#!/usr/bin/env bash
# Run from the user's writable gb_check_new folder after unpacking the repair bundle.
set -euo pipefail

work="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="${PAN_NEURO_ROOT:-/data02/linzhenzong/GB2/Pan-neuro}"
gb_sdc="${GB2_SDC_FILE:-$root/GB2/GB2_SDC_4S156/mean_SDC.csv}"
matrix="$root/GB2/GB2_SDC_4S156/SDC_mean_matrix_4S156.csv"
script="$work/21_compare_c3_gb2_mean_sdc.py"
membership="$work/cohort_union_membership.csv"
c3_sdc="$work/C3_mean_SDC_7523.csv"
out="$work/results_C3_GB2_mean_SDC/run_$(date +%Y%m%d_%H%M%S)"

for file in "$script" "$work/20_compare_c3_gb2_baseline.py" "$membership" "$c3_sdc" "$gb_sdc"; do
    if [[ ! -r "$file" ]]; then
        printf 'Input is absent or unreadable: %s\n' "$file" >&2
        if [[ "$file" == "$gb_sdc" ]]; then
            printf 'Use GB2_SDC_FILE=/path/to/readable/mean_SDC.csv bash %s\n' "$0" >&2
        fi
        exit 1
    fi
done

# The user's step 18 image-score file provides an independent ID coverage check.
# Its rows include imaging patients outside the final complete-case visit union.
if [[ -r "$work/GB2_map_scores.csv" ]]; then
    python - "$membership" "$work/GB2_map_scores.csv" <<'PY'
import sys
import pandas as pd

def normalize(values):
    return values.astype('string').str.strip().str.replace(r'^(\d+)\.0+$', r'\1', regex=True)

roster = pd.read_csv(sys.argv[1], dtype=str)
scores = pd.read_csv(sys.argv[2], dtype=str)
ids = normalize(scores['id'])
required = set(normalize(roster.loc[roster['cohort'].eq('GB2'), 'id']))
if ids.isna().any() or ids.eq('').any() or ids.duplicated().any():
    raise SystemExit('GB2_map_scores.csv has missing or duplicate IDs')
if roster.loc[roster['cohort'].eq('GB2')].shape[0] != 11045 or len(required) != 11045:
    raise SystemExit('Locked GB2 membership is invalid; expected 11,045 unique IDs')
missing = required - set(ids)
print(f'Own GB2_map_scores.csv: {len(ids):,} IDs, matched locked GB2 roster: {len(required)-len(missing):,}/11,045')
if missing:
    raise SystemExit(f'{len(missing)} final GB2 IDs are absent from the owned mapping file; verify its version')
PY
else
    printf 'Optional GB2_map_scores.csv unavailable; use the verified membership file directly.\n'
fi

# Select the ROI cross-check only when readable. The project-root argument is
# the owned work folder; all required sources are specified explicitly.
args=(--project-root "$work" --membership-file "$membership"
      --c3-sdc "$c3_sdc" --c3-sdc-id id
      --gb2-sdc "$gb_sdc" --out-dir "$out")
if [[ -r "$matrix" ]]; then
    args+=(--gb2-sdc-matrix "$matrix")
fi

python -u "$script" "${args[@]}"
