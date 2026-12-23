#!/usr/bin/env python3
"""Extract and compare the 4S156 mean SDC of the final C3 and GB2 cohorts.

Place this script and 20_compare_c3_gb2_baseline.py in the same server
directory (C3_CV) and run:

    python 21_compare_c3_gb2_mean_sdc.py

The default mode reconstructs the actual final visit memberships from the
archived model inputs. To use the already verified patient-ID union without
reading the other clinical and imaging sources, pass --membership-file
cohort_union_membership.csv.

Dependencies: pandas, numpy, scipy, openpyxl (Excel input in default mode).
All input files are read-only. Outputs include the matched patient-level
mean SDC, the between-cohort statistics and a Table 1-ready row.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd


# Reuse the same ID normalization, exact visit eligibility, C3 ROI correction,
# descriptive statistics and group test as the main baseline-characteristics code.
sys.dont_write_bytecode = True
try:
    baseline = import_module('20_compare_c3_gb2_baseline')
except ModuleNotFoundError as error:
    if error.name == '20_compare_c3_gb2_baseline':
        sys.exit('Place 20_compare_c3_gb2_baseline.py beside this script before running.')
    raise
VISITS = baseline.VISITS
EXPECTED = {'C3': (7490, 7358, 7128, 7523), 'GB2': (11045, 10738, 10231, 11045)}
GB2_COMMON_SCORE_N = 11059
GB2_PRE_RECURRENCE = (11045, 10806, 10376)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project-root', type=Path, default=baseline.PROJECT)
    parser.add_argument('--membership-file', type=Path,
                        help='Optional verified cohort_union_membership.csv from step 20')
    parser.add_argument('--c3-sdc', type=Path, help='C3 156-ROI SDC matrix or corrected mean_sdc CSV')
    parser.add_argument('--c3-sdc-id', default='subject_id', help='Use id for an archived corrected C3 mean CSV')
    parser.add_argument('--gb2-sdc', type=Path, help='GB2 mean_SDC.csv with subject_id and mean_sdc')
    parser.add_argument('--gb2-sdc-matrix', type=Path,
                        help='Optional GB2 4S156 ROI mean matrix for independent equality check')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--allow-missing', action='store_true',
                        help='Report available-case SDC comparison if the locked roster has missing values')
    args = parser.parse_args()
    root = args.project_root
    args.c3_sdc = args.c3_sdc or root / 'C3/C3_SDC_NT/4S156/SDC_mean_matrix_4S156.csv'
    args.gb2_sdc = args.gb2_sdc or root / 'GB2/GB2_SDC_4S156/mean_SDC.csv'
    default_matrix = root / 'GB2/GB2_SDC_4S156/SDC_mean_matrix_4S156.csv'
    if args.gb2_sdc_matrix is None and default_matrix.is_file():
        args.gb2_sdc_matrix = default_matrix
    args.out_dir = args.out_dir or (root / 'C3_CV/results_C3_GB2_mean_SDC' /
                                   datetime.now().strftime('run_%Y%m%d_%H%M%S_%f'))
    return args


def membership_from_visits(cohort, visits):
    ids = sorted(set.union(*(visits[visit] for visit in VISITS)))
    table = pd.DataFrame({'cohort': cohort, 'id': ids})
    for visit in VISITS:
        table[f'in_{visit}'] = table['id'].isin(visits[visit])
    return table


def validate_membership(table, source):
    columns = ['cohort', 'id', *[f'in_{visit}' for visit in VISITS]]
    baseline.require_columns(table, columns, source)
    table = table[columns].copy()
    table['cohort'] = table['cohort'].astype('string').str.strip().str.upper()
    if set(table['cohort'].dropna()) != set(EXPECTED) or table['cohort'].isna().any():
        raise ValueError(f'{source}: expected only C3 and GB2 membership records')
    frames = []
    for cohort, numbers in EXPECTED.items():
        frame = baseline.index_data(table.loc[table['cohort'].eq(cohort)].copy(),
                                    'id', cohort, source)
        for visit in VISITS:
            column = f'in_{visit}'
            value = frame[column].astype('string').str.strip().str.casefold()
            if not value.isin(['true', 'false', '1', '0']).all():
                raise ValueError(f'{source}: invalid {cohort} {column} membership flag')
            frame[column] = value.isin(['true', '1'])
        flags = frame[[f'in_{visit}' for visit in VISITS]]
        observed = tuple(map(int, flags.sum())) + (len(frame),)
        if observed != numbers or not flags.any(axis=1).all():
            raise ValueError(f'{source}: {cohort} expected visit and union counts {numbers}, found {observed}')
        frames.append(frame.reset_index())
    return pd.concat(frames, ignore_index=True)


def reconstruct_membership(args):
    """Use the previously archived model memberships and apply recurrence per visit."""
    root = args.project_root
    c3_run = root / baseline.C3_RUN
    gb18_run = root / baseline.GB18_RUN
    gb19_run = root / baseline.GB19_RUN
    c3_roster = baseline.select_roster(c3_run / 'full_pca/frozen9_scores.csv', 'C3', 'complete_nine',
                                       EXPECTED['C3'][-1])
    c3_paths = [c3_run / 'inputs' / f'FDNT_absFDC_FisherZ_4S156_s156_{visit}.csv' for visit in VISITS]
    c3_visits = baseline.c3_visit_rosters(SimpleNamespace(c3_visit_rosters=c3_paths,
                                                         expected_c3_visits=EXPECTED['C3'][:3]), c3_roster)
    gb2_roster = baseline.select_roster(gb19_run / 'gb2_map_scores.csv', 'GB2', 'common_score', GB2_COMMON_SCORE_N)
    gb2_clinical = root / baseline.GB_CLINICAL
    raw = baseline.indexed(gb2_clinical, 'ID', 'GB2', 'Sheet1')
    raw, _ = baseline.subset(raw, gb2_roster, gb2_clinical)
    # The existing step 20 helper independently verifies raw complete-case
    # eligibility against the archived OOF IDs and applies hospital separation.
    config = SimpleNamespace(gb2_clinical=gb2_clinical, gb2_recurrence_file=None,
                             gb2_recurrence_mode='visit-union', gb2_hospital_col='脱敏中心编码',
                             gb2_visit_roster=gb18_run / 'oof_logloss.csv',
                             expected_gb2_before=GB2_PRE_RECURRENCE,
                             expected_gb2_visits=EXPECTED['GB2'][:3], local_archive=False,
                             gb2_fdc=gb18_run / 'GB2_map_scores.csv', gb2_sdc=args.gb2_sdc)
    _, audit, _, gb2_visits = baseline.filter_gb2_recurrence(raw, config)
    membership = pd.concat([membership_from_visits('C3', c3_visits),
                            membership_from_visits('GB2', gb2_visits)], ignore_index=True)
    return validate_membership(membership, 'archived visit model inputs'), audit


def load_sdc(args, membership):
    rows, audit, matching = [], [], []
    for cohort in EXPECTED:
        subjects = membership.loc[membership['cohort'].eq(cohort)].set_index('id')
        if cohort == 'C3':
            source = args.c3_sdc
            raw = baseline.c3_mean_sdc(source, args.c3_sdc_id, subjects.index, matching)
        else:
            source = args.gb2_sdc
            table = baseline.indexed(source, 'subject_id', cohort)
            baseline.require_columns(table, ['mean_sdc'], source)
            selected, absent = baseline.subset(table, subjects.index, source, require_all=False)
            matching.append(dict(cohort=cohort, check='GB2 designated patient mean_SDC table',
                                 source=str(source), n_roster_ids_missing=absent))
            raw = selected['mean_sdc']
        if raw.astype('string').str.strip().str.endswith(('%', '％'), na=False).any():
            raise ValueError(f'{source}: expected the original 0–1 probability-scale values, found percentage text')
        values = baseline.clean_numeric(raw, cohort, 'mean_sdc', audit, str(source))
        if values.gt(1).any():
            raise ValueError(f'{source}: mean SDC exceeds 1 for {int(values.gt(1).sum())} included patients. Check units.')
        if cohort == 'GB2' and args.gb2_sdc_matrix is not None:
            # The GB2 extraction writes the weak-ROI-zeroed values and their
            # equal 156-ROI mean to two separate files. Confirm they agree.
            matrix = baseline.indexed(args.gb2_sdc_matrix, 'subject_id', cohort)
            matrix, n_absent = baseline.subset(matrix, subjects.index, args.gb2_sdc_matrix, require_all=False)
            roi = [f'roi_{i:03d}' for i in range(1, 157)]
            baseline.require_columns(matrix, roi, args.gb2_sdc_matrix)
            if {col for col in matrix if col.startswith('roi_')} != set(roi):
                raise ValueError('GB2 SDC matrix does not contain exactly 156 ROI columns')
            roi_values = matrix[roi].apply(pd.to_numeric, errors='raise').astype(float)
            if np.isinf(roi_values.to_numpy()).any() or roi_values.lt(0).any().any() or roi_values.gt(1).any().any():
                raise ValueError('GB2 SDC ROI matrix contains values outside the 0–1 probability scale')
            recomputed = roi_values.mean(axis=1, skipna=False)
            comparable = recomputed.notna() & values.notna()
            difference = (recomputed[comparable] - values[comparable]).abs()
            if not np.allclose(recomputed[comparable], values[comparable], rtol=1e-8, atol=1e-10):
                raise ValueError('GB2 mean_SDC.csv disagrees with the equal mean of the 156 ROI matrix')
            matching.append(dict(cohort=cohort, check='156 ROI equal mean independently verified',
                                 source=str(args.gb2_sdc_matrix), n_roster_ids_missing=n_absent,
                                 n_compared=int(comparable.sum()), n_incomplete_roi=int(recomputed.isna().sum()),
                                 max_absolute_difference=float(difference.max()) if len(difference) else None))
            if not comparable.any():
                raise ValueError('GB2 mean table and ROI matrix have no valid matched patient values')
        subjects['mean_sdc'] = values
        rows.append(subjects.reset_index())
    return pd.concat(rows, ignore_index=True), audit, matching


def comparison(data):
    c3 = data.loc[data['cohort'].eq('C3'), 'mean_sdc'].dropna()
    gb2 = data.loc[data['cohort'].eq('GB2'), 'mean_sdc'].dropna()
    test, statistic, p, smd = baseline.compare(c3, gb2, 'median')
    numbers = dict(variable='mean_sdc', characteristic='Mean SDC', summary_type='median',
                   c3=baseline.summary(c3, 'median', 5), gb2=baseline.summary(gb2, 'median', 5),
                   c3_valid=len(c3), gb2_valid=len(gb2),
                   c3_missing=EXPECTED['C3'][-1] - len(c3), gb2_missing=EXPECTED['GB2'][-1] - len(gb2),
                   test=test, statistic=statistic, p_value=p, p_below_float_precision=(p == 0), abs_smd=smd,
                   rank_biserial=(2 * statistic / (len(c3) * len(gb2)) - 1 if len(c3) and len(gb2) else np.nan),
                   **baseline.distribution(c3, 'c3'), **baseline.distribution(gb2, 'gb2'))
    return pd.DataFrame([numbers])


def file_hash(path):
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    args = parse_args()
    if args.membership_file:
        membership = validate_membership(baseline.read_table(args.membership_file), args.membership_file)
        roster_audit = {'source': str(args.membership_file), 'membership_sha256': file_hash(args.membership_file)}
    else:
        membership, roster_audit = reconstruct_membership(args)
    data, audit, matching = load_sdc(args, membership)
    result = comparison(data)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    data.to_csv(args.out_dir / 'C3_GB2_mean_SDC_by_patient.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(audit).to_csv(args.out_dir / 'sdc_source_QC.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(matching).to_csv(args.out_dir / 'sdc_matching_QC.csv', index=False, encoding='utf-8-sig')
    manifest = dict(c3_sdc=str(args.c3_sdc), c3_sdc_sha256=file_hash(args.c3_sdc),
                    gb2_sdc=str(args.gb2_sdc), gb2_sdc_sha256=file_hash(args.gb2_sdc),
                    gb2_20261219_source_sha256='656ffedf44ab3b3e8bf93bbfd46c2a7554a65d60eb836987f151aea2fe4a4cb4',
                    gb2_sdc_matrix=str(args.gb2_sdc_matrix) if args.gb2_sdc_matrix else None,
                    scale='Original 0–1 probability-scale values for both cohorts',
                    membership=roster_audit, expected_visit_and_union_counts=EXPECTED,
                    c3_method='Equal mean across all 156 ROIs, including zeros, after ROI negative-value clipping; '
                              'or the already corrected patient mean_SDC table when specified.',
                    gb2_method='Read the designated subject_id/mean_sdc model source. Prior GB2 extraction '
                               'computes the equal mean of 156 ROI means after including zero voxels and zeroing weak ROIs.',
                    inference='Two-sided Mann-Whitney U, raw-value absolute SMD and rank-biserial correlation.',
                    n_missing_c3=int(result.at[0, 'c3_missing']), n_missing_gb2=int(result.at[0, 'gb2_missing']))
    (args.out_dir / 'analysis_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
                                                                    default=str), encoding='utf-8')
    if manifest['gb2_sdc_sha256'] != manifest['gb2_20261219_source_sha256']:
        print('GB2 mean SDC file hash differs from the 12/19 archive. Verify the source version in the manifest.',
              file=sys.stderr)
    if (manifest['n_missing_c3'] or manifest['n_missing_gb2']) and not args.allow_missing:
        raise ValueError('SDC is missing or invalid for patients in the locked complete-case cohorts. '
                         f'See QC and patient-level data in {args.out_dir}. Verify the original input version, '
                         'or explicitly use --allow-missing for an available-case comparison.')
    if not result.at[0, 'c3_valid'] or not result.at[0, 'gb2_valid']:
        raise ValueError(f'No valid SDC observations for one cohort. See {args.out_dir}.')
    result.to_csv(args.out_dir / 'mean_SDC_comparison_statistics.csv', index=False, encoding='utf-8-sig')
    header = ['Characteristic', f"C3 (N={EXPECTED['C3'][-1]:,})", f"GB2 (N={EXPECTED['GB2'][-1]:,})", 'P value', '|SMD|']
    display = pd.DataFrame(baseline.display_results(result), columns=header)
    display.to_csv(args.out_dir / 'Table1_mean_SDC_row.csv', index=False, encoding='utf-8-sig')
    print(display.to_string(index=False))
    print(f"Valid observations: C3 {result.at[0, 'c3_valid']:,}/{EXPECTED['C3'][-1]:,}, "
          f"GB2 {result.at[0, 'gb2_valid']:,}/{EXPECTED['GB2'][-1]:,}")
    print(f'Output: {args.out_dir.resolve()}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        sys.exit(f'Error: {error}')
