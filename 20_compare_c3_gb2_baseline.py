#!/usr/bin/env python3
"""Compare the C3 discovery and GB2 external-validation baseline cohorts.

Run on the Pan-neuro server (Python 3.10+):
    python 20_compare_c3_gb2_baseline.py

Dependencies: pandas, numpy, scipy, openpyxl, python-docx.
All inputs are read-only. Use --help to override paths after relocation.
The starting rosters are the C3 fixed-nine PCA cohort (7,523) and GB2
common-score cohort (11,059). The default population is the patient-ID
union of the actual 3-, 6-, and 12-month model samples. GB2 recurrent
stroke is excluded independently within the corresponding visit.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats


PROJECT = Path('/data02/linzhenzong/GB2/Pan-neuro')
C3_RUN = Path('C3_CV/results_c3_7582/run_20261213_154153')
GB18_RUN = Path('C3_CV/results_18_gb2/run_20261219_222454_637105')
GB19_RUN = Path('C3_CV/results_19_gb2_hospital/run_20261220_010054_271436')
C3_CLINICAL = Path('C3/C3_clinical_cst_7582_20261213_123250_575247/'
                   'C3_merged_clinical_lesion_add_CST_clinical_cst_recomputed_7582.csv')
GB_CLINICAL = Path('GB2/GB2_selected_afterthrombolysis_CST.xlsx')
VISITS = ('m3', 'm6', 'm12')
GB2_RECURRENCE = {'m6': ('m6_is', 'm6_ich'), 'm12': ('m12_is', 'm12_ich')}

# Exact source columns, as recorded in export_reaudited.py (C3) and
# results_18_gb2/.../clinical_sources.json (GB2). C3 clinical files may
# use upper-case headers. These are normalized on reading.
C3_COLUMNS = {
    'gender': 'gender', 'age': 'age', 'a_nihss': 'a_nihss',
    'h_mrs': 'h_mrs', 'h_stroke': 'h_stroke', 'd_hypt': 'd_hypt',
    'd_diab': 'd_diab', 'd_lipid': 'd_lipid',
    'volume_ml': 'lesion_volume_mm3', 'cst_load(%)': 'cst_load(%)',
}
GB_COLUMNS = {
    'gender': 'gender', 'age': 'age', 'a_nihss': 'a_nihss_1',
    'h_mrs': 'h_mrs', 'h_stroke': 'h_stroke01', 'd_hypt': 'h_hypt01',
    'd_diab': 'h_diab01', 'd_lipid': 'h_lipid01',
    'volume_ml': 'lesion_volume_ml', 'cst_load(%)': 'cst_load(%)',
}
BINARY = ('gender', 'h_stroke', 'd_hypt', 'd_diab', 'd_lipid')
BOUNDS = {'age': (18, 120), 'a_nihss': (0, 42), 'h_mrs': (0, 6),
          'volume_ml': (0, np.inf), 'cst_load(%)': (0, 100),
          'mean_fdc': (0, np.inf), 'mean_sdc': (0, 100)}

# The display uses original clinically interpretable units. The model's
# log1p lesion volume is also exported in the numeric results CSV.
ROWS = (
    ('age', 'Age, years', 'mean', 1),
    ('gender', 'Male sex, n (%)', 'binary', 1),
    ('a_nihss', 'Admission NIHSS score', 'median', 0),
    ('h_mrs', 'Pre-stroke mRS score', 'median', 0),
    ('h_stroke', 'History of stroke, n (%)', 'binary', 1),
    ('d_hypt', 'Hypertension, n (%)', 'binary', 1),
    ('d_diab', 'Diabetes mellitus, n (%)', 'binary', 1),
    ('d_lipid', 'Dyslipidaemia, n (%)', 'binary', 1),
    ('volume_ml', 'Lesion volume, mL', 'median', 2),
    ('cst_load(%)', 'CST lesion load, %', 'median', 2),
    ('mean_fdc', 'Mean FDC', 'median', 2),
    ('mean_sdc', 'Mean SDC', 'median', 5),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project-root', type=Path, default=PROJECT)
    parser.add_argument('--local-archive', type=Path, metavar='WORKSPACE',
                        help='Produce a provisional table from archived local data. GB2 mean SDC is unavailable.')
    for name in ('c3-clinical', 'c3-roster', 'c3-sdc', 'gb2-clinical',
                 'gb2-roster', 'gb2-fdc', 'gb2-sdc', 'out-dir'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--c3-fdc', type=Path, nargs='+',
                        help='Archived 4S156 FDNT tables containing id and mean_fdc (one or more visits)')
    parser.add_argument('--c3-clinical-id', default='selected_id')
    parser.add_argument('--c3-sdc-id', default='subject_id',
                        help='ID in raw SDC matrix or a corrected mean_sdc CSV')
    parser.add_argument('--gb2-clinical-id', default='ID')
    parser.add_argument('--gb2-sheet', default='Sheet1')
    parser.add_argument('--gb2-recurrence-mode', choices=('visit-union', 'any', 'm6', 'm12', 'none'),
                        default='visit-union', help='visit-union: union of final visit model samples (default). '
                        'The other modes are recurrence-only sensitivity tables using the starting cohort.')
    parser.add_argument('--gb2-visit-roster', type=Path,
                        help='Pre-recurrence complete-case id,timepoint CSV (default: archived step 18 oof_logloss.csv)')
    parser.add_argument('--c3-visit-rosters', type=Path, nargs=3, metavar=('M3', 'M6', 'M12'),
                        help='Exact C3 model visit rosters, in visit order (default: three archived FDNT input CSVs)')
    parser.add_argument('--expected-c3-visits', type=int, nargs=3, default=[7490, 7358, 7128])
    parser.add_argument('--expected-gb2-before', type=int, nargs=3, default=[11045, 10806, 10376],
                        help='Archived complete-case counts before recurrence exclusion')
    parser.add_argument('--expected-gb2-visits', type=int, nargs=3, default=[11045, 10738, 10231],
                        help='Final visit model counts after recurrence and hospital-separation exclusions')
    parser.add_argument('--gb2-hospital-col', default='脱敏中心编码')
    parser.add_argument('--gb2-recurrence-file', type=Path,
                        help='Optional separate patient-level Excel/CSV with all four recurrence fields')
    parser.add_argument('--gb2-recurrence-id', help='ID column in separate recurrence file (default: clinical ID column)')
    parser.add_argument('--gb2-recurrence-sheet', default='Sheet1')
    parser.add_argument('--c3-stroke-yes-code', type=int, choices=(1, 2), default=2,
                        help='C3 H_STROKE affirmative code, default 2 (verify against codebook)')
    parser.add_argument('--expected-c3', type=int, default=7523)
    parser.add_argument('--expected-gb2', type=int, default=11059)
    args = parser.parse_args()
    root = args.project_root
    if args.local_archive:
        workspace = args.local_archive.resolve()
        revision = workspace / 'Science Bulletin/返修'
        c3_run = revision / 'results_7582/results_c3_7582/run_20261213_154153'
        args.c3_clinical = args.c3_clinical or (revision / 'fixed8_results_7582/fixed8_20261215_001621'
                                                 / 'full_pca/spatial_inputs.csv')
        args.c3_clinical_id = 'id'
        args.c3_roster = args.c3_roster or c3_run / 'full_pca/frozen9_scores.csv'
        args.c3_fdc = args.c3_fdc or [c3_run / 'inputs' /
                                     f'FDNT_absFDC_FisherZ_4S156_s156_{visit}.csv' for visit in VISITS]
        args.c3_sdc = args.c3_sdc or (revision / 'results_1218/fixed9_PO_C3_7582_clinical_only'
                                      / 'results_20261218_130606/rebuild_inputs/matched_covariates.csv')
        args.c3_sdc_id = 'id'
        args.gb2_clinical = args.gb2_clinical or workspace / 'GB_results/00_merged_directional_balance_ordinal_mrs.csv'
        args.gb2_clinical_id = 'subject_id'
        gb18_run = revision / 'results_1222_new/results_18_gb2/run_20261219_222454_637105'
        gb19_run = revision / 'results_1222_new/results_19_gb2_hospital/run_20261220_010054_271436'
        args.gb2_roster = args.gb2_roster or gb19_run / 'gb2_map_scores.csv'
        args.gb2_fdc = args.gb2_fdc or gb18_run / 'GB2_map_scores.csv'
        args.gb2_visit_roster = args.gb2_visit_roster or gb18_run / 'oof_logloss.csv'
        args.gb2_archive_audit = gb18_run / 'clinical_audit.csv'
        args.gb2_archive_visit_categories = gb18_run / 'gb2_categories.csv'
        args.c3_visit_rosters = args.c3_visit_rosters or [c3_run / 'inputs' /
                                  f'FDNT_absFDC_FisherZ_4S156_s156_{visit}.csv' for visit in VISITS]
        args.out_dir = args.out_dir or (workspace / 'output' /
                                        datetime.now().strftime('C3_GB2_baseline_archive_%Y%m%d_%H%M%S_%f'))
        return args
    args.c3_clinical = args.c3_clinical or root / C3_CLINICAL
    args.c3_roster = args.c3_roster or root / C3_RUN / 'full_pca/frozen9_scores.csv'
    args.c3_fdc = args.c3_fdc or [root / C3_RUN / 'inputs' /
                                 f'FDNT_absFDC_FisherZ_4S156_s156_{visit}.csv' for visit in VISITS]
    args.c3_sdc = args.c3_sdc or root / 'C3/C3_SDC_NT/4S156/SDC_mean_matrix_4S156.csv'
    args.gb2_clinical = args.gb2_clinical or root / GB_CLINICAL
    args.gb2_roster = args.gb2_roster or root / GB19_RUN / 'gb2_map_scores.csv'
    args.gb2_fdc = args.gb2_fdc or root / GB18_RUN / 'GB2_map_scores.csv'
    args.gb2_visit_roster = args.gb2_visit_roster or root / GB18_RUN / 'oof_logloss.csv'
    args.c3_visit_rosters = args.c3_visit_rosters or [root / C3_RUN / 'inputs' /
                              f'FDNT_absFDC_FisherZ_4S156_s156_{visit}.csv' for visit in VISITS]
    args.gb2_sdc = args.gb2_sdc or root / 'GB2/GB2_SDC_4S156/mean_SDC.csv'
    args.out_dir = args.out_dir or (root / 'C3_CV/results_C3_GB2_baseline' /
                                   datetime.now().strftime('run_%Y%m%d_%H%M%S_%f'))
    return args


def read_table(path, sheet='Sheet1'):
    if not path.is_file():
        raise FileNotFoundError(f'Input not found: {path}')
    if path.suffix.lower() in {'.xlsx', '.xlsm'}:
        data = pd.read_excel(path, sheet_name=sheet, dtype=str, engine='openpyxl')
    else:
        sep = '\t' if path.suffix.lower() == '.tsv' else ','
        for encoding in ('utf-8-sig', 'gb18030'):
            try:
                data = pd.read_csv(path, dtype=str, encoding=encoding, sep=sep, low_memory=False)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError(f'Cannot decode: {path}')
    data = data.dropna(how='all')
    data.columns = data.columns.str.strip().str.casefold()
    if data.columns.duplicated().any():
        raise ValueError(f'Duplicate normalized column names: {path}')
    return data


def require_columns(data, columns, path):
    missing = set(columns) - set(data.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')


def indexed(path, id_col, cohort, sheet='Sheet1'):
    data = read_table(path, sheet)
    return index_data(data, id_col, cohort, path)


def index_data(data, id_col, cohort, path, allow_repeats=False):
    id_col = id_col.strip().casefold()
    require_columns(data, [id_col], path)
    ids = data.pop(id_col).astype('string').str.strip()
    ids = ids.str.replace(r'^(\d+)\.0+$', r'\1', regex=True)
    if cohort == 'C3':
        # C3 archives define positive integer IDs. GB2 IDs are strings and
        # their leading zeros must be preserved.
        valid = ids.str.fullmatch(r'[0-9]+', na=False)
        if not valid.all():
            raise ValueError(f'{path}: malformed numeric C3 ID')
        ids = ids.str.lstrip('0')
    if ids.isna().any() or ids.eq('').any() or (not allow_repeats and ids.duplicated().any()):
        raise ValueError(f'{path}: empty or duplicate patient ID')
    data.index = pd.Index(ids.astype(str), name='id')
    return data


def select_roster(path, cohort, flag, expected):
    data = indexed(path, 'id', cohort)
    require_columns(data, [flag], path)
    values = data[flag].str.strip().str.casefold()
    if not values.isin(['true', 'false', '1', '0']).all():
        raise ValueError(f'{path}: unexpected eligibility flag in {flag}')
    ids = data.index[values.isin(['true', '1'])]
    if len(ids) != expected:
        raise ValueError(f'{cohort}: selected {len(ids)} patients, expected {expected}. '
                         'Check the source or explicitly set --expected-c3/--expected-gb2.')
    return ids


def subset(data, ids, path, require_all=True):
    missing = ids.difference(data.index)
    if require_all and len(missing):
        raise ValueError(f'{path}: {len(missing)} roster patients absent from source')
    return data.reindex(ids), len(missing)


def clean_numeric(raw, cohort, key, audit, source, allowed=None, scale=1.0):
    """Invalid or missing observations stay missing, with aggregate diagnostics."""
    raw = raw.astype('string').str.strip().replace('', pd.NA)
    numeric_text = raw
    if key == 'cst_load(%)':
        # Archived GB2 reader also accepts values written as percentage text.
        numeric_text = raw.str.rstrip('%％')
    elif key == 'mean_sdc':
        suffix = raw.dropna().str.endswith(('%', '％'))
        if suffix.any() and not suffix.all():
            raise ValueError(f'{source}: mixed percentage and numeric SDC units')
        numeric_text = raw.str.rstrip('%％')
    num = pd.to_numeric(numeric_text, errors='coerce').astype(float) * scale
    good = pd.Series(np.isfinite(num), index=raw.index)
    if allowed is not None:
        good &= num.isin(allowed)
    else:
        low, high = BOUNDS.get(key, (0, np.inf))
        good &= num.between(low, high)
        if key in ('a_nihss', 'h_mrs'):
            good &= num.mod(1).eq(0)
    invalid = raw.notna() & ~good
    audit.append(dict(cohort=cohort, variable=key, source=source,
                      n_total=len(raw), n_raw_missing=int(raw.isna().sum()),
                      n_invalid=int(invalid.sum()), n_valid=int(good.sum()),
                      invalid_values=json.dumps(raw[invalid].value_counts().head(20).to_dict(),
                                                ensure_ascii=False)))
    return num.where(good)


def c3_mean_fdc(paths, roster):
    columns = []
    for path in paths:
        data = indexed(path, 'id', 'C3')
        require_columns(data, ['mean_fdc'], path)
        columns.append(pd.to_numeric(data['mean_fdc'], errors='raise').rename(str(path)))
    frame = pd.concat(columns, axis=1).reindex(roster)
    # Baseline FDC should be the same for all visits of the same patient.
    reference = frame.bfill(axis=1).iloc[:, 0]
    for column in frame:
        both = frame[column].notna() & reference.notna()
        if not np.allclose(frame.loc[both, column], reference[both], rtol=1e-8, atol=1e-10):
            raise ValueError('Inconsistent C3 mean_fdc across archived visit files')
    if reference.isna().any():
        raise ValueError(f'C3 mean_fdc missing for {int(reference.isna().sum())} PCA patients')
    return reference


def c3_mean_sdc(path, id_col, roster, audit):
    data = indexed(path, id_col, 'C3')
    data, missing_ids = subset(data, roster, path, require_all=False)
    if 'mean_sdc' in data.columns:
        values = data['mean_sdc']
        audit.append(dict(cohort='C3', check='SDC precomputed mean',
                          source=str(path), n_roster_ids_missing=missing_ids))
        return values
    roi = [f'roi_{i:03d}' for i in range(1, 157)]
    require_columns(data, roi, path)
    actual = {column for column in data if column.startswith('roi_')}
    if actual != set(roi):
        raise ValueError(f'{path}: expected exactly the 156 4S156 ROI columns')
    matrix = data[roi].apply(pd.to_numeric, errors='raise').astype(float)
    if np.isinf(matrix.to_numpy()).any():
        raise ValueError(f'{path}: infinite ROI SDC values')
    negatives = matrix.lt(0)
    # The recent rebuild_clinical.py uses zero clipping for negative ROI values
    # and the equal mean of all 156 ROIs, including zeros, with no partial mean.
    audit.append(dict(cohort='C3', check='SDC negative ROI correction', source=str(path),
                      n_roster_ids_missing=missing_ids,
                      n_negative_rois=int(negatives.sum().sum()),
                      n_patients_with_negative_roi=int(negatives.any(axis=1).sum()),
                      n_patients_with_incomplete_rois=int(matrix.isna().any(axis=1).sum())))
    return matrix.clip(lower=0).mean(axis=1, skipna=False)


def archive_c3_clinical(args, roster, joins):
    """The frozen-eight export has the identical frozen-nine pooled ID roster."""
    data = index_data(read_table(args.c3_clinical), args.c3_clinical_id, 'C3',
                      args.c3_clinical, allow_repeats=True)
    covariates = [column for column in C3_COLUMNS.values() if column != 'lesion_volume_mm3']
    covariates.append('log_volume')
    require_columns(data, ['timepoint', *covariates], args.c3_clinical)
    if data.reset_index().duplicated(['id', 'timepoint']).any():
        raise ValueError('Duplicate C3 ID and visit in archive')
    if not data.groupby(level=0)[covariates].nunique(dropna=False).le(1).all().all():
        raise ValueError('C3 archived baseline characteristics differ across visits')
    unique = data.loc[~data.index.duplicated(), covariates].copy()
    if set(unique.index) != set(roster):
        raise ValueError('C3 archived patient IDs do not equal the fixed-nine roster')
    unique['lesion_volume_mm3'] = 1000 * np.expm1(pd.to_numeric(unique['log_volume'], errors='raise'))
    updates = indexed(args.c3_sdc, args.c3_sdc_id, 'C3')
    require_columns(updates, ['h_stroke', 'mean_sdc'], args.c3_sdc)
    latest = subset(updates, unique.index, args.c3_sdc)[0]['h_stroke']
    changed = (unique['h_stroke'].astype(float) != latest.astype(float)).sum()
    unique['h_stroke'] = latest
    joins.append(dict(cohort='C3', check='Archived clinical values and 12/18 H_STROKE update',
                      source=str(args.c3_clinical), update_source=str(args.c3_sdc),
                      n_source=len(data), n_unique=len(unique), n_h_stroke_changed=int(changed)))
    return unique


def validate_archive_gb2(raw, path):
    """Verify available archived categorical distributions against the 12/19 audit."""
    profile = read_table(path).set_index('term')['profile']
    for key in BINARY:
        column = GB_COLUMNS[key]
        observed = pd.to_numeric(raw[column], errors='raise').value_counts().to_dict()
        expected = ast.literal_eval(profile.loc[key])
        if observed != expected:
            raise ValueError(f'GB2 local archive {column} counts disagree with latest clinical audit')
    observed = raw['group'].value_counts().to_dict()
    if observed != json.loads(profile.loc['group']):
        raise ValueError('GB2 local archive trial group counts disagree with latest clinical audit')
    grades = json.loads(profile.loc['hgrade'])
    if sum(grades.values()) != len(raw):
        raise ValueError('GB2 archived hospital-grade profile has a different denominator')
    return grades


def c3_visit_rosters(args, roster):
    """Confirm that the C3 pooled roster is the union of its actual visit samples."""
    visits = {}
    for visit, path, expected in zip(VISITS, args.c3_visit_rosters, args.expected_c3_visits):
        visit_ids = indexed(path, 'id', 'C3').index
        if len(visit_ids) != expected:
            raise ValueError(f'C3 {visit}: expected {expected} model patients, found {len(visit_ids)}')
        visits[visit] = set(visit_ids)
    if set.union(*visits.values()) != set(roster):
        raise ValueError('C3 model-visit union differs from the frozen PCA roster')
    return visits


def gb2_hospitals(raw, column):
    """Read the same Cxxx hospital identities used by the fixed-effect model."""
    names = pd.Series(raw.index, index=raw.index, dtype='string').str.strip().str.upper()
    prefix = names.str.extract(r'^(C[0-9]{3})(?=[A-Z_\-]|$)', expand=False)
    column = column.strip().casefold()
    if column in raw:
        explicit = raw[column].astype('string').str.strip().str.upper().replace('', pd.NA)
        invalid = explicit.notna() & ~explicit.str.fullmatch(r'C[0-9]{3}', na=False)
        mismatch = explicit.notna() & prefix.notna() & explicit.ne(prefix).fillna(False)
        if invalid.any() or mismatch.any():
            raise ValueError('GB2 hospital codes are invalid or conflict with the patient ID prefix')
        hospitals = explicit.combine_first(prefix)
    else:
        hospitals = prefix
    if hospitals.isna().any():
        raise ValueError('GB2 hospital column or Cxxx patient ID prefix is required for visit model samples')
    return hospitals


def remove_separated_hospitals(sample):
    """Mirror gb2_validate.visit_model_inputs's hospital fixed-effect eligibility."""
    removed = []
    while sample['mrs'].nunique() >= 2:
        limits = sample.groupby('hospital')['mrs'].agg(['min', 'max'])
        extreme = limits['min'].isin([sample['mrs'].min(), sample['mrs'].max()])
        omit = limits.index[limits['min'].eq(limits['max']) & extreme]
        if omit.empty:
            break
        removed.extend(map(str, omit))
        sample = sample.loc[~sample['hospital'].isin(omit)]
    return sample, removed


def gb2_visit_rosters(raw, args, masks):
    """Reconstruct final model memberships from the archived pre-recurrence OOF roster."""
    path = args.gb2_visit_roster
    # Each patient and visit appears once per CV repetition in the OOF file.
    # Only ID and visit determine membership, so read those columns alone.
    data = pd.read_csv(path, usecols=['id', 'timepoint'], dtype=str, encoding='utf-8-sig')
    data = index_data(data, 'id', 'GB2', path, allow_repeats=True)
    data['timepoint'] = data['timepoint'].str.strip().str.casefold()
    if not data['timepoint'].isin(VISITS).all():
        raise ValueError(f'{path}: unexpected visit in the GB2 complete-case roster')
    if not data.index.isin(raw.index).all():
        raise ValueError('GB2 archived visit roster contains IDs outside the matched common-score cohort')
    hospital = gb2_hospitals(raw, args.gb2_hospital_col)
    require_columns(raw, [f'{visit}_mrs' for visit in VISITS], args.gb2_clinical)
    before, final, audit = {}, {}, []
    for visit, n_before, n_final in zip(VISITS, args.expected_gb2_before, args.expected_gb2_visits):
        ids = pd.Index(data.index[data['timepoint'].eq(visit)].unique(), name='id')
        if len(ids) != n_before:
            raise ValueError(f'GB2 {visit}: expected {n_before} pre-recurrence complete cases, found {len(ids)}')
        mrs = pd.to_numeric(raw.loc[ids, f'{visit}_mrs'], errors='coerce')
        valid = mrs.between(0, 6) & mrs.mod(1).eq(0)
        if not valid.all():
            raise ValueError(f'GB2 {visit}: archived complete-case roster includes invalid original mRS values')
        sample = pd.DataFrame({'mrs': mrs, 'hospital': hospital.loc[ids]})
        recurrent = masks.get(visit, masks['none']).loc[ids]
        after = sample.loc[~recurrent]
        eligible, separated = remove_separated_hospitals(after)
        if len(eligible) != n_final:
            raise ValueError(f'GB2 {visit}: expected {n_final} final model patients, found {len(eligible)}. '
                             'Check the recurrence source, OOF roster, mRS and hospital codes.')
        before[visit], final[visit] = set(ids), set(eligible.index)
        audit.append(dict(cohort='GB2', timepoint=visit, n_complete_before_recurrence=len(ids),
                          n_excluded_recurrence=int(recurrent.sum()), n_after_recurrence=len(after),
                          n_excluded_hospital_separation=len(after) - len(eligible), n_final=len(eligible),
                          separated_hospitals=','.join(sorted(set(separated))),
                          n_hospitals=eligible['hospital'].nunique()))
    return before, final, audit


def verify_gb2_raw_visit_rosters(raw, args, archived):
    """On the server, independently check valid outcomes and complete predictors against OOF IDs."""
    available = pd.Series(True, index=raw.index)
    qc = []
    for key, column in GB_COLUMNS.items():
        allowed = (1, 2) if key == 'gender' else (0, 1) if key in BINARY else None
        value = clean_numeric(raw[column], 'GB2', key, qc, str(args.gb2_clinical), allowed=allowed)
        available &= value.notna()
    require_columns(raw, ['group'], args.gb2_clinical)
    available &= raw['group'].astype('string').str.strip().replace({'': pd.NA, '.': pd.NA}).notna()
    available &= gb2_hospitals(raw, args.gb2_hospital_col).notna()
    for key, path, id_col in [('mean_fdc', args.gb2_fdc, 'id'), ('mean_sdc', args.gb2_sdc, 'subject_id')]:
        imaging = indexed(path, id_col, 'GB2')
        require_columns(imaging, [key], path)
        values = clean_numeric(imaging[key].reindex(raw.index), 'GB2', key, qc, str(path))
        available &= values.notna()
    results = []
    for visit in VISITS:
        mrs = pd.to_numeric(raw[f'{visit}_mrs'], errors='coerce')
        valid = mrs.between(0, 6) & mrs.mod(1).eq(0)
        eligible = set(raw.index[available & valid])
        missing_ids = archived[visit] - eligible
        extra_ids = eligible - archived[visit]
        if missing_ids or extra_ids:
            raise ValueError(f'GB2 {visit}: original server clinical and imaging eligibility differs from '
                             f'the archived model roster ({len(missing_ids)} missing, {len(extra_ids)} extra). '
                             'Check the exact clinical and imaging input version.')
        results.append(dict(timepoint=visit, n_common_score=len(raw),
                            n_valid_mrs=int(valid.sum()), n_complete_predictors=int(available.sum()),
                            n_complete_case=len(eligible), n_missing_vs_archive=0, n_extra_vs_archive=0))
    return results


def filter_gb2_recurrence(raw, args):
    """Select the visit-sample union or an explicitly requested sensitivity cohort."""
    path = args.gb2_recurrence_file or args.gb2_clinical
    fields = [field for pair in GB2_RECURRENCE.values() for field in pair]
    if args.gb2_recurrence_file:
        source = indexed(path, args.gb2_recurrence_id or args.gb2_clinical_id, 'GB2',
                         args.gb2_recurrence_sheet)
        source, _ = subset(source, raw.index, path)
    else:
        source = raw
    require_columns(source, fields, path)
    flags = source[fields].astype('string').apply(lambda col: col.str.strip().replace('', pd.NA))
    codes = flags.apply(pd.to_numeric, errors='coerce')
    yes = codes.eq(1).fillna(False)
    known = codes.isin([0, 1])
    masks = {visit: yes[list(pair)].any(axis=1) for visit, pair in GB2_RECURRENCE.items()}
    masks['any'] = masks['m6'] | masks['m12']
    masks['none'] = pd.Series(False, index=raw.index)
    before, final, model_audit = {}, {}, []
    if args.gb2_recurrence_mode == 'visit-union':
        before, final, model_audit = gb2_visit_rosters(raw, args, masks)
        union = set.union(*final.values())
        selected = pd.Series(~raw.index.isin(union), index=raw.index)
    else:
        selected = masks[args.gb2_recurrence_mode]
    if selected.all():
        raise ValueError('GB2 recurrence screening removed every patient')
    visits = {}
    for visit, pair in GB2_RECURRENCE.items():
        is_field, ich_field = pair
        recurrence = masks[visit]
        visits[visit] = dict(n_roster=len(raw), n_is_1=int(yes[is_field].sum()),
                             n_ich_1=int(yes[ich_field].sum()),
                             n_both_fields_1=int((yes[is_field] & yes[ich_field]).sum()),
                             n_confirmed_recurrence=int(recurrence.sum()),
                             n_no_positive_with_unknown_flag=int((~recurrence & ~known[list(pair)].all(axis=1)).sum()),
                             n_remaining_if_excluded=int((~recurrence).sum()))
    visits['any'] = dict(n_roster=len(raw), n_confirmed_recurrence=int(masks['any'].sum()),
                         n_recurrence_at_both_visits=int((masks['m6'] & masks['m12']).sum()),
                         n_no_positive_with_unknown_flag=int((~masks['any'] & ~known.all(axis=1)).sum()),
                         n_remaining_if_excluded=int((~masks['any']).sum()))
    audit = dict(source=str(path), mode=args.gb2_recurrence_mode,
                 policy='m6: m6_IS == 1 OR m6_ICH == 1. m12: m12_IS == 1 OR m12_ICH == 1. '
                        'Visit-union mode applies recurrence only to its own visit, then forms the union '
                        'of all three final model rosters. Unknown flags alone do not trigger exclusion.',
                 n_before=len(raw), n_excluded=int(selected.sum()), n_after=int((~selected).sum()),
                 fields={field: dict(n_missing=int(flags[field].isna().sum()),
                                     n_nonbinary=int((flags[field].notna() & ~known[field]).sum()))
                         for field in fields}, visits=visits)
    if final:
        before_union, final_union = set.union(*before.values()), set.union(*final.values())
        audit.update(n_complete_case_union_before=len(before_union),
                     n_final_visit_union=len(final_union),
                     n_not_in_any_complete_case_visit=len(raw) - len(before_union),
                     n_lost_from_union_by_visit_exclusions=len(before_union - final_union),
                     n_in_later_visits_only=len(final_union - final['m3']),
                     n_in_all_three_visits=len(set.intersection(*final.values())),
                     model_visits=model_audit)
        if not args.local_archive:
            audit['raw_server_visit_verification'] = verify_gb2_raw_visit_rosters(raw, args, before)
    return raw.loc[~selected].copy(), audit, before, final


def archive_visit_hospital_grades(raw, before, path):
    """An archived aggregate is usable only when the final union equals that exact visit's IDs."""
    matching_visits = [visit for visit, ids in before.items() if ids == set(raw.index)]
    if not matching_visits:
        return None, None
    visit = matching_visits[0]
    file = read_table(path)
    require_columns(file, ['timepoint', 'term', 'level', 'n'], path)
    rows = file.loc[file['timepoint'].eq(visit)]
    grade_rows = rows.loc[rows['term'].eq('hgrade')]
    group_rows = rows.loc[rows['term'].eq('group')]
    grades = pd.to_numeric(grade_rows.set_index('level')['n'], errors='raise').astype(int).to_dict()
    groups = pd.to_numeric(group_rows.set_index('level')['n'], errors='raise').astype(int).to_dict()
    if sum(grades.values()) != len(raw) or groups != raw['group'].value_counts().to_dict():
        raise ValueError('GB2 exact-visit hospital grade audit does not match the final union roster')
    return grades, visit


def build_cohort(args, cohort, audit, joins, recurrence_audit, memberships):
    c3 = cohort == 'C3'
    if c3:
        roster = select_roster(args.c3_roster, cohort, 'complete_nine', args.expected_c3)
        path = args.c3_clinical
        raw = (archive_c3_clinical(args, roster, joins) if args.local_archive
               else indexed(path, args.c3_clinical_id, cohort))
        mapping = C3_COLUMNS
        disease_yes = 2
    else:
        roster = select_roster(args.gb2_roster, cohort, 'common_score', args.expected_gb2)
        path = args.gb2_clinical
        raw = indexed(path, args.gb2_clinical_id, cohort, args.gb2_sheet)
        mapping = GB_COLUMNS
        disease_yes = 1
    n_source = len(raw)
    raw, _ = subset(raw, roster, path)
    require_columns(raw, mapping.values(), path)
    joins.append(dict(cohort=cohort, check='Clinical roster match', source=str(path),
                      n_source=n_source, n_roster=len(roster), n_matched=len(raw)))
    grades = None
    if c3 and args.gb2_recurrence_mode == 'visit-union':
        memberships['C3'] = c3_visit_rosters(args, roster)
        joins.append(dict(cohort=cohort, check='Union of exact model visit rosters equals pooled PCA roster',
                          source=', '.join(map(str, args.c3_visit_rosters)), n_matched=len(raw)))
    elif not c3:
        if args.local_archive:
            grades = validate_archive_gb2(raw, args.gb2_archive_audit)
            joins.append(dict(cohort=cohort, check='Starting roster categorical counts agree with clinical audit',
                              source=str(args.gb2_archive_audit), n_matched=len(raw)))
        raw, recurrence, before, final = filter_gb2_recurrence(raw, args)
        recurrence_audit.update(recurrence)
        if final:
            memberships['GB2'] = final
        roster = raw.index
        joins.append(dict(cohort=cohort, check='Final visit-model union' if final else 'Confirmed recurrent stroke exclusion',
                          source=recurrence['source'], n_source=recurrence['n_before'],
                          n_roster=recurrence['n_after'], n_excluded=recurrence['n_excluded'],
                          recurrence_mode=recurrence['mode']))
        if args.local_archive and final and 'hgrade' not in raw:
            grades, grade_visit = archive_visit_hospital_grades(raw, before, args.gb2_archive_visit_categories)
            if grades is not None:
                joins.append(dict(cohort=cohort, check=f'Hospital grade counts from identical {grade_visit} model roster',
                                  source=str(args.gb2_archive_visit_categories), n_matched=len(raw)))
        elif recurrence['n_excluded'] > 0:
            grades = None
    frame = pd.DataFrame(index=roster)
    for key, column in mapping.items():
        source = f'{path} [{column}]'
        if c3 and args.local_archive and key == 'h_stroke':
            source = f'{args.c3_sdc} [h_stroke, 12/18 updated]'
        if c3 and args.local_archive and key == 'volume_ml':
            source = f'{path} [expm1(log_volume), mL]'
        if key in BINARY:
            allowed = (1, 2) if c3 or key == 'gender' else (0, 1)
            yes = 1 if key == 'gender' else disease_yes
            if c3 and key == 'h_stroke':
                yes = args.c3_stroke_yes_code
            value = clean_numeric(raw[column], cohort, key, audit, source, allowed)
            frame[key] = value.eq(yes).astype(float).where(value.notna())
        else:
            scale = 0.001 if c3 and key == 'volume_ml' else 1.0
            frame[key] = clean_numeric(raw[column], cohort, key, audit, source, scale=scale)
    frame['log_volume'] = np.log1p(frame['volume_ml'])

    if c3:
        fdc = c3_mean_fdc(args.c3_fdc, roster)
        sdc = c3_mean_sdc(args.c3_sdc, args.c3_sdc_id, roster, joins)
        fdc_source = ', '.join(map(str, args.c3_fdc))
        sdc_source = str(args.c3_sdc)
    else:
        fdc_table = indexed(args.gb2_fdc, 'id', cohort)
        require_columns(fdc_table, ['mean_fdc'], args.gb2_fdc)
        fdc = subset(fdc_table, roster, args.gb2_fdc)[0]['mean_fdc']
        if args.gb2_sdc is not None:
            sdc_table = indexed(args.gb2_sdc, 'subject_id', cohort)
            require_columns(sdc_table, ['mean_sdc'], args.gb2_sdc)
            sdc, n_missing = subset(sdc_table, roster, args.gb2_sdc, require_all=False)
            joins.append(dict(cohort=cohort, check='Mean SDC roster match', source=str(args.gb2_sdc),
                              n_roster_ids_missing=n_missing))
            sdc = sdc['mean_sdc']
        else:
            sdc = None
        fdc_source, sdc_source = str(args.gb2_fdc), str(args.gb2_sdc)
        require_columns(raw, ['group'], path)
        frame['group'] = raw['group'].astype('string').str.strip().replace({'': pd.NA, '.': pd.NA})
        if 'hgrade' in raw or not args.local_archive:
            require_columns(raw, ['hgrade'], path)
            frame['hgrade'] = raw['hgrade'].astype('string').str.strip().replace({'': pd.NA, '.': pd.NA})
        elif grades is not None:
            # Only an exact matching archived roster can supply aggregate grades.
            frame.attrs['hospital_grade_counts'] = grades

    frame['mean_fdc'] = clean_numeric(fdc, cohort, 'mean_fdc', audit, fdc_source)
    if sdc is not None:
        frame['mean_sdc'] = clean_numeric(sdc, cohort, 'mean_sdc', audit, sdc_source)
    else:
        audit.append(dict(cohort=cohort, variable='mean_sdc', source='Original server file unavailable',
                          n_total=len(roster), n_raw_missing=np.nan, n_invalid=np.nan, n_valid=np.nan))
    if frame['mean_fdc'].notna().sum() == 0 or ('mean_sdc' in frame and frame['mean_sdc'].notna().sum() == 0):
        raise ValueError(f'{cohort}: an available imaging covariate has no valid observations. Check IDs/source.')
    return frame


def summary(values, kind, digits):
    if len(values) == 0:
        return 'NA'
    if kind == 'binary':
        return f'{int(values.sum()):,} ({100 * values.mean():.1f})'
    if kind == 'mean':
        sd = f'{values.std(ddof=1):.{digits}f}' if len(values) > 1 else 'NA'
        return f'{values.mean():.{digits}f} ({sd})'
    q1, median, q3 = values.quantile([.25, .5, .75])
    return f'{median:.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]'


def compare(a, b, kind):
    if not len(a) or not len(b):
        return 'Unavailable', np.nan, np.nan, np.nan
    if kind == 'binary':
        table = np.array([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]], dtype=int)
        if (table.sum(axis=0) == 0).any():
            test, statistic, p = 'Constant category', np.nan, 1.0
        else:
            chi2, p_chi, _, expected = stats.chi2_contingency(table, correction=False)
            if (expected < 5).any():
                statistic, p = stats.fisher_exact(table, alternative='two-sided')
                test = 'Fisher exact'
            else:
                test, statistic, p = 'Pearson chi-square', chi2, p_chi
        scale = np.sqrt((a.mean() * (1 - a.mean()) + b.mean() * (1 - b.mean())) / 2)
    else:
        scale = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if min(len(a), len(b)) > 1 else np.nan
        if kind == 'mean':
            test = 'Welch t-test'
            if min(len(a), len(b)) < 2:
                statistic, p = np.nan, np.nan
            elif scale == 0:
                statistic, p = (0.0, 1.0) if a.mean() == b.mean() else (np.nan, np.nan)
            else:
                statistic, p = stats.ttest_ind(a, b, equal_var=False)
        else:
            test = 'Mann-Whitney U'
            statistic, p = stats.mannwhitneyu(a, b, alternative='two-sided', method='asymptotic')
    difference = abs(a.mean() - b.mean())
    smd = difference / scale if np.isfinite(scale) and scale > 0 else (0.0 if scale == 0 and difference == 0 else np.nan)
    return test, float(statistic), float(p), float(smd)


def distribution(values, prefix):
    q1, q3 = values.quantile([.25, .75]) if len(values) else (np.nan, np.nan)
    iqr = q3 - q1
    return {prefix + '_mean': values.mean(), prefix + '_sd': values.std(ddof=1),
            prefix + '_median': values.median(), prefix + '_q1': q1, prefix + '_q3': q3,
            prefix + '_min': values.min(), prefix + '_max': values.max(),
            prefix + '_skewness': values.skew(),
            prefix + '_outside_3iqr': int(((values < q1 - 3 * iqr) | (values > q3 + 3 * iqr)).sum())}


def make_results(c3, gb2):
    records = []
    for key, label, kind, digits in (*ROWS, ('log_volume', 'Log lesion volume, log(1 + mL)', 'median', 2)):
        a = c3[key].dropna()
        if key not in gb2:
            records.append(dict(variable=key, characteristic=label, summary_type=kind,
                                c3=summary(a, kind, digits), gb2='Unavailable',
                                c3_valid=len(a), gb2_valid=np.nan, c3_missing=len(c3) - len(a),
                                gb2_missing=np.nan, test='Source unavailable', p_value=np.nan,
                                abs_smd=np.nan, **distribution(a, 'c3')))
            continue
        b = gb2[key].dropna()
        test, statistic, p, smd = compare(a, b, kind)
        records.append(dict(variable=key, characteristic=label, summary_type=kind,
                            c3=summary(a, kind, digits), gb2=summary(b, kind, digits),
                            c3_valid=len(a), gb2_valid=len(b), c3_missing=len(c3) - len(a),
                            gb2_missing=len(gb2) - len(b), test=test, statistic=statistic,
                            p_value=p, p_below_float_precision=(p == 0), abs_smd=smd,
                            rank_biserial=(2 * statistic / (len(a) * len(b)) - 1
                                           if test == 'Mann-Whitney U' else np.nan),
                            **distribution(a, 'c3'), **distribution(b, 'gb2')))
    for key, label in [('hgrade', 'Hospital grade'), ('group', 'Trial group')]:
        if key in gb2:
            counts = gb2[key].dropna().value_counts().sort_index().to_dict()
        elif 'hospital_grade_counts' in gb2.attrs:
            counts = gb2.attrs['hospital_grade_counts']
        else:
            records.append(dict(variable=key, characteristic=f'{label}, n (%)',
                                summary_type='GB2 only', c3='—', gb2='Unavailable',
                                c3_valid=np.nan, gb2_valid=np.nan, c3_missing=np.nan,
                                gb2_missing=np.nan, test='Source unavailable after recurrence exclusion',
                                p_value=np.nan, abs_smd=np.nan))
            continue
        n_valid = sum(counts.values())
        for value, count in counts.items():
            translated = {'对照组': 'Control', '干预组': 'Intervention'}.get(str(value), str(value))
            records.append(dict(variable=key, characteristic=f'{label}: {translated}, n (%)',
                                summary_type='GB2 only', c3='—',
                                gb2=f'{count:,} ({100 * count / n_valid:.1f})',
                                c3_valid=np.nan, gb2_valid=n_valid, c3_missing=np.nan,
                                gb2_missing=len(gb2) - n_valid, test='GB2 only',
                                p_value=np.nan, abs_smd=np.nan))
    return pd.DataFrame(records)


def format_p(p):
    return '—' if pd.isna(p) else '<0.001' if p < .001 else f'{p:.3f}'


def display_results(results):
    rows = []
    for row in results.itertuples(index=False):
        if row.variable == 'log_volume':
            continue
        label = row.characteristic
        if row.summary_type == 'median':
            label += ', median [IQR]'
        elif row.summary_type == 'mean':
            label += ', mean (SD)'
        a, b = row.c3, row.gb2
        if pd.notna(row.c3_missing) and row.c3_missing > 0:
            a += f' (n={int(row.c3_valid):,})'
        if row.gb2_missing > 0:
            b += f' (n={int(row.gb2_valid):,})'
        rows.append([label, a, b, format_p(row.p_value),
                     '—' if pd.isna(row.abs_smd) else f'{row.abs_smd:.3f}'])
    return rows


def write_docx(path, header, rows, notes, provisional=False):
    """Editable three-line table using the existing Table S1 Word convention."""
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt

    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.top_margin = section.bottom_margin = Inches(.65)
    section.left_margin = section.right_margin = Inches(.55)
    normal = document.styles['Normal']
    normal.font.name, normal.font.size = 'Times New Roman', Pt(10)
    title = document.add_paragraph()
    title.paragraph_format.keep_with_next = True
    title.paragraph_format.space_after = Pt(6)
    run = title.add_run('Table 1. Baseline characteristics of the C3 and GB2 cohorts' +
                        (' (archive preview)' if provisional else ''))
    run.bold, run.font.size = True, Pt(12)
    table = document.add_table(rows=1, cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = (2.71, 1.61, 1.61, .62, .60)
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        border = OxmlElement('w:' + edge)
        border.set(qn('w:val'), 'single' if edge in ('top', 'bottom') else 'nil')
        border.set(qn('w:sz'), '12')
        border.set(qn('w:color'), '000000')
        borders.append(border)
    table._tbl.tblPr.append(borders)
    for index, values in enumerate([header, *rows]):
        row = table.rows[0] if index == 0 else table.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        if index == 0:
            row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for j, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Inches(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            text = p.add_run(str(value))
            text.bold = index == 0
            if index == 0:
                cell_borders = OxmlElement('w:tcBorders')
                bottom = OxmlElement('w:bottom')
                bottom.set(qn('w:val'), 'single')
                bottom.set(qn('w:sz'), '6')
                bottom.set(qn('w:color'), '000000')
                cell_borders.append(bottom)
                cell._tc.get_or_add_tcPr().append(cell_borders)
    for note in notes:
        paragraph = document.add_paragraph(note)
        paragraph.paragraph_format.space_before = Pt(4)
        paragraph.paragraph_format.space_after = Pt(0)
        for run in paragraph.runs:
            run.font.size = Pt(9)
    document.save(path)


def main():
    args = parse_args()
    numeric_audit, join_audit = [], []
    recurrence_audit, memberships = {}, {}
    c3 = build_cohort(args, 'C3', numeric_audit, join_audit, recurrence_audit, memberships)
    gb2 = build_cohort(args, 'GB2', numeric_audit, join_audit, recurrence_audit, memberships)
    result = make_results(c3, gb2)
    header = ['Characteristic', f'C3 (N={len(c3):,})', f'GB2 (N={len(gb2):,})', 'P value', '|SMD|']
    rows = display_results(result)
    if memberships:
        visits_c3, visits_gb2 = memberships['C3'], memberships['GB2']
        population_note = (
            'Both cohorts comprise the unique patients included at any of the three model visits. '
            f"C3 visit counts at 3, 6 and 12 months were {len(visits_c3['m3']):,}, "
            f"{len(visits_c3['m6']):,} and {len(visits_c3['m12']):,}. "
            f"GB2 corresponding final model counts were {len(visits_gb2['m3']):,}, "
            f"{len(visits_gb2['m6']):,} and {len(visits_gb2['m12']):,}, after visit-specific recurrence "
            'and hospital-separation exclusions. Each patient contributed one baseline record. '
            'Confirmed recurrence at 6 months is m6_IS = 1 or m6_ICH = 1. At 12 months it is m12_IS = 1 '
            'or m12_ICH = 1. A recurrence flag excludes the patient only from the corresponding visit. '
            'Unknown flags alone do not trigger exclusion. ')
    else:
        population_note = (
            'C3 is the pooled fixed-nine PCA discovery cohort. GB2 starts with the common-score external-validation cohort. '
            'This sensitivity table counts patients once, before exclusions for missing visit outcomes and hospital separation. '
            f"GB2 recurrence screening used mode '{recurrence_audit['mode']}' and excluded "
            f"{recurrence_audit['n_excluded']:,} of {recurrence_audit['n_before']:,} patients. "
            'Confirmed recurrence at 6 months is m6_IS = 1 or m6_ICH = 1. At 12 months it is m12_IS = 1 or m12_ICH = 1. '
            'Unknown flags alone do not trigger exclusion. ')
    notes = [
        'Values are mean (SD), median [Q1, Q3] or n (%). Percentages use the non-missing denominator. '
        'When observations are missing, the variable-specific n is shown. P values are two-sided and unadjusted. '
        'Age was compared using Welch’s t-test, other continuous and ordinal variables using the Mann–Whitney U test, '
        'and binary variables using Pearson’s chi-square or Fisher’s exact test (expected count <5). '
        'Absolute standardized mean differences (SMDs) use the average of the two within-cohort variances.',
        population_note +
        'Lesion volume is expressed in mL. The model uses log(1 + volume in mL). '
        'C3 hypertension, diabetes and dyslipidaemia are coded D_HYPT, D_DIAB and D_LIPID. '
        'GB2 uses H_HYPT01, H_DIAB01 and H_LIPID01. These recorded definitions may differ between registries. '
        f'C3 H_STROKE affirmative code was set to {args.c3_stroke_yes_code}.',
        'FDC and SDC summaries are based on the existing 4S156 model inputs. Their between-cohort comparisons '
        'are exploratory because image-processing and measurement distributions can differ. Extreme finite values '
        'are retained and documented in the numeric results. SMDs can be affected by these values. '
        'Hospital grade and trial group are GB2-only variables. '
        'NIHSS = National Institutes of Health Stroke Scale. mRS = modified Rankin Scale. '
        'CST = corticospinal tract. FDC = functional disconnection. SDC = structural disconnection.',
    ]
    if args.local_archive:
        grade_note = ('The hospital grade counts are from an archived aggregate for an identical patient roster. '
                      if 'hospital_grade_counts' in gb2.attrs else
                      'Patient-level hospital grades require the original server file. ')
        notes.insert(0, 'Archive preview. C3 clinical values are from the 12/15 archived visit-level model inputs, '
                        'with the 12/18 H_STROKE and mean SDC corrections. GB2 clinical values are from the older '
                        'merged table restricted to the current common-score IDs, with categorical counts checked '
                        'against the 12/19 clinical audit. Recurrence indicators are taken from the archived '
                        'patient-level table unless a separate recurrence source is supplied. '
                        + grade_note + 'GB2 mean SDC requires the original server file. '
                        'Run the server mode before '
                        'using the final table in a manuscript.')
    args.out_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows, columns=header).to_csv(args.out_dir / 'Table1_C3_GB2.csv', index=False, encoding='utf-8-sig')
    result.to_csv(args.out_dir / 'covariate_comparison_statistics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(numeric_audit).to_csv(args.out_dir / 'covariate_source_QC.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(join_audit).to_csv(args.out_dir / 'cohort_matching_QC.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame.from_dict(recurrence_audit['visits'], orient='index').rename_axis('timepoint').to_csv(
        args.out_dir / 'gb2_recurrence_QC.csv', encoding='utf-8-sig')
    if memberships:
        visit_counts = [dict(cohort='C3', timepoint=visit, n_final=len(ids))
                        for visit, ids in memberships['C3'].items()] + recurrence_audit['model_visits']
        pd.DataFrame(visit_counts).to_csv(args.out_dir / 'cohort_visit_counts.csv', index=False, encoding='utf-8-sig')
        union_summary, roster_tables = [], []
        for cohort, visits in memberships.items():
            union = set.union(*visits.values())
            union_summary.append(dict(cohort=cohort, n_m3=len(visits['m3']), n_m6=len(visits['m6']),
                                      n_m12=len(visits['m12']), n_union=len(union),
                                      n_later_visits_without_m3=len(union - visits['m3']),
                                      n_all_three=len(set.intersection(*visits.values()))))
            table = pd.DataFrame({'cohort': cohort, 'id': sorted(union)})
            for visit, ids in visits.items():
                table[f'in_{visit}'] = table['id'].isin(ids)
            roster_tables.append(table)
        pd.DataFrame(union_summary).to_csv(args.out_dir / 'cohort_union_counts.csv', index=False, encoding='utf-8-sig')
        pd.concat(roster_tables, ignore_index=True).to_csv(args.out_dir / 'cohort_union_membership.csv',
                                                          index=False, encoding='utf-8-sig')
        harmonized = []
        for cohort, frame in [('C3', c3), ('GB2', gb2)]:
            data = frame.rename_axis('id').reset_index()
            data.insert(0, 'cohort', cohort)
            membership = next(table for table in roster_tables if table['cohort'].iat[0] == cohort)
            harmonized.append(data.merge(membership, on=['cohort', 'id'], how='left', validate='one_to_one'))
        pd.concat(harmonized, ignore_index=True).to_csv(args.out_dir / 'cohort_union_covariates.csv',
                                                       index=False, encoding='utf-8-sig')
        if 'raw_server_visit_verification' in recurrence_audit:
            pd.DataFrame(recurrence_audit['raw_server_visit_verification']).to_csv(
                args.out_dir / 'gb2_raw_visit_verification.csv', index=False, encoding='utf-8-sig')
    write_docx(args.out_dir / 'Table1_C3_GB2.docx', header, rows, notes, provisional=bool(args.local_archive))
    manifest = {key: value for key, value in vars(args).items()}
    manifest.update(n_c3=len(c3), n_gb2=len(gb2),
                    cohort_definition=('Unique ID union of three final visit model samples' if memberships else
                                       'C3 complete_nine and GB2 common_score sensitivity cohort'),
                    gb2_recurrence=recurrence_audit,
                    c3_disease_yes=2, gb2_disease_yes=1, male_code=1,
                    c3_volume_factor_to_ml=0.001, gb2_volume_factor_to_ml=1,
                    notes=notes)
    (args.out_dir / 'analysis_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(f'C3: {len(c3):,} | GB2: {len(gb2):,}')
    if memberships:
        print(pd.DataFrame(union_summary).to_string(index=False))
    else:
        print(f"GB2 recurrence screening ({recurrence_audit['mode']}): "
              f"{recurrence_audit['n_before']:,} - {recurrence_audit['n_excluded']:,} = {recurrence_audit['n_after']:,}")
    print(pd.DataFrame(rows, columns=header).to_string(index=False))
    print(f'Output: {args.out_dir.resolve()}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        sys.exit(f'Error: {error}')
