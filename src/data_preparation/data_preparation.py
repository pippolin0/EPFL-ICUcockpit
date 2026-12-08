"""Functions preparing the dataset to be used for the ML pipeline"""
import ast
from pathlib import Path
import numpy as np
import pandas as pd


# --- Step 2: Feature lists coming from feature_selection.ipynb & raw_feature_selection.ipynb ---

SELECTED_STATIC_COLS = [
    'age', 'bmi', 'weight', 'ASA',
    'is_male', 'is_inpatient', 'is_left_handed',
    'endo_EGD', 'endo_EUS',
]

SELECTED_PEEG_COLS = [
    'abs_subdelta', 'abs_delta1', 'abs_theta', 'abs_alpha', 'abs_beta1', 'abs_beta2',
    'rel_delta1', 'rel_delta2', 'rel_beta2', 'rel_gamma',
    'sync_subdelta', 'sync_delta1', 'sync_delta2', 'sync_theta',
    'sync_alpha', 'sync_beta1', 'sync_beta2', 'sync_gamma',
    'MF', 'SEF95', 'PE31', 'PE32', 'PE61', 'SFS', 'CFS',
    'WSMF49_16', 'WSMF_Klimpel_16',
]

# 6 direct vitals/events + 3 sparse source columns ('SOC', 'MOAAS', 'Propofol') needed in Steps 4-5
SELECTED_RAW_COLS = [
    'Intellivue/ECG_HR',
    'Intellivue/RR',
    'Intellivue/PLETH_SAT_O2',
    'Intellivue/PLETH_PERF_REL',
    'Intellivue/NIBP_MEAN',
    'Endoscopy',
    'SOC',
    'MOAAS',
    'Propofol',
]


def select_static_features(static: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical static variables and keep only the 9 selected static features (+ ID)."""
    out = static.copy()
    out['is_male'] = (out['sex'] == 'male').astype(int)
    out['is_inpatient'] = (out['care_type'] == 'inpatient').astype(int)
    out['is_left_handed'] = (out['handedness'] == 'left').astype(int)

    parsed_endo = out['endoscopy_type'].apply(ast.literal_eval)
    for proc in ['EGD', 'EUS']:
        out[f'endo_{proc}'] = parsed_endo.apply(lambda lst: int(proc in lst))

    return out[['ID'] + SELECTED_STATIC_COLS]


def select_peeg_features(pEEG: pd.DataFrame) -> pd.DataFrame:
    """Keep only the 27 selected pure EEG features (excluding duplicated raw columns)."""
    return pEEG[SELECTED_PEEG_COLS].copy()


def select_raw_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep only the selected raw features (+ source columns for Step 4-5), adding NaN if a track is absent."""
    out = pd.DataFrame(index=raw.index)
    for col in SELECTED_RAW_COLS:
        out[col] = raw[col] if col in raw.columns else np.nan
    return out


def merge_data(
    raw: pd.DataFrame, 
    pEEG: pd.DataFrame, 
    static: pd.DataFrame, 
    patient_id: int,
    resolution: str = '1s') -> pd.DataFrame:
    """Merge all separated datasets into one containing all the features measured at the 
    same frequency. 
    Note that this function only supports downsampling, i.e. resolution >= 1s, since 
    this fits our study use.
    Ensures the 8 duplicated features from raw data to pEEG are kept from raw data and excluded from pEEG datasets, 
    as discussed in feature analysis.

    Args:
        raw (pd.DataFrame): the raw data containing most of the features measured at a resolution of 4ms
        pEEG (pd.DataFrame): processed EEG data containing several pre-computed features at a resolution of 1s
        static (pd.DataFrame): data containing interesting features about the patients, no resolution
        patient_id (int): study ID of the patient recording (e.g. 3 for '10-003.csv')
        resolution (str): the resolution at which all features are merged, default is '1s'
    """
    # --- Downsampling rules: raw (selected features only) ---
    agg_mean_raw_cols = [
        'Intellivue/ECG_HR', 'Intellivue/RR', 'Intellivue/PLETH_SAT_O2',
        'Intellivue/PLETH_PERF_REL', 'Intellivue/NIBP_MEAN',
    ]
    agg_last_raw_cols = ['SOC', 'MOAAS', 'Endoscopy']
    agg_sum_raw_cols = ['Propofol']
    agg_dict_raw = (
        {col: 'mean' for col in agg_mean_raw_cols if col in raw.columns} |
        {col: 'last' for col in agg_last_raw_cols if col in raw.columns} |
        {col: 'sum' for col in agg_sum_raw_cols if col in raw.columns}
    )

    # --- Downsampling rules: pEEG (selected features only) ---
    agg_dict_pEEG = {col: 'mean' for col in SELECTED_PEEG_COLS if col in pEEG.columns}

    downsampled_raw = raw.resample(rule=resolution, closed='right', label='right').agg(agg_dict_raw)
    if 'Endoscopy' in downsampled_raw.columns:
        downsampled_raw['Endoscopy'] = downsampled_raw['Endoscopy'].ffill().fillna(0.0)
    if 'Intellivue/NIBP_MEAN' in downsampled_raw.columns:
        downsampled_raw['Intellivue/NIBP_MEAN'] = downsampled_raw['Intellivue/NIBP_MEAN'].ffill()

    # Keep vital-sign forward-fill capped at 5 seconds regardless of resolution
    vital_ffill_limit = int(pd.Timedelta('5s') // pd.Timedelta(resolution))
    if vital_ffill_limit > 0:
        for vital_col in ['Intellivue/ECG_HR', 'Intellivue/RR', 'Intellivue/PLETH_SAT_O2', 'Intellivue/PLETH_PERF_REL']:
            if vital_col in downsampled_raw.columns:
                downsampled_raw[vital_col] = downsampled_raw[vital_col].ffill(limit=vital_ffill_limit)

    downsampled_pEEG = (
        pEEG[list(agg_dict_pEEG.keys())]
        if resolution == '1s'
        else pEEG.resample(rule=resolution, closed='right', label='right').agg(agg_dict_pEEG)
    )

    # --- Merging ---
    full_timed_data = downsampled_raw.merge(
        downsampled_pEEG, 
        left_index=True,
        right_index=True, 
        how='left'
    )
    # insert patient ID up front and merge static features for this recording
    full_timed_data.insert(0, 'ID', patient_id)
    full_data = full_timed_data.reset_index(names='Time').merge(static, on='ID', how='left')
    return full_data


def merge_all_recordings(
    raw_dir: str | Path,
    peeg_dir: str | Path,
    static_path: str | Path,
    resolution: str = '1s') -> pd.DataFrame:
    """Load, apply per-dataset feature selection, downsample, and merge across all patient recordings.

    Args:
        raw_dir (str | Path): directory containing '10-XXX.csv' raw files
        peeg_dir (str | Path): directory containing '10-XXX_pEEG.csv' pEEG files
        static_path (str | Path): path to 'DOSE-I_static_data.csv'
        resolution (str): target downsampling resolution (>= '1s'), default is '1s'
    """
    raw_dir = Path(raw_dir)
    peeg_dir = Path(peeg_dir)

    # Step 1 & 2 (static): load and select static features once
    static = pd.read_csv(static_path)
    static = select_static_features(static)

    patient_dfs = []
    for raw_path in sorted(raw_dir.glob('10-*.csv')):
        patient_id = int(raw_path.stem.split('-')[1])
        peeg_path = peeg_dir / f'{raw_path.stem}_pEEG.csv'

        # Step 1: load raw (only needed columns if present) & pEEG
        avail_raw_cols = pd.read_csv(raw_path, nrows=0).columns
        use_raw_cols = ['Time'] + [c for c in SELECTED_RAW_COLS if c in avail_raw_cols]
        raw = pd.read_csv(raw_path, usecols=use_raw_cols, index_col=0, na_values=['?', 'NA', ''], low_memory=False)
        raw.index = pd.to_datetime(raw.index, format='ISO8601')

        pEEG = pd.read_csv(peeg_path, index_col=0, na_values=['?', 'NA', ''])
        pEEG.index = pd.to_datetime(pEEG.index, format='ISO8601')

        # Step 2: apply feature selection to raw & pEEG
        raw = select_raw_features(raw)
        pEEG = select_peeg_features(pEEG)

        # Step 3: downsample and merge
        df_patient = merge_data(raw, pEEG, static, patient_id=patient_id, resolution=resolution)
        patient_dfs.append(df_patient)

    return pd.concat(patient_dfs, ignore_index=True)


def add_medication_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create new propofol and consciousness related features: 
    - time since last bolus received 
    - amount of last bolus received 
    - cumulative amount of propofol received
    - time since last LoC 
    - last MOAA/S score 
    - time since last MOAA/S measure 

    Args:
        data (pd.DataFrame): merged data containing needed features ('SOC', 'MOAAS', 'Propofol')
    """
    df = data.copy()

    # --- Propofol bolus features ---
    bolus_mask = df['Propofol'] > 0
    last_bolus_time = df['Time'].where(bolus_mask).groupby(df['ID']).ffill()
    df['time_since_last_bolus'] = (df['Time'] - last_bolus_time).dt.total_seconds()
    df['last_bolus_amount'] = df['Propofol'].where(bolus_mask).groupby(df['ID']).ffill()

    # chose cumulative feature to be split by episodes: take last conscious + current unconscious episodes into account only
    roc_cycle = (df['SOC'] == 1).groupby(df['ID']).cumsum()
    df['cumul_propofol'] = df['Propofol'].groupby([df['ID'], roc_cycle]).cumsum()

    # --- Consciousness feature ---
    loc_mask = df['SOC'] == 0
    last_loc_time = df['Time'].where(loc_mask).groupby([df['ID'], roc_cycle]).ffill()
    df['time_since_last_loc'] = (df['Time'] - last_loc_time).dt.total_seconds()

    # --- Sedation (MOAAS) features ---
    moaas_mask = df['MOAAS'].notna()
    df['last_moaas'] = df['MOAAS'].groupby(df['ID']).ffill()
    last_moaas_time = df['Time'].where(moaas_mask).groupby(df['ID']).ffill()
    df['time_since_last_moaas'] = (df['Time'] - last_moaas_time).dt.total_seconds()

    return df


def downsample_data(data: pd.DataFrame, resolution: str = '10s') -> pd.DataFrame:
    """Downsample the 1s enriched dataset to a coarser resolution (e.g. '10s', '30s').

    Continuous vitals and pEEG features are averaged over each bin; state, engineered,
    and static features take the last value in the bin.
    """
    if resolution == '1s':
        return data

    mean_cols = [
        'Intellivue/ECG_HR', 'Intellivue/RR', 'Intellivue/PLETH_SAT_O2',
        'Intellivue/PLETH_PERF_REL', 'Intellivue/NIBP_MEAN',
    ] + SELECTED_PEEG_COLS

    feature_cols = [c for c in data.columns if c not in ('ID', 'Time')]
    agg_dict = {col: ('mean' if col in mean_cols else 'last') for col in feature_cols}

    downsampled_dfs = []
    for patient_id, df_patient in data.groupby('ID', sort=False):
        df_res = (
            df_patient.set_index('Time')
            .resample(rule=resolution, closed='right', label='right')
            .agg(agg_dict)
            .dropna(how='all')
            .reset_index()
        )
        df_res.insert(0, 'ID', patient_id)
        downsampled_dfs.append(df_res)

    return pd.concat(downsampled_dfs, ignore_index=True)


def create_labels(
    data: pd.DataFrame,
    episodes_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the features (X) and labels (y) needed for survival ML validation:
    - event_observed (bool): True if RoC occurred, False if right-censored
    - time_to_roc (float): exact seconds remaining until next RoC (followup_end_time)

    Slices the dataset to unconscious episodes from episodes_path and stores
    ('ID', 'episode_id', 'Time', 'test_fold') in the MultiIndex of both X and y.

    Args:
        data (pd.DataFrame): merged dataset after add_medication_features()
        episodes_path (str | Path): path to episodes.csv (e.g. five_folds/episodes.csv)
    """
    episodes = pd.read_csv(episodes_path)
    episodes['loc_time'] = pd.to_datetime(episodes['loc_time'], format='ISO8601')
    episodes['followup_end_time'] = pd.to_datetime(episodes['followup_end_time'], format='ISO8601')

    ep_cols = ['subject_id', 'episode_id', 'loc_time', 'followup_end_time', 'event_observed', 'test_fold']
    matched = (
        data[['ID', 'Time']]
        .reset_index(names='row_idx')
        .merge(episodes[ep_cols], left_on='ID', right_on='subject_id', how='inner')
    )

    in_episode = (matched['Time'] >= matched['loc_time']) & (
        (matched['Time'] < matched['followup_end_time']) |
        ((matched['event_observed'] == 0) & (matched['Time'] <= matched['followup_end_time']))
    )
    matched = matched.loc[in_episode].sort_values('row_idx').reset_index(drop=True)

    index = pd.MultiIndex.from_frame(
        matched[['ID', 'episode_id', 'Time', 'test_fold']]
    )

    # Drop identifiers and sparse raw event columns already used for feature/label creation
    drop_cols = [col for col in ['ID', 'Time', 'SOC', 'Propofol', 'MOAAS', 'EVENT', 'Misc'] if col in data.columns]
    X = data.loc[matched['row_idx']].drop(columns=drop_cols).set_axis(index, axis=0)

    y = pd.DataFrame(
        {
            'event_observed': matched['event_observed'].astype(bool).to_numpy(),
            'time_to_roc': (matched['followup_end_time'] - matched['Time']).dt.total_seconds().to_numpy(),
        },
        index=index,
    )

    return X, y


def impute_fold(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute remaining NaN values in both X_train and X_test using medians computed strictly on X_train.

    Guarantees 0 NaN values for survival models (e.g. RandomSurvivalForest, Coxnet) while preventing
    any test-fold data leakage into the imputation statistics.
    """
    train_medians = X_train.median(numeric_only=True)
    return X_train.fillna(train_medians), X_test.fillna(train_medians)

