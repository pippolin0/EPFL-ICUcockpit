"""End-to-end 7-step preprocessing pipeline building and saving (X, y)."""
import argparse
from pathlib import Path
import pandas as pd

from data_preparation.data_preparation import (
    merge_all_recordings,
    add_medication_features,
    downsample_data,
    create_labels,
    impute_fold,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / 'data' / 'raw'
PEEG_DIR = REPO_ROOT / 'data' / 'pEEG' / 'pEEG'
STATIC_PATH = REPO_ROOT / 'data' / 'static' / 'DOSE-I_static_data.csv'
EPISODES_PATH = REPO_ROOT / 'src' / 'data_separation' / 'five_folds' / 'episodes.csv'
DEFAULT_OUT_DIR = REPO_ROOT / 'data' / 'processed'


def run_pipeline(
    resolution: str = '10s',
    output_dir: Path | None = DEFAULT_OUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Steps 1, 2 & 3: Load datasets, select features per dataset, merge at 1s
    print('[1-3/7] Loading, selecting features, and merging all recordings at 1s...')
    merged = merge_all_recordings(
        raw_dir=RAW_DIR,
        peeg_dir=PEEG_DIR,
        static_path=STATIC_PATH,
        resolution='1s',
    )
    print(f'        Merged shape: {merged.shape} across {merged["ID"].nunique()} patients')

    # Step 4: Add engineered medication, LOC, and MOAAS features at 1s, then downsample
    print(f'[4/7]   Adding engineered features at 1s and downsampling to {resolution}...')
    enriched = add_medication_features(merged)
    enriched = downsample_data(enriched, resolution=resolution)
    print(f'        Downsampled shape ({resolution}): {enriched.shape}')

    # Steps 5 & 6: Create survival labels and slice/tag unconscious episodes with episodes.csv
    print('[5-6/7] Slicing unconscious episodes and creating (X, y) with fold tags...')
    X, y = create_labels(enriched, episodes_path=EPISODES_PATH)
    print(
        f'        Final X shape: {X.shape} | y shape: {y.shape} | '
        f'Episodes: {X.index.get_level_values("episode_id").nunique()}'
    )

    # Step 7: Save X and y to Parquet (preserving MultiIndex and column dtypes)
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        x_path = output_dir / f'X_{resolution}.parquet'
        y_path = output_dir / f'y_{resolution}.parquet'
        X.to_parquet(x_path)
        y.to_parquet(y_path)
        print(f'[7/7]   Saved X -> {x_path} ({x_path.stat().st_size / 1e6:.2f} MB)')
        print(f'        Saved y -> {y_path} ({y_path.stat().st_size / 1e6:.2f} MB)')

    return X, y


def report_missing_values(X: pd.DataFrame) -> pd.DataFrame:
    """Print a concise diagnostic summary of remaining NaN values in X (before fold imputation)."""
    miss_cnt = X.isna().sum()
    miss_pct = (X.isna().mean() * 100).round(2)
    report = pd.DataFrame({'missing_rows': miss_cnt, 'missing_pct': miss_pct}).sort_values(
        'missing_rows', ascending=False
    )
    non_zero = report[report['missing_rows'] > 0]
    print(f'\n=== Remaining NaNs Before Fold Imputation ({len(non_zero)}/{X.shape[1]} columns) ===')
    print(non_zero.to_string())

    # Sanity check: verify impute_fold leaves 0 NaNs across all 5 folds
    folds = X.index.get_level_values('test_fold')
    for f in sorted(folds.unique()):
        X_tr, X_te = impute_fold(X[folds != f], X[folds == f])
        assert not X_tr.isna().any().any() and not X_te.isna().any().any()
    print('\nVerified impute_fold(): 0 NaNs in both X_train and X_test across all 5 CV folds.')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resolution', default='10s', help='Downsampling resolution >= 1s (default: 10s)')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUT_DIR, help='Output directory for X/y parquet')
    args = parser.parse_args()

    X, y = run_pipeline(resolution=args.resolution, output_dir=args.output_dir)
    report_missing_values(X)
