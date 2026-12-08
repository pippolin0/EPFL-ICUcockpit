# EPFL-ICUcockpit
The goal of this repository is to create a ML model based on the DOSE-I dataset, by EPFL students under the supervision of ICUcockpit members.

## Download the dataset

With Python 3.9 or a newer version, run this command on your terminal:

```bash
python3 scripts/download_data.py
```

This downloads all six dataset archives from the pinned [DOSE-I v2 Zenodo record](https://zenodo.org/records/22145442), checks their published MD5 checksums, and extracts them into:

```text
data/
├── raw/       # Original biosignal CSVs from data.zip
├── pEEG/      # Precomputed EEG features
├── metadata/  # Recording metadata and its README
├── static/    # Static subject data and its README
├── artifacts/ # EEG artifact annotations and summaries
└── plots/     # Recording overview plots
```

It is also possible to go on the Zenodo record and manually download the dataset, but be sure to keep the above format for consistency.

The download is approximately 808 MB compressed. Please read the dataset's [Data Use Agreement](https://zenodo.org/records/22145442/files/Data_Use_Agreement.txt?download=1) before use, and cite the dataset using the citation provided on its Zenodo page.

The script always saves the dataset in the repository's `data/` directory, regardless of the current working directory. The destination cannot be changed through a command-line option, keeping the folder structure consistent across users.

Rerunning skips completed folders whose recorded files still exist with the expected sizes. This checks completion, not whether extracted files have been edited. Interrupted archive downloads restart; already completed folders are retained.

ZIP files are removed after successful extraction. Add `--keep-archives` to retain them in the destination's `.downloads/` directory. Downloaded data is excluded from Git by `.gitignore`.

## Build the processed dataset

Once the dataset is downloaded (and with `pandas`, `numpy`, and `pyarrow` installed in your Python environment), run:

```bash
python3 src/run_preprocessing.py
```

This applies feature selection across all sets, merges recordings and builds engineered temporal features at `1s`, downsamples to the target resolution (default: `10s`), creates survival labels, slices the unconscious episodes with the 5-fold CV assignments from `src/data_separation/five_folds/episodes.csv`, and writes:

```text
data/processed/
├── X_10s.parquet  # (17,062 x 48) feature matrix indexed by (ID, episode_id, Time, test_fold)
└── y_10s.parquet  # (17,062 x 2) survival targets: event_observed (bool) and time_to_roc (float, s)
```

To generate a dataset at another resolution (e.g. `1s` or `30s`) without overwriting existing files, pass `--resolution`:

```bash
python3 src/run_preprocessing.py --resolution 30s
# -> writes data/processed/X_30s.parquet and data/processed/y_30s.parquet
```

Remaining `NaN`s are intentionally left in `X_<resolution>.parquet` to avoid cross-fold data leakage; use `impute_fold(X_train, X_test)` from `src/data_preparation/data_preparation.py` inside each CV split so medians are fit strictly on `X_train`.
