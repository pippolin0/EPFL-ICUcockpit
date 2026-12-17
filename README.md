# Predicting Return of Consciousness Under Propofol-Induced Sedation

Machine learning project (EPFL CS-433, supervised by ICUcockpit at UZH) modeling **time to Return of Consciousness (RoC)** during unconsciousness episodes on the **DOSE-I** anesthesia/sedation dataset using survival analysis.

## Project Overview

We frame RoC prediction as a dynamic survival analysis task evaluated across 5 patient-grouped cross-validation folds (171 subjects, 566 unconscious episodes, 30–300 s prediction horizons):

1. **Exploratory Analysis & Feature Selection** (`src/data_analysis/`): Inspected raw biosignals, processed EEG (`pEEG`), static clinical variables, and missingness to select informative predictors.
2. **Episode Extraction & Patient-Grouped CV** (`src/data_separation/`): Extracted Loss-of-Consciousness (LOC) to RoC intervals and created 5 subject-grouped folds balanced by episode count to prevent patient leakage.
3. **Preprocessing & Feature Engineering** (`src/data_preparation/`, `src/run_preprocessing.py`): Merged raw, pEEG, and static tables at `1s`, engineered temporal medication/LOC/MOAAS features, downsampled to the target landmark resolution (default `10s`, 48 features), and attached survival targets (`event_observed`, `time_to_roc`).
4. **Survival Modeling** (`src/models_training/`): Evaluated baseline models (Kaplan-Meier, CoxPH, Coxnet), Random Survival Forest (RSF), and Gradient-Boosted Survival Trees (GBST) using Harrell/Uno C-index, time-dependent AUROC, and Brier score / IBS.
5. **Tuning & Ablation Studies** (`src/hyperparameter_optimization/`, `src/parameters_testing/`): Performed GBST grid search and sensitivity analysis, then evaluated landmarking resolutions (`5s`, `10s`, `30s`) and feature-group ablations (medication, static, vitals, EEG, consciousness/sedation).

## Environment Setup

From the repository root, create the Conda environment (installs packages from `requirements.txt`):

```bash
conda env create -f environment.yml
conda activate dose-i-project
```

To use a custom environment name instead of the default `dose-i-project`:

```bash
conda env create -f environment.yml -n <your-env-name>
conda activate <your-env-name>
```

Alternatively, with `pip` / `venv` (Python 3.11–3.14):

```bash
pip install -r requirements.txt
```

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

## Reproducing Our Work

Run commands from the repository root with the environment activated.

### 1. Build the processed dataset

Precomputed episode boundaries and 5-fold CV splits are already included in `src/data_separation/five_folds/`. Generate the default `10s` processed dataset (`data/processed/X_10s.parquet` and `y_10s.parquet`, 17,062 × 48):

```bash
python3 src/run_preprocessing.py
```

To also run the resolution comparison in `parameters_testing.ipynb`, generate `5s` and `30s`:

```bash
python3 src/run_preprocessing.py --resolution 5s
python3 src/run_preprocessing.py --resolution 30s
```

*(Optional)* To regenerate the episode table and 5-fold splits from scratch before preprocessing:

```bash
python3 src/data_separation/prepare_episodes.py \
  --raw-dir data/raw \
  --metadata data/metadata/DOSE-I_metadata.csv \
  --output-dir src/data_separation/episodes

python3 src/data_separation/prepare_cv_folds.py \
  --episodes src/data_separation/episodes/episodes.csv \
  --output-dir src/data_separation/five_folds_new
```

Remaining `NaN`s are intentionally kept in `X_<resolution>.parquet` to avoid cross-fold leakage; all modeling scripts call `impute_fold(X_train, X_test)` from `src/data_preparation/data_preparation.py` inside each CV split.

### 2. Where to run each step

| Step | File | Description |
| :--- | :--- | :--- |
| **EDA & Feature Selection** *(optional)* | `src/data_analysis/exploratory_analysis.ipynb`<br>`src/data_analysis/raw_feature_selection.ipynb`<br>`src/data_analysis/feature_selection.ipynb` | Dataset exploration, missingness checks, and feature selection across raw, pEEG, and static tables. |
| **Baseline Models** | `src/models_training/baseline_models/run.ipynb` | 5-fold CV for Kaplan-Meier, CoxPH, and Coxnet. |
| **Random Survival Forest** | `src/models_training/RandomSurvivalForest.ipynb` | RSF training, grid search, and 5-fold CV (writes to `src/models_training/results_RSF/`). |
| **Gradient-Boosted Survival** | `src/models_training/GradientBoostedSurvival.ipynb` | Baseline 5-fold CV for GBST on `X_10s.parquet`. |
| **GBST Hyperparameter Tuning** | `src/hyperparameter_optimization/GradientBoostedSurvivalGridSearch.ipynb`<br>`src/hyperparameter_optimization/GradientBoostedSurvivalSensitivity.ipynb` | Grid search and per-parameter sensitivity analysis for GBST. |
| **Resolution & Feature Ablations** | `src/parameters_testing/parameters_testing.ipynb` | Tuned GBST across `5s`/`10s`/`30s` resolutions and feature-group ablations (writes to `src/parameters_testing/results/`). |
| **Model Comparison Plot** | `python3 src/models_training/plot_model_comparison.py` | Regenerates the Coxnet vs. RSF vs. GBST AUROC & Brier comparison figures in `src/models_training/`. |
