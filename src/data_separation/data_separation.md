# DOSE-I data preparation

## `prepare_episodes.py`

**INPUT:** The script reads the raw DOSE-I recording CSVs and the dataset metadata.

**FUNCTION:** It pairs each loss of consciousness marker with the next return of consciousness marker, using the last recorded time if no awakening was observed. It checks each recording's marker count against the metadata.

**OUTPUT:** It writes `episodes.csv` and `prep_summary.json` to `src/data_separation/episodes/`.


## `prepare_cv_folds.py`

**INPUT:** The script reads `episodes/episodes.csv` from the first step.

**FUNCTION:** It builds five cross-validation folds, keeping each person's recordings and episodes together while balancing the episode counts. In each round, one fold is held out for testing and the others are used for training.

**OUTPUT:** It writes the episode table with fold assignments, `recording_folds.csv` for teammates, and `fold_summary.json` to `src/data_separation/five_folds/`.
