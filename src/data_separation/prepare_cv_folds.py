"""Read the episode table from prepare_episodes.py.

Build five folds by default, keeping each person's recordings together and balancing episode counts.
Each fold is used for testing once while the other folds are used for training.
Write the episode and recording assignments and a summary of the fold sizes.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_episodes import write_csv


def prepare_folds(episode_table, output_dir, fold_count):
    # INPUT: Take the episode CSV produced by prepare_episodes.py.
    # FUNCTION: Read its header and check that it contains the episode, recording, and subject IDs.
    # OUTPUT: Load one row per episode, including its original timestamps.
    with episode_table.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fieldnames = list(reader.fieldnames or [])
        required = {"episode_id", "recording_id", "subject_id"}
        if not required.issubset(fieldnames):
            raise ValueError(f"Episode table must include {', '.join(sorted(required))}")
        episodes = list(reader)

    # INPUT: Take the loaded episode rows and their IDs.
    # FUNCTION: Check that IDs are present and unique per episode and that each recording belongs to one person.
    # OUTPUT: Build a recording-to-subject lookup and count each person's episodes.
    episode_ids = set()
    recording_subjects = {}
    episode_counts = Counter()
    for episode in episodes:
        episode_id = episode["episode_id"]
        recording_id = episode["recording_id"]
        subject_id = episode["subject_id"]
        if not all((episode_id, recording_id, subject_id)) or episode_id in episode_ids:
            raise ValueError(f"Missing identifier or duplicate episode ID: {episode_id!r}")
        if recording_subjects.setdefault(recording_id, subject_id) != subject_id:
            raise ValueError(f"Recording {recording_id!r} has more than one subject ID")
        episode_ids.add(episode_id)
        episode_counts[subject_id] += 1

    # INPUT: Take the requested fold count and each person's episode count.
    # FUNCTION: Start with the people who have the most episodes and place each in the fold with the fewest so far.
    #           Break ties by subject count, then fold number, so the result is repeatable.
    # OUTPUT: Produce one fold per person and keep running counts of subjects and episodes per fold.
    if not 2 <= fold_count <= len(episode_counts):
        raise ValueError("Fold count must be between two and the number of subjects with episodes")

    fold_numbers = range(1, fold_count + 1)
    episodes_by_fold = Counter()
    subjects_by_fold = Counter()
    subject_folds = {}
    for subject_id in sorted(episode_counts, key=lambda subject: (-episode_counts[subject], subject)):
        fold = min(fold_numbers, key=lambda n: (episodes_by_fold[n], subjects_by_fold[n], n))
        subject_folds[subject_id] = fold
        episodes_by_fold[fold] += episode_counts[subject_id]
        subjects_by_fold[fold] += 1

    # INPUT: Take the subject assignments and the recording-to-subject lookup.
    # FUNCTION: Give every recording its subject's fold, then add that fold to every episode in the recording.
    # OUTPUT: Produce the recording lookup and an episode table where test_fold is the round held out for testing.
    recording_folds = {
        recording_id: subject_folds[subject_id]
        for recording_id, subject_id in sorted(recording_subjects.items())
    }
    recordings_by_fold = Counter(recording_folds.values())
    for episode in episodes:
        episode["test_fold"] = recording_folds[episode["recording_id"]]
    if "test_fold" not in fieldnames:
        fieldnames.append("test_fold")

    # INPUT: Take the counts of subjects, recordings, and episodes assigned to each fold.
    # FUNCTION: Group those counts by the round in which they are held out for testing.
    # OUTPUT: Build a summary that makes the fold sizes easy to compare.
    summary = {
        "folds": {
            fold: {
                "test_subjects": subjects_by_fold[fold],
                "test_recordings": recordings_by_fold[fold],
                "test_episodes": episodes_by_fold[fold],
            }
            for fold in fold_numbers
        }
    }
    # INPUT: Take the episode table, recording lookup, summary, and an unused output path.
    # FUNCTION: Write the files in a temporary folder first, then move them into place together.
    # OUTPUT: Save episodes.csv, recording_folds.csv, and fold_summary.json, and print the summary.
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists. Choose a new output directory.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp_dir:
        staged = Path(temp_dir) / "folds"
        staged.mkdir()
        write_csv(staged / "episodes.csv", fieldnames, episodes)
        write_csv(
            staged / "recording_folds.csv",
            ["recording_id", "test_fold"],
            ({"recording_id": recording, "test_fold": fold} for recording, fold in recording_folds.items()),
        )
        (staged / "fold_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staged.rename(output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    # INPUT: Take the episode CSV path, output path, and optional fold count from the terminal command.
    # FUNCTION: Use five folds by default and pass the settings to the fold preparation step.
    # OUTPUT: The command produces the assignment files in the chosen folder.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True, type=Path, help="Existing episodes.csv")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the assigned folds")
    parser.add_argument("--folds", type=int, default=5, help="Number of folds (default: 5)")
    args = parser.parse_args()
    prepare_folds(args.episodes, args.output_dir, args.folds)
