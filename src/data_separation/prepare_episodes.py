"""Read the raw DOSE-I recordings and their metadata.

Find each period of unconsciousness and check the marker counts against the metadata.
Write an episode table and a summary of the extraction.
"""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


# INPUT: This record takes the IDs and timestamps found for one episode.
# FUNCTION: It holds the start, end, and whether awakening was observed.
# OUTPUT: Each record becomes one row in episodes.csv.
@dataclass(frozen=True)
class Episode:
    subject_id: int                        # Patient ID used to group cross-validation folds.
    recording_id: str                      # Source CSV name without .csv, such as 10-003.
    episode_id: str                        # Recording and episode number, such as 10-003-002.
    recording_start_time: datetime          # First recorded sample and fallback for missing history.
    previous_roc_time: Optional[datetime]   # Prior awakening in this recording. Blank for the first episode.
    loc_time: datetime                      # Start of the current unconscious episode.
    followup_end_time: datetime             # Current awakening, or last sample if awakening is unobserved.
    duration_s: float                       # Seconds from loc_time to followup_end_time.
    event_observed: int                     # 1 if awakening was recorded, 0 if follow-up ended first.


def read_episodes(path, subject_id):
    # INPUT: This step reads one raw recording with timestamped state-of-consciousness (SOC) markers.
    # FUNCTION: A 0 marks loss of consciousness (LOC), and the next 1 marks return of consciousness (ROC).
    #           Keep both rows at a repeated timestamp because they can carry different annotations.
    # OUTPUT: The scan collects start and end times, plus marker and repeated-timestamp counts.
    episodes = []
    previous_time = None
    # None means no episode is open. An LOC marker stores its start time here.
    loc = None
    transition_count = 0
    duplicate_rows = 0
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.reader(source)
        header = next(rows)
        time_column = header.index("Time")
        soc_column = header.index("SOC")
        for row in rows:
            timestamp = row[time_column]
            if previous_time is None:
                recording_start = datetime.fromisoformat(timestamp)
            elif timestamp < previous_time:
                raise ValueError(f"{path.name}: timestamps out of order at {timestamp}")
            elif timestamp == previous_time:
                duplicate_rows += 1
            previous_time = timestamp
            state = row[soc_column].strip()
            # Most raw rows contain signals and have no SOC transition marker.
            if not state:
                continue

            transition_count += 1
            event_time = datetime.fromisoformat(timestamp)
            # SOC 0 opens an episode. The following SOC 1 closes it at awakening.
            if state in ("0", "0.0") and loc is None:
                loc = event_time
            elif state in ("1", "1.0") and loc is not None and event_time > loc:
                episodes.append((loc, event_time, 1))
                loc = None
            else:
                raise ValueError(f"{path.name}: invalid SOC sequence ({state}) at {timestamp}")

    # INPUT: After the last row, check whether an episode is still open.
    # FUNCTION: Use the last timestamp as the end of follow-up if no awakening marker arrived.
    # OUTPUT: The episode list then includes that interval with its awakening flag set to 0.
    if previous_time is None:
        raise ValueError(f"{path.name}: empty recording")
    recording_end = datetime.fromisoformat(previous_time)
    if loc is not None:
        if recording_end <= loc:
            raise ValueError(f"{path.name}: no follow-up after the last LOC")
        episodes.append((loc, recording_end, 0))

    # INPUT: Take the intervals found in this recording and give each one a unique ID.
    # FUNCTION: Calculate its duration and store the previous awakening time for optional signal history.
    # OUTPUT: Return the episode records and the counts used to check this recording.
    result = []
    previous_roc = None
    for number, (start, end, observed) in enumerate(episodes, 1):
        result.append(Episode(
            subject_id=subject_id,
            recording_id=path.stem,
            episode_id=f"{path.stem}-{number:03d}",
            recording_start_time=recording_start,
            previous_roc_time=previous_roc,
            loc_time=start,
            followup_end_time=end,
            duration_s=(end - start).total_seconds(),
            event_observed=observed,
        ))
        if observed:
            # This episode's awakening becomes the previous awakening for the next episode.
            previous_roc = end
    return result, transition_count, duplicate_rows


def read_metadata(path):
    # INPUT: Read the DOSE-I metadata CSV.
    # FUNCTION: Pick out each subject ID and its SOC_trans value, the expected number of markers.
    # OUTPUT: Return a lookup table for checking the raw recordings.
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.reader(source)
        header = next(rows)
        transitions = header.index("SOC_trans")
        return {int(row[0]): int(row[transitions]) for row in rows}


def write_csv(path, fieldnames, rows):
    # INPUT: Take an output path, the column names, and the rows to save.
    # FUNCTION: Write the column names first, then write each row under those columns.
    # OUTPUT: The result is a CSV file used by the next step or by teammates.
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare(raw_dir, metadata_path, output_dir):
    # INPUT: Take the raw recording folder and the expected marker counts from the metadata.
    # FUNCTION: Read each recording and check its marker count, then check that every subject was found.
    # OUTPUT: Collect the episodes and any repeated timestamps across the dataset.
    expected_transitions = read_metadata(metadata_path)
    episodes = []
    seen_subjects = set()
    duplicate_timestamps = {}

    for path in sorted(raw_dir.glob("10-*.csv")):
        # The numeric filename suffix is the metadata subject ID (10-003.csv -> 3).
        subject_id = int(path.stem.removeprefix("10-"))
        if subject_id not in expected_transitions:
            raise ValueError(f"{path.name}: subject ID {subject_id} is missing from metadata")
        recording_episodes, count, duplicates = read_episodes(path, subject_id)
        if count != expected_transitions[subject_id]:
            raise ValueError(f"{path.name}: found {count} SOC markers, expected "
                            f"{expected_transitions[subject_id]}")
        seen_subjects.add(subject_id)
        episodes.extend(recording_episodes)
        if duplicates:
            duplicate_timestamps[path.stem] = duplicates

    if seen_subjects != expected_transitions.keys():
        missing = sorted(expected_transitions.keys() - seen_subjects)
        raise ValueError(f"Missing raw recordings for metadata subjects: {missing}")
    if not episodes:
        raise ValueError("No LOC episodes found")

    # INPUT: Take the collected episodes and recording checks.
    # FUNCTION: Convert the episodes into CSV rows and count how many ended with an observed awakening.
    # OUTPUT: Write episodes.csv and prep_summary.json, and print the summary in the terminal.
    episode_rows = [asdict(episode) for episode in episodes]
    completed = sum(episode.event_observed for episode in episodes)
    summary = {
        "subjects": len(seen_subjects),
        "soc_markers_verified_against_metadata": sum(expected_transitions.values()),
        "episodes": len(episodes),
        "completed_episodes": completed,
        "right_censored_episodes": len(episodes) - completed,
        "recordings_with_duplicate_timestamp_rows": duplicate_timestamps,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "episodes.csv", list(episode_rows[0]), episode_rows)
    (output_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    # INPUT: Take the recording, metadata, and output paths from the terminal command.
    # FUNCTION: Check that the required paths were provided, then pass them to the preparation step.
    # OUTPUT: The command produces the episode CSV and summary in the chosen folder.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.raw_dir, args.metadata, args.output_dir)
