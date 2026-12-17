"""Validate subject/session inputs used by aggregate_somatotopic_map.py."""

import argparse
import json
from pathlib import Path
from platform import system
from typing import Any


def default_dataroot() -> Path:
    """Return the SCAN Mayo data root used by the group analysis."""
    userpath = Path.home()
    if system() == "Windows":
        boxpath = userpath
    else:
        boxpath = userpath / "Library" / "CloudStorage" / "Box-Box"
    return boxpath / "Brunner Lab" / "DATA" / "SCAN_Mayo"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Check that every subjects.json subject/session pair has the inputs "
            "required by aggregate_somatotopic_map.py."
        )
    )
    parser.add_argument(
        "--dataroot",
        type=Path,
        default=default_dataroot(),
        help="SCAN_Mayo data root containing subjects.json and Aggregate/.",
    )
    parser.add_argument(
        "--subjects-file",
        type=Path,
        default=None,
        help="Subjects JSON path. Defaults to <dataroot>/subjects.json.",
    )
    parser.add_argument(
        "--patients-root",
        type=Path,
        default=Path.home() / "Documents" / "NCAN" / "patients",
        help="Patient directory containing projected electrode data.",
    )
    parser.add_argument(
        "--atlas-res",
        default="32k",
        help="Atlas resolution used in projected electrode paths.",
    )
    parser.add_argument(
        "--metric",
        default="r-sq",
        help="Task-power metric name used by the group analysis.",
    )
    return parser.parse_args()


def load_subject_sessions(subjects_file: Path) -> list[tuple[str, str]]:
    """Load and validate paired subject and session values."""
    with subjects_file.open("r", encoding="utf-8") as fp:
        data: Any = json.load(fp)

    if not isinstance(data, dict):
        raise ValueError("subjects.json must contain a JSON object")

    subjects = data.get("subjects")
    sessions = data.get("sessions")
    if not isinstance(subjects, list) or not isinstance(sessions, list):
        raise ValueError("subjects.json must contain 'subjects' and 'sessions' lists")
    if len(subjects) != len(sessions):
        raise ValueError(
            f"subjects and sessions have different lengths: {len(subjects)} != {len(sessions)}"
        )
    if not all(isinstance(value, str) and value for value in subjects + sessions):
        raise ValueError("subjects and sessions must contain non-empty strings")

    return list(zip(subjects, sessions))


def valid_json_object(path: Path, allow_empty: bool = False) -> bool:
    """Return whether a path contains a valid, possibly encoded JSON object."""
    try:
        with path.open("r", encoding="utf-8") as fp:
            value: Any = json.load(fp)
        if isinstance(value, str):
            value = json.loads(value)
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(value, dict) and (allow_empty or bool(value))


def missing_inputs(
    subject: str,
    session: str,
    dataroot: Path,
    patients_root: Path,
    atlas_res: str,
    metric: str,
) -> list[str]:
    """Return missing or invalid inputs for one subject/session pair."""
    pair = f"{subject}_{session}"
    aggregate_dir = dataroot / "Aggregate" / pair
    metric_file = (
        dataroot
        / "Aggregate"
        / "task_power"
        / pair
        / f"{metric}_{subject}_metrics.json"
    )
    electrode_dir = (
        patients_root
        / subject
        / "gifti"
        / "pt-space"
        / f"fs_LR.{atlas_res}"
        / "electrodes_bipolar"
    )

    problems: list[str] = []
    if not aggregate_dir.is_dir():
        problems.append(f"missing aggregate directory: {aggregate_dir}")
    if not metric_file.is_file():
        problems.append(f"missing task-power file: {metric_file}")
    elif not valid_json_object(metric_file):
        problems.append(f"invalid or empty task-power JSON: {metric_file}")

    for hemisphere in ("lh", "rh"):
        electrode_file = electrode_dir / f"{hemisphere}.{atlas_res}.electrodes.json"
        if not electrode_file.is_file():
            problems.append(f"missing electrode file: {electrode_file}")
        elif not valid_json_object(electrode_file, allow_empty=True):
            problems.append(f"invalid electrode JSON: {electrode_file}")

    return problems


def write_runnable_subjects(
    output_file: Path,
    pairs: list[tuple[str, str]],
) -> None:
    """Write valid subject/session pairs using the subjects.json schema."""
    output = {
        "subjects": [subject for subject, _ in pairs],
        "sessions": [session for _, session in pairs],
    }
    with output_file.open("w", encoding="utf-8") as fp:
        json.dump(output, fp, indent=4)
        fp.write("\n")


def main() -> int:
    """Validate all configured subject/session pairs and print a summary."""
    args = parse_args()
    dataroot = args.dataroot.expanduser().resolve()
    subjects_file = (
        args.subjects_file.expanduser().resolve()
        if args.subjects_file is not None
        else dataroot / "subjects.json"
    )
    patients_root = args.patients_root.expanduser().resolve()

    try:
        pairs = load_subject_sessions(subjects_file)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: could not load {subjects_file}: {exc}")
        return 2

    valid_pairs: list[tuple[str, str]] = []
    invalid_count = 0
    for subject, session in pairs:
        problems = missing_inputs(
            subject,
            session,
            dataroot,
            patients_root,
            args.atlas_res,
            args.metric,
        )
        pair = f"{subject}_{session}"
        if not problems:
            print(f"OK   {pair}")
            valid_pairs.append((subject, session))
            continue

        invalid_count += 1
        print(f"FAIL {pair}")
        for problem in problems:
            print(f"     - {problem}")

    output_file = subjects_file.parent / "subjects_runable.json"
    try:
        write_runnable_subjects(output_file, valid_pairs)
    except OSError as exc:
        print(f"ERROR: could not write {output_file}: {exc}")
        return 2

    valid_count = len(valid_pairs)
    print(f"\nSummary: {valid_count}/{len(pairs)} pairs valid; {invalid_count} invalid")
    print(f"Wrote runnable subject list to {output_file}")
    return 1 if invalid_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
