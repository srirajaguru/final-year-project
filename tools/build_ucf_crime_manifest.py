"""Build a CSV index for the official UCF-Crime surveillance benchmark.

No video data is downloaded or modified by this script. It only indexes a locally
obtained UCF-Crime extraction and reads the official anomaly split/temporal files.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import re
import sys

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
ANOMALY_CLASSES = {
    "abuse": "Abuse",
    "arrest": "Arrest",
    "arson": "Arson",
    "assault": "Assault",
    "burglary": "Burglary",
    "explosion": "Explosion",
    "fighting": "Fighting",
    "roadaccident": "RoadAccidents",
    "roadaccidents": "RoadAccidents",
    "robbery": "Robbery",
    "shooting": "Shooting",
    "shoplifting": "Shoplifting",
    "stealing": "Stealing",
    "vandalism": "Vandalism",
}
NORMAL_MARKERS = {
    "normal",
    "normalvideosevent",
    "trainingnormalvideosanomaly",
    "testingnormalvideosanomaly",
    "trainingnormal",
    "testingnormal",
    "normalvideosforeventrecognition",
}
FIELDNAMES = [
    "video_path",
    "video_name",
    "event_class",
    "anomaly_label",
    "official_split",
    "file_size_mb",
    "temporal_start_frame_1",
    "temporal_end_frame_1",
    "temporal_start_frame_2",
    "temporal_end_frame_2",
    "annotation_event",
]


def compact(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def classify_video(video_path: Path, root: Path) -> tuple[str | None, int | None]:
    """Return (event class, binary anomaly label); unknown videos return (None, None)."""
    parts = [compact(part) for part in video_path.relative_to(root).parts[:-1]]

    if any(part in NORMAL_MARKERS for part in parts):
        return "Normal", 0

    for part in reversed(parts):
        if part in ANOMALY_CLASSES:
            return ANOMALY_CLASSES[part], 1

    # Some extracted mirrors flatten the folders but keep the event in the filename.
    stem = compact(video_path.stem)
    for key, label in ANOMALY_CLASSES.items():
        if stem.startswith(key):
            return label, 1

    if stem.startswith("normalvideos") or stem.startswith("normal"):
        return "Normal", 0

    return None, None


def _read_split_file(path: Path, split: str, result: dict[str, str]) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip().replace("|", " ")
        if not line or line.startswith("#"):
            continue
        candidates = [token for token in line.split() if token.lower().endswith(tuple(VIDEO_EXTENSIONS))]
        if not candidates:
            continue
        name = Path(candidates[-1].replace("\\", "/")).name.lower()
        previous = result.get(name)
        result[name] = split if previous in (None, split) else "conflict"


def load_official_splits(root: Path) -> dict[str, str]:
    """Read Anomaly_Train/Test.txt wherever the split archive was extracted."""
    result: dict[str, str] = {}
    for split_name, split in (("Anomaly_Train.txt", "train"), ("Anomaly_Test.txt", "test")):
        for path in root.rglob(split_name):
            if "anomalydetectionsplits" in compact(str(path.parent)):
                _read_split_file(path, split, result)
    return result


def load_temporal_annotations(root: Path) -> dict[str, dict[str, str]]:
    """Read UCF-Crime test-video interval annotations (frame indices)."""
    annotations: dict[str, dict[str, str]] = {}
    candidates = list(root.rglob("Temporal_Anomaly_Annotation_for_Testing_Videos.txt"))
    candidates += list(root.rglob("Temporal_Anomaly_Annotation.txt"))

    for path in candidates:
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            fields = raw_line.strip().replace("|", " ").split()
            if len(fields) < 4 or not fields[0].lower().endswith(tuple(VIDEO_EXTENSIONS)):
                continue
            try:
                start_1, end_1 = int(fields[2]), int(fields[3])
                start_2 = int(fields[4]) if len(fields) > 4 else -1
                end_2 = int(fields[5]) if len(fields) > 5 else -1
            except ValueError:
                continue
            annotations[Path(fields[0].replace("\\", "/")).name.lower()] = {
                "start_1": "" if start_1 < 0 else str(start_1),
                "end_1": "" if end_1 < 0 else str(end_1),
                "start_2": "" if start_2 < 0 else str(start_2),
                "end_2": "" if end_2 < 0 else str(end_2),
                "event": fields[1],
            }
    return annotations


def build_manifest(root: Path, output: Path) -> dict:
    root = root.resolve()
    output = output.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    split_by_name = load_official_splits(root)
    annotations = load_temporal_annotations(root)
    rows = []

    for video in sorted(root.rglob("*")):
        if not video.is_file() or video.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        event_class, anomaly_label = classify_video(video, root)
        if event_class is None:
            continue

        name = video.name.lower()
        annotation = annotations.get(name, {})
        split = split_by_name.get(name)
        if split is None:
            parent_tokens = [compact(part) for part in video.relative_to(root).parts[:-1]]
            if any(token.startswith("trainingnormal") for token in parent_tokens):
                split = "train"
            elif any(token.startswith("testingnormal") for token in parent_tokens):
                split = "test"
            else:
                split = "unassigned"
        if split == "conflict":
            split = "review_conflict"

        rows.append({
            "video_path": video.relative_to(root).as_posix(),
            "video_name": video.name,
            "event_class": event_class,
            "anomaly_label": anomaly_label,
            "official_split": split,
            "file_size_mb": round(video.stat().st_size / (1024 * 1024), 3),
            "temporal_start_frame_1": annotation.get("start_1", ""),
            "temporal_end_frame_1": annotation.get("end_1", ""),
            "temporal_start_frame_2": annotation.get("start_2", ""),
            "temporal_end_frame_2": annotation.get("end_2", ""),
            "annotation_event": annotation.get("event", ""),
        })

    if not rows:
        raise RuntimeError(
            "No recognized UCF-Crime videos found. Check that the extracted root contains "
            "the 13 event folders and/or normal-video folders."
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    by_event = Counter(row["event_class"] for row in rows)
    by_split = Counter(row["official_split"] for row in rows)
    summary = {
        "dataset_root": str(root),
        "manifest": str(output),
        "videos_indexed": len(rows),
        "by_event_class": dict(sorted(by_event.items())),
        "by_official_split": dict(sorted(by_split.items())),
        "temporal_annotations_matched": sum(bool(row["annotation_event"]) for row in rows),
        "videos_not_in_official_anomaly_split": by_split.get("unassigned", 0),
        "split_conflicts": by_split.get("review_conflict", 0),
    }
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Index a local UCF-Crime dataset.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("datasets/raw/UCF_Crime"),
        help="Folder containing extracted UCF-Crime videos and optional official split files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/manifests/ucf_crime_manifest.csv"),
        help="Path for the generated CSV manifest.",
    )
    args = parser.parse_args()

    try:
        summary = build_manifest(args.root, args.output)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    print("\nManifest created. Video files were not changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
