"""Audit cached UCF-Crime features before training or official evaluation.

This checks manifest labels/splits, feature-file presence and train/test leakage.
It intentionally does not import NumPy or PyTorch and does not inspect NPZ internals.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys


REQUIRED_COLUMNS = {"video_name", "event_class", "anomaly_label", "official_split", "feature_path"}


def audit_feature_manifest(feature_manifest: Path) -> dict:
    if not feature_manifest.is_file():
        raise FileNotFoundError(f"Feature manifest not found: {feature_manifest}")

    with feature_manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing_columns = sorted(REQUIRED_COLUMNS - fields)
        if missing_columns:
            raise ValueError(f"Feature manifest is missing columns: {', '.join(missing_columns)}")
        rows = list(reader)

    counts = {
        split: {"normal": 0, "anomalous": 0}
        for split in ("train", "test")
    }
    missing_features = {"train": [], "test": []}
    invalid_rows = []
    video_ids_by_split = defaultdict(set)
    categories = Counter()

    for line_number, row in enumerate(rows, start=2):
        split = (row.get("official_split") or "").strip().lower()
        label = (row.get("anomaly_label") or "").strip()
        name = (row.get("video_name") or "").strip()
        feature_value = (row.get("feature_path") or "").strip()

        if split not in counts or label not in {"0", "1"} or not name or not feature_value:
            invalid_rows.append({
                "line": line_number,
                "video_name": name,
                "official_split": split,
                "anomaly_label": label,
                "reason": "invalid split, label, video name or feature path",
            })
            continue

        video_identity = (row.get("video_path") or name).strip()
        video_ids_by_split[split].add(video_identity)
        counts[split]["anomalous" if label == "1" else "normal"] += 1
        if label == "1" and split == "train":
            categories[row.get("event_class", "unknown") or "unknown"] += 1

        feature_path = Path(feature_value).expanduser()
        if not feature_path.is_file():
            missing_features[split].append({
                "video_name": name,
                "feature_path": str(feature_path),
            })

    leaked_videos = sorted(video_ids_by_split["train"] & video_ids_by_split["test"])
    train_complete = (
        counts["train"]["normal"] >= 2
        and counts["train"]["anomalous"] >= 2
        and not missing_features["train"]
        and not invalid_rows
        and not leaked_videos
    )
    test_complete = (
        counts["test"]["normal"] >= 1
        and counts["test"]["anomalous"] >= 1
        and not missing_features["test"]
        and not invalid_rows
        and not leaked_videos
    )

    notes = [
        "This audit checks file presence, not feature-array shape or numeric validity.",
        "Two videos per class is only the minimum needed for the script's stratified train/validation split; it is not enough for a credible research result.",
        "Use the untouched official test split for final metrics. Do not use test videos for training or threshold selection.",
    ]
    if leaked_videos:
        notes.append("The same video_path (or fallback video_name) appears in both train and test splits.")
    if not train_complete:
        notes.append("Training is not ready: add valid train features for both binary labels and resolve audit errors.")
    if not test_complete:
        notes.append("Official evaluation is not ready: valid test features for both binary labels are required.")

    return {
        "feature_manifest": str(feature_manifest.resolve()),
        "rows_read": len(rows),
        "counts": counts,
        "anomalous_training_categories": dict(sorted(categories.items())),
        "missing_feature_files": missing_features,
        "invalid_rows": invalid_rows,
        "train_test_video_overlap": leaked_videos,
        "training_ready": train_complete,
        "official_test_evaluation_ready": test_complete,
        "notes": notes,
    }


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Audit UCF-Crime cached features before MIL training.")
    parser.add_argument(
        "--features-manifest",
        type=Path,
        default=project_root / "datasets/manifests/ucf_crime_features.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path. Defaults beside the feature manifest.",
    )
    args = parser.parse_args()

    try:
        summary = audit_feature_manifest(args.features_manifest)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    output_path = args.output or args.features_manifest.with_suffix(".audit.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nAudit saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
