"""Evaluate the trained UCF-Crime anomaly baseline on the official test split.

The video-level threshold is taken from the training-only validation split; this
script never tunes a threshold on the official test set.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from ai_engine.classification.mil_anomaly_scorer import MILAnomalyScorer
from tools.train_ucf_crime_mil import calculate_metrics


def load_test_rows(feature_manifest: Path):
    with feature_manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    selected = []
    missing = []
    for row in rows:
        if row.get("official_split") != "test" or row.get("anomaly_label") not in {"0", "1"}:
            continue
        feature_path = Path(row["feature_path"])
        if not feature_path.is_file():
            missing.append(str(feature_path))
            continue
        with np.load(feature_path) as cache:
            features = cache["features"].astype(np.float32)
            valid_length = int(cache["valid_length"])
            frame_indices = cache["frame_indices"].astype(np.int64)
            frame_count = int(cache["frame_count"])
            fps = float(cache["fps"])
        if features.ndim != 2 or features.shape[1] != 768 or valid_length < 1:
            missing.append(str(feature_path))
            continue
        row["_features"] = features
        row["_valid_length"] = valid_length
        row["_frame_indices"] = frame_indices
        row["_frame_count"] = frame_count
        row["_fps"] = fps
        selected.append(row)
    return selected, missing


def binary_metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float32)
    predictions = (scores >= float(threshold)).astype(np.int64)
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    auc = None
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if len(positive) and len(negative):
        comparisons = positive[:, None] - negative[None, :]
        auc = float((np.sum(comparisons > 0) + 0.5 * np.sum(comparisons == 0)) / comparisons.size)
    return {
        "count": int(len(labels)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((tp + tn) / max(1, len(labels))),
        "roc_auc": auc,
        "threshold": float(threshold),
        "confusion_matrix": {
            "true_positive": tp, "true_negative": tn,
            "false_positive": fp, "false_negative": fn,
        },
    }


def parse_intervals(row):
    intervals = []
    for start_key, end_key in (
        ("temporal_start_frame_1", "temporal_end_frame_1"),
        ("temporal_start_frame_2", "temporal_end_frame_2"),
    ):
        try:
            start = int(row.get(start_key, "") or -1)
            end = int(row.get(end_key, "") or -1)
        except ValueError:
            continue
        if start >= 0 and end >= start:
            intervals.append((start, end))
    return intervals


def evaluate(feature_manifest: Path, checkpoint_path: Path, output_dir: Path, batch_size: int = 8):
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    rows, missing = load_test_rows(feature_manifest)
    if not rows:
        raise RuntimeError("No official UCF-Crime test features found.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MILAnomalyScorer(
        feature_dim=int(checkpoint.get("feature_dim", 768)),
        hidden_dim=int(checkpoint.get("hidden_dim", 256)),
        dropout=float(checkpoint.get("dropout", 0.2)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    threshold = float(checkpoint.get("threshold", 0.5))

    video_scores = []
    segment_scores = []
    inference_started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start:start + batch_size]
            batch_x = torch.from_numpy(np.stack([r["_features"] for r in batch_rows]))
            batch_lengths = torch.tensor([r["_valid_length"] for r in batch_rows], dtype=torch.long)
            batch_segments, batch_videos = model(batch_x, batch_lengths)
            segment_scores.extend(batch_segments.numpy())
            video_scores.extend(batch_videos.numpy().tolist())
    model_inference_seconds = time.perf_counter() - inference_started

    video_labels = [int(row["anomaly_label"]) for row in rows]
    video_metrics = binary_metrics(video_labels, video_scores, threshold)

    normal_video_seconds = sum(
        row["_frame_count"] / row["_fps"]
        for row in rows
        if int(row["anomaly_label"]) == 0 and row["_fps"] > 0
    )
    false_positive_count = video_metrics["confusion_matrix"]["false_positive"]
    false_alarms_per_normal_video_hour = (
        false_positive_count / (normal_video_seconds / 3600.0)
        if normal_video_seconds > 0 else None
    )

    category_metrics = {}
    anomaly_categories = sorted({
        row.get("event_class", "unknown")
        for row in rows if int(row["anomaly_label"]) == 1
    })
    for category in anomaly_categories:
        category_items = [
            (row, float(score)) for row, score in zip(rows, video_scores)
            if int(row["anomaly_label"]) == 1
            and row.get("event_class", "unknown") == category
        ]
        category_metrics[category] = {
            "video_count": len(category_items),
            "binary_anomaly_recall": sum(
                score >= threshold for _, score in category_items
            ) / max(1, len(category_items)),
            "mean_anomaly_score": sum(
                score for _, score in category_items
            ) / max(1, len(category_items)),
        }

    sampled_frame_labels = []
    sampled_frame_scores = []
    event_intervals = []
    detected_events = 0
    for row, scores in zip(rows, segment_scores):
        length = int(row["_valid_length"])
        indices = row["_frame_indices"][:length]
        intervals = parse_intervals(row)
        for frame_index, score in zip(indices, scores[:length]):
            if frame_index < 0:
                continue
            # UCF-Crime temporal annotation text uses frame numbering starting at 1.
            frame_number = int(frame_index) + 1
            is_anomalous = any(start <= frame_number <= end for start, end in intervals)
            sampled_frame_labels.append(1 if is_anomalous else 0)
            sampled_frame_scores.append(float(score))

        for interval in intervals:
            event_intervals.append((row["video_name"], interval))
            seen = False
            for frame_index, score in zip(indices, scores[:length]):
                frame_number = int(frame_index) + 1
                if interval[0] <= frame_number <= interval[1] and float(score) >= threshold:
                    seen = True
                    break
            if seen:
                detected_events += 1

    frame_metrics = binary_metrics(
        sampled_frame_labels, sampled_frame_scores, threshold
    ) if sampled_frame_labels else None

    event_recall = (
        detected_events / len(event_intervals) if event_intervals else None
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    video_csv = output_dir / "ucf_crime_test_video_scores.csv"
    with video_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["video_name", "event_class", "anomaly_label", "anomaly_score", "predicted_anomaly", "official_split"],
        )
        writer.writeheader()
        for row, score in zip(rows, video_scores):
            writer.writerow({
                "video_name": row["video_name"],
                "event_class": row["event_class"],
                "anomaly_label": row["anomaly_label"],
                "anomaly_score": round(float(score), 6),
                "predicted_anomaly": int(float(score) >= threshold),
                "official_split": row["official_split"],
            })

    summary = {
        "task": "video-level NORMAL vs ANOMALOUS evaluation",
        "checkpoint": str(checkpoint_path.resolve()),
        "official_test_videos": len(rows),
        "missing_feature_files": missing,
        "video_level_metrics": video_metrics,
        "anomaly_detection_by_ground_truth_category": category_metrics,
        "normal_test_footage_hours": round(normal_video_seconds / 3600.0, 6),
        "false_alarms_per_normal_video_hour": (
            None if false_alarms_per_normal_video_hour is None
            else round(false_alarms_per_normal_video_hour, 6)
        ),
        "model_inference_benchmark": {
            "scope": "MIL head on cached ViT embeddings only; excludes video decoding and ViT feature extraction.",
            "seconds": round(model_inference_seconds, 6),
            "mean_milliseconds_per_video": round(
                model_inference_seconds * 1000.0 / max(1, len(rows)), 6
            ),
            "videos_per_second": round(
                len(rows) / max(model_inference_seconds, 1e-12), 6
            ),
        },
        "sampled_temporal_metrics": frame_metrics,
        "temporal_event_intervals": len(event_intervals),
        "temporal_event_intervals_detected_at_threshold": detected_events,
        "sampled_event_interval_recall": event_recall,
        "limitations": [
            "This is a binary anomaly score, not a 13-class event classifier.",
            "Temporal metrics use at most the sampled frames per video, not every frame.",
            "The model is a research baseline and requires review on held-out camera footage.",
        ],
        "video_scores_csv": str(video_csv.resolve()),
    }
    (output_dir / "ucf_crime_test_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate UCF-Crime MIL anomaly model on its official test split.")
    parser.add_argument("--features-manifest", type=Path, default=project_root / "datasets/manifests/ucf_crime_features.csv")
    parser.add_argument("--checkpoint", type=Path, default=project_root / "datasets/models/ucf_crime_mil.pt")
    parser.add_argument("--output-dir", type=Path, default=project_root / "datasets/evaluation/ucf_crime")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    try:
        summary = evaluate(
            feature_manifest=args.features_manifest,
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
