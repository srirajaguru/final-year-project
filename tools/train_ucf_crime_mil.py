"""Train a lightweight MIL anomaly scorer from frozen UCF-Crime ViT features.

The model learns video-level NORMAL vs ANOMALOUS scores from weak labels. It does
not predict one of the 13 event subcategories; event classification is a later head.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from ai_engine.classification.mil_anomaly_scorer import MILAnomalyScorer


def load_features(feature_manifest: Path):
    if not feature_manifest.is_file():
        raise FileNotFoundError(f"Feature manifest not found: {feature_manifest}")

    features, lengths, labels, names = [], [], [], []
    missing = []
    with feature_manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        if row.get("official_split") != "train" or row.get("anomaly_label") not in {"0", "1"}:
            continue
        path = Path(row["feature_path"])
        if not path.is_file():
            missing.append(str(path))
            continue
        with np.load(path) as cache:
            array = cache["features"].astype(np.float32)
            valid_length = int(cache["valid_length"])
        if array.ndim != 2 or array.shape[1] != 768 or valid_length < 1:
            missing.append(str(path))
            continue
        features.append(array)
        lengths.append(valid_length)
        labels.append(int(row["anomaly_label"]))
        names.append(row["video_name"])

    if not features:
        raise RuntimeError("No training features found. Run the feature-extraction script first.")

    return (
        np.stack(features).astype(np.float32),
        np.asarray(lengths, dtype=np.int64),
        np.asarray(labels, dtype=np.int64),
        names,
        missing,
    )


def split_train_validation(labels: np.ndarray, validation_fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    train_indices, validation_indices = [], []
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        if len(indices) < 2:
            raise RuntimeError(
                "Need at least two training videos in each binary class to create "
                "a train/validation split."
            )
        validation_count = max(1, int(round(len(indices) * validation_fraction)))
        validation_count = min(validation_count, len(indices) - 1)
        validation_indices.extend(indices[:validation_count].tolist())
        train_indices.extend(indices[validation_count:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return np.asarray(train_indices), np.asarray(validation_indices)


def sequence_masks(lengths: torch.Tensor, sequence_length: int):
    steps = torch.arange(sequence_length, device=lengths.device).unsqueeze(0)
    valid = steps < lengths.unsqueeze(1)
    adjacent = steps[:, :-1] < (lengths.unsqueeze(1) - 1)
    return valid, adjacent


def calculate_metrics(labels: np.ndarray, scores: np.ndarray):
    labels = labels.astype(np.int64)
    predictions = (scores >= 0.5).astype(np.int64)
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    accuracy = (tp + tn) / max(1, len(labels))

    positive = scores[labels == 1]
    negative = scores[labels == 0]
    auc = None
    if len(positive) and len(negative):
        comparisons = positive[:, None] - negative[None, :]
        auc = float((np.sum(comparisons > 0) + 0.5 * np.sum(comparisons == 0)) / comparisons.size)

    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.95, 91):
        pred = (scores >= threshold).astype(np.int64)
        p = int(np.sum((labels == 1) & (pred == 1)))
        f = int(np.sum((labels == 0) & (pred == 1)))
        n = int(np.sum((labels == 1) & (pred == 0)))
        candidate_precision = p / max(1, p + f)
        candidate_recall = p / max(1, p + n)
        candidate_f1 = (
            2 * candidate_precision * candidate_recall
            / max(1e-12, candidate_precision + candidate_recall)
        )
        if candidate_f1 > best_f1:
            best_f1 = candidate_f1
            best_threshold = float(threshold)

    return {
        "video_count": int(len(labels)),
        "accuracy_at_0_5": float(accuracy),
        "precision_at_0_5": float(precision),
        "recall_at_0_5": float(recall),
        "f1_at_0_5": float(f1),
        "roc_auc": auc,
        "validation_best_threshold": best_threshold,
        "validation_best_f1": float(best_f1),
        "confusion_matrix": {"true_positive": tp, "true_negative": tn, "false_positive": fp, "false_negative": fn},
    }


def predict_scores(model, features, lengths, batch_size, device):
    model.eval()
    all_scores = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch_x = torch.from_numpy(features[start:start + batch_size]).to(device)
            batch_lengths = torch.from_numpy(lengths[start:start + batch_size]).to(device)
            _, video_scores = model(batch_x, batch_lengths)
            all_scores.extend(video_scores.cpu().numpy().tolist())
    return np.asarray(all_scores, dtype=np.float32)


def train(
    feature_manifest: Path,
    output_model: Path,
    output_summary: Path,
    epochs: int = 20,
    batch_size: int = 8,
    learning_rate: float = 1e-3,
    margin: float = 1.0,
    validation_fraction: float = 0.2,
    seed: int = 42,
    torch_threads: int = 4,
):
    torch.set_num_threads(max(1, torch_threads))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    features, lengths, labels, names, missing = load_features(feature_manifest)
    train_idx, validation_idx = split_train_validation(labels, validation_fraction, seed)

    train_labels = labels[train_idx]
    positive_pool = train_idx[train_labels == 1]
    negative_pool = train_idx[train_labels == 0]
    if not len(positive_pool) or not len(negative_pool):
        raise RuntimeError("Training split must contain both normal and anomalous videos.")

    device = torch.device("cpu")
    model = MILAnomalyScorer(feature_dim=768, hidden_dim=256, dropout=0.2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    steps_per_epoch = max(1, math.ceil(max(len(positive_pool), len(negative_pool)) / batch_size))
    best_f1 = -1.0
    best_payload = None
    history = []

    train_features = features[train_idx]
    train_lengths = lengths[train_idx]

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []

        for _ in range(steps_per_epoch):
            positive_indices = rng.choice(positive_pool, size=batch_size, replace=True)
            negative_indices = rng.choice(negative_pool, size=batch_size, replace=True)

            positive_x = torch.from_numpy(features[positive_indices]).to(device)
            negative_x = torch.from_numpy(features[negative_indices]).to(device)
            positive_lengths = torch.from_numpy(lengths[positive_indices]).to(device)
            negative_lengths = torch.from_numpy(lengths[negative_indices]).to(device)

            positive_segment_scores, positive_video_scores = model(positive_x, positive_lengths)
            negative_segment_scores, negative_video_scores = model(negative_x, negative_lengths)

            ranking_loss = F.relu(
                margin - positive_video_scores + negative_video_scores
            ).mean()

            positive_mask, positive_adjacent = sequence_masks(
                positive_lengths, positive_segment_scores.shape[1]
            )
            sparse_loss = (
                (positive_segment_scores * positive_mask).sum()
                / positive_mask.sum().clamp_min(1)
            )
            smooth_differences = (
                positive_segment_scores[:, 1:] - positive_segment_scores[:, :-1]
            ).pow(2)
            smooth_loss = (
                (smooth_differences * positive_adjacent).sum()
                / positive_adjacent.sum().clamp_min(1)
            )

            loss = ranking_loss + 1e-4 * sparse_loss + 1e-4 * smooth_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))

        validation_scores = predict_scores(
            model, features[validation_idx], lengths[validation_idx],
            batch_size=batch_size, device=device
        )
        metrics = calculate_metrics(labels[validation_idx], validation_scores)
        metrics["epoch"] = epoch
        metrics["mean_training_loss"] = float(np.mean(epoch_losses))
        history.append(metrics)
        print(json.dumps(metrics))

        if metrics["validation_best_f1"] > best_f1:
            best_f1 = metrics["validation_best_f1"]
            best_payload = {
                "model_state_dict": model.state_dict(),
                "feature_dim": 768,
                "hidden_dim": 256,
                "dropout": 0.2,
                "threshold": metrics["validation_best_threshold"],
                "task": "video_level_normal_vs_anomalous",
                "feature_model": "google/vit-base-patch16-224-in21k",
                "training_method": "weakly_supervised_multiple_instance_learning",
                "validation_metrics": metrics,
            }

    if best_payload is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    output_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_payload, output_model)
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "feature_manifest": str(feature_manifest.resolve()),
        "checkpoint": str(output_model.resolve()),
        "task": "video-level NORMAL vs ANOMALOUS scoring",
        "event_subcategory_classification": "not implemented by this baseline",
        "training_videos": int(len(train_idx)),
        "validation_videos": int(len(validation_idx)),
        "normal_training_videos": int(len(negative_pool)),
        "anomalous_training_videos": int(len(positive_pool)),
        "missing_or_invalid_feature_files": missing,
        "best_validation_f1": best_f1,
        "best_checkpoint_metrics": best_payload["validation_metrics"],
        "history": history,
        "official_test_split_used_for_training": False,
    }
    output_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train UCF-Crime weakly supervised video anomaly baseline.")
    parser.add_argument("--features-manifest", type=Path, default=project_root / "datasets/manifests/ucf_crime_features.csv")
    parser.add_argument("--output-model", type=Path, default=project_root / "datasets/models/ucf_crime_mil.pt")
    parser.add_argument("--output-summary", type=Path, default=project_root / "datasets/models/ucf_crime_mil_training.json")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-threads", type=int, default=min(4, torch.get_num_threads()))
    args = parser.parse_args()

    try:
        summary = train(
            feature_manifest=args.features_manifest,
            output_model=args.output_model,
            output_summary=args.output_summary,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            margin=args.margin,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            torch_threads=args.torch_threads,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    print("\nCheckpoint created. The official UCF-Crime test split was not used for training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
