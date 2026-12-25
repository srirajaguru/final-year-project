"""Extract cached, frozen ViT features from UCF-Crime videos.

This is an offline data-preparation step. It does not train the model or write alerts
to Django. By default, at most 16 frames are sampled uniformly from each video.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, ViTModel

MODEL_NAME = "google/vit-base-patch16-224-in21k"


def sample_video_frames(video_path: Path, max_frames: int):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if frame_count <= 0:
        capture.release()
        raise RuntimeError(f"Video has no readable frames: {video_path}")

    sample_count = min(max_frames, frame_count)
    indices = np.linspace(0, frame_count - 1, num=sample_count, dtype=np.int64)
    frames = []
    actual_indices = []

    for frame_index in indices.tolist():
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = capture.read()
        if not success or frame is None:
            continue
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        actual_indices.append(int(frame_index))

    capture.release()
    if not frames:
        raise RuntimeError(f"Could not decode sampled frames: {video_path}")

    return frames, actual_indices, frame_count, fps


def encode_frames(frames, processor, model, batch_size: int):
    outputs = []
    for start in range(0, len(frames), batch_size):
        batch = [Image.fromarray(frame) for frame in frames[start:start + batch_size]]
        inputs = processor(images=batch, return_tensors="pt")
        with torch.inference_mode():
            features = model(pixel_values=inputs["pixel_values"]).last_hidden_state[:, 0, :]
        outputs.append(features.cpu().numpy().astype(np.float32))
    return np.concatenate(outputs, axis=0)


def build_feature_cache(
    dataset_root: Path,
    source_manifest: Path,
    feature_root: Path,
    output_manifest: Path,
    max_frames: int = 16,
    batch_size: int = 4,
    torch_threads: int = 4,
    limit: int = 0,
    force: bool = False,
):
    if not source_manifest.is_file():
        raise FileNotFoundError(f"Video manifest not found: {source_manifest}")
    if max_frames < 1 or batch_size < 1:
        raise ValueError("max_frames and batch_size must be at least 1")

    torch.set_num_threads(max(1, torch_threads))
    feature_root.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    with source_manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        video_rows = list(csv.DictReader(handle))
    if limit > 0:
        video_rows = video_rows[:limit]

    print(f"Loading frozen ViT model on CPU: {MODEL_NAME}")
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = ViTModel.from_pretrained(MODEL_NAME)
    model.to("cpu")
    model.eval()

    feature_rows = []
    errors = []
    for number, row in enumerate(video_rows, start=1):
        relative_path = Path(row["video_path"])
        video_path = dataset_root / relative_path
        digest = hashlib.sha1(row["video_path"].encode("utf-8")).hexdigest()[:16]
        feature_path = feature_root / f"{digest}.npz"

        try:
            if feature_path.exists() and not force:
                with np.load(feature_path) as cached:
                    cached_features = cached["features"]
                    valid_length = int(cached["valid_length"])
                    frame_count = int(cached["frame_count"])
                    fps = float(cached["fps"])
                if cached_features.shape == (max_frames, 768):
                    feature_rows.append({
                        "video_path": row["video_path"],
                        "video_name": row["video_name"],
                        "event_class": row["event_class"],
                        "anomaly_label": row["anomaly_label"],
                        "official_split": row["official_split"],
                        "feature_path": str(feature_path.resolve()),
                        "valid_length": valid_length,
                        "frame_count": frame_count,
                        "fps": fps,
                        "temporal_start_frame_1": row.get("temporal_start_frame_1", ""),
                        "temporal_end_frame_1": row.get("temporal_end_frame_1", ""),
                        "temporal_start_frame_2": row.get("temporal_start_frame_2", ""),
                        "temporal_end_frame_2": row.get("temporal_end_frame_2", ""),
                        "annotation_event": row.get("annotation_event", ""),
                    })
                    continue

            frames, frame_indices, frame_count, fps = sample_video_frames(video_path, max_frames)
            encoded = encode_frames(frames, processor, model, batch_size)

            feature_array = np.zeros((max_frames, 768), dtype=np.float32)
            frame_index_array = np.full((max_frames,), -1, dtype=np.int64)
            valid_length = min(len(encoded), max_frames)
            feature_array[:valid_length] = encoded[:valid_length]
            frame_index_array[:valid_length] = np.asarray(frame_indices[:valid_length], dtype=np.int64)

            np.savez_compressed(
                feature_path,
                features=feature_array,
                valid_length=np.int64(valid_length),
                frame_indices=frame_index_array,
                frame_count=np.int64(frame_count),
                fps=np.float32(fps),
            )
            feature_rows.append({
                "video_path": row["video_path"],
                "video_name": row["video_name"],
                "event_class": row["event_class"],
                "anomaly_label": row["anomaly_label"],
                "official_split": row["official_split"],
                "feature_path": str(feature_path.resolve()),
                "valid_length": valid_length,
                "frame_count": frame_count,
                "fps": fps,
                "temporal_start_frame_1": row.get("temporal_start_frame_1", ""),
                "temporal_end_frame_1": row.get("temporal_end_frame_1", ""),
                "temporal_start_frame_2": row.get("temporal_start_frame_2", ""),
                "temporal_end_frame_2": row.get("temporal_end_frame_2", ""),
                "annotation_event": row.get("annotation_event", ""),
            })
            if number == 1 or number % 10 == 0:
                print(f"[{number}/{len(video_rows)}] cached {row['video_name']}")
        except Exception as exc:
            errors.append({"video_path": row.get("video_path", ""), "error": str(exc)})
            print(f"[SKIP] {row.get('video_path')}: {exc}", file=sys.stderr)

    fields = [
        "video_path", "video_name", "event_class", "anomaly_label",
        "official_split", "feature_path", "valid_length", "frame_count", "fps",
        "temporal_start_frame_1", "temporal_end_frame_1",
        "temporal_start_frame_2", "temporal_end_frame_2", "annotation_event",
    ]
    with output_manifest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(feature_rows)

    summary = {
        "source_manifest": str(source_manifest.resolve()),
        "feature_manifest": str(output_manifest.resolve()),
        "feature_root": str(feature_root.resolve()),
        "model": MODEL_NAME,
        "max_frames_per_video": max_frames,
        "feature_dimension": 768,
        "videos_requested": len(video_rows),
        "videos_cached": len(feature_rows),
        "videos_skipped": len(errors),
        "errors": errors,
    }
    output_manifest.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Cache frozen ViT features for UCF-Crime.")
    parser.add_argument("--root", type=Path, default=project_root / "datasets/raw/UCF_Crime")
    parser.add_argument("--manifest", type=Path, default=project_root / "datasets/manifests/ucf_crime_manifest.csv")
    parser.add_argument("--feature-root", type=Path, default=project_root / "datasets/features/ucf_crime")
    parser.add_argument("--output", type=Path, default=project_root / "datasets/manifests/ucf_crime_features.csv")
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--limit", type=int, default=0, help="Optional smoke-test limit; 0 processes all manifest rows.")
    parser.add_argument("--force", action="store_true", help="Recompute existing feature files.")
    args = parser.parse_args()

    try:
        summary = build_feature_cache(
            dataset_root=args.root,
            source_manifest=args.manifest,
            feature_root=args.feature_root,
            output_manifest=args.output,
            max_frames=args.max_frames,
            batch_size=args.batch_size,
            torch_threads=args.torch_threads,
            limit=args.limit,
            force=args.force,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
