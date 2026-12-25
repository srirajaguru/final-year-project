"""Lazy CPU runtime for the trained video-level UCF-Crime anomaly scorer."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "UCF-Crime ViT + MIL video anomaly scorer"


class VideoAnomalyRuntime:
    """Load a local trained checkpoint only when it exists and is first needed."""

    def __init__(self, checkpoint_path: str | Path | None = None):
        configured_path = (
            checkpoint_path
            or os.getenv("UCF_CRIME_MIL_CHECKPOINT")
            or PROJECT_ROOT / "datasets" / "models" / "ucf_crime_mil.pt"
        )
        self.checkpoint_path = Path(configured_path).expanduser()
        self._model = None
        self._torch = None
        self._threshold = None
        self._load_error = None

    def get_status(self) -> dict:
        available = self.checkpoint_path.is_file()
        if not available:
            return {
                "available": False,
                "loaded": False,
                "status": "checkpoint_missing",
                "model": MODEL_NAME,
                "checkpoint_path": str(self.checkpoint_path),
                "message": "Train the UCF-Crime MIL model to enable learned anomaly scoring.",
            }
        if self._load_error:
            return {
                "available": True,
                "loaded": False,
                "status": "load_error",
                "model": MODEL_NAME,
                "checkpoint_path": str(self.checkpoint_path),
                "message": self._load_error,
            }
        return {
            "available": True,
            "loaded": self._model is not None,
            "status": "loaded" if self._model is not None else "checkpoint_ready",
            "model": MODEL_NAME,
            "checkpoint_path": str(self.checkpoint_path),
            "threshold": self._threshold,
        }

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Anomaly model checkpoint not found: {self.checkpoint_path}"
            )

        try:
            import torch
            from ai_engine.classification.mil_anomaly_scorer import MILAnomalyScorer

            try:
                checkpoint = torch.load(
                    self.checkpoint_path,
                    map_location="cpu",
                    weights_only=False,
                )
            except TypeError:
                checkpoint = torch.load(self.checkpoint_path, map_location="cpu")

            if checkpoint.get("task") != "video_level_normal_vs_anomalous":
                raise ValueError("Checkpoint task is not video-level NORMAL vs ANOMALOUS scoring.")
            if checkpoint.get("feature_model") != "google/vit-base-patch16-224-in21k":
                raise ValueError("Checkpoint ViT feature model does not match the live feature extractor.")

            feature_dim = int(checkpoint.get("feature_dim", 768))
            if feature_dim != 768:
                raise ValueError(f"Expected a 768-dimensional ViT checkpoint, got {feature_dim}.")

            model = MILAnomalyScorer(
                feature_dim=feature_dim,
                hidden_dim=int(checkpoint.get("hidden_dim", 256)),
                dropout=float(checkpoint.get("dropout", 0.2)),
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to("cpu")
            model.eval()

            self._torch = torch
            self._model = model
            self._threshold = float(checkpoint.get("threshold", 0.5))
            self._load_error = None
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            raise

    def score(self, frame_embeddings: np.ndarray) -> dict:
        embeddings = np.asarray(frame_embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[1] != 768:
            raise ValueError("Expected frame embeddings with shape [frames, 768].")
        if embeddings.shape[0] < 1:
            raise ValueError("At least one sampled frame embedding is required.")
        if not np.isfinite(embeddings).all():
            raise ValueError("Frame embeddings contain NaN or infinite values.")

        self._ensure_loaded()
        torch = self._torch
        features = torch.from_numpy(embeddings).unsqueeze(0)
        valid_lengths = torch.tensor([embeddings.shape[0]], dtype=torch.long)

        with torch.inference_mode():
            segment_scores, video_scores = self._model(features, valid_lengths)

        scores = segment_scores[0].cpu().numpy().astype(float).tolist()
        video_score = float(video_scores[0].cpu())
        best_segment_index = int(np.argmax(scores))
        threshold = float(self._threshold)

        return {
            "available": True,
            "loaded": True,
            "status": "scored",
            "model": MODEL_NAME,
            "task": "video_level_normal_vs_anomalous",
            "video_score": round(video_score, 6),
            "threshold": round(threshold, 6),
            "is_anomalous": bool(video_score >= threshold),
            "sampled_frame_count": int(embeddings.shape[0]),
            "segment_scores": [round(value, 6) for value in scores],
            "best_segment_index": best_segment_index,
        }
