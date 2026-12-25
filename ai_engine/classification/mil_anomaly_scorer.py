"""Lightweight multiple-instance-learning head for video-level anomaly scores."""

from __future__ import annotations

import math

import torch
from torch import nn


class MILAnomalyScorer(nn.Module):
    """Scores sampled video segments and pools the strongest segments per video.

    Inputs are frozen ViT CLS features with shape [batch, time, feature_dim].
    The model is deliberately small so it can be trained on a CPU.
    """

    def __init__(self, feature_dim: int = 768, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.segment_scorer = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        valid_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 3:
            raise ValueError("features must have shape [batch, time, feature_dim]")
        if features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Expected feature dimension {self.feature_dim}, got {features.shape[-1]}"
            )

        segment_scores = torch.sigmoid(self.segment_scorer(features).squeeze(-1))
        batch_size, sequence_length = segment_scores.shape

        if valid_lengths is None:
            valid_lengths = torch.full(
                (batch_size,), sequence_length, dtype=torch.long, device=features.device
            )
        else:
            valid_lengths = valid_lengths.to(device=features.device, dtype=torch.long)

        if valid_lengths.shape[0] != batch_size:
            raise ValueError("valid_lengths must contain one length per video")

        video_scores = []
        for index in range(batch_size):
            length = int(valid_lengths[index].item())
            if length < 1 or length > sequence_length:
                raise ValueError("Each valid sequence length must be between 1 and T")
            top_k = max(1, math.ceil(length * 0.1))
            top_values = torch.topk(segment_scores[index, :length], k=top_k).values
            video_scores.append(top_values.mean())

        return segment_scores, torch.stack(video_scores)
