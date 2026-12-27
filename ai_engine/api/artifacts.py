"""Safe local storage helpers for generated video-analysis artifacts."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ANALYSIS_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_EVIDENCE_NAME_PATTERN = re.compile(r"^event_[0-9]{3}\.jpg$")


def get_analysis_output_root() -> Path:
    configured = os.getenv("ANALYSIS_OUTPUT_DIR")
    root = Path(configured).expanduser() if configured else PROJECT_ROOT / "media" / "analysis"
    return root.resolve()


def create_analysis_directory() -> tuple[str, Path]:
    root = get_analysis_output_root()
    root.mkdir(parents=True, exist_ok=True)
    analysis_id = uuid.uuid4().hex
    directory = root / analysis_id
    directory.mkdir(parents=False, exist_ok=False)
    return analysis_id, directory


def resolve_analysis_artifact(
    analysis_id: str,
    filename: str,
    root: Path | None = None,
) -> Path:
    """Resolve a known artifact filename under its generated analysis directory."""
    if not _ANALYSIS_ID_PATTERN.fullmatch(str(analysis_id)):
        raise ValueError("Invalid analysis ID.")

    if filename in {"annotated_video.mp4", "report.json"}:
        relative_path = Path(filename)
    elif _EVIDENCE_NAME_PATTERN.fullmatch(str(filename)):
        # Evidence JPEGs are stored in an evidence/ child directory.
        relative_path = Path("evidence") / filename
    else:
        raise ValueError("Invalid artifact filename.")

    base = (root or get_analysis_output_root()).resolve()
    analysis_directory = (base / analysis_id).resolve()
    try:
        analysis_directory.relative_to(base)
    except ValueError as exc:
        raise ValueError("Invalid analysis directory.") from exc

    artifact_path = (analysis_directory / relative_path).resolve()
    try:
        artifact_path.relative_to(analysis_directory)
    except ValueError as exc:
        raise ValueError("Invalid artifact path.") from exc

    return artifact_path
