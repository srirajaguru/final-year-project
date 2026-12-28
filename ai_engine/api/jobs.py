"""Single-worker, file-backed background jobs for CPU-friendly video processing."""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
JOB_ROOT = PROJECT_ROOT / "media" / "analysis_jobs"
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
LOGGER = logging.getLogger(__name__)

# Keep model inference serial on CPU and avoid concurrent access to the shared YOLO model.
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cctv-video")
_LOCK = threading.RLock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _job_directory(job_id: str) -> Path:
    if not JOB_ID_PATTERN.fullmatch(str(job_id)):
        raise ValueError("Invalid job ID.")
    return JOB_ROOT / job_id


def get_job_upload_path(job_id: str, extension: str) -> Path:
    """Return a safe upload path under the job's private staging directory."""
    if extension.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise ValueError("Unsupported video extension.")
    directory = _job_directory(job_id)
    directory.mkdir(parents=True, exist_ok=False)
    return directory / f"input{extension.lower()}"


def _write_job_locked(job: dict) -> None:
    directory = _job_directory(job["job_id"])
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "job.json"
    temporary = directory / "job.json.tmp"
    temporary.write_text(json.dumps(job, indent=2), encoding="utf-8")
    temporary.replace(target)


def create_job(job_id: str, filename: str, camera_id: int | None = None, zone_coordinates=None) -> dict:
    with _LOCK:
        _job_directory(job_id).mkdir(parents=True, exist_ok=True)
        job = {
            "job_id": job_id,
            "filename": Path(filename or "uploaded-video").name,
            "camera_id": camera_id,
            "zone_coordinates": zone_coordinates,
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "frames_processed": 0,
            "total_frames": None,
            "message": "Video uploaded. Waiting for the AI worker.",
            "error": None,
            "created_at": _now(),
            "updated_at": _now(),
            "result": None,
        }
        _write_job_locked(job)
        return job


def get_job(job_id: str) -> dict | None:
    try:
        path = _job_directory(job_id) / "job.json"
    except ValueError:
        return None
    with _LOCK:
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None


def update_job(job_id: str, **changes) -> dict | None:
    try:
        _job_directory(job_id)
    except ValueError:
        return None
    with _LOCK:
        job = get_job(job_id)
        if job is None:
            return None
        job.update(changes)
        job["updated_at"] = _now()
        _write_job_locked(job)
        return job


def _run_video_job(job_id: str, video_path: Path) -> None:
    try:
        update_job(
            job_id,
            status="processing",
            stage="initializing",
            progress=2,
            message="AI worker started. Initializing video analysis.",
        )

        # Import lazily so job metadata utilities remain lightweight for tests/tools.
        from ai_engine.api.processor import process_video

        def report_progress(values: dict) -> None:
            update_job(job_id, **values)

        job = get_job(job_id) or {}
        result = process_video(
            video_path,
            progress_callback=report_progress,
            camera_id=job.get("camera_id"),
            zone_coordinates=job.get("zone_coordinates"),
        )
        update_job(
            job_id,
            status="completed",
            stage="completed",
            progress=100,
            message="Video analysis completed successfully.",
            result=result,
            error=None,
        )
    except Exception as exc:
        LOGGER.exception("Video analysis job %s failed", job_id)
        update_job(
            job_id,
            status="failed",
            stage="failed",
            message="Video processing failed. Check the FastAPI terminal for details.",
            error=f"{type(exc).__name__}: {exc}",
            result=None,
        )
    finally:
        try:
            video_path.unlink(missing_ok=True)
        except OSError:
            LOGGER.warning("Could not remove staged upload for job %s", job_id)


def submit_job(job_id: str, video_path: Path) -> None:
    if get_job(job_id) is None:
        raise ValueError("Job record does not exist.")
    _EXECUTOR.submit(_run_video_job, job_id, Path(video_path))


def recover_incomplete_jobs() -> int:
    """Mark queued/running jobs as interrupted after an AI service restart."""
    recovered = 0
    if not JOB_ROOT.is_dir():
        return recovered
    with _LOCK:
        for path in JOB_ROOT.glob("*/job.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if job.get("status") not in {"queued", "processing"}:
                continue
            job.update({
                "status": "failed",
                "stage": "interrupted",
                "message": "The AI service restarted before this job finished. Please submit the video again.",
                "error": "AI service restarted while the job was active.",
                "updated_at": _now(),
                "result": None,
            })
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(job, indent=2), encoding="utf-8")
            temporary.replace(path)
            recovered += 1
    return recovered


def new_job_id() -> str:
    return uuid.uuid4().hex
