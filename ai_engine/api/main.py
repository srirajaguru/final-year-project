from datetime import datetime, timezone
from pathlib import Path
import json
import os
import re
import shutil

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from ai_engine.api.artifacts import resolve_analysis_artifact
from ai_engine.api.jobs import (
    create_job,
    get_job,
    get_job_upload_path,
    new_job_id,
    recover_incomplete_jobs,
    submit_job,
)
from ai_engine.api.processor import get_anomaly_model_status
from ai_engine.analysis.surveillance_rules import DEFAULT_RESTRICTED_ZONE, validate_zone_coordinates

app = FastAPI(
    title="Smart CCTV AI Service",
    description="YOLOv11 and ByteTrack video processing service",
    version="1.2.0"
)

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB
ANALYSIS_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


@app.on_event("startup")
def recover_jobs_after_restart():
    recovered = recover_incomplete_jobs()
    if recovered:
        print(f"Marked {recovered} unfinished video job(s) as interrupted.")


@app.get("/")
def home():
    return {
        "status": "success",
        "service": "Smart CCTV AI Service"
    }


@app.get("/health/")
def health_check():
    return {
        "status": "healthy",
        "service": "AI Engine",
        "models": ["YOLOv11", "ByteTrack", "Vision Transformer"],
        "general_anomaly_model": get_anomaly_model_status(),
        "artifact_storage_enabled": True,
        "background_jobs_enabled": True,
        "background_worker_count": 1,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.post("/process-video/", status_code=202)
def upload_and_process_video(file: UploadFile = File(...), camera_id: int | None = Form(None), zone_coordinates: str | None = Form(None)):
    """Save the upload, enqueue one CPU job, and return without waiting for inference."""
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format.")

    if camera_id is not None and camera_id <= 0:
        raise HTTPException(status_code=400, detail="Invalid camera ID.")
    try:
        parsed_zone = json.loads(zone_coordinates) if zone_coordinates else DEFAULT_RESTRICTED_ZONE
        normalized_zone = validate_zone_coordinates(parsed_zone)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid restricted-zone polygon: {exc}")

    job_id = new_job_id()
    upload_path = get_job_upload_path(job_id, extension)
    total_size = 0

    try:
        with upload_path.open("wb") as destination:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                total_size += len(chunk)
                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds 100 MB limit."
                    )
                destination.write(chunk)

        if total_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded video is empty.")

        create_job(
            job_id, file.filename or upload_path.name,
            camera_id=camera_id, zone_coordinates=normalized_zone,
        )
        submit_job(job_id, upload_path)
        accepted = get_job(job_id) or {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "progress": 0,
        }
        return JSONResponse(status_code=202, content=accepted)
    except HTTPException:
        shutil.rmtree(upload_path.parent, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(upload_path.parent, ignore_errors=True)
        raise HTTPException(
            status_code=500,
            detail=f"Could not queue video analysis: {type(exc).__name__}: {exc}",
        )
    finally:
        file.file.close()


@app.get("/jobs/{job_id}")
def get_video_job(job_id: str):
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Video job not found.")
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video job not found.")
    return job


def _get_existing_artifact(analysis_id: str, filename: str) -> Path:
    if not ANALYSIS_ID_PATTERN.fullmatch(analysis_id):
        raise HTTPException(status_code=404, detail="Analysis artifact not found.")
    try:
        path = resolve_analysis_artifact(analysis_id, filename)
    except ValueError:
        raise HTTPException(status_code=404, detail="Analysis artifact not found.")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Analysis artifact not found.")
    return path


@app.get("/analysis-jobs/{analysis_id}/video")
def get_annotated_video(analysis_id: str):
    path = _get_existing_artifact(analysis_id, "annotated_video.mp4")
    return FileResponse(
        path,
        media_type="video/mp4",
        headers={"Cache-Control": "private, no-store"},
    )


@app.get("/analysis-jobs/{analysis_id}/report")
def get_analysis_report(analysis_id: str):
    path = _get_existing_artifact(analysis_id, "report.json")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(status_code=500, detail="Analysis report could not be read.")
    return JSONResponse(
        content=report,
        headers={"Cache-Control": "private, no-store"},
    )


@app.get("/analysis-jobs/{analysis_id}/evidence/{filename}")
def get_evidence_image(analysis_id: str, filename: str):
    path = _get_existing_artifact(analysis_id, filename)
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, no-store"},
    )
