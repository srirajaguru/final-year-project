from datetime import datetime, timezone
from pathlib import Path
import json
import os
import re
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from ai_engine.api.artifacts import get_analysis_output_root, resolve_analysis_artifact
from ai_engine.api.processor import get_anomaly_model_status, process_video

app = FastAPI(
    title="Smart CCTV AI Service",
    description="YOLOv11 and ByteTrack video processing service",
    version="1.1.0"
)

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB
ANALYSIS_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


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
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.post("/process-video/")
def upload_and_process_video(file: UploadFile = File(...)):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temp_file:
            temp_path = temp_file.name
            total_size = 0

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
                temp_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded video is empty."
            )

        results = process_video(temp_path)
        return {
            "status": "success",
            "message": "Video processing completed.",
            "filename": file.filename,
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "artifacts": results.get("artifacts", {}),
            "results": results,
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        file.file.close()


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
