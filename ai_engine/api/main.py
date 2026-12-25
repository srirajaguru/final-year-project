
from fastapi import FastAPI, UploadFile, File, HTTPException
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import os

from ai_engine.api.processor import get_anomaly_model_status, process_video

app = FastAPI(
    title="Smart CCTV AI Service",
    description="YOLOv11 and ByteTrack video processing service",
    version="1.0.0"
)

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB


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
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.post("/process-video/")
def upload_and_process_video(file: UploadFile = File(...)):

    extension = Path(file.filename).suffix.lower()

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
            "results": results
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        file.file.close()
