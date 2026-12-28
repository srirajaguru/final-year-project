# Edge AI-Driven Smart CCTV Surveillance and Emergency Alert System

## Project focus: general CCTV anomaly and emergency-event monitoring

This project is a **general-purpose Edge AI CCTV surveillance and emergency-alert system**, not a fall-detection-only application. It aims to identify unusual or potentially dangerous activity, support restricted-zone monitoring, detect abnormal movement/scene patterns, and deliver reviewable alerts. Fall-like movement is one possible signal among many, not the project's only objective.

The intended event coverage is developed in stages:
- General anomaly versus normal activity.
- Movement and behaviour patterns such as sudden movement, running-like motion and loitering.
- Camera-specific restricted-zone entry/exit.
- Human interaction and crowd anomalies, including possible aggressive activity.
- Selected vehicle/activity anomalies where the detector and dataset support them.
- Specific emergency classes (for example fire/smoke or road incidents) only after a suitable detector/classifier and labelled evaluation data are added.

An AI alert is a **candidate requiring human review**, not an automatic confirmation of a crime or emergency.

## Target architecture

```text
CCTV / Webcam / Video Input
        |
YOLOv11 Person + Relevant Object Detection
        |
ByteTrack Object Tracking
        |
Temporal Analysis -------- Spatial Analysis
        |                       |
        +---- Incident Fusion -+
                    |
       Select candidate crops / scene features
                    |
       Vision Transformer (ViT) embeddings
                    |
       Trained anomaly / event-scoring head
                    |
       Confidence + temporal confirmation
                    |
       FastAPI AI Processing Service
                    |
       Django REST API + PostgreSQL
                    |
       React Dashboard + Human-reviewed Alert
```

**Current implementation status:** the prototype implements YOLOv11 detection, ByteTrack, basic person-track movement analysis, one example restricted-zone polygon, temporal/spatial incident fusion, selective person-crop ViT feature extraction, and Django alert ingestion. The ViT currently extracts 768-dimensional embeddings only; it is not an event classifier. The current rules do not yet recognize every UCF-Crime event class. A CPU-friendly UCF-Crime ViT+MIL video-level anomaly scorer is now wired into FastAPI and the React processing report. It becomes active only after a locally trained checkpoint is created; wider object/activity handling, per-camera zone calibration, and held-out dataset evaluation are still required before claiming broad incident recognition.

The primary benchmark is **UCF-Crime** for general anomaly detection and event recognition. ShanghaiTech Campus and CUHK Avenue provide complementary multi-scene and spatial-localization evaluation. See `datasets/README.md` for dataset choices, local organization and manifest preparation.

## Optional fall-specific evaluation

A fall-specific dataset is an optional supplementary benchmark only. GMDCSA24 may be used later to evaluate the possible-fall movement signal, but it does not define the overall project scope. See `datasets/GMDCSA24_OPTIONAL.md`.

## Repository layout

- `ai_engine/`: detection, tracking, analysis, ViT feature extraction, FastAPI service.
- `ai_engine/api/jobs.py`: file-backed single-worker video job queue and persisted progress state.
- `ai_engine/analysis/surveillance_rules.py`: normalized camera-zone validation, loitering dwell and crowd-density confirmation rules.
- `backend/`: Django project and surveillance API.
- `frontend/`: React dashboard.
- `datasets/README.md`: general surveillance dataset selection and evaluation protocol.
- `tools/build_ucf_crime_manifest.py`: local UCF-Crime manifest builder.
- `tools/extract_ucf_crime_features.py`: CPU frozen-ViT feature-cache builder.
- `tools/train_ucf_crime_mil.py`: weakly supervised normal-vs-anomalous MIL baseline trainer.
- `tools/evaluate_ucf_crime_mil.py`: official UCF-Crime test-split evaluator.
- `ai_engine/classification/anomaly_runtime.py`: lazily loads the trained video-level MIL checkpoint for FastAPI inference.
- `tests/`: fusion, anomaly-runtime and dataset-manifest tests.
- `requirements.txt`: Python dependencies.
- `.env.example`: environment variable template. Never commit your actual `.env`.

## Before switching branches on an existing local checkout

The repository previously tracked `backend/db.sqlite3`. The integration branch removes that database from the repository snapshot so local database contents are not included in future commits. Before switching to this branch, back up any local SQLite file you need:

```powershell
if (Test-Path .\backend\db.sqlite3) {
    Copy-Item .\backend\db.sqlite3 ..\smart-cctv-db.sqlite3.backup
}
```

The development configuration uses PostgreSQL by default. Keep the backup outside the Git repository.

## Windows development setup

Open PowerShell in the project root.

### 1. Activate the virtual environment

```powershell
cd D:\Projects\myprojects
.\venv\Scripts\Activate.ps1
```

Create it if needed:

```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install CPU PyTorch and dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 3. Configure environment variables

```powershell
Copy-Item .env.example .env
notepad .env
```

Generate a Django secret:

```powershell
python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
```

Generate the AI-to-Django token:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Place these values in the matching fields in `.env`. Set your own PostgreSQL password in `DB_PASSWORD`. The same `DJANGO_AI_API_TOKEN` is used by both services. Both read the project-root `.env` automatically.

Do not paste passwords or tokens into chat or commit them to Git.

### 4. Start Django on port 8000 (main application API)

PowerShell window 1:

```powershell
cd D:\Projects\myprojects
.\venv\Scripts\Activate.ps1
cd backend
python manage.py check
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

Django health endpoint: `http://127.0.0.1:8000/api/health/`.

### 5. Start FastAPI/Uvicorn on port 8001 (internal AI service and direct testing)

PowerShell window 2:

```powershell
cd D:\Projects\myprojects
.\venv\Scripts\Activate.ps1
uvicorn ai_engine.api.main:app --host 127.0.0.1 --port 8001
```

FastAPI health endpoint: `http://127.0.0.1:8001/health/`. Direct testing / Swagger: `http://127.0.0.1:8001/docs`.

### 6. Start the React development server

PowerShell window 3:

```powershell
cd D:\Projects\myprojects\frontend
npm run dev
```

Open `http://127.0.0.1:5173`. Vite forwards **all browser API traffic only to Django on port 8000**. React video uploads use `POST /api/ai/process-video/`; Django authenticates the user and forwards the file to FastAPI using `AI_ENGINE_BASE_URL=http://127.0.0.1:8001`. React never calls Uvicorn directly.

Django also proxies the generated video, report and evidence URLs back to React using time-limited signed links. The FastAPI Swagger UI on port 8001 remains available for isolated AI testing.

FastAPI sends AI alerts back to Django using `DJANGO_AI_INGEST_URL=http://127.0.0.1:8000/api/ai/ingest/`. Make sure the existing project-root `.env` uses port 8000 for this callback and port 8001 for `AI_ENGINE_BASE_URL`.

FastAPI loads `datasets/models/ucf_crime_mil.pt` automatically when that checkpoint exists, samples up to 16 full-frame ViT embeddings, scores the video as NORMAL vs ANOMALOUS, and sends an above-threshold `GENERAL_ANOMALY` candidate to Django. To use a checkpoint elsewhere, set `UCF_CRIME_MIL_CHECKPOINT` before starting FastAPI. The model remains inactive when no trained checkpoint exists.

### 7. Review annotated video and incident evidence

After a job reaches `completed`, its `GET /jobs/{job_id}` response includes the final `result.artifacts` object:
- `annotated_video_url`: annotated MP4 with YOLO detections, ByteTrack IDs, movement labels, timestamps and the current example restricted-zone polygon.
- `evidence_images`: event frames associated with generated incident candidates.
- `report_url`: stored JSON copy of the processing report.

The FastAPI service exposes:
- `GET /analysis-jobs/{analysis_id}/video`
- `GET /analysis-jobs/{analysis_id}/evidence/{filename}`
- `GET /analysis-jobs/{analysis_id}/report`

Generated files are stored locally under `media/analysis/` by default. Set `ANALYSIS_OUTPUT_DIR` to use another local directory. The `media/` directory is ignored by Git. These artifact routes are intended for local development; production deployment must add user authorization, retention limits and protected media storage.

The annotated video shows the current detector and rule-based outputs. It does not prove a particular crime occurred, and the general anomaly model remains inactive until a trained checkpoint exists.

### 7.1 Background video analysis jobs

Video upload is asynchronous. React sends the upload to Django, Django forwards it to FastAPI, and FastAPI saves it before returning an HTTP `202 Accepted` response with a `job_id`. A single in-process worker performs CPU inference so two videos are not processed concurrently against the shared YOLO model.

- `POST /process-video/`: accepts and queues an upload; returns the job ID immediately after the file is staged.
- `GET /jobs/{job_id}`: returns `queued`, `processing`, `completed` or `failed`, the current stage, percentage, frame counts, and final result when complete.
- `GET /api/ai/jobs/{job_id}/`: authenticated Django proxy used by React to poll job status.
- The React Video Analysis page polls the Django endpoint and shows frame-based progress. It stores the active job ID in the current browser session so the page can resume monitoring after navigation or refresh.
- Job metadata and staged uploads are stored under `media/analysis_jobs/`; generated video/evidence artifacts remain under `media/analysis/`.
- On an AI service restart, jobs that were queued or processing are marked failed/interrupted. Submit those videos again.
- Run one Uvicorn worker for this local implementation. The job queue is intentionally single-worker and file-backed; it is designed for the current single-machine CPU prototype, not multi-instance production deployment.

### 7.2 Camera zones and lightweight behavior rules

Each camera stores a restricted-zone polygon as normalized JSON points in `Camera.restricted_zone`. Coordinates use the range 0..1 with the image origin at the top-left. Select a camera on the Video Analysis page to apply that saved polygon to the uploaded video and associate its resulting alerts with that camera. The default polygon is only an example; calibrate the coordinates against each camera image.

The processor also adds two conservative temporal rules:
- **Loitering candidate:** a tracked person remains below the stationary-speed threshold for `LOITERING_DWELL_SECONDS` continuously (default 20 seconds).
- **Crowd-density candidate:** at least `CROWD_MIN_PERSONS` tracked people remain present for `CROWD_CONFIRMATION_SECONDS` (defaults 6 people for 5 seconds).

These are explainable rule-based candidates, not semantic recognition of suspicious intent, violence, or a crime. They require human review. Thresholds can be adjusted in the project-root `.env`. Crowd events store a full-frame evidence image; loitering events use a matched person frame where available.

### 8. Run fusion tests

From the project root:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Django stores each alert's validated relative evidence path on the associated incident. The authenticated `GET /api/incidents/` response exposes a short-lived signed `evidence_image_url` for the React Alerts page; the browser retrieves the image through Django, not directly from FastAPI. Alerts created before this evidence field was added remain without an image; reprocess the source video to generate new alert records with evidence attached.

## Django API endpoints

- `GET /api/health/`: health check.
- `/api/cameras/`: camera CRUD (authenticated).
- `/api/incidents/`: incident CRUD (authenticated).
- `/api/alerts/`: alert CRUD (authenticated).
- `POST /api/ai/ingest/`: AI ingestion protected by a shared bearer token.
- `POST /api/ai/process-video/`: authenticated upload endpoint; returns a queued job ID after forwarding the file to FastAPI.
- `GET /api/ai/jobs/{job_id}/`: authenticated job-status endpoint for the React polling monitor.
- `/api/ai/analysis-jobs/{id}/...`: signed, time-limited Django proxy routes for annotated video, reports and evidence.

Dashboard-facing endpoints require Django authentication. React login/OTP is not implemented yet.

## Security notes

- Django secrets and database credentials are read from `.env`.
- Rotate any secret key or database password previously committed to a public repository.
- Keep `.env`, database backups, videos, and private camera stream URLs out of Git.
- Do not expose the development FastAPI server publicly.
- Before deployment, add production user authentication, HTTPS, rate limits, camera-specific access controls, and authentication for video-processing uploads.
- Use HTTPS and a secret manager for production service-to-service credentials.

## Current development scope

The repository includes the AI processing pipeline, Django ingestion backend, React dashboard, UCF-Crime feature extraction/training/evaluation scripts, a live FastAPI inference adapter for the trained video-level MIL anomaly scorer, camera-specific restricted zones, and basic loitering/crowd-density candidates. Zones must be calibrated for each camera view, and behavior thresholds require evaluation on representative footage before operational use. Live-camera integration, broader object/activity signals, model-based event classification, notification delivery, SMTP email OTP, and production hardening remain staged future work.
