# Edge AI-Driven Smart CCTV Surveillance and Emergency Alert System

## Project focus: fall detection

The project's only incident-detection objective is **human fall detection from fixed-camera video**. Activities of Daily Living (ADL) are used as the non-fall class so that ordinary actions are not incorrectly reported as falls. Violence, intrusion, restricted-area monitoring, and general anomaly detection are outside the project scope.

## Target architecture

```text
CCTV / Webcam Video
        |
YOLOv11 Person Detection
        |
ByteTrack Person Tracking
        |
Fall-specific Temporal + Posture Features
        |
Selected Frame / Person Crops
        |
Vision Transformer (ViT) Feature Embeddings
        |
Trained FALL vs NON_FALL Classifier
        |
Temporal Confirmation / False-Alarm Reduction
        |
FastAPI AI Service
        |
Django REST API + PostgreSQL
        |
React Dashboard + Human-reviewed Alert
```

**Current implementation status:** the existing prototype detects people, tracks them, identifies sudden movement, applies a sample restricted-area rule, fuses candidate signals, and extracts 768-dimensional ViT embeddings. It does **not** yet contain a trained fall-vs-non-fall classifier. A sudden movement or ViT embedding is not proof of a fall. The restricted-area rule is legacy prototype logic and is outside the fall-only project scope; it must be replaced with fall-specific posture/spatial features before final validation.

The recommended benchmark is GMDCSA-24 v2.1. See `datasets/README.md` for the verified downloader, CSV time annotations, class-count discrepancy, and subject-held-out evaluation plan.

## Repository layout

- `ai_engine/`: detection, tracking, analysis, ViT feature extraction, FastAPI service.
- `backend/`: Django project and surveillance API.
- `tests/`: fusion tests.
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

### 4. Start Django on port 8001

PowerShell window 1:

```powershell
cd D:\Projects\myprojects
.\venv\Scripts\Activate.ps1
cd backend
python manage.py check
python manage.py migrate
python manage.py runserver 127.0.0.1:8001
```

Health endpoint: `http://127.0.0.1:8001/api/health/`.

### 5. Start FastAPI on port 8000

PowerShell window 2:

```powershell
cd D:\Projects\myprojects
.\venv\Scripts\Activate.ps1
uvicorn ai_engine.api.main:app --host 127.0.0.1 --port 8000
```

Health endpoint: `http://127.0.0.1:8000/health/`. API docs: `http://127.0.0.1:8000/docs`.

Upload a test video using `POST /process-video/` in Swagger. FastAPI sends final, ViT-enriched incident candidates to Django on port 8001.

### 6. Run fusion tests

From the project root:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

## Django API endpoints

- `GET /api/health/`: health check.
- `/api/cameras/`: camera CRUD (authenticated).
- `/api/incidents/`: incident CRUD (authenticated).
- `/api/alerts/`: alert CRUD (authenticated).
- `POST /api/ai/ingest/`: AI ingestion protected by a shared bearer token.

Dashboard-facing endpoints require Django authentication. React login/OTP is not implemented yet.

## Security notes

- Django secrets and database credentials are read from `.env`.
- Rotate any secret key or database password previously committed to a public repository.
- Keep `.env`, database backups, videos, and private camera stream URLs out of Git.
- Do not expose the development FastAPI server publicly.
- Before deployment, add production user authentication, HTTPS, rate limits, camera-specific access controls, and authentication for video-processing uploads.
- Use HTTPS and a secret manager for production service-to-service credentials.

## Current development scope

The repository includes the AI processing pipeline, Django ingestion backend, and React dashboard. The next milestone is a fall-only classifier trained and evaluated using GMDCSA-24 v2.1 and subject-held-out testing. Live-camera validation, fall-alert notification delivery, SMTP email OTP, and production hardening remain future work. Do not add unrelated incident categories.
