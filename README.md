# Edge AI-Driven Smart CCTV Surveillance and Emergency Alert System

## Current architecture

```text
Video Input
   |
YOLOv11 Detection
   |
ByteTrack Object Tracking
   |
Temporal Analysis -------- Spatial Analysis
          \                 /
            Incident Fusion
                  |
       Select candidate person crops
                  |
       Vision Transformer (ViT)
          768-D feature embeddings
                  |
        Final alert enrichment
                  |
       FastAPI AI Processing Service
                  |
       Django REST API + PostgreSQL
                  |
          React dashboard
```

**Important:** The current ViT integration extracts 768-dimensional embeddings for candidate crops. It does not yet classify falls, violence, or other incidents. Sudden movement is recorded as `POSSIBLE_FALL_CANDIDATE` and requires human review.

The restricted-area polygon in `ai_engine/api/processor.py` is an example normalized zone. Calibrate it for each camera before real-world use.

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

The repository includes the AI processing pipeline, Django ingestion backend, and React dashboard. The next validation milestone is training and evaluating fall-versus-ADL classification using the dataset protocol in `datasets/README.md`. SMTP email OTP, calibrated per-camera zones, and production hardening remain future work.
