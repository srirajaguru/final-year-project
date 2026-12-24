# Smart CCTV React dashboard

This React + Vite frontend connects to the existing Django REST API and FastAPI video-processing service.

## Requirements

- Node.js 18 or newer
- Project Python virtual environment and dependencies
- PostgreSQL running
- Django running at 127.0.0.1:8001
- FastAPI running at 127.0.0.1:8000

## Install and run

Open PowerShell:

1. Navigate to the frontend directory:

   cd D:\Projects\myprojects\frontend

2. Install frontend dependencies:

   npm install

3. Start Vite:

   npm run dev

4. Open http://127.0.0.1:5173

## Sign in

Use a Django account created with the Django createsuperuser command.

The dashboard currently uses Django REST Framework Basic Authentication for local development. The credential is held in sessionStorage for the current browser tab and is cleared when you sign out.

## API routing

Vite proxies requests automatically:

- /api/* to Django at http://127.0.0.1:8001
- /process-video/ to FastAPI at http://127.0.0.1:8000

No frontend API secret or .env file is required for local development.

## Current capabilities

- Overview metrics for cameras, incidents and alerts
- Camera metadata registration
- Incident list and search
- Alert review status updates
- CCTV video upload to FastAPI
- Display of video-processing metrics and Django synchronization results

## Important scope and security notes

- Camera registration stores metadata only. Live RTSP and webcam streaming are not implemented in this frontend.
- Video processing is synchronous; results display after FastAPI completes the request.
- ViT embeddings are not incident classifications. Generated records remain candidates requiring human review.
- Basic Authentication is suitable only for trusted local development. Do not deploy over plain HTTP or expose the Vite development server publicly. Production should use secure authentication over HTTPS with role-based access control.
- The FastAPI video upload endpoint currently has no user authentication. Keep it bound to localhost during development.