# GMDCSA24 fall-detection dataset

This project uses **GMDCSA24 v1.1.0** as its first labelled fall-versus-normal video benchmark.

## Dataset facts

- 150 MP4 clips across four actor folders.
- 67 fall clips and 83 activities-of-daily-living (ADL) clips.
- Clips were recorded across four actors and three home environments.
- The Zenodo v1.1.0 archive is approximately 984.7 MB.
- Published license: Creative Commons Attribution 4.0 International (CC BY 4.0).
- The archive includes per-actor CSV files describing the ADL and fall clips.

The source repository's v1.1.0 tree contains these clip counts:

| Actor | ADL clips | Fall clips | Total |
|---|---:|---:|---:|
| Actor 1 | 16 | 16 | 32 |
| Actor 2 | 26 | 14 | 40 |
| Actor 3 | 20 | 20 | 40 |
| Actor 4 | 21 | 17 | 38 |
| **Total** | **83** | **67** | **150** |

Individual MP4 files in the published source tree range from approximately 1.1 MB to 13.4 MB, so they fit the current FastAPI 100 MB per-file upload limit.

## Download on Windows

From the repository root in PowerShell:

```powershell
cd D:\Projects\myprojects
powershell -ExecutionPolicy Bypass -File .\tools\download_gmdcsa24.ps1
```

The script:
1. Downloads the Zenodo v1.1.0 archive.
2. Verifies its published MD5 checksum.
3. Extracts it into `datasets/raw/GMDCSA24/`.
4. Checks that it contains 150 MP4 clips and the actor CSV files.

To replace a damaged archive or re-extract the data:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\download_gmdcsa24.ps1 -Force
```

The video data stays in the local `datasets/` folder. It is intentionally excluded from Git and must not be pushed to the project repository.

## Evaluation protocol

Do not randomly split individual clips. Clips from one actor can share appearance, camera, room and recording conditions, which can inflate results if the same actor appears in both training and test sets.

Use **actor-held-out evaluation**:
- Run four folds.
- In each fold, keep one entire actor as the test set.
- Use only the other three actors for training (and split one of those actors out for validation when tuning thresholds).
- Report per-fold and mean precision, recall, F1-score, confusion matrix, and false alerts per video.

This evaluates person-independent generalization more honestly than a random clip split. With only four actors, report the small sample size as a limitation.

## How it fits the current project

The current pipeline already performs YOLOv11 person detection, ByteTrack tracking, temporal movement analysis, spatial restricted-zone analysis, incident fusion and ViT feature extraction.

Important limitations of the current implementation:
- The ViT currently produces a 768-dimensional feature embedding; it is **not a trained fall/ADL classifier**.
- Sudden movement is only a possible-fall signal, not proof of a fall.
- The restricted-area polygon is an example zone and must be calibrated per camera.
- The current pipeline must be extended with a trained fall-versus-ADL decision stage and validated against held-out actors before the project can claim fall detection.

For the first smoke test, upload a few ADL and fall MP4 clips individually using the Video Analysis page. This proves the video-processing path runs, but it does **not** by itself prove classification accuracy. The classifier and batch evaluation stage are separate implementation tasks.

## Secondary CCTV anomaly benchmark

Use the [CUHK Avenue dataset](https://jiaya.me/file/archive/projects/detectabnormal/dataset.html) after the fall benchmark. Its official page lists 16 normal training videos, 21 test videos containing normal and abnormal events, 30,652 frames, and rectangle annotations for abnormal event locations. It is useful for testing unusual movement and scene-level anomaly localization, but it is not a dedicated fall dataset.

## Citations

GMDCSA24: Ekram Alam et al., *GMDCSA24: A Dataset for Human Fall Detection in Videos*, Zenodo, version 1.1.0 (2024), DOI: [10.5281/zenodo.11216408](https://doi.org/10.5281/zenodo.11216408). Cite the dataset and retain its CC BY 4.0 attribution when using or redistributing derived material.

CUHK Avenue: Cewu Lu, Jianping Shi and Jiaya Jia, *Abnormal Event Detection at 150 FPS in MATLAB*, ICCV 2013; [official dataset page](https://jiaya.me/file/archive/projects/detectabnormal/dataset.html).
