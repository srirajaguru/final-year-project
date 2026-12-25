# Fall-detection dataset: GMDCSA-24 v2.1

**Project scope: fall detection only.** We are not building violence detection, intrusion detection, general anomaly detection, or unrelated activity-recognition features.

Use **ADL (activities of daily living) only as the negative / non-fall class**. These examples are essential: a fall detector must learn not to alert for ordinary actions such as sleeping, bending to pick something up, or push-ups.

## Recommended dataset

- **Name:** GMDCSA-24
- **Version:** v2.1
- **Zenodo record:** https://zenodo.org/records/13354453
- **DOI:** https://doi.org/10.5281/zenodo.13354453
- **Archive:** approximately 1.1 GB
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Videos:** 160 MP4 clips across four subjects and three home environments
- **CSV metadata:** per-clip class descriptions and start/end time ranges for activities, including falling

The dataset was recorded using a fixed, low-resolution webcam in indoor home environments. It is a useful first benchmark for a fixed-camera indoor fall detector, but it is not a substitute for testing on the actual CCTV cameras and scenes where the finished system will run.

## Important class-count discrepancy

The v2.1 GitHub release folder tree contains 160 clips. Counting the actual class folders gives:

| Subject | ADL folder | Fall folder | Total |
|---|---:|---:|---:|
| Subject 1 | 16 | 16 | 32 |
| Subject 2 | 23 | 25 | 48 |
| Subject 3 | 22 | 21 | 43 |
| Subject 4 | 20 | 17 | 37 |
| **Total by folder names** | **81** | **79** | **160** |

The GMDCSA-24 paper abstract reports 81 falls and 79 ADL clips, which is the reverse of the v2.1 repository folder totals. Do not silently assume these counts are interchangeable. The downloader reports the actual extracted folder counts; before training, use the CSV descriptions and inspect the labels for consistency. Keep the final audited manifest with the experiment results.

## Download on Windows

From the repository root in PowerShell:

```powershell
cd D:\Projects\myprojects
powershell -ExecutionPolicy Bypass -File .\tools\download_gmdcsa24.ps1
```

The script:
1. Downloads the v2.1 Zenodo archive.
2. Verifies the MD5 checksum published by Zenodo.
3. Extracts into `datasets/raw/GMDCSA24-v2.1/`.
4. Checks for 160 MP4 files and the eight subject-level CSV files.
5. Reports the number of videos in the `Fall` and `ADL` directories.

To replace a damaged archive or re-extract it:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\download_gmdcsa24.ps1 -Force
```

All downloaded data remains local under `datasets/`, which is ignored by Git. Do not commit raw videos or private footage to the repository.

## Fall-only model target

The only target classification is:

- `FALL`: a fall event.
- `NON_FALL`: an ADL action, including difficult fall-like normal actions.

The CSV time ranges should be used to identify the fall portion of a clip. For each video, preserve both the clip-level label and the event start/end time. Do not treat every frame of a fall-labelled clip as a fall frame: the beginning of the clip can show a normal action before the fall occurs.

## Planned fall-detection pipeline

1. **YOLOv11:** detect the person.
2. **ByteTrack:** maintain a consistent person track.
3. **Fall-specific temporal and posture features:** measure rapid vertical descent, change in bounding-box height/width, body orientation or pose where available, and whether the person remains on the ground.
4. **ViT:** extract visual features from selected frames/crops. The existing ViT service currently produces a 768-dimensional embedding; it is not itself a fall classifier.
5. **Fall-vs-non-fall classifier:** train and validate a lightweight classifier using the labelled dataset and the temporal features.
6. **Temporal decision logic:** require consistent evidence across adjacent frames to reduce one-frame false alarms.
7. **Django + React:** store and display a fall candidate alert for human review.

The current prototype still contains a restricted-area-entry spatial rule and uses sudden movement as a possible-fall signal. Those are not sufficient to claim fall detection. The restricted-area rule is outside this project's target and should be removed or replaced by fall-specific posture/spatial features in the fall-focused implementation.

## Evaluation protocol

Use **subject-held-out evaluation**, not a random clip split:

- Four folds; each fold holds out one entire subject for testing.
- Use the other three subjects for training and carefully selected validation.
- Do not tune thresholds using the held-out subject.
- Report the confusion matrix, precision, recall/sensitivity, F1-score, specificity, and false alerts per video or per hour.
- Prioritize fall recall, but do not ignore false positives on difficult ADL clips.
- Record inference speed (FPS), processing latency, and CPU memory use on the target laptop.
- Report per-subject results as well as the average. With only four subjects, describe the dataset's limited subject diversity as a limitation.

After benchmark testing, run a separate test using the actual webcam/IP CCTV camera and scenes. A good score on GMDCSA-24 alone does not prove reliable CCTV performance.

## Dataset and paper citations

Alam, E., Sufian, A., Dutta, P., Leo, M., & Hameed, I. A. (2024). *GMDCSA-24: A dataset for human fall detection in videos*. Data in Brief, 57, 110892. https://doi.org/10.1016/j.dib.2024.110892

Dataset release: Ekram Alam (2024), *GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos*, v2.1, Zenodo. https://doi.org/10.5281/zenodo.13354453

Retain the dataset's CC BY 4.0 attribution when using or redistributing derived material.
