# Surveillance anomaly datasets and evaluation plan

This project is **not a fall-detection-only system**. Its goal is an Edge AI-driven CCTV surveillance and emergency-alert platform that detects unusual or potentially dangerous activity, tracks people and relevant objects, applies camera-specific spatial rules, fuses temporal/spatial evidence, and presents reviewable alerts.

## Dataset strategy

### Primary: UCF-Crime

Official source: https://www.crcv.ucf.edu/projects/real-world/

- 1,900 long, untrimmed surveillance videos and approximately 128 hours.
- 13 anomaly categories plus normal activities.
- Categories: Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, RoadAccidents, Robbery, Shooting, Shoplifting, Stealing and Vandalism.
- The official benchmark provides video-level anomaly training/test splits and temporal frame annotations for test videos.
- Training labels are weak/video-level labels. The temporal test annotations give event start/end frames for evaluation.

This is the best broad benchmark for the project's general anomaly and emergency-alert objective. The official page links the original video archives and the experiment split/annotation files. The complete archive is very large (third-party mirrors report around 100 GB), so check free disk space before downloading everything. Prefer the official UCF/CRCV page and its linked Dropbox folder; do not substitute a re-labelled mirror without checking its provenance.

Official files needed for the anomaly-detection protocol include:
- `Anomaly-Videos-Part-1.zip` through `Anomaly-Videos-Part-4.zip`.
- `Training-Normal-Videos-Part-1.zip` and `Training-Normal-Videos-Part-2.zip`.
- `Testing_Normal_Videos.zip`.
- `UCF_Crimes-Train-Test-Split.zip` and `Temporal_Anomaly_Annotation_for_Testing_Videos.txt`.

Official links:
- [UCF/CRCV project and download page](https://www.crcv.ucf.edu/projects/real-world/).
- [Official linked Dropbox archive folder](https://www.dropbox.com/sh/75v5ehq4cdg5g5g/AABvnJSwZI7zXb8_myBA0CLHa?dl=0).

Download the videos and split/annotation files into the local structure below. The manifest tool does not download the large archive; it validates and indexes the extracted data.

### Secondary: ShanghaiTech Campus

Official project page: https://svip-lab.github.io/dataset/campus_dataset.html

- 13 campus scenes with different camera angles and lighting.
- 330 training videos and 107 test videos.
- 130 abnormal events with pixel-level ground truth.
- Includes sudden-motion anomalies such as chasing and brawling.

Use this dataset to evaluate scene-level anomaly localization and cross-scene robustness. It is complementary to UCF-Crime; it does not provide the same 13-class crime taxonomy.

### Lightweight regression benchmark: CUHK Avenue

Official project page: https://jiaya.me/file/archive/projects/detectabnormal/dataset.html

- 16 normal training videos and 21 testing videos.
- 30,652 total frames.
- Testing includes strange actions, wrong-direction movement and abnormal objects.
- Test annotations include bounding rectangles for abnormal regions.

Use Avenue for an early end-to-end video and spatial-localization check. Its single campus-avenue setting is not sufficient by itself to claim broad CCTV generalization.

### Optional specialist benchmark: XD-Violence

Official project page: https://roc-ng.github.io/XD-Violence/

- 4,754 untrimmed videos and 217 hours.
- Weakly labelled, multi-label violent-event videos with audio.
- Categories include abuse, car accident, explosion, fighting, riot and shooting.

Use only when evaluating a violence-specific branch. The current project is visual; audio is not implemented, so do not claim audio-visual performance.

### Optional event/activity benchmark: VIRAT

Official source: https://viratdata.org/

VIRAT contains realistic ground/aerial surveillance footage and human/vehicle activities. Ground-camera release access is subject to its data protection agreement. It is useful later for person/vehicle interaction and activity evaluation.

### Optional fall-only add-on: GMDCSA24

GMDCSA24 can be retained as an auxiliary dataset for a future possible-fall submodule. It is not the primary dataset or the definition of the project.

## Local folder layout

Obtain datasets from their official source pages, then organize them locally:

```text
datasets/
  raw/
    UCF_Crime/
      Videos/
        Abuse/
        Arrest/
        Arson/
        Assault/
        Burglary/
        Explosion/
        Fighting/
        RoadAccidents/
        Robbery/
        Shooting/
        Shoplifting/
        Stealing/
        Vandalism/
        Training_Normal_Videos_Anomaly/
        Testing_Normal_Videos_Anomaly/
      UCF_Crimes-Train-Test-Split/
        Anomaly_Detection_splits/
          Anomaly_Train.txt
          Anomaly_Test.txt
        Temporal_Anomaly_Annotation_for_Testing_Videos.txt
    ShanghaiTech/
    Avenue/
  manifests/
```

Folder names differ slightly across mirrors. The manifest builder below uses parent folder names or UCF-Crime filename prefixes to infer event labels, and reads official split/temporal files when present.

## Build the UCF-Crime manifest

From the repository root:

```powershell
cd D:\Projects\myprojects
python tools\build_ucf_crime_manifest.py --root datasets\raw\UCF_Crime
```

It creates:
- `datasets/manifests/ucf_crime_manifest.csv`
- `datasets/manifests/ucf_crime_manifest.summary.json`

The script only indexes files. It does not download, move, modify, or upload video data. Check that the summary contains all event categories and normal videos; any `unassigned` rows or split conflicts must be reviewed before training.

## How the datasets fit the actual model

The intended processing sequence remains:

1. YOLOv11 detection.
2. ByteTrack identity tracking.
3. Temporal analysis (movement, speed changes, persistence/loitering and track behaviour).
4. Spatial analysis (camera-calibrated zones, entry/exit and object/person relationships).
5. Incident fusion (combine evidence and suppress duplicate/noisy events).
6. Selective ViT feature extraction for fused candidates.
7. A trained lightweight temporal/anomaly scoring head using ViT features plus track/scene features.
8. Confidence thresholding, alert creation, Django ingestion and human review.

The current code implements YOLO person detection, ByteTrack, a basic sudden-movement signal, one example restricted-zone polygon, incident fusion and frozen ViT embeddings. **It does not yet implement a trained general anomaly classifier or a 13-class event classifier.** ViT embeddings are features, not predictions. The current track-level temporal/spatial rules cannot reliably identify every UCF-Crime category, and the default polygon must be calibrated for each camera.

For CPU development, begin with a small sample of clips across normal and several anomaly categories, sample frames at a low fixed rate, cache frozen features, and train a lightweight head. Do not fine-tune the full ViT or process all 128 hours on the laptop initially. Then expand to the official UCF-Crime test split and the secondary multi-scene benchmarks.

## CPU-friendly baseline training workflow

After the UCF-Crime videos and official split/annotation files have been downloaded and extracted:

### 1. Index videos and labels

```powershell
python tools\build_ucf_crime_manifest.py --root datasets\raw\UCF_Crime
```

Check `datasets\manifests\ucf_crime_manifest.summary.json`. The manifest should include anomalous and normal videos, with official training/testing splits. Investigate `unassigned` or `review_conflict` rows before proceeding.

### 2. Smoke-test the frozen ViT feature extractor

```powershell
python tools\extract_ucf_crime_features.py --limit 20
```

This only verifies that the local video paths decode and ViT features can be cached. It is **not** sufficient to train or report model performance because the first 20 paths may not contain both classes.

### 3. Extract the full feature cache

```powershell
python tools\extract_ucf_crime_features.py --max-frames 16 --batch-size 4
```

The extractor samples up to 16 frames uniformly from each video, runs the frozen `google/vit-base-patch16-224-in21k` model on CPU, and saves 768-dimensional CLS features under `datasets/features/ucf_crime/`. It caches features and skips valid existing cache files. Use `--force` to recompute.

### 4. Train the video-level anomaly baseline

```powershell
python tools\train_ucf_crime_mil.py --epochs 20 --batch-size 8
```

The lightweight multiple-instance-learning (MIL) head learns **NORMAL vs ANOMALOUS** from UCF-Crime's video-level weak labels. It uses only the official training split; a validation subset is held out from those training videos. It saves:
- `datasets/models/ucf_crime_mil.pt`
- `datasets/models/ucf_crime_mil_training.json`

This baseline does not yet classify the 13 anomaly subcategories. Those require a separate event-classification head and evaluation. The official test split is not used during training.

### 5. Evaluate on the untouched official test split

```powershell
python tools\evaluate_ucf_crime_mil.py
```

The evaluator uses the threshold selected on the training-only validation subset. It reports video-level NORMAL/ANOMALOUS metrics, sampled-frame temporal metrics and sampled event-interval recall. Temporal scores are based on the up-to-16 uniformly sampled frames, not every frame of the source videos. Outputs are saved under `datasets/evaluation/ucf_crime/`.

The feature extractor uses full-frame ViT embeddings to capture scene context. The existing real-time prototype's selective person-crop embeddings remain a separate feature stream; do not treat either embedding as an event label.

## Live FastAPI integration

The trained checkpoint is automatically read from:

```text
datasets/models/ucf_crime_mil.pt
```

After creating the checkpoint, restart FastAPI and upload a video through the React Video Analysis page or `POST /process-video/`. The live processor:
1. Samples up to 16 full frames uniformly across the video.
2. Extracts 768-dimensional embeddings with the same frozen ViT model used during training.
3. Loads the MIL checkpoint on CPU and scores the frame sequence.
4. Uses the threshold saved from the training-only validation subset.
5. Creates one `GENERAL_ANOMALY` candidate if the video score meets or exceeds that threshold.
6. Sends the candidate to Django with the score, threshold and human-review requirement.

The React processing report displays the model status, video score, threshold and sampled-frame count. FastAPI's `/health/` response exposes `general_anomaly_model.status`. If the checkpoint is absent, the model reports `checkpoint_missing`, no full-frame ViT inference is performed, and the existing YOLO/ByteTrack/temporal/spatial rule pipeline continues.

To point FastAPI at a checkpoint elsewhere, set `UCF_CRIME_MIL_CHECKPOINT` in its environment before starting the service. The scorer is loaded lazily on the first processed video and stays in memory for subsequent requests.

The live model produces a **video-level NORMAL-versus-ANOMALOUS candidate**, not a 13-class crime prediction. The top-scoring sampled frame timestamp is attached as supporting context; it is not an exact event boundary. Do not describe a score as a confirmed emergency. Human verification remains required.


## Phase 5 — trained anomaly recognition readiness

Before training, run the lightweight audit (it does not require PyTorch or NumPy):

```powershell
python tools\audit_ucf_crime_features.py --features-manifest datasets\manifests\ucf_crime_features.csv
```

The audit reports normal/anomalous counts for the train and official test splits, missing cached feature files, invalid rows and video-name overlap between splits. It writes an `*.audit.json` report beside the feature manifest. At least two feature files per class in the training split are required by the current stratified split helper, but that is only a software minimum—not a statistically credible dataset size.

After the audit reports `training_ready: true`, train using only the `train` rows:

```powershell
python tools\train_ucf_crime_mil.py --epochs 20 --batch-size 8 --torch-threads 2
```

Then evaluate once on the untouched official test split:

```powershell
python tools\evaluate_ucf_crime_mil.py --batch-size 4
```

The evaluation report additionally includes anomaly recall grouped by the ground-truth anomaly category (this is **not** a 13-class prediction), false alerts per hour of normal test footage, and the MIL-head inference time on cached embeddings. The timing excludes video decoding and ViT feature extraction, so it must not be reported as end-to-end CCTV FPS.

A completed training run creates the checkpoint at `datasets/models/ucf_crime_mil.pt`; only then does the live FastAPI learned-scoring status become available. Until a real, sufficiently representative dataset has been extracted and trained, the runtime correctly remains `checkpoint_missing`. Do not commit dataset videos, feature caches or model checkpoints to Git.

## Validation protocol

Do not randomly split adjacent clips/segments from the same source video across training and testing. Use official UCF-Crime anomaly train/test split files and preserve official temporal annotations for testing. For multi-class event recognition, use the official four-fold action-recognition splits.

Report:
- Video-level anomaly precision, recall, F1 and ROC-AUC.
- Segment/frame-level ROC-AUC or event temporal-overlap recall using the official temporal annotations.
- Per-category precision/recall/F1 for any event classifier.
- False alerts per video/hour and missed event count.
- Average CPU processing FPS/latency and peak memory.
- Per-camera calibration results and robustness on unseen scenes.

A successful upload to Django proves integration, not model accuracy. The project should only claim detection of event types supported by measured held-out results. Human verification remains required for emergency alerts.

## References

- W. Sultani, C. Chen and M. Shah, "Real-World Anomaly Detection in Surveillance Videos," CVPR 2018. Official dataset page: https://www.crcv.ucf.edu/projects/real-world/
- W. Liu, W. Luo, D. Lian and S. Gao, "Future Frame Prediction for Anomaly Detection — A New Baseline," CVPR 2018. ShanghaiTech project page: https://svip-lab.github.io/dataset/campus_dataset.html
- C. Lu, J. Shi and J. Jia, "Abnormal Event Detection at 150 FPS in MATLAB," ICCV 2013. Avenue project page: https://jiaya.me/file/archive/projects/detectabnormal/dataset.html
- P. Wu et al., "Not only Look, but also Listen: Learning Multimodal Violence Detection under Weak Supervision," ECCV 2020. XD-Violence page: https://roc-ng.github.io/XD-Violence/
