# 🚦 Smart Traffic Vision

A computer vision pipeline for monitoring traffic from CCTV feeds: **congestion classification**, **accident detection**, **speed estimation**, and **traffic violation detection** (red-light running, wrong-way driving, restricted-zone stops, busway intrusion).

> **MVP baseline assumptions** — adjust to your own deployment:
> single recorded/live CCTV source · on-premise/dev-laptop deployment · one pilot camera · priority order = detection+tracking → speed → violations → accidents.

---

## 1. Architecture

```mermaid
flowchart LR
    A[Video / CCTV<br/>file, RTSP/HLS] --> B[Preprocessing<br/>resize, FPS sampling]
    B --> C[Object Detection<br/>YOLOv8 - Ultralytics]
    C --> D[Multi-Object Tracking<br/>ByteTrack, persistent ID]
    D --> E[Homography Calibration<br/>pixel → meters]
    E --> F1[Speed Estimation]
    D --> F2[Congestion Analyzer]
    D --> F3[Accident Detector<br/>anomaly heuristics]
    F1 --> G[Rules Engine<br/>red light · wrong way · zones]
    G --> H[Alert Sink<br/>JSONL + snapshot + webhook]
    F2 --> H
    F3 --> H
    H --> I[FastAPI + WebSocket]
    I --> J[Dashboard Streamlit / React]
```

**Streaming vs. batch:** the MVP processes frames in a single streaming process from a file or RTSP/HLS source — enough for one camera at 15–30 FPS on a consumer GPU, or ~5–10 FPS on CPU with frame-skipping. For city-scale deployments, split inference into a per-camera worker (edge Jetson + TensorRT, or a GPU server with NVIDIA DeepStream) and ship events through a message queue (Redis/Kafka) to a central backend. Batch processing only fits forensic/statistical analysis, not real-time alerting.

## 2. Models & techniques

| Component | MVP choice | Why | Upgrade path |
|---|---|---|---|
| Detection | **YOLOv8n/s** (Ultralytics) | fast, mature API, COCO pretrained already knows car/motorcycle/bus/truck | YOLOv11, or fine-tune on local CCTV data |
| Tracking | **ByteTrack** (built into `model.track()`) | no extra Re-ID model needed, robust to low-confidence detections | BoT-SORT/DeepSORT under heavy occlusion |
| Speed | **Homography** of the road plane (4+ points) + real-world distance / Δt over a sliding window | accurate without extra sensors, lane markings are enough as reference | full intrinsic + extrinsic calibration |
| Accidents | Heuristics: *sudden stop* + *collision overlap* | works without labeled training data; candidate events go through human review | verify clips with a temporal model (3D-CNN/VideoMAE) trained on CADP |
| Violations | Rule-based on virtual zones/lines (per-camera JSON) | transparent, easy to audit and tune per location | add helmet detection (fine-tuned YOLO helmet/no-helmet classes) |

## 3. Datasets

- **UA-DETRAC** — CCTV vehicle footage (viewing angle close to this use case), good for fine-tuning detection.
- **BDD100K / COCO** — general vehicle variety (COCO already backs the pretrained model).
- **CADP** — CCTV accident clips, for training an advanced accident verifier.
- **Local data** — record the target camera over several days, annotate in YOLO format (Roboflow/CVAT/Label Studio). Virtual zones (stop lines, lanes, busway) are **not** part of the dataset annotations — they're drawn once per camera in `config/zones/<cam>.json`.

## 4. Project structure

```
├── config/
│   ├── config.yaml          # thresholds, model, alerting
│   └── zones/cam01.json     # homography + virtual zones per camera
├── src/
│   ├── main.py                      # main pipeline entry point
│   ├── detection/detector.py        # YOLO + ByteTrack
│   ├── calibration/homography.py    # pixel → meters
│   ├── calibration/calibrate_tool.py # interactive calibration-point picker
│   ├── analytics/speed.py           # speed estimation
│   ├── analytics/congestion.py      # LIGHT / MODERATE / HEAVY status
│   ├── analytics/accident.py        # sudden stop + collision
│   ├── rules/                       # red_light, wrong_way, restricted_zone, engine
│   ├── alerting/alerts.py           # JSONL + snapshot + webhook
│   └── utils/geometry.py            # pure utilities (unit-tested)
├── api/server.py            # FastAPI: REST + WebSocket alerts
├── dashboard/app.py         # Streamlit dashboard
└── tests/                   # pytest (geometry, speed, rules)
```

## 5. Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Calibrate the camera (once per camera): click 4+ points with known real-world distance
python -m src.calibration.calibrate_tool --source data/videos/cam01.mp4
#    → paste the resulting homography into config/zones/cam01.json
#    → also adjust the zone polygons (congestion_roi, stop_line, lanes, etc.)

# 2) Run the pipeline
python -m src.main --source data/videos/cam01.mp4
#    output: output/cam01_annotated.mp4, data/events/cam01.jsonl, data/snapshots/

# 2b) Live stream (HLS/RTSP) + live browser view (http://localhost:8090)
python -m src.main --live --stride 3 --serve 8090 --show-zones \
    --config config/config_ct01.yaml \
    --source "https://its.binamarga.pu.go.id:8989/play/hls/CT-01/index.m3u8"

# 2c) MULTI-CAMERA with a dropdown (registry-driven)
python -m src.live_multi --serve 8090
#    open http://localhost:8090 and pick a camera from the dropdown (registry: config/cameras.yaml)

# 3) API + dashboard (optional, separate terminal)
uvicorn api.server:app --port 8000
#    http://localhost:8000/watch  -> watch the annotated output video in the browser
streamlit run dashboard/app.py

# 3b) Record a CCTV clip and process it as a file
./scripts/record_stream.sh "<hls-url>" 60 data/videos/recording.mp4
python -m src.main --source data/videos/recording.mp4 --stride 2 --config config/config_ct01_file.yaml

# Tests (no GPU/model required)
pytest tests/
```

## 5b. Phase 2 — Fine-tuning for a specific camera

The COCO-pretrained model struggles at night and on small objects. Semi-automated fine-tuning workflow (pseudo-labeling with a larger "teacher" model):

```bash
# 1) Collect footage (repeat across conditions: day, night, rain)
./scripts/record_stream.sh "<hls-url>" 180 data/videos/train_night.mp4

# 2) Extract frames (use --enhance to match inference-time preprocessing)
python scripts/collect_frames.py --videos data/videos/train_*.mp4 \
    --out dataset/raw_frames --interval 1.5 --enhance

# 3) Auto-label with a teacher model (YOLOv8x @1280)
python scripts/autolabel.py --frames dataset/raw_frames --out dataset/ct01
#    >>> Reviewing labels in CVAT/Roboflow (YOLO format) before proceeding is recommended <<<

# 4) Fine-tune YOLOv8s (frozen backbone, small dataset)
python scripts/train_finetune.py --data dataset/ct01/data.yaml --epochs 25

# 5) Compare before vs. after on the validation set
python scripts/eval_compare.py --data dataset/ct01 \
    --finetuned models/yolov8s_ct01_ft.pt

# 6) Deploy: config_ct01_ft.yaml already points to the new weights
python -m src.main --live --serve 8090 --config config/config_ct01_ft.yaml --source "<url>"
```

Note: pseudo-labels inherit the teacher model's blind spots (motorcycles the teacher misses stay unlabeled). Human review of the labels — especially adding missed motorcycles — is what improves recall the most.

**Real results on CT-01** (154 night frames, 1215 boxes, 18 epochs, best epoch 9):

| Model | Recall | Detections on 1 dense frame (teacher=14) |
|---|---|---|
| Baseline YOLOv8s (COCO) | 0.32 | **2** |
| Fine-tuned CT-01 | **0.72** | **16** |

Recall more than doubled — the "many undetected vehicles at night" problem was resolved (evidence: `data/snapshots/compare_baseline_vs_ft.jpg`). Deployed as `config/config_ct01_ft.yaml` (points to the fine-tuned weights + a new 5-class mapping + confidence 0.3).

> **Remaining limitation (for the next iteration):** the model tends to label most vehicles as `car` (motorcycles often get mixed up). Cause: the night pseudo-label data is car-dominated and the teacher itself is less confident about class in low light. This doesn't affect vehicle counting/congestion/speed (class-independent), but it does affect class-specific rules (busway, helmets). Fix: (1) manually review motorcycle labels in CVAT/Roboflow, (2) add daytime/rush-hour data so motorcycles are better represented, (3) retrain.

## 6. Evaluation & metrics

| Aspect | Metric | Measured via |
|---|---|---|
| Detection | mAP@0.5 | validation on annotated local CCTV data |
| Tracking | MOTA, IDF1 | TrackEval on annotated sequences |
| Speed | MAE / % error | comparison against a speed gun or GPS-tracked probe vehicles |
| Violations | Precision / Recall | manual review of snapshots vs. ground truth over a test period |
| Congestion | classification accuracy | comparison against operator judgment per 5-minute interval |

## 7. Challenges & mitigations

- **Night/rain/glare** → augment and fine-tune on adverse-condition data; consider IR-capable cameras; raise the confidence threshold at night.
- **Vehicle occlusion** → ByteTrack already helps (associates low-score detections); prefer a higher camera angle; BoT-SORT + Re-ID if IDs swap frequently.
- **Imprecise calibration** → validate with a vehicle of known speed; homography error grows with distance from the camera — restrict the measurement zone; recalibrate if the camera shifts (detect drift via static features).
- **False-positive violations** → cooldown + minimum duration/distance requirements (already in the rules engine); keep snapshots for human verification before any enforcement action; never auto-ticket from the MVP.
- **HSV-based traffic light detection is unreliable** → integrate directly with the traffic signal controller where possible (`light_mode: manual` + feed state via API).

## 8. Roadmap

**Phase 1 — MVP (this repo)**: detection + tracking + speed + congestion + basic rules on recorded video, JSONL events + dashboard.
**Phase 2 — Hardening**: fine-tune YOLO on local CCTV data, validated calibration, PostgreSQL/TimescaleDB replacing JSONL, Redis pub/sub for alerts, API authentication.
**Phase 3 — Advanced features**: temporal-model accident verifier, helmet detection, ANPR (license plate recognition) for enforcement, multi-camera orchestration.
**Phase 4 — Scale & edge**: export to ONNX/TensorRT, per-site Jetson deployment, city-wide aggregation, React + map-based dashboard.
