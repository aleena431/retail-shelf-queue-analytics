# Retail Shelf & Queue Analytics

CPU-friendly checkout queue analytics for standard laptops. The project uses Ultralytics YOLO11n (or YOLOv8n), ByteTrack, OpenCV, and FastAPI to count people in polygon zones, estimate queue dwell time, add privacy-aware overlays, and publish structured metrics.

## Architecture

```mermaid
flowchart LR
    S[Camera / video / image] --> D[1. YOLO person detection + ByteTrack]
    D --> P[2. OpenCV spatial analytics<br/>polygon, line, grid, heatmap]
    P --> Q[3. Queue dwell + decision rules<br/>ID recovery + alert debounce]
    Q --> B[4. Privacy middleware<br/>blur estimated head regions]
    B --> O[Annotated preview / MP4]
    Q --> L[Local CSV + JSONL + JSON]
    Q --> C[5. JSON-only metrics client]
    C --> A[Central FastAPI<br/>POST /metrics]
    A --> J[output/api/metrics.jsonl]
```

Raw frames stay on the local machine for inference and annotation. The central API accepts metrics JSON only; it does not accept images or video. Privacy blur estimates head regions from person bounding boxes and is not a dedicated face detector.

## The five demo modules

1. **Detection and tracking:** YOLO person detections and ByteTrack IDs.
2. **Spatial CV:** polygon ROI counts, line crossings, grid occupancy, and density heatmap.
3. **Queue analytics:** dwell time, decision thresholds, ID-switch recovery, and alert debouncing.
4. **Privacy middleware:** blur estimated head regions before preview and saved output.
5. **Delivery and logging:** JSON-only FastAPI metrics, local CSV and JSONL logs, and annotated media.

## Setup (Windows PowerShell)

Run these commands from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first YOLO run may take longer while the model weights load. `yolo11n.pt` is included locally; use `--model yolov8n.pt` if you have those weights available.

## Run the live end-to-end demo

Open **PowerShell 1** in this folder and start the metrics API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn baseline:app --host 127.0.0.1 --port 8000
```

Open **PowerShell 2** in the same folder and start the five-module demo on the laptop camera:

```powershell
.\.venv\Scripts\python.exe demo_day8.py --source 0 --show
```

Press `q` in the preview to stop. To reduce CPU load, process one frame out of every two:

```powershell
.\.venv\Scripts\python.exe demo_day8.py --source 0 --frame-skip 2 --show
```

By default, the polygon covers most of the image. For a more accurate queue count, provide at least three normalized `x,y` vertices from 0 to 1. Example:

```powershell
.\.venv\Scripts\python.exe demo_day8.py --source 0 --roi 0.2,0.3 0.8,0.3 0.9,0.95 0.1,0.95 --show
```

You can also run the full pipeline on a video or one still image:

```powershell
.\.venv\Scripts\python.exe demo_day8.py --source ".\samples\checkout.mp4" --frame-skip 2
.\.venv\Scripts\python.exe demo_day8.py --source "C:\path\to\dataset\sample.jpg" --no-api
```

A still image demonstrates one-frame detection, spatial overlays, blur, decisions, and logging. It cannot demonstrate tracking across time or real dwell time; use a camera or video for those.

## Demo outputs

The demo writes to `output/day8/`:

- `latest_annotated.jpg` and `demo_*.mp4`
- `heatmap.png`
- `metrics.csv`, `metrics.jsonl`, and final `metrics.json`

With the API running, each processed frame also posts its metrics to `POST /metrics`. View service health at `http://127.0.0.1:8000/health`, API docs at `http://127.0.0.1:8000/docs`, and the latest event at `http://127.0.0.1:8000/metrics/latest`. Server-side metrics are appended to `output/api/metrics.jsonl`.

## Standalone tools

The full integration demo is `demo_day8.py`. Other entry points remain available:

- `checkout_queue_monitor.py`: queue dwell, JSON decisions, CSV/JSON logs, and optional annotated video.
- `spatial_cv.py`: polygon, line, grid, blur, and heatmap overlays.
- `baseline.py`: FastAPI health, still-image detection, and central metrics ingestion.
- `demo_simulated_queue.py`: synthetic dwell-time example without a camera or video.
- `demo_day7_tuning.py`: simulated ID-switch recovery and alert debounce example.

For example, run the spatial overlay tool on one Roboflow dataset image:

```powershell
$img = Get-ChildItem -LiteralPath "C:\Users\ZAEEM\Downloads\queue.v1i.yolov8\train\images" -Filter "*.jpg" | Select-Object -First 1
.\.venv\Scripts\python.exe spatial_cv.py --source $img.FullName --no-api
```

Run the still-image detector API with `POST /detect` from the Swagger UI at `/docs`. It accepts a base64-encoded image and returns person detections; it does not calculate dwell time.

## Queue timing, alerts, and tuning

The queue zone is a polygon. A person is counted when the bottom-center of their detection box is inside the polygon. Video uses clip timestamps; a live camera uses elapsed monotonic time. Default decision thresholds are warning at 4 people or 60 seconds average wait, and critical at 8 people or 120 seconds. These values are starting points and should be calibrated for the camera view.

Day 7 tuning options include:

- `--id-switch-distance 100`: foot-point distance in pixels for short ID-switch recovery.
- `--alert-confirm-frames 3`: consecutive sampled frames before a threshold alert is emitted.
- `--alert-clear-frames 2`: below-threshold frames before that alert can fire again.
- `--frame-skip 2`: analyze every second input frame. This lowers inference workload and may miss brief events.

These options are available in `checkout_queue_monitor.py`. The Day 8 demo also supports `--frame-skip`.

## Project milestones

| Day | Work |
| --- | --- |
| 1 | Repository setup, environment, sample media guidance |
| 2 | YOLO baseline and FastAPI health/detection route |
| 3 | Spatial polygons, lines, grids, blur, and heatmaps |
| 4 | Decision rules and standardized JSON output |
| 5 | Reusable `process_frame` API and CSV analytics logging |
| 6 | Privacy middleware and central metrics API integration |
| 7 | ID-switch smoothing, alert debouncing, and frame skipping |
| 8 | Architecture documentation and integrated five-module demo |

## Notes and limitations

- `samples/` is a place for permitted clips and images; no sample video is included in the repository. A local Roboflow still-image dataset can demonstrate detection and spatial overlays.
- A still image cannot validate ByteTrack continuity, real queue dwell time, or live FPS. Those require a clip or camera.
- Privacy blur covers estimated head areas within detected person boxes. It may miss faces that YOLO does not detect or that lie outside those regions.
- The metrics API is intended for local development and has no authentication configured. Keep it bound to `127.0.0.1` unless you add suitable access controls.
