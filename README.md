# Checkout Queue Dwell-Time Monitor

CPU-friendly checkout queue monitor using Ultralytics YOLO11n (or YOLOv8n), ByteTrack, OpenCV polygon zones, and Python monotonic time. It includes a FastAPI baseline for still-image person detection.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The virtual environment can be used directly; PowerShell activation is optional.

## Day 2 baseline API

Start the server:

```powershell
.\.venv\Scripts\python.exe -m uvicorn baseline:app --host 127.0.0.1 --port 8000
```

Check service health in another PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

The health route returns `status`, configured model, whether the model has been loaded, and the CPU device. To detect people in one image, open `http://127.0.0.1:8000/docs`, choose `POST /detect`, and send JSON with a base64-encoded JPEG or PNG in `image_base64`. The model loads on the first `/detect` request, and inference runs on CPU. The endpoint returns `person_count` and bounding boxes. This still-image baseline does not produce track IDs or dwell times.

## Queue monitor

Run against a camera or video. Set polygon vertices in the source frame's pixel coordinates:

```powershell
.\.venv\Scripts\python.exe checkout_queue_monitor.py --source 0 --roi 100,100 500,100 520,400 80,400 --show
```

For a video file, replace `0` with its path. The default model is `yolo11n.pt`; use `--model yolov8n.pt` to choose YOLOv8n. Ultralytics downloads weights on first use. Press `q` to close the preview. The yellow polygon should cover the floor where people wait, including their feet.

Each frame prints JSON to stdout:

```json
{"queue_length": 2, "avg_wait_sec": 14.25, "alerts": []}
```

`queue_length` counts detected tracks whose bottom-center point falls inside the polygon. `avg_wait_sec` is the mean current dwell time for those tracks. A `long_wait` alert is emitted once per visit after 60 seconds by default; change this with `--alert-after 90`.

## Run without video or camera

```powershell
.\.venv\Scripts\python.exe demo_simulated_queue.py
```

This prints sample queue snapshots and a long-wait alert using synthetic track IDs and timestamps. It demonstrates the dwell-time logic only; it does not represent real tracking output.

## Samples and dataset

Place permitted retail sample images or clips in `samples/`. No media is included in the repository yet. A local Roboflow YOLOv8 dataset with 666 labeled still images of people can be used for person-detection experiments; the dataset metadata identifies CC BY 4.0. Still images do not provide temporal data for validating ByteTrack or real wait times.

## Day 3 spatial overlays

Run the spatial CV script on a still image or video. The defaults draw a normalized polygon ROI, a horizontal line, a 3x4 occupancy grid, blur over detected person head regions, and a density heatmap. Video input uses ByteTrack; still-image input shows one-frame geometry and occupancy only.

```powershell
$img = Get-ChildItem -LiteralPath "C:\Users\ZAEEM\Downloads\queue.v1i.yolov8\train\images" -Filter "*.jpg" | Select-Object -First 1
.\.venv\Scripts\python.exe spatial_cv.py --source $img.FullName --output-dir output/spatial
```

The command writes `overlay_<image-name>.jpg`, `heatmap.png`, and `metrics.json` under `output/spatial`. The output folder is ignored by Git. Customize the zone and grid, for example:

```powershell
.\.venv\Scripts\python.exe spatial_cv.py --source path\to\clip.mp4 --roi 0.1,0.2 0.9,0.2 0.9,0.9 0.1,0.9 --grid-rows 4 --grid-cols 5 --line-y 0.6
```



## Day 4 decision rules and JSON output

Run the checkout monitor on a still dataset image (no video or camera needed):

```powershell
.\.venv\Scripts\python.exe checkout_queue_monitor.py `
  --source "C:\path\to\dataset\sample.jpg" `
  --roi 100,100 500,100 520,400 80,400 `
  --output-dir output/day4
```

A still image can provide a one-frame queue count, decision, JSON record, and annotated image; its wait time is `0` because it has no temporal information. To calculate dwell time, use a video clip instead:

```powershell
.\.venv\Scripts\python.exe checkout_queue_monitor.py `
  --source .\samples\checkout_queue.mp4 `
  --roi 100,100 500,100 520,400 80,400 `
  --output-dir output/day4
```

The default decision rules mark a queue as `warning` at 4 people or 60 seconds average wait, and `critical` at 8 people or 120 seconds. Change them with `--queue-warning`, `--queue-critical`, `--wait-warning`, and `--wait-critical`. They are configurable starting values, not store-calibrated targets.

The standardized per-frame JSON contract includes `schema_version`, `timestamp_utc`, `frame_index`, `queue_length`, `avg_wait_sec`, `status`, `recommendation`, `rule_hits`, `alerts`, `annotated_frame`, and `annotated_video`. Outputs are saved under `output/day4/`: `metrics.jsonl` (all processed frames), `metrics.json` (the final snapshot and configured thresholds), `latest_annotated.jpg`, and an annotated MP4. Add `--show` to view the annotated frames while processing.


## Day 5 reusable frame API and analytics CSV

`retail_analytics.py` exposes `RetailAnalytics.process_frame(frame, frame_index, timestamp_sec, track)` for reuse in scripts, APIs, or a UI. It returns `(metrics, annotated_frame)`. Pass clip time in seconds when processing recorded video; still-image mode has no dwell-time information and reports zero wait.

Example for one of your dataset images:

```python
import cv2
from retail_analytics import RetailAnalytics, CsvAnalyticsLogger

frame = cv2.imread(r"C:\path\to\dataset\sample.jpg")
roi = [(100, 100), (500, 100), (520, 400), (80, 400)]
with CsvAnalyticsLogger("output/day5/metrics.csv") as logger:
    analytics = RetailAnalytics(roi=roi, csv_logger=logger, source="sample.jpg")
    metrics, annotated = analytics.process_frame(frame, track=False)
cv2.imwrite("output/day5/latest_annotated.jpg", annotated)
print(metrics)
```

The command-line monitor uses this same class and appends one row per frame to local-time `output/day5/metrics.csv`. Structured output remains available as `metrics.jsonl` and final `metrics.json`; the annotated image/video is saved beside them. The CSV includes local and UTC timestamps, queue count, average wait, status, recommendation, rules hit, and alerts. `queue_dwell.py` contains the reusable per-track timer; `decision_rules.py` holds configurable decision thresholds and the annotation helper.


## Day 6 privacy middleware and central metrics API

The shared `privacy_middleware.py` filter blurs the estimated head region for every detected person before an annotated frame is displayed or saved. Raw frames stay local for YOLO/ByteTrack inference; the central API client sends only a JSON metrics allow-list (no image or video bytes). `spatial_cv.py` and the reusable `RetailAnalytics.process_frame` class use the same blur helper; both post JSON-only events to the API. Spatial events set `avg_wait_sec` to `null` because that module does not calculate dwell time.

Start the central FastAPI service in one PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m uvicorn baseline:app --host 127.0.0.1 --port 8000
```

Run the CV pipeline in another window; it posts each frame's metrics to `POST /metrics`, saves local CSV/JSON and sanitized annotated media under `output/day6`, and continues local processing if the API is temporarily unavailable:

```powershell
.\.venv\Scripts\python.exe checkout_queue_monitor.py `
  --source "C:\path\to\dataset\sample.jpg" `
  --roi 100,100 500,100 520,400 80,400 `
  --output-dir output/day6
```

Check `GET http://127.0.0.1:8000/metrics/latest` for the latest received event. The API appends JSON lines to `output/api/metrics.jsonl`; set `METRICS_LOG_PATH` to choose another local log path. To work offline, add `--no-api`.


## Day 7 tracking and CPU tuning

The queue monitor can recover a brief ByteTrack ID change by matching a new foot point to a nearby recently missing track. The default match radius is 100 pixels and the prior dwell/alert state carries over. Threshold alerts require three consecutive sampled frames and re-arm after two frames below threshold. One-time per-track long-wait alerts remain one-shot.

Use `--frame-skip 2` to run YOLO once every two input frames; `1` (the default) processes every frame. Recorded video timestamps still use original clip frame positions, and the annotated output video uses the correspondingly reduced playback rate. Increase `--frame-skip` on slower laptops; this can miss very brief changes. The other tuning options are `--id-switch-distance 100`, `--alert-confirm-frames 3`, and `--alert-clear-frames 2`.

Run the no-camera Day 7 simulation to check ID continuity and false-alert debounce:

```powershell
.\.venv\Scripts\python.exe demo_day7_tuning.py
```
