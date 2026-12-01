"""FastAPI baseline for CPU person detection on a still image.

Run the PowerShell command shown in README.md.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from ultralytics import YOLO

MODEL_PATH = os.getenv("YOLO_MODEL", "yolo11n.pt")
MAX_IMAGE_BYTES = 15 * 1024 * 1024

app = FastAPI(
    title="Retail Shelf & Queue Analytics Baseline",
    description="CPU-friendly baseline health and person-detection API.",
    version="0.2.0",
)
_model: YOLO | None = None
_model_lock = threading.Lock()


class DetectRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded JPEG or PNG image")
    confidence: float = Field(default=0.25, ge=0.0, le=1.0)


class QueueMetricsRequest(BaseModel):
    schema_version: str = "1.0"
    timestamp_utc: datetime
    frame_index: int = Field(ge=0)
    queue_length: int = Field(ge=0)
    avg_wait_sec: float | None = Field(default=None, ge=0)
    status: Literal["normal", "warning", "critical"]
    recommendation: str = ""
    module: str = "retail_analytics"
    spatial_metrics: dict[str, Any] | None = None
    rule_hits: list[str] = Field(default_factory=list)
    alerts: list[dict[str, Any]] = Field(default_factory=list)
    source: str = ""
    media_time_sec: float | None = Field(default=None, ge=0)
    privacy_blurred_regions: int = Field(default=0, ge=0)


METRICS_LOG_PATH = Path(os.getenv("METRICS_LOG_PATH", "output/api/metrics.jsonl"))
_metrics_lock = threading.Lock()
_latest_metrics: dict[str, Any] | None = None


def get_model() -> YOLO:
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = YOLO(MODEL_PATH)
    return _model


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service readiness without loading model weights."""
    return {
        "status": "ok",
        "service": "retail-queue-baseline",
        "model": MODEL_PATH,
        "model_loaded": _model is not None,
        "device": "cpu",
    }


@app.post("/detect")
def detect(payload: DetectRequest) -> dict[str, Any]:
    """Detect COCO person class (0) in one base64-encoded image."""
    try:
        image_bytes = base64.b64decode(payload.image_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="image_base64 must be valid base64") from exc

    if not image_bytes:
        raise HTTPException(status_code=400, detail="image_base64 is empty")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="image exceeds the 15 MB limit")

    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="decoded data is not a supported image")

    model = get_model()
    result = model.predict(
        source=image,
        classes=[0],
        conf=payload.confidence,
        device="cpu",
        verbose=False,
    )[0]

    detections = []
    if result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        class_ids = result.boxes.cls.int().cpu().tolist()
        for box, score, class_id in zip(boxes, scores, class_ids):
            detections.append({
                "class_id": class_id,
                "class_name": str(model.names[class_id]),
                "confidence": round(float(score), 4),
                "bbox_xyxy": [round(float(value), 1) for value in box],
            })

    return {"person_count": len(detections), "detections": detections}

@app.post("/metrics")
def ingest_metrics(payload: QueueMetricsRequest) -> dict[str, Any]:
    """Store one structured queue-metrics event; image data is never accepted."""
    global _latest_metrics
    event = json.loads(payload.json())
    try:
        METRICS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _metrics_lock:
            with METRICS_LOG_PATH.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, separators=(",", ":")) + "\n")
            _latest_metrics = event
    except OSError as exc:
        raise HTTPException(status_code=500, detail="could not persist metrics") from exc
    return {"accepted": True, "frame_index": event["frame_index"],
            "queue_length": event["queue_length"], "status": event["status"]}


@app.get("/metrics/latest")
def latest_metrics() -> dict[str, Any]:
    """Return the latest in-memory metrics event received since API startup."""
    if _latest_metrics is None:
        return {"status": "empty", "message": "No metrics have been received yet."}
    return _latest_metrics

