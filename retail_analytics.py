"""Reusable per-frame retail queue analytics and local CSV time-series logging."""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from api_client import MetricsApiClient
from decision_rules import AlertDebouncer, DecisionThresholds, annotate_frame, evaluate_queue
from privacy_middleware import apply_privacy_blur
from queue_dwell import QueueDwellMonitor


class CsvAnalyticsLogger:
    """Append one local-time, machine-readable metrics row per processed frame."""

    FIELDS = [
        "timestamp_local", "timestamp_utc", "source", "frame_index",
        "queue_length", "avg_wait_sec", "status", "recommendation",
        "rule_hits", "alerts",
    ]

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not self.path.exists() or self.path.stat().st_size == 0
        if not needs_header:
            with self.path.open("r", encoding="utf-8-sig", newline="") as stream:
                existing_fields = next(csv.reader(stream), [])
            if existing_fields != self.FIELDS:
                raise ValueError(f"CSV header in {self.path} does not match the analytics schema")
        self._stream = self.path.open("a", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._stream, fieldnames=self.FIELDS)
        if needs_header:
            self._writer.writeheader()
            self._stream.flush()

    def write(self, result: dict[str, Any], source: str = "") -> None:
        now_local = datetime.now().astimezone().isoformat(timespec="seconds")
        row = {
            "timestamp_local": now_local,
            "timestamp_utc": result["timestamp_utc"],
            "source": source,
            "frame_index": result["frame_index"],
            "queue_length": result["queue_length"],
            "avg_wait_sec": result["avg_wait_sec"],
            "status": result["status"],
            "recommendation": result["recommendation"],
            "rule_hits": json.dumps(result["rule_hits"], separators=(",", ":")),
            "alerts": json.dumps(result["alerts"], separators=(",", ":")),
        }
        self._writer.writerow(row)
        self._stream.flush()

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.close()

    def __enter__(self) -> "CsvAnalyticsLogger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


class RetailAnalytics:
    """Run person tracking, queue rules, and annotations on each input frame.

    ``process_frame`` returns ``(metrics, annotated_frame)``. Supply source-media
    seconds for recorded video to measure dwell independently of CPU speed.
    Set ``track=False`` for a single still image; its wait time is zero.
    """

    def __init__(self, model_path: str = "yolo11n.pt",
                 roi: list[tuple[int, int]] | np.ndarray | None = None,
                 thresholds: DecisionThresholds | None = None,
                 alert_after_sec: float = 60.0,
                 csv_logger: CsvAnalyticsLogger | None = None,
                 api_client: MetricsApiClient | None = None,
                 source: str = "",
                 id_switch_distance_px: float = 100.0,
                 alert_confirm_frames: int = 3,
                 alert_clear_frames: int = 2) -> None:
        if roi is None:
            raise ValueError("roi must contain at least three (x, y) points")
        self.model = YOLO(model_path)
        self.roi = np.asarray(roi, dtype=np.int32)
        self.monitor = QueueDwellMonitor(self.roi, alert_after_sec=alert_after_sec,
                                         id_switch_distance_px=id_switch_distance_px)
        self.thresholds = thresholds or DecisionThresholds()
        self.alert_debouncer = AlertDebouncer(enter_frames=alert_confirm_frames,
                                              clear_frames=alert_clear_frames)
        self.csv_logger = csv_logger
        self.api_client = api_client
        self.source = source

    def process_frame(self, frame: np.ndarray, frame_index: int = 0,
                      timestamp_sec: float | None = None,
                      track: bool = True) -> tuple[dict[str, Any], np.ndarray]:
        """Process a BGR OpenCV frame and return its JSON metrics and overlay."""
        if frame is None or frame.size == 0:
            raise ValueError("frame must be a non-empty OpenCV image")
        if track:
            result = self.model.track(frame, persist=True, tracker="bytetrack.yaml",
                                      classes=[0], device="cpu", verbose=False)[0]
        else:
            result = self.model.predict(frame, classes=[0], device="cpu", verbose=False)[0]

        people: dict[int, tuple[int, int]] = {}
        person_boxes: list[tuple[int, int, int, int]] = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            person_boxes = [tuple(map(int, box)) for box in xyxy]
            if track and boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
            else:
                # Do not accidentally accumulate dwell across frames when the
                # tracker has not assigned persistent IDs.
                ids = [-(frame_index * 100000 + index + 1) if track else -(index + 1)
                       for index in range(len(xyxy))]
            for track_id, (x1, y1, x2, y2) in zip(ids, xyxy):
                people[track_id] = (int((x1 + x2) / 2), int(y2))

        media_time = timestamp_sec
        if media_time is None:
            media_time = 0.0 if not track else time.monotonic()
        queue_metrics = self.monitor.update(people, now=media_time)
        metrics = evaluate_queue(queue_metrics, self.thresholds, frame_index)
        metrics["alerts"] = self.alert_debouncer.update(metrics["alerts"])
        metrics["module"] = "retail_analytics"
        metrics["source"] = Path(self.source).name if self.source else ""
        metrics["media_time_sec"] = round(timestamp_sec, 3) if timestamp_sec is not None else None
        sanitized_frame, blur_count = apply_privacy_blur(frame, person_boxes)
        metrics["privacy_blurred_regions"] = blur_count
        annotated = annotate_frame(sanitized_frame, self.roi, metrics, person_boxes)
        if self.csv_logger is not None:
            self.csv_logger.write(metrics, source=self.source)
        if self.api_client is not None:
            self.api_client.send(metrics)
        return metrics, annotated
