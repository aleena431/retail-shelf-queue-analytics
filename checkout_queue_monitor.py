"""Checkout queue dwell-time monitor with decision rules and JSON output.

Example:
    python checkout_queue_monitor.py --source checkout.mp4 \
        --roi 100,100 500,100 520,400 80,400 --show

Outputs per-frame JSON to stdout and metrics.jsonl, the final metrics.json,
and annotated video/frame files under output/day6 by default.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from api_client import MetricsApiClient
from queue_dwell import QueueDwellMonitor
from retail_analytics import CsvAnalyticsLogger, RetailAnalytics
from decision_rules import DecisionThresholds


def _parse_roi(values: list[str]) -> np.ndarray:
    try:
        pts = [tuple(map(int, value.split(","))) for value in values]
        return np.asarray(pts, dtype=np.int32)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("ROI points must look like x,y") from exc


def run(source: str, roi: np.ndarray, model_path: str, alert_after_sec: float,
        show: bool = False, output_dir: Path = Path("output/day6"),
        thresholds: DecisionThresholds | None = None,
        api_url: str | None = "http://127.0.0.1:8000/metrics") -> dict[str, Any]:
    thresholds = thresholds or DecisionThresholds()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = Path(source)
    is_image = input_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    is_camera = source.isdecimal()
    cap: cv2.VideoCapture | None = None
    image: np.ndarray | None = None
    if is_image:
        image = cv2.imread(str(input_path))
        if image is None:
            raise RuntimeError(f"Could not read image source: {source}")
    else:
        cap = cv2.VideoCapture(int(source) if is_camera else source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) if cap is not None else 0.0
    fps = fps if fps and fps > 0 else 25.0
    video_path = None if is_image else output_dir / (
        "annotated_camera.mp4" if is_camera else f"annotated_{input_path.stem}.mp4"
    )
    latest_frame_path = output_dir / "latest_annotated.jpg"
    jsonl_path = output_dir / "metrics.jsonl"
    final_json_path = output_dir / "metrics.json"
    csv_path = output_dir / "metrics.csv"
    writer: cv2.VideoWriter | None = None
    latest: dict[str, Any] | None = None
    frame_index = 0

    with CsvAnalyticsLogger(csv_path) as csv_logger:
        api_client = MetricsApiClient(api_url) if api_url else None
        analytics = RetailAnalytics(model_path, roi, thresholds, alert_after_sec,
                                    csv_logger=csv_logger, api_client=api_client, source=source)
        try:
            with jsonl_path.open("w", encoding="utf-8") as frame_log:
                while True:
                    if is_image:
                        if frame_index > 0:
                            break
                        frame = image.copy()
                        now = 0.0
                    else:
                        assert cap is not None
                        ok, frame = cap.read()
                        if not ok:
                            break
                        if writer is None:
                            height, width = frame.shape[:2]
                            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                     fps, (width, height))
                            if not writer.isOpened():
                                raise RuntimeError(f"Could not create annotated video: {video_path}")
                        now = None if is_camera else frame_index / fps

                    latest, annotated = analytics.process_frame(
                        frame, frame_index=frame_index, timestamp_sec=now,
                        track=not is_image,
                    )
                    latest["annotated_frame"] = str(latest_frame_path)
                    latest["annotated_video"] = str(video_path) if video_path else None
                    if writer is not None:
                        writer.write(annotated)
                    if not cv2.imwrite(str(latest_frame_path), annotated):
                        raise RuntimeError(f"Could not write annotated frame: {latest_frame_path}")
                    frame_log.write(json.dumps(latest, separators=(",", ":")) + "\n")
                    frame_log.flush()
                    print(json.dumps(latest), flush=True)
                    frame_index += 1
                    if show:
                        cv2.imshow("Checkout Queue Decision Monitor", annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            if show:
                cv2.destroyAllWindows()

        if latest is None:
            raise RuntimeError(f"No frames were read from source: {source}")
        latest["frames_processed"] = frame_index
        latest["thresholds"] = {
            "queue_warning": thresholds.queue_warning,
            "queue_critical": thresholds.queue_critical,
            "wait_warning_sec": thresholds.wait_warning_sec,
            "wait_critical_sec": thresholds.wait_critical_sec,
        }
        final_json_path.write_text(json.dumps(latest, indent=2), encoding="utf-8")
    return latest


def main() -> None:
    parser = argparse.ArgumentParser(description="Track a checkout queue and emit Day 6 privacy-filtered metrics")
    parser.add_argument("--source", default="0", help="Video path or camera index (default: 0)")
    parser.add_argument("--roi", nargs="+", required=True, metavar="X,Y",
                        help="At least three polygon vertices, e.g. 100,100 500,100 500,400")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO model weights")
    parser.add_argument("--alert-after", type=float, default=60.0,
                        help="Emit one long_wait alert per visit after this many seconds")
    parser.add_argument("--queue-warning", type=int, default=4, help="Queue warning threshold")
    parser.add_argument("--queue-critical", type=int, default=8, help="Queue critical threshold")
    parser.add_argument("--wait-warning", type=float, default=60.0, help="Average wait warning in seconds")
    parser.add_argument("--wait-critical", type=float, default=120.0, help="Average wait critical in seconds")
    parser.add_argument("--output-dir", default="output/day6", help="Directory for CSV, JSON, and annotated outputs")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000/metrics",
                        help="Central metrics endpoint; use --no-api to disable posting")
    parser.add_argument("--no-api", action="store_true", help="Run locally without posting metrics")
    parser.add_argument("--show", action="store_true", help="Display annotated preview (press q to stop)")
    args = parser.parse_args()
    thresholds = DecisionThresholds(args.queue_warning, args.queue_critical,
                                    args.wait_warning, args.wait_critical)
    api_url = None if args.no_api else args.api_url
    result = run(args.source, _parse_roi(args.roi), args.model, args.alert_after,
                 args.show, Path(args.output_dir), thresholds, api_url)
    print(f"Final metrics written to {Path(args.output_dir) / 'metrics.json'}")
    print(f"Annotated frame written to {result['annotated_frame']}")
    if result['annotated_video']:
        print(f"Annotated video written to {result['annotated_video']}")


if __name__ == "__main__":
    main()
