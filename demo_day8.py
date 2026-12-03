"""End-to-end five-module demo: detection, spatial CV, dwell/rules, privacy, and API/logs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2

from api_client import MetricsApiClient
from decision_rules import AlertDebouncer, DecisionThresholds, evaluate_queue
from queue_dwell import QueueDwellMonitor
from retail_analytics import CsvAnalyticsLogger
from spatial_cv import IMAGE_SUFFIXES, SpatialOverlayProcessor, parse_normalized_polygon


def run_demo(source: str, output_dir: Path, model_path: str,
             roi_normalized: list[tuple[float, float]], line_y: float,
             api_url: str | None, show: bool = False,
             frame_skip: int = 1) -> dict[str, Any]:
    if frame_skip < 1:
        raise ValueError("frame_skip must be at least 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = Path(source)
    is_camera = source.isdecimal()
    is_image = not is_camera and source_path.suffix.lower() in IMAGE_SUFFIXES
    cap: cv2.VideoCapture | None = None
    still: Any = None
    if is_image:
        still = cv2.imread(str(source_path))
        if still is None:
            raise RuntimeError(f"Could not read image: {source}")
        width, height = still.shape[1], still.shape[0]
        fps = 25.0
    else:
        cap = cv2.VideoCapture(int(source) if is_camera else source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera or video: {source}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0:
            fps = 25.0

    polygon = [(round(x * (width - 1)), round(y * (height - 1)))
               for x, y in roi_normalized]
    processor = SpatialOverlayProcessor(model_path, 3, 4, roi_normalized, line_y,
                                        blur_faces=True, source=source)
    dwell = QueueDwellMonitor(polygon, alert_after_sec=60.0)
    debouncer = AlertDebouncer(enter_frames=3, clear_frames=2)
    api = MetricsApiClient(api_url) if api_url else None
    video_path = None if is_image else output_dir / (
        "demo_camera.mp4" if is_camera else f"demo_{source_path.stem}.mp4"
    )
    writer: cv2.VideoWriter | None = None
    latest: dict[str, Any] | None = None
    source_frame_index = 0
    processed_frames = 0
    jsonl_path = output_dir / "metrics.jsonl"
    image_path = output_dir / "latest_annotated.jpg"
    heatmap_path = output_dir / "heatmap.png"
    summary_path = output_dir / "metrics.json"

    try:
        with CsvAnalyticsLogger(output_dir / "metrics.csv") as csv_logger, jsonl_path.open(
            "w", encoding="utf-8"
        ) as jsonl:
            while True:
                if is_image:
                    if source_frame_index > 0:
                        break
                    frame = still.copy()
                else:
                    assert cap is not None
                    ok, frame = cap.read()
                    if not ok:
                        break

                current_index = source_frame_index
                source_frame_index += 1
                if not is_image and current_index % frame_skip != 0:
                    continue

                annotated = processor.process(frame, track=not is_image)
                if writer is None and video_path is not None:
                    writer = cv2.VideoWriter(
                        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                        max(1.0, fps / frame_skip), (frame.shape[1], frame.shape[0]),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not create demo video: {video_path}")

                if is_image:
                    now = 0.0
                elif is_camera:
                    now = time.monotonic()
                else:
                    now = current_index / fps
                queue_metrics = dwell.update(processor.last_people, now=now)
                decision = evaluate_queue(queue_metrics, DecisionThresholds(), current_index)
                decision["alerts"] = debouncer.update(decision["alerts"])
                decision.update({
                    "module": "day8_integrated_demo",
                    "source": "camera" if is_camera else source_path.name,
                    "media_time_sec": None if is_camera else round(now, 3),
                    "privacy_blurred_regions": processor.last_blurred_count,
                    "spatial_metrics": {
                        "person_detections_total": processor.total_detections,
                        "people_in_roi_last_frame": processor.last_roi_count,
                        "line_crossings_total": len(processor.crossing_events),
                        "grid_occupancy_last_frame": processor.last_grid_counts,
                    },
                })
                cv2.rectangle(annotated, (0, frame.shape[0] - 38),
                              (frame.shape[1], frame.shape[0]), (18, 30, 48), -1)
                wait = decision["avg_wait_sec"]
                wait_text = "n/a" if wait is None else f"{wait:.1f}s"
                cv2.putText(annotated,
                            f"QUEUE {decision['queue_length']}  WAIT {wait_text}  {decision['status'].upper()}",
                            (12, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (60, 235, 90), 2, cv2.LINE_AA)
                decision["annotated_frame"] = str(image_path)
                decision["annotated_video"] = str(video_path) if video_path else None
                if not cv2.imwrite(str(image_path), annotated):
                    raise RuntimeError(f"Could not write annotated image: {image_path}")
                if writer is not None:
                    writer.write(annotated)
                csv_logger.write(decision, source=source)
                jsonl.write(json.dumps(decision, separators=(",", ":")) + "\n")
                jsonl.flush()
                if api is not None:
                    api.send(decision)
                print(json.dumps(decision), flush=True)
                latest = decision
                processed_frames += 1

                if show:
                    cv2.imshow("Retail Analytics Day 8 Team Demo", annotated)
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
        raise RuntimeError("No frames were processed")
    processor.save_heatmap(heatmap_path)
    latest.update({
        "frames_processed": processed_frames,
        "input_frames_read": source_frame_index,
        "frame_skip": frame_skip,
        "annotated_frame": str(image_path),
        "annotated_video": str(video_path) if video_path else None,
        "heatmap": str(heatmap_path),
        "metrics_csv": str(output_dir / "metrics.csv"),
        "metrics_jsonl": str(jsonl_path),
    })
    summary_path.write_text(json.dumps(latest, indent=2), encoding="utf-8")
    return latest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the integrated five-module retail analytics demo")
    parser.add_argument("--source", default="0", help="Camera index, video path, or still image")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO model weights")
    parser.add_argument("--output-dir", default="output/day8", help="Directory for demo outputs")
    parser.add_argument("--roi", nargs="+", metavar="X,Y",
                        help="Normalized polygon points from 0 to 1; default covers most of frame")
    parser.add_argument("--line-y", type=float, default=0.65)
    parser.add_argument("--frame-skip", type=int, default=1,
                        help="Process every Nth frame; use 1 for every frame")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000/metrics")
    parser.add_argument("--no-api", action="store_true", help="Skip central API posting")
    parser.add_argument("--show", action="store_true", help="Show preview; press q to stop")
    args = parser.parse_args()
    roi = parse_normalized_polygon(args.roi)
    result = run_demo(args.source, Path(args.output_dir), args.model, roi, args.line_y,
                      None if args.no_api else args.api_url, args.show, args.frame_skip)
    print(f"\nDay 8 demo complete. Outputs: {args.output_dir}")
    print(json.dumps({key: result[key] for key in (
        "queue_length", "avg_wait_sec", "status", "annotated_frame", "heatmap", "metrics_csv"
    )}, indent=2))


if __name__ == "__main__":
    main()
