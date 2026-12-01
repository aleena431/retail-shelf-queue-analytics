"""Per-track dwell time measurement for people inside a queue polygon."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class TrackState:
    entered_at: float
    last_seen_at: float
    dwell_sec: float = 0.0


@dataclass
class QueueDwellMonitor:
    """Maintain per-track dwell time while a person's foot point is in an ROI."""

    polygon: np.ndarray
    alert_after_sec: float = 60.0
    stale_after_sec: float = 3.0
    tracks: dict[int, TrackState] = field(default_factory=dict)
    _alerted: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        points = np.asarray(self.polygon, dtype=np.int32)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            raise ValueError("polygon must contain at least three (x, y) points")
        self.polygon = points
        if self.alert_after_sec <= 0 or self.stale_after_sec < 0:
            raise ValueError("alert_after_sec must be positive and stale_after_sec nonnegative")

    def update(self, people: dict[int, tuple[int, int]], now: float | None = None) -> dict[str, Any]:
        """Update with {track_id: (foot_x, foot_y)} detections for one frame."""
        now = time.monotonic() if now is None else now
        inside_ids: set[int] = set()
        for track_id, (x, y) in people.items():
            inside = cv2.pointPolygonTest(self.polygon, (float(x), float(y)), False) >= 0
            state = self.tracks.get(track_id)
            if inside:
                inside_ids.add(track_id)
                if state is None:
                    state = TrackState(entered_at=now, last_seen_at=now)
                    self.tracks[track_id] = state
                else:
                    elapsed = max(0.0, now - state.last_seen_at)
                    state.dwell_sec += min(elapsed, self.stale_after_sec)
                    state.last_seen_at = now

        for track_id, state in list(self.tracks.items()):
            if track_id not in inside_ids and now - state.last_seen_at > self.stale_after_sec:
                del self.tracks[track_id]
                self._alerted.discard(track_id)

        active = [(tid, st) for tid, st in self.tracks.items()
                  if now - st.last_seen_at <= self.stale_after_sec]
        active_inside = [(tid, st) for tid, st in active if tid in inside_ids]
        waits = [st.dwell_sec + max(0.0, now - st.last_seen_at) for _, st in active_inside]
        alerts = []
        for (track_id, _), wait in zip(active_inside, waits):
            if wait >= self.alert_after_sec and track_id not in self._alerted:
                alerts.append({"type": "long_wait", "track_id": track_id,
                               "wait_sec": round(wait, 1)})
                self._alerted.add(track_id)
        return {
            "queue_length": len(inside_ids),
            "avg_wait_sec": round(sum(waits) / len(waits), 2) if waits else 0.0,
            "alerts": alerts,
        }
