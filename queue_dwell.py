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
    last_position: tuple[int, int] | None = None


@dataclass
class QueueDwellMonitor:
    """Maintain per-track dwell time while a person's foot point is in an ROI."""

    polygon: np.ndarray
    alert_after_sec: float = 60.0
    stale_after_sec: float = 3.0
    id_switch_distance_px: float = 100.0
    tracks: dict[int, TrackState] = field(default_factory=dict)
    _alerted: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        points = np.asarray(self.polygon, dtype=np.int32)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            raise ValueError("polygon must contain at least three (x, y) points")
        self.polygon = points
        if self.alert_after_sec <= 0 or self.stale_after_sec < 0 or self.id_switch_distance_px < 0:
            raise ValueError("alert_after_sec must be positive; stale_after_sec and ID switch distance must be nonnegative")

    def update(self, people: dict[int, tuple[int, int]], now: float | None = None) -> dict[str, Any]:
        """Update with {track_id: (foot_x, foot_y)} detections for one frame."""
        now = time.monotonic() if now is None else now
        inside_ids: set[int] = set()
        inside_people: dict[int, tuple[int, int]] = {}
        for track_id, (x, y) in people.items():
            inside = cv2.pointPolygonTest(self.polygon, (float(x), float(y)), False) >= 0
            if inside:
                inside_ids.add(track_id)
                inside_people[track_id] = (int(x), int(y))

        # Recover a short ByteTrack ID switch by matching a new detection to a
        # recently missing track at a nearby foot point. Each old track can be
        # claimed only once per frame, preserving its dwell and alert state.
        claimed_old_ids: set[int] = set()
        for new_id, position in inside_people.items():
            if new_id in self.tracks:
                continue
            candidates: list[tuple[float, int]] = []
            for old_id, state in self.tracks.items():
                if old_id in inside_ids or old_id in claimed_old_ids or state.last_position is None:
                    continue
                if now - state.last_seen_at > self.stale_after_sec:
                    continue
                distance = float(np.hypot(position[0] - state.last_position[0],
                                          position[1] - state.last_position[1]))
                if distance <= self.id_switch_distance_px:
                    candidates.append((distance, old_id))
            if candidates:
                _, old_id = min(candidates)
                state = self.tracks.pop(old_id)
                self.tracks[new_id] = state
                if old_id in self._alerted:
                    self._alerted.remove(old_id)
                    self._alerted.add(new_id)
                claimed_old_ids.add(old_id)

        for track_id, position in inside_people.items():
            state = self.tracks.get(track_id)
            if state is None:
                state = TrackState(entered_at=now, last_seen_at=now, last_position=position)
                self.tracks[track_id] = state
            else:
                elapsed = max(0.0, now - state.last_seen_at)
                state.dwell_sec += min(elapsed, self.stale_after_sec)
                state.last_seen_at = now
                state.last_position = position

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
