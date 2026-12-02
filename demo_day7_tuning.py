"""Offline check for Day 7 ID recovery and alert debounce behavior."""

import json

from decision_rules import AlertDebouncer, DecisionThresholds, evaluate_queue
from queue_dwell import QueueDwellMonitor


roi = [(0, 0), (100, 0), (100, 100), (0, 100)]
monitor = QueueDwellMonitor(roi, stale_after_sec=3.0, id_switch_distance_px=25.0)
monitor.update({101: (50, 80)}, now=0.0)
monitor.update({}, now=1.0)  # brief detector miss
recovered = monitor.update({909: (54, 82)}, now=2.0)  # ByteTrack assigned a new ID
assert recovered["queue_length"] == 1
assert recovered["avg_wait_sec"] == 2.0
assert 909 in monitor.tracks and 101 not in monitor.tracks

debouncer = AlertDebouncer(enter_frames=3, clear_frames=2)
thresholds = DecisionThresholds(queue_warning=2, queue_critical=5)
queue_alerts = []
for frame in range(3):
    decision = evaluate_queue({"queue_length": 2, "avg_wait_sec": 0, "alerts": []},
                              thresholds, frame)
    queue_alerts.append(debouncer.update(decision["alerts"]))
assert queue_alerts[0] == [] and queue_alerts[1] == []
assert len(queue_alerts[2]) == 1 and queue_alerts[2][0]["type"] == "queue_threshold"

still_active = evaluate_queue({"queue_length": 2, "avg_wait_sec": 0, "alerts": []}, thresholds, 3)
assert debouncer.update(still_active["alerts"]) == []  # no repeated alert
clear = evaluate_queue({"queue_length": 0, "avg_wait_sec": 0, "alerts": []}, thresholds, 4)
debouncer.update(clear["alerts"])
debouncer.update(clear["alerts"])  # re-arm after two clear frames
realert = []
for frame in range(3):
    decision = evaluate_queue({"queue_length": 2, "avg_wait_sec": 0, "alerts": []},
                              thresholds, frame + 5)
    realert.extend(debouncer.update(decision["alerts"]))
assert len(realert) == 1

print(json.dumps({
    "id_switch_recovered": True,
    "dwell_sec_preserved": recovered["avg_wait_sec"],
    "alert_emitted_after_frames": 3,
    "repeated_alert_suppressed": True,
    "alert_rearmed_after_clear_frames": 2,
    "alert_emitted_again": len(realert) == 1,
}, indent=2))
