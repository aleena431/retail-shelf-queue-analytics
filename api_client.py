"""Small JSON-only HTTP client for the central queue metrics API."""

from __future__ import annotations

import json
import logging
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


LOGGER = logging.getLogger(__name__)
METRIC_FIELDS = (
    "schema_version", "timestamp_utc", "frame_index", "queue_length",
    "avg_wait_sec", "status", "recommendation", "rule_hits", "alerts",
    "source", "media_time_sec", "privacy_blurred_regions", "module", "spatial_metrics",
)


class MetricsApiClient:
    """Post only allow-listed metric fields; never sends frame or image bytes."""

    def __init__(self, endpoint: str, timeout_sec: float = 2.0,
                 retry_interval_sec: float = 5.0) -> None:
        self.endpoint = endpoint
        self.timeout_sec = timeout_sec
        self.retry_interval_sec = retry_interval_sec
        self._retry_after = 0.0
        self.last_success: bool | None = None
        self.last_error: str | None = None

    def send(self, metrics: dict[str, Any]) -> bool:
        now = time.monotonic()
        if now < self._retry_after:
            self.last_success = False
            return False
        payload = {key: metrics[key] for key in METRIC_FIELDS if key in metrics}
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request = Request(self.endpoint, data=body, headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        }, method="POST")
        try:
            with urlopen(request, timeout=self.timeout_sec) as response:
                if not 200 <= response.status < 300:
                    raise RuntimeError(f"metrics API returned HTTP {response.status}")
                response.read()
            self.last_success = True
            self.last_error = None
            self._retry_after = 0.0
            return True
        except (HTTPError, URLError, TimeoutError, RuntimeError, OSError) as exc:
            self.last_success = False
            self.last_error = str(exc)
            self._retry_after = time.monotonic() + self.retry_interval_sec
            LOGGER.warning("Could not deliver queue metrics to %s: %s", self.endpoint, exc)
            return False
