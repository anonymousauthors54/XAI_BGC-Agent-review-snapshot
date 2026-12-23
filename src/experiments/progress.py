"""Low-noise progress reporting for long-running experiment conditions."""

from __future__ import annotations

import math
import os
import sys
import time
from typing import TextIO


def progress_interval_seconds() -> float:
    """Return the heartbeat interval configured for streamed runner output."""
    raw = os.getenv("XAI_BGC_PROGRESS_INTERVAL_SECONDS", "15")
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            "XAI_BGC_PROGRESS_INTERVAL_SECONDS must be a positive number"
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("XAI_BGC_PROGRESS_INTERVAL_SECONDS must be positive")
    return value


class ProgressReporter:
    """Print periodic, pipe-friendly progress heartbeats for one condition.

    A line-oriented heartbeat is intentional: the notebook streams subprocess
    stdout line by line, so a carriage-return progress bar would remain buffered
    until the child process exits.
    """

    def __init__(
        self,
        *,
        label: str,
        total: int,
        interval_seconds: float | None = None,
        stream: TextIO | None = None,
    ) -> None:
        if total < 0:
            raise ValueError("total must be non-negative")
        self.label = label
        self.total = total
        self.interval_seconds = (
            progress_interval_seconds()
            if interval_seconds is None
            else float(interval_seconds)
        )
        if not math.isfinite(self.interval_seconds) or self.interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.stream = stream or sys.stdout
        self.started = time.monotonic()
        self._last_report = self.started - self.interval_seconds

    def update(
        self,
        completed: int,
        *,
        api_calls: int = 0,
        cache_hits: int = 0,
        force: bool = False,
    ) -> None:
        """Report progress when due, or always for the final item."""
        now = time.monotonic()
        if (
            not force
            and completed < self.total
            and now - self._last_report < self.interval_seconds
        ):
            return
        elapsed = max(now - self.started, 1e-9)
        rate = completed / elapsed
        remaining = max(self.total - completed, 0)
        eta = remaining / rate if rate > 0 else float("inf")
        eta_text = "unknown" if eta == float("inf") else f"{eta:.0f}s"
        percent = 100.0 if self.total == 0 else 100.0 * completed / self.total
        print(
            f"[progress] {self.label}: {completed}/{self.total} rows "
            f"({percent:.1f}%); "
            f"elapsed={elapsed:.0f}s rate={rate:.2f}/s eta={eta_text}; "
            f"api_calls={api_calls} cache_hits={cache_hits}",
            file=self.stream,
            flush=True,
        )
        self._last_report = now
