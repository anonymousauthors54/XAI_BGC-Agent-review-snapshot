"""Test bounded progress reporting for long experiment conditions."""

from __future__ import annotations

import io

import pytest

from src.experiments.progress import ProgressReporter, progress_interval_seconds


def test_progress_reporter_emits_pipe_friendly_heartbeat() -> None:
    stream = io.StringIO()
    reporter = ProgressReporter(
        label="BGC demo", total=4, interval_seconds=1, stream=stream
    )

    reporter.update(1, api_calls=2, cache_hits=3)

    output = stream.getvalue()
    assert "[progress] BGC demo: 1/4 rows" in output
    assert "api_calls=2 cache_hits=3" in output


def test_progress_reporter_rejects_invalid_interval() -> None:
    with pytest.raises(ValueError, match="interval_seconds must be positive"):
        ProgressReporter(label="demo", total=1, interval_seconds=0)


def test_progress_interval_environment_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_BGC_PROGRESS_INTERVAL_SECONDS", "invalid")
    with pytest.raises(ValueError, match="must be a positive number"):
        progress_interval_seconds()
