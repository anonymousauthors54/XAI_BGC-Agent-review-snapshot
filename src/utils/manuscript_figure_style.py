"""Shared visual system for the manuscript's interaction-trace figures."""

from __future__ import annotations

from typing import Any

INTERACTION_TRACE_COLORS = (
    "#1565C0",
    "#D55E00",
    "#009E73",
    "#7A5195",
    "#6B7280",
)


def apply_interaction_trace_style(rc_params: dict[str, Any]) -> None:
    """Apply the typography shared by Study 1 and Study 2 trace figures."""
    rc_params.update(
        {
            "font.family": "serif",
            "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
            "text.color": "#000000",
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "legend.labelcolor": "#000000",
        }
    )
