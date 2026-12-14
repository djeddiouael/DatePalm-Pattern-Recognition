"""Session activity tracker for the monitoring dashboard.

Counts real inference events performed during this browser session —
gate outcomes and predictions — stored in ``st.session_state``. Nothing is
persisted across sessions and nothing is fabricated: counters only move
when the user actually runs an analysis.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

_KEY = "dpr_activity"


def _state() -> dict[str, Any]:
    return st.session_state.setdefault(_KEY, {
        "analyses": 0,
        "accepted": 0,
        "uncertain": 0,
        "rejected": 0,
        "predictions": {0: 0, 1: 0, 2: 0},
        "last": None,
    })


def record(gate_status: str, result: dict | None = None) -> None:
    """Record one completed analysis (gate outcome + optional prediction)."""
    a = _state()
    a["analyses"] += 1
    key = gate_status.lower()
    if key in ("accepted", "uncertain", "rejected"):
        a[key] += 1
    if result is not None:
        idx = int(result.get("class_idx", -1))
        if idx in a["predictions"]:
            a["predictions"][idx] += 1
        a["last"] = {
            "class_idx": idx,
            "class_name": result.get("class_name", ""),
            "model": result.get("model_display", ""),
            "latency_ms": result.get("inference_time_ms"),
            "gate": gate_status,
        }


def snapshot() -> dict[str, Any]:
    """Read-only copy of the current activity counters."""
    a = _state()
    return {
        "analyses": a["analyses"],
        "accepted": a["accepted"],
        "uncertain": a["uncertain"],
        "rejected": a["rejected"],
        "predictions": dict(a["predictions"]),
        "last": dict(a["last"]) if a["last"] else None,
    }
