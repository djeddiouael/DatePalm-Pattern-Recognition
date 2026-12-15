"""Persistent analysis history — SQLite storage.

One row per completed analysis (single-image or batch). Stores only what is
needed to review past runs: timestamp, file name, model, gate status,
prediction, latency, match status and rejection reasons. No personal data,
no image payloads.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from . import model_loader

DB_PATH = model_loader.DEMO_DIR / "data" / "history.db"
_LOCK = threading.Lock()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    filename TEXT,
    model TEXT,
    gate_status TEXT,
    prediction TEXT,
    class_idx INTEGER,
    latency_ms REAL,
    match_status TEXT,
    match_detail TEXT,
    reasons TEXT,
    source TEXT DEFAULT 'single'
);
"""


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.execute(_SCHEMA)
    return c


def record(
    filename: str,
    model: str,
    gate_status: str,
    prediction: str | None,
    class_idx: int | None,
    latency_ms: float | None,
    match: dict | None = None,
    reasons: list | None = None,
    source: str = "single",
) -> None:
    """Append one analysis record. Never raises — history must not break UX."""
    try:
        with _LOCK, _conn() as c:
            c.execute(
                "INSERT INTO analyses (ts, filename, model, gate_status, "
                "prediction, class_idx, latency_ms, match_status, "
                "match_detail, reasons, source) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    filename, model, gate_status, prediction, class_idx,
                    latency_ms,
                    (match or {}).get("status"),
                    json.dumps(match, ensure_ascii=False) if match else None,
                    json.dumps(reasons or [], ensure_ascii=False),
                    source,
                ),
            )
    except Exception:
        pass


def recent(limit: int = 200) -> list[dict]:
    """Return recent analyses, newest first."""
    try:
        with _LOCK, _conn() as c:
            c.row_factory = sqlite3.Row
            rows = c.execute(
                "SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["reasons"] = json.loads(d["reasons"] or "[]")
            d["match_detail"] = json.loads(d["match_detail"]) if d["match_detail"] else None
            out.append(d)
        return out
    except Exception:
        return []


def delete(ids: list[int]) -> int:
    """Delete specific rows by id. Returns number of rows removed."""
    if not ids:
        return 0
    try:
        with _LOCK, _conn() as c:
            marks = ",".join("?" for _ in ids)
            cur = c.execute(f"DELETE FROM analyses WHERE id IN ({marks})", ids)
            return cur.rowcount
    except Exception:
        return 0


def clear_all() -> int:
    """Delete every row. Returns number of rows removed."""
    try:
        with _LOCK, _conn() as c:
            cur = c.execute("DELETE FROM analyses")
            return cur.rowcount
    except Exception:
        return 0


def count() -> int:
    try:
        with _LOCK, _conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM analyses").fetchone()[0])
    except Exception:
        return 0
