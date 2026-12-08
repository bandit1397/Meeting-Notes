"""SQLite storage."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS meeting (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    audio_path TEXT NOT NULL,
    duration_s REAL,
    num_speakers INTEGER,
    status TEXT NOT NULL DEFAULT 'queued',   -- queued | transcribing | diarizing | done | error
    progress REAL NOT NULL DEFAULT 0,
    error TEXT,
    stt_model TEXT,
    summary_md TEXT
);
CREATE TABLE IF NOT EXISTS segment (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL REFERENCES meeting(id) ON DELETE CASCADE,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    speaker TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS speaker (
    meeting_id INTEGER NOT NULL REFERENCES meeting(id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    name TEXT NOT NULL,
    PRIMARY KEY (meeting_id, label)
);
CREATE INDEX IF NOT EXISTS idx_segment_meeting ON segment(meeting_id, start_s);
"""


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()

    def _q(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(sql, args)
            rows = [dict(r) for r in cur.fetchall()]
            self._conn.commit()
            return rows

    # meetings
    def create_meeting(self, title: str, audio_path: str, num_speakers: int | None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO meeting(title, created_at, audio_path, num_speakers) VALUES (?,?,?,?)",
                (title, datetime.now().isoformat(timespec="seconds"), audio_path, num_speakers),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_meetings(self) -> list[dict]:
        return self._q(
            "SELECT id, title, created_at, duration_s, status, progress, error FROM meeting ORDER BY id DESC"
        )

    def get_meeting(self, mid: int) -> dict | None:
        rows = self._q("SELECT * FROM meeting WHERE id=?", (mid,))
        return rows[0] if rows else None

    def update_meeting(self, mid: int, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self._q(f"UPDATE meeting SET {cols} WHERE id=?", (*fields.values(), mid))

    def delete_meeting(self, mid: int) -> None:
        self._q("DELETE FROM meeting WHERE id=?", (mid,))

    # segments / speakers
    def replace_segments(self, mid: int, utterances: list) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM segment WHERE meeting_id=?", (mid,))
            self._conn.execute("DELETE FROM speaker WHERE meeting_id=?", (mid,))
            self._conn.executemany(
                "INSERT INTO segment(meeting_id, start_s, end_s, speaker, text) VALUES (?,?,?,?,?)",
                [(mid, u.start, u.end, u.speaker, u.text) for u in utterances],
            )
            labels = sorted({u.speaker for u in utterances})
            self._conn.executemany(
                "INSERT INTO speaker(meeting_id, label, name) VALUES (?,?,?)",
                [(mid, lab, f"화자 {i + 1}") for i, lab in enumerate(labels)],
            )
            self._conn.commit()

    def segments(self, mid: int) -> list[dict]:
        return self._q(
            "SELECT id, start_s, end_s, speaker, text FROM segment WHERE meeting_id=? ORDER BY start_s", (mid,)
        )

    def speakers(self, mid: int) -> dict[str, str]:
        return {r["label"]: r["name"] for r in self._q("SELECT label, name FROM speaker WHERE meeting_id=?", (mid,))}

    def rename_speaker(self, mid: int, label: str, name: str) -> None:
        self._q("UPDATE speaker SET name=? WHERE meeting_id=? AND label=?", (name, mid, label))

    def update_segment(self, mid: int, sid: int, text: str | None = None, speaker: str | None = None) -> None:
        if text is not None:
            self._q("UPDATE segment SET text=? WHERE id=? AND meeting_id=?", (text, sid, mid))
        if speaker is not None:
            self._q("UPDATE segment SET speaker=? WHERE id=? AND meeting_id=?", (speaker, sid, mid))
