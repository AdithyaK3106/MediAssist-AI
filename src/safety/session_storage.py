"""
session_storage.py
==================
Lightweight, zero-dependency SQLite session persistence for MediAssist AI.
Persists SharedPatientContext and multi-turn dialogue memory across server restarts.
Database path: data/mediassist_sessions.db
"""

import json
import sqlite3
import time
from pathlib import Path
from typing import Optional, Dict, Any, List
import threading

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "mediassist_sessions.db"

class SQLiteSessionStorage:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, db_path: Optional[Path] = None):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(SQLiteSessionStorage, cls).__new__(cls)
                cls._instance.db_path = Path(db_path) if db_path else DB_PATH
                cls._instance.db_path.parent.mkdir(parents=True, exist_ok=True)
                cls._instance._init_db()
            return cls._instance

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS patient_contexts (
                    session_id TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS triage_sessions (
                    session_id TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    message TEXT NOT NULL,
                    payload_json TEXT,
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_history(session_id, channel_id)")
            conn.commit()

    # ── PATIENT CONTEXT PERSISTENCE ───────────────────────────────────────────
    def save_context(self, session_id: str, context_dict: Dict[str, Any]):
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO patient_contexts (session_id, data_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, json.dumps(context_dict), time.time())
            )
            conn.commit()

    def load_context(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT data_json FROM patient_contexts WHERE session_id = ?", (session_id,))
            row = cur.fetchone()
            if row:
                try:
                    return json.loads(row["data_json"])
                except Exception:
                    return None
        return None

    def delete_context(self, session_id: str):
        with self._get_connection() as conn:
            conn.execute("DELETE FROM patient_contexts WHERE session_id = ?", (session_id,))
            conn.commit()

    def clear_all_contexts(self):
        with self._get_connection() as conn:
            conn.execute("DELETE FROM patient_contexts")
            conn.commit()

    # ── TRIAGE MULTI-TURN MEMORY PERSISTENCE ──────────────────────────────────
    def save_triage_session(self, session_id: str, session_dict: Dict[str, Any]):
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO triage_sessions (session_id, data_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, json.dumps(session_dict), time.time())
            )
            conn.commit()

    def load_triage_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT data_json FROM triage_sessions WHERE session_id = ?", (session_id,))
            row = cur.fetchone()
            if row:
                try:
                    return json.loads(row["data_json"])
                except Exception:
                    return None
        return None

    def delete_triage_session(self, session_id: str):
        with self._get_connection() as conn:
            conn.execute("DELETE FROM triage_sessions WHERE session_id = ?", (session_id,))
            conn.commit()

    def clear_all_triage_sessions(self):
        with self._get_connection() as conn:
            conn.execute("DELETE FROM triage_sessions")
            conn.commit()

    # ── CHAT MESSAGE LOGGING & REPLAY ─────────────────────────────────────────
    def log_message(
        self,
        session_id: str,
        channel_id: str,
        sender: str,
        message: str,
        payload: Optional[Dict[str, Any]] = None
    ):
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO chat_history (session_id, channel_id, sender, message, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, channel_id, sender, message, json.dumps(payload) if payload else None, time.time())
            )
            conn.commit()

    def get_chat_history(self, session_id: str, channel_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cur = conn.cursor()
            if channel_id:
                cur.execute(
                    """
                    SELECT channel_id, sender, message, payload_json, created_at
                    FROM chat_history
                    WHERE session_id = ? AND channel_id = ?
                    ORDER BY id ASC LIMIT ?
                    """,
                    (session_id, channel_id, limit)
                )
            else:
                cur.execute(
                    """
                    SELECT channel_id, sender, message, payload_json, created_at
                    FROM chat_history
                    WHERE session_id = ?
                    ORDER BY id ASC LIMIT ?
                    """,
                    (session_id, limit)
                )
            rows = cur.fetchall()
            return [
                {
                    "channel_id": r["channel_id"],
                    "sender": r["sender"],
                    "message": r["message"],
                    "payload": json.loads(r["payload_json"]) if r["payload_json"] else None,
                    "created_at": r["created_at"]
                }
                for r in rows
            ]

    def reset_all(self, session_id: str):
        with self._get_connection() as conn:
            conn.execute("DELETE FROM patient_contexts WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM triage_sessions WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
            conn.commit()
