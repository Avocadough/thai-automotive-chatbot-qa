"""Phase 4: SQLite Persistent Session Store & HITL Staff Handoff Queue (PDPA-safe)."""
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional
import uuid

from app.thai_normalizer import mask_pii


class SessionStore:
    """Persistent store for customer chat sessions, PDPA-masked logs, and HITL handoff tickets."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                channel TEXT NOT NULL DEFAULT 'web',
                mode TEXT NOT NULL DEFAULT 'BOT_ACTIVE',
                bot_operating_mode TEXT NOT NULL DEFAULT 'auto',
                latest_state_json TEXT,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content_raw TEXT NOT NULL,
                content_masked TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS handoff_tickets (
                ticket_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open',
                reason TEXT,
                commercial_json TEXT,
                vehicle_card_json TEXT,
                draft_reply TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def get_or_create_session(self, session_id: str, channel: str = "web", operating_mode: str = "auto") -> Dict[str, Any]:
        row = self.conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if row:
            return dict(row)
        self.conn.execute(
            "INSERT INTO sessions (session_id, channel, mode, bot_operating_mode) VALUES (?, ?, 'BOT_ACTIVE', ?)",
            (session_id, channel, operating_mode),
        )
        self.conn.commit()
        return dict(self.conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone())

    def set_session_mode(self, session_id: str, mode: str) -> None:
        self.conn.execute(
            "UPDATE sessions SET mode = ?, updated_at = CURRENT_TIMESTAMP WHERE session_id = ?",
            (mode, session_id),
        )
        self.conn.commit()

    def set_operating_mode(self, session_id: str, op_mode: str) -> None:
        self.conn.execute(
            "UPDATE sessions SET bot_operating_mode = ?, updated_at = CURRENT_TIMESTAMP WHERE session_id = ?",
            (op_mode, session_id),
        )
        self.conn.commit()

    def save_state(self, session_id: str, state: Dict[str, Any]) -> None:
        self.conn.execute(
            "UPDATE sessions SET latest_state_json = ?, updated_at = CURRENT_TIMESTAMP WHERE session_id = ?",
            (json.dumps(state, ensure_ascii=False), session_id),
        )
        self.conn.commit()

    def append_message(self, session_id: str, role: str, content: str) -> None:
        masked = mask_pii(content)
        self.conn.execute(
            "INSERT INTO messages (session_id, role, content_raw, content_masked) VALUES (?, ?, ?, ?)",
            (session_id, role, content, masked),
        )
        self.conn.commit()

    def get_history(self, session_id: str, masked: bool = False) -> List[Dict[str, str]]:
        col = "content_masked" if masked else "content_raw"
        rows = self.conn.execute(
            f"SELECT role, {col} as content FROM messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in rows]

    def create_handoff_ticket(
        self,
        session_id: str,
        reason: str,
        commercial: List[str],
        vehicle_card: Dict[str, Any],
        draft_reply: str,
    ) -> str:
        tid = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        self.conn.execute(
            """INSERT INTO handoff_tickets
               (ticket_id, session_id, status, reason, commercial_json, vehicle_card_json, draft_reply)
               VALUES (?, ?, 'open', ?, ?, ?, ?)""",
            (
                tid,
                session_id,
                reason,
                json.dumps(commercial, ensure_ascii=False),
                json.dumps(vehicle_card, ensure_ascii=False),
                draft_reply,
            ),
        )
        self.conn.commit()
        return tid

    def list_handoffs(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM handoff_tickets ORDER BY created_at DESC LIMIT 50"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["commercial"] = json.loads(d.pop("commercial_json") or "[]")
            d["vehicle_card"] = json.loads(d.pop("vehicle_card_json") or "{}")
            out.append(d)
        return out

    def update_ticket_status(self, ticket_id: str, status: str) -> Optional[Dict[str, Any]]:
        self.conn.execute("UPDATE handoff_tickets SET status = ? WHERE ticket_id = ?", (status, ticket_id))
        self.conn.commit()
        row = self.conn.execute("SELECT * FROM handoff_tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        return dict(row) if row else None
