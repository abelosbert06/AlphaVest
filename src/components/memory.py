import sqlite3
import json
from typing import Dict, Any, List
from config import SQLITE_DB_PATH


class MemoryManager:
    """
    Manages short-term conversation context, persistent SQLite chat history,
    and long-term investor profile/preferences.
    """
    def __init__(self, db_path: str = SQLITE_DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Conversations table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Investor profiles table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS investor_profiles (
                    user_id TEXT PRIMARY KEY,
                    client_name TEXT,
                    risk_profile TEXT,
                    preferred_industries TEXT,
                    investment_goals TEXT,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

    def add_message(self, session_id: str, role: str, content: str):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO conversations (session_id, role, content) VALUES (?, ?, ?)",
                (session_id, role, content)
            )
            conn.commit()

    def get_conversation_history(self, session_id: str, limit: int = 20) -> List[Dict[str, str]]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT role, content FROM conversations WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit)
            )
            rows = cursor.fetchall()
            return [{"role": r[0], "content": r[1]} for r in reversed(rows)]

    def clear_session(self, session_id: str):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
            conn.commit()

    def get_sessions(self) -> List[str]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT DISTINCT session_id FROM conversations ORDER BY id DESC")
            return [row[0] for row in cursor.fetchall()]

    def save_investor_profile(self, user_id: str, client_name: str, risk_profile: str, preferred_industries: List[str], investment_goals: str):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO investor_profiles (user_id, client_name, risk_profile, preferred_industries, investment_goals, updated_at)
                VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    client_name=excluded.client_name,
                    risk_profile=excluded.risk_profile,
                    preferred_industries=excluded.preferred_industries,
                    investment_goals=excluded.investment_goals,
                    updated_at=CURRENT_TIMESTAMP
            """, (user_id, client_name, risk_profile, json.dumps(preferred_industries), investment_goals))
            conn.commit()

    def get_investor_profile(self, user_id: str = "default_user") -> Dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT client_name, risk_profile, preferred_industries, investment_goals FROM investor_profiles WHERE user_id = ?", (user_id,))
            row = cursor.fetchone()
            if row:
                return {
                    "client_name": row[0] or "Valued Investor",
                    "risk_profile": row[1] or "Moderate",
                    "preferred_industries": json.loads(row[2]) if row[2] else ["Technology", "Semiconductors"],
                    "investment_goals": row[3] or "Long-term growth"
                }
            return {
                "client_name": "Valued Investor",
                "risk_profile": "Moderate",
                "preferred_industries": ["Technology", "Semiconductors"],
                "investment_goals": "Long-term capital growth with manageable risk"
            }
