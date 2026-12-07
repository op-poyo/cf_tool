from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

from db import sessions
from db.database import SCHEMA_PATH


class PracticeTest(unittest.TestCase):
    def test_ending_session_stops_timers_and_keeps_legacy_notes(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA_PATH.read_text())
        conn.execute("INSERT INTO sessions (id, handle, started_at, notes) VALUES (1, 'Demo', 10, 'keep')")
        self.assertEqual(sessions.get_active_session(conn, "demo")["id"], 1)
        running = sessions.add_attempt(conn, 1, 1, "A")
        paused = sessions.add_attempt(conn, 1, 1, "B")

        with patch("db.sessions.time.time", side_effect=[100, 105, 108, 110, 120, 121, 122]):
            sessions.start_timer(conn, running)
            sessions.start_timer(conn, paused)
            sessions.pause_timer(conn, paused)
            sessions.end_session(conn, 1)
            sessions.start_timer(conn, running)
            sessions.mark_solved(conn, running, None, "late")
            sessions.end_session(conn, 1, "overwritten")

        history = sessions.get_session_history(conn, "demo")
        self.assertEqual(history[["ended_at", "notes"]].values.tolist(), [[110, "keep"]])
        attempts = sessions.get_past_session_attempts(conn, "demo").set_index("id")
        self.assertEqual(attempts.loc[running, "active_seconds"], 10)
        self.assertEqual(attempts.loc[paused, "active_seconds"], 3)
        self.assertTrue((attempts.timer_state == sessions.TIMER_STOPPED).all())
        self.assertTrue((attempts.status == sessions.STATUS_IN_PROGRESS).all())
