from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from db import database
from fixtures.generate_fixtures import HANDLE, load


class DashboardTest(unittest.TestCase):
    def test_fixture_dashboard_loads(self):
        temp_dir = TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name) / "test.db"
        database.init_db(path)
        connect = partial(database.get_connection, path)
        with connect() as conn:
            load(conn, HANDLE)

        app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
        app = AppTest.from_file(str(app_path))
        with patch.object(database, "get_connection", connect):
            app.run()
            self.assertEqual(app.title[0].value, "Codeforces Analytics")
            self.assertIn("Enter a handle", app.info[0].value)
            app.session_state.handle = HANDLE
            app.session_state.data_loaded = True
            app.run()
        self.assertEqual([element.message for element in app.exception], [])
        self.assertEqual([element.value for element in app.error], [])
        self.assertEqual(len(app.tabs), 9)
        self.assertEqual(app.tabs[6].label, "Practice Session")
