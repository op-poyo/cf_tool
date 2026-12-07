import sys
import unittest
from unittest.mock import patch

from main import main


class LauncherTest(unittest.TestCase):
    @patch("main.subprocess.run")
    def test_launcher_uses_current_interpreter_and_returns_child_status(self, run):
        run.return_value.returncode = 7
        with patch.object(sys, "argv", ["main.py", "demo", "--refresh"]):
            self.assertEqual(main(), 7)
        command = run.call_args.args[0]
        self.assertEqual(command[:4], [sys.executable, "-m", "streamlit", "run"])
        self.assertEqual(command[5:], ["--server.address", "127.0.0.1", "--", "--handle", "demo", "--refresh"])
