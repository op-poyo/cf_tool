from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from db.database import get_connection, get_last_refresh, init_db, mark_refreshed, submission_ids_for_handle_sql
from ingestion.client import APIRejection, CFClient, InvalidHandleError
from ingestion.rate_limiter import IngestionError
from ingestion.sync import sync_global_data, sync_user_data, upsert_problems_and_tags, upsert_submissions


def submission(submission_id, contest_id, **metadata):
    return {
        "id": submission_id,
        "creationTimeSeconds": submission_id,
        "verdict": "OK",
        "problem": {"contestId": contest_id, "index": "A", **metadata},
    }


class RefreshTest(unittest.TestCase):
    def setUp(self):
        temp_dir = TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name) / "test.db"
        init_db(path)
        self.connect = partial(get_connection, path)
        self.client = Mock(spec=CFClient)
        self.client.get_user_info.return_value = {"handle": "Demo", "rating": 1200}
        self.client.get_user_rating.return_value = []
        self.client.get_user_status.return_value = []
        self.client.get_contest_list.return_value = [{"id": 1}]
        self.client.get_problemset_problems.return_value = {"problems": []}

    def test_cached_user_info_outage_and_uncached_failure(self):
        with self.connect() as conn:
            mark_refreshed(conn, "user:Demo")
        self.client.get_user_info.side_effect = IngestionError("offline")
        self.assertEqual(sync_user_data(self.client, "DEMO", force=True, connection=self.connect), (False, True))
        self.client.get_user_rating.assert_not_called()
        with self.assertRaises(IngestionError):
            sync_user_data(self.client, "other", connection=self.connect)

    def test_backfill_failure_does_not_rollback_submissions_and_is_deferred(self):
        self.client.get_user_status.return_value = [submission(10, 1)]
        self.client.get_contest_problems.side_effect = APIRejection("contest not found")
        self.assertEqual(sync_user_data(self.client, "Demo", connection=self.connect), (True, False))
        self.assertEqual(sync_user_data(self.client, "Demo", connection=self.connect), (True, False))
        self.client.get_contest_problems.assert_called_once_with(1)
        with self.connect() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM submissions").fetchone()[0], 1)
            self.assertIsNotNone(get_last_refresh(conn, "user:demo"))
            self.assertIsNone(get_last_refresh(conn, "contest_problems:1"))

    def test_network_runs_outside_write_transactions_and_backfill_can_resume(self):
        self.client.get_user_status.return_value = [submission(10, 1), submission(20, 2)]

        def check_writer():
            with self.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")

        def fetch_problemset():
            check_writer()
            return {"problems": []}

        def fetch_standings(contest_id):
            check_writer()
            return [{"contestId": contest_id, "index": "A"}]

        self.client.get_problemset_problems.side_effect = fetch_problemset
        self.client.get_contest_problems.side_effect = fetch_standings
        self.assertTrue(sync_global_data(self.client, connection=self.connect))
        with self.assertRaises(InterruptedError):
            sync_user_data(
                self.client, "Demo", connection=self.connect,
                backfill_progress_callback=Mock(side_effect=InterruptedError),
            )
        with self.connect() as conn:
            self.assertIsNotNone(get_last_refresh(conn, "contest_problems:2"))
            self.assertIsNone(get_last_refresh(conn, "contest_problems:1"))
        self.assertEqual(sync_user_data(self.client, "Demo", connection=self.connect), (True, True))
        self.client.get_user_status.assert_called_once()
        self.assertEqual([call.args[0] for call in self.client.get_contest_problems.call_args_list], [2, 1])

    def test_partial_problem_data_preserves_known_rating_and_tags(self):
        with self.connect() as conn:
            upsert_problems_and_tags(conn, [{"contestId": 1, "index": "A", "rating": 1600, "tags": ["dp"]}])
        self.client.get_user_status.return_value = [submission(10, 1)]
        self.client.get_contest_problems.return_value = [{"contestId": 1, "index": "A", "tags": []}]
        sync_user_data(self.client, "demo", connection=self.connect)
        with self.connect() as conn:
            self.assertEqual(conn.execute("SELECT rating FROM problems").fetchone()[0], 1600)
            self.assertEqual(conn.execute("SELECT tag FROM problem_tags").fetchone()[0], "dp")

    def test_legacy_submission_and_shared_id_memberships(self):
        with self.connect() as conn:
            conn.execute("INSERT INTO submissions VALUES (10, 'Demo', 1, 'A', 'WRONG_ANSWER', 10)")
            upsert_submissions(conn, "DEMO", [submission(10, 1)])
            upsert_submissions(conn, "Teammate", [submission(10, 1)])
            upsert_submissions(conn, "other", [submission(20, 2)])
            for handle in ("demo", "teammate"):
                rows = conn.execute(
                    f"SELECT submission_id, verdict FROM submissions WHERE submission_id IN ({submission_ids_for_handle_sql()})",
                    (handle, handle),
                ).fetchall()
                self.assertEqual([tuple(row) for row in rows], [(10, "OK")])
            self.assertEqual(conn.execute("SELECT handle FROM submissions WHERE submission_id=10").fetchone()[0], "Demo")


class ClientTest(unittest.TestCase):
    @patch("ingestion.client.requests.get")
    def test_only_user_endpoints_report_invalid_handles(self, get):
        response = get.return_value
        response.status_code = 400
        response.json.return_value = {"status": "FAILED", "comment": "handle: User not found"}
        client = CFClient()
        client._limiter = Mock()
        with self.assertRaises(InvalidHandleError):
            client.get_user_info("missing")
        response.json.return_value = {"status": "FAILED", "comment": "contestId: Contest not found"}
        with self.assertRaises(APIRejection):
            client.get_contest_problems(1)

    @patch("ingestion.rate_limiter.time.sleep")
    @patch("ingestion.client.requests.get")
    def test_malformed_json_is_retried(self, get, _sleep):
        response = get.return_value
        response.status_code = 200
        response.json.side_effect = [ValueError("not JSON"), {"status": "OK", "result": [{"handle": "demo"}]}]
        client = CFClient()
        client._limiter = Mock()
        self.assertEqual(client.get_user_info("demo"), {"handle": "demo"})
        self.assertEqual(get.call_count, 2)
