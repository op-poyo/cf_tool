"""Glue between the CF API client and SQLite storage. This is the piece
that actually populates the schema: pulls from the API only when the
cache is stale, upserts into the tables, and handles the two failure
paths we designed -- invalid handle (caller should reprompt) and
transient API failure (fall back to existing cache if there is one).
"""

import time
import logging
import sqlite3

from db.database import (
    bump_data_revision, get_connection, get_last_refresh, is_stale, mark_refreshed,
    submission_ids_for_handle_sql,
)
from .client import APIRejection, CFClient
from .rate_limiter import IngestionError

logger = logging.getLogger(__name__)

GLOBAL_TTL_SECONDS = 86400   # contest list / problemset: refresh daily
USER_TTL_SECONDS = 3600      # per-user data: refresh hourly, or force-refresh on demand


# -- upserts ------------------------------------------------------------

def upsert_contests(conn: sqlite3.Connection, contests: list[dict]) -> None:
    now = int(time.time())
    rows = [
        {
            "id": c["id"],
            "name": c.get("name"),
            "phase": c.get("phase"),
            "type": c.get("type"),
            "start_time": c.get("startTimeSeconds"),
            "duration": c.get("durationSeconds"),
            "fetched_at": now,
        }
        for c in contests
    ]
    conn.executemany(
        """INSERT INTO contests (id, name, phase, type, start_time, duration, fetched_at)
           VALUES (:id, :name, :phase, :type, :start_time, :duration, :fetched_at)
           ON CONFLICT(id) DO UPDATE SET
             name=excluded.name, phase=excluded.phase, type=excluded.type,
             start_time=excluded.start_time, duration=excluded.duration,
             fetched_at=excluded.fetched_at""",
        rows,
    )


def upsert_problems_and_tags(conn: sqlite3.Connection, problems: list[dict], *, partial: bool = False) -> None:
    now = int(time.time())
    problem_rows, tag_rows, replace_tags = [], [], []
    for p in problems:
        contest_id, index = p.get("contestId"), p.get("index")
        if contest_id is None or index is None:
            continue  # problems with no contestId (pure problemset entries) aren't usable for per-contest analytics
        problem_rows.append(
            {
                "contest_id": contest_id,
                "problem_index": index,
                "name": p.get("name"),
                "rating": p.get("rating"),
                "fetched_at": now,
                "partial": partial,
            }
        )
        tags = p.get("tags") or []
        if tags or not partial:
            replace_tags.append({"contest_id": contest_id, "problem_index": index})
        for tag in tags:
            tag_rows.append({"contest_id": contest_id, "problem_index": index, "tag": tag})

    conn.executemany(
        """INSERT INTO problems (contest_id, problem_index, name, rating, fetched_at)
           VALUES (:contest_id, :problem_index, :name, :rating, :fetched_at)
           ON CONFLICT(contest_id, problem_index) DO UPDATE SET
             name=COALESCE(excluded.name, problems.name),
             rating=CASE WHEN :partial THEN COALESCE(excluded.rating, problems.rating)
                         ELSE excluded.rating END,
             fetched_at=excluded.fetched_at""",
        problem_rows,
    )
    # Simplest correct way to handle a problem's tag set changing: clear then reinsert.
    conn.executemany(
        "DELETE FROM problem_tags WHERE contest_id = :contest_id AND problem_index = :problem_index",
        replace_tags,
    )
    if tag_rows:
        conn.executemany(
            "INSERT OR IGNORE INTO problem_tags (contest_id, problem_index, tag) "
            "VALUES (:contest_id, :problem_index, :tag)",
            tag_rows,
        )


def insert_embedded_problems(conn: sqlite3.Connection, problems: list[dict]) -> None:
    now = int(time.time())
    for problem in problems:
        contest_id, index = problem["contestId"], problem["index"]
        inserted = conn.execute(
            """INSERT INTO problems (contest_id, problem_index, name, rating, fetched_at)
               VALUES (?, ?, ?, ?, ?) ON CONFLICT(contest_id, problem_index) DO NOTHING""",
            (contest_id, index, problem.get("name"), problem.get("rating"), now),
        )
        if inserted.rowcount:
            conn.executemany(
                "INSERT OR IGNORE INTO problem_tags (contest_id, problem_index, tag) VALUES (?, ?, ?)",
                ((contest_id, index, tag) for tag in (problem.get("tags") or [])),
            )


def _extract_embedded_problems(submissions: list[dict]) -> list[dict]:
    """Every submission embeds a full Problem object (including rating and
    tags when known). problemset.problems only covers the main problemset,
    not gym problems -- so without this, a gym attempt would have no
    rating anywhere in our data and would be silently invisible to the
    tag-weighting functions. Submissions are the one place gym problem
    metadata is actually available to us."""
    seen: dict[tuple, dict] = {}
    for s in submissions:
        p = s.get("problem") or {}
        contest_id, index = p.get("contestId"), p.get("index")
        if contest_id is None or index is None:
            continue
        seen.setdefault((contest_id, index), p)
    return list(seen.values())


def _backfill_missing_contest_problems(
    connection,
    client: CFClient,
    handle: str,
    progress_callback=None,
) -> bool:
    with connection() as conn:
        missing = conn.execute(
            f"""SELECT s.contest_id, retry.last_refreshed_at AS retry_at
                FROM submissions s
                LEFT JOIN cache_meta done ON done.key = 'contest_problems:' || s.contest_id
                LEFT JOIN cache_meta retry ON retry.key = 'standings_retry:' || s.contest_id
                WHERE s.submission_id IN ({submission_ids_for_handle_sql()})
                    AND s.contest_id IS NOT NULL AND done.key IS NULL
                GROUP BY s.contest_id, retry.last_refreshed_at
                ORDER BY MAX(s.creation_time) DESC""",
            (handle, handle),
        ).fetchall()
    retry_before = time.time() - GLOBAL_TTL_SECONDS
    pending = [row["contest_id"] for row in missing if row["retry_at"] is None or row["retry_at"] < retry_before]

    complete = len(pending) == len(missing)
    for i, contest_id in enumerate(pending, start=1):
        try:
            problems = client.get_contest_problems(contest_id)
        except (IngestionError, APIRejection) as exc:
            logger.warning("Couldn't backfill problem list for contest %s: %s", contest_id, exc)
            complete = False
            with connection() as conn:
                mark_refreshed(conn, f"standings_retry:{contest_id}")
        else:
            with connection() as conn:
                upsert_problems_and_tags(conn, problems, partial=True)
                mark_refreshed(conn, f"contest_problems:{contest_id}")
                bump_data_revision(conn, "shared")
        if progress_callback is not None:
            progress_callback(i, len(pending))
    return complete


def upsert_user_info(conn: sqlite3.Connection, handle: str, rating: int | None) -> None:
    now = int(time.time())
    conn.execute(
        """INSERT INTO users (handle, current_rating, last_synced_at) VALUES (?, ?, ?)
           ON CONFLICT(handle) DO UPDATE SET
             current_rating=excluded.current_rating, last_synced_at=excluded.last_synced_at""",
        (handle, rating, now),
    )


def upsert_rating_history(conn: sqlite3.Connection, handle: str, rating_changes: list[dict]) -> None:
    rows = [
        {
            "handle": handle,
            "contest_id": rc["contestId"],
            "rating_before": rc.get("oldRating"),
            "rating_after": rc.get("newRating"),
            "rank": rc.get("rank"),
            "rating_update_time": rc.get("ratingUpdateTimeSeconds"),
        }
        for rc in rating_changes
    ]
    conn.executemany(
        """INSERT INTO user_rating_history
             (handle, contest_id, rating_before, rating_after, rank, rating_update_time)
           VALUES (:handle, :contest_id, :rating_before, :rating_after, :rank, :rating_update_time)
           ON CONFLICT(handle, contest_id) DO UPDATE SET
             rating_before=excluded.rating_before, rating_after=excluded.rating_after,
             rank=excluded.rank, rating_update_time=excluded.rating_update_time""",
        rows,
    )


def upsert_submissions(conn: sqlite3.Connection, handle: str, submissions: list[dict]) -> None:
    handle = handle.lower()
    rows = []
    for s in submissions:
        problem = s.get("problem") or {}
        rows.append(
            {
                "submission_id": s["id"],
                "handle": handle,
                "contest_id": problem.get("contestId"),
                "problem_index": problem.get("index"),
                "verdict": s.get("verdict"),
                "creation_time": s["creationTimeSeconds"],
            }
        )
    conn.executemany(
        """INSERT INTO submissions
             (submission_id, handle, contest_id, problem_index, verdict, creation_time)
           VALUES (:submission_id, :handle, :contest_id, :problem_index, :verdict, :creation_time)
           ON CONFLICT(submission_id) DO UPDATE SET verdict=excluded.verdict""",
        rows,
    )
    conn.executemany(
        "INSERT OR IGNORE INTO submission_handles (handle, submission_id) VALUES (?, ?)",
        ((handle, row["submission_id"]) for row in rows),
    )


# -- orchestration --------------------------------------------------------

def sync_global_data(client: CFClient, force: bool = False, *, connection=get_connection) -> bool:
    """Refresh stale global snapshots. Return whether both are available and fresh."""
    with connection() as conn:
        refresh_contests = force or is_stale(conn, "global:contest_list", GLOBAL_TTL_SECONDS)
        refresh_problems = force or is_stale(conn, "global:problemset", GLOBAL_TTL_SECONDS)

    fresh = True
    for key, refresh, fetch, save in (
        ("global:contest_list", refresh_contests, client.get_contest_list, upsert_contests),
        ("global:problemset", refresh_problems, lambda: client.get_problemset_problems()["problems"],
         upsert_problems_and_tags),
    ):
        if not refresh:
            continue
        try:
            data = fetch()
        except (IngestionError, APIRejection) as exc:
            logger.warning("Couldn't refresh %s, keeping cached data: %s", key, exc)
            fresh = False
        else:
            with connection() as conn:
                save(conn, data)
                mark_refreshed(conn, key)
                bump_data_revision(conn, "shared")
    return fresh


def sync_user_data(
    client: CFClient,
    handle: str,
    force: bool = False,
    backfill_progress_callback=None,
    *,
    connection=get_connection,
) -> tuple[bool, bool]:
    """Return (fresh user data, complete contest backfill)."""
    handle = handle.lower()
    cache_key = f"user:{handle}"
    with connection() as conn:
        last_refresh = conn.execute(
            "SELECT MAX(last_refreshed_at) FROM cache_meta WHERE key = ? COLLATE NOCASE",
            (cache_key,),
        ).fetchone()[0]
    if not force and last_refresh is not None and time.time() - last_refresh <= USER_TTL_SECONDS:
        return True, _backfill_missing_contest_problems(
            connection, client, handle, progress_callback=backfill_progress_callback
        )

    try:
        info = client.get_user_info(handle)
        rating_changes = client.get_user_rating(handle)
        submissions = client.get_user_status(handle)
    except (IngestionError, APIRejection) as exc:
        if last_refresh is None:
            raise IngestionError(f"Couldn't refresh user data: {exc}") from exc
        logger.warning("Couldn't refresh data for %s, using cached data: %s", handle, exc)
        return False, True

    with connection() as conn:
        upsert_user_info(conn, handle, info.get("rating"))
        upsert_rating_history(conn, handle, rating_changes)
        insert_embedded_problems(conn, _extract_embedded_problems(submissions))
        upsert_submissions(conn, handle, submissions)
        mark_refreshed(conn, cache_key)
        bump_data_revision(conn, "shared")

    complete = _backfill_missing_contest_problems(
        connection, client, handle, progress_callback=backfill_progress_callback
    )
    return True, complete


def sync_all(
    client: CFClient,
    handle: str,
    force: bool = False,
    backfill_progress_callback=None,
    *,
    connection=get_connection,
) -> None:
    sync_global_data(client, force=force, connection=connection)
    sync_user_data(
        client, handle, force=force, backfill_progress_callback=backfill_progress_callback,
        connection=connection,
    )
