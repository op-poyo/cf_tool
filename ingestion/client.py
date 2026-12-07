"""Thin wrapper around the public Codeforces API.

Every method goes through the shared RateLimiter and call_with_retry so
callers never have to think about throttling.
"""

import requests
import logging

from .rate_limiter import RateLimiter, call_with_retry, TransientAPIError

logger = logging.getLogger(__name__)

BASE_URL = "https://codeforces.com/api"
REQUEST_TIMEOUT = 15  # seconds


class InvalidHandleError(Exception):
    """Raised when CF reports the handle doesn't exist / user not found."""


class APIRejection(Exception):
    """The upstream API rejected a request that should not be retried immediately."""


class CFClient:
    def __init__(self):
        self._limiter = RateLimiter()

    # -- low-level request plumbing ------------------------------------

    def _get(self, method: str, params: dict | None = None) -> list | dict:
        def do_request():
            self._limiter.wait()
            try:
                resp = requests.get(
                    f"{BASE_URL}/{method}", params=params, timeout=REQUEST_TIMEOUT
                )
            except requests.RequestException as exc:
                raise TransientAPIError(str(exc)) from exc

            if resp.status_code == 429 or resp.status_code >= 500:
                raise TransientAPIError(f"HTTP {resp.status_code}")

            try:
                data = resp.json()
            except ValueError as exc:
                raise TransientAPIError("Codeforces returned invalid JSON") from exc
            if not isinstance(data, dict) or "status" not in data:
                raise TransientAPIError("Codeforces returned an invalid API response")
            if data.get("status") != "OK":
                comment = str(data.get("comment", ""))
                lower_comment = comment.lower()
                if method.startswith("user.") and "not found" in lower_comment and (
                    method == "user.info" or "handle" in lower_comment
                ):
                    raise InvalidHandleError(comment)
                if "call limit" in lower_comment:
                    raise TransientAPIError(comment)
                raise APIRejection(f"CF API error for {method}: {comment}")

            result = data.get("result")
            if method in ("contest.standings", "problemset.problems"):
                rows = result.get("problems") if isinstance(result, dict) else None
            else:
                rows = result
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                raise TransientAPIError(f"Codeforces returned an invalid result for {method}")
            if method == "user.info" and not rows:
                raise TransientAPIError("Codeforces returned no user information")
            return result

        return call_with_retry(do_request)

    # -- per-user endpoints -----------------------------------------------

    def get_user_info(self, handle: str) -> dict:
        result = self._get("user.info", {"handles": handle})
        return result[0]

    def get_user_rating(self, handle: str) -> list[dict]:
        """Full rating change history, chronological."""
        return self._get("user.rating", {"handle": handle})

    def get_user_status(self, handle: str, batch_size: int = 1000) -> list[dict]:
        """All submissions for a user, fetched in batches for consistency
        even though CF will usually return everything in one call."""
        all_submissions = []
        start = 1
        while True:
            batch = self._get(
                "user.status",
                {"handle": handle, "from": start, "count": batch_size},
            )
            all_submissions.extend(batch)
            if len(batch) < batch_size:
                break
            start += batch_size
        return all_submissions

    # -- global endpoints ---------------------------------------------------

    def get_contest_list(self, gym: bool = False) -> list[dict]:
        return self._get("contest.list", {"gym": str(gym).lower()})

    def get_problemset_problems(self) -> dict:
        """Returns {'problems': [...], 'problemStatistics': [...]}."""
        return self._get("problemset.problems")

    def get_contest_problems(self, contest_id: int) -> list[dict]:
        """Authoritative, always-immediate full problem list for ONE
        contest -- unlike problemset.problems (a daily-cached bulk
        endpoint that can lag behind a contest that just happened),
        contest.standings reflects a contest's real problem set right
        away.

        IMPORTANT: contestId must be the ONLY parameter. CF rejects
        contest.standings for a non-gym contest, as a non-admin, if any
        other parameter is present (from, count, showUnofficial, etc.) --
        "available only via anonymous GET requests with no extra
        parameters." An earlier version of this passed from/count/
        showUnofficial to keep the payload small, which meant every real
        call failed (caught as an IngestionError and silently logged,
        so the backfill this exists for never actually ran). This does
        mean the full standings payload comes back -- one to several MB
        for a popular round, thousands of participant rows we don't
        want -- but there's no smaller request CF will accept here; we
        just discard 'rows' and keep 'problems'."""
        result = self._get("contest.standings", {"contestId": contest_id})
        problems = result["problems"]
        if not problems:
            raise APIRejection(f"No problems in standings for contest {contest_id}")
        for p in problems:
            p["contestId"] = contest_id  # contest.standings problems omit this; upsert needs it
        return problems
