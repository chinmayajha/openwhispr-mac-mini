"""Constant-time Bearer/API-key authentication and sliding-window rate limiting."""

from __future__ import annotations

import hmac
import re
import threading
import time
from collections import defaultdict, deque

_ACCOUNT_BAD_CHARS = re.compile(r"[^a-zA-Z0-9_-]+")


def sanitize_account_name(name: str) -> str:
    """Normalize an account label into a safe single path segment."""
    cleaned = _ACCOUNT_BAD_CHARS.sub("-", (name or "").strip()).strip("-_").lower()[:48]
    return cleaned or "default"


def parse_api_keys(
    single_key: str,
    multi_keys: str = "",
    *,
    default_account: str = "chinmay",
) -> dict[str, str]:
    """Build a token -> sanitized account map from legacy single key + comma-separated account:key pairs."""
    keys: dict[str, str] = {}
    if single_key.strip():
        keys[single_key.strip()] = sanitize_account_name(default_account)
    for item in (multi_keys or "").split(","):
        account, sep, token = item.strip().partition(":")
        if sep and token.strip():
            keys[token.strip()] = sanitize_account_name(account)
    return keys


def extract_api_token(authorization: str | None, x_api_key: str | None) -> str:
    """Extract raw API token from Authorization Bearer or x-api-key header."""
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    if x_api_key:
        return x_api_key.strip()
    return ""


def verify_api_token(expected: str, authorization: str | None, x_api_key: str | None) -> bool:
    """Return True iff the provided header carries a constant-time match to `expected`."""
    if not expected:
        return False
    provided = extract_api_token(authorization, x_api_key)
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def authenticate_account(
    api_keys: dict[str, str],
    authorization: str | None,
    x_api_key: str | None,
) -> str | None:
    """Return the matched account name using constant-time comparison across all configured keys."""
    provided = extract_api_token(authorization, x_api_key)
    if not provided or not api_keys:
        return None
    provided_bytes = provided.encode("utf-8")
    matched: str | None = None
    for token, account in api_keys.items():
        if token and hmac.compare_digest(provided_bytes, token.encode("utf-8")):
            matched = account
    return matched


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window request rate limiter."""

    def __init__(self, max_requests: int, window_sec: float = 60.0) -> None:
        self._max_requests = max_requests
        self._window_sec = window_sec
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_id: str, now: float | None = None) -> bool:
        if self._max_requests <= 0:
            return True
        ts = time.monotonic() if now is None else now
        cutoff = ts - self._window_sec
        with self._lock:
            bucket = self._hits[client_id]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                return False
            bucket.append(ts)
            return True
