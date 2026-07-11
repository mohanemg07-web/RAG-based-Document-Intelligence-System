"""Retry-with-backoff for Cohere calls.

Cohere's free trial is aggressively rate-limited, so a 200-question eval WILL hit
429s. This wraps any callable with exponential backoff on transient errors
(rate limits, timeouts, 5xx) and re-raises immediately on real errors (bad key,
bad request) so failures are fast and legible.
"""
from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")

_TRANSIENT_MARKERS = (
    "rate", "limit", "429", "timeout", "timed out", "temporarily",
    "overloaded", "unavailable", "502", "503", "504", "connection reset",
)


def _is_transient(e: Exception) -> bool:
    status = getattr(e, "status_code", None) or getattr(e, "http_status", None)
    if status in (429, 500, 502, 503, 504):
        return True
    msg = str(e).lower()
    return any(m in msg for m in _TRANSIENT_MARKERS)


def call_with_retry(
    fn: Callable[..., T], *args,
    max_retries: int = 6, base_delay: float = 2.0, max_delay: float = 60.0,
    **kwargs,
) -> T:
    attempt = 0
    while True:
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - classify then re-raise
            attempt += 1
            if not _is_transient(e) or attempt > max_retries:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            print(f"  [retry {attempt}/{max_retries}] transient error: {e}; "
                  f"backing off {delay:.1f}s", flush=True)
            time.sleep(delay)
