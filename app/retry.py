"""Reusable bounded retry mechanism for transient failures (Day 13).

Safety rules:
- Retries ONLY transient failures (timeouts, temporary network interruptions,
  HTTP 429 rate limits, HTTP 5xx server errors, or explicit TransientError).
- NEVER retries permanent failures (invalid credentials, authentication/401/403,
  permission errors, invalid customer inputs, business validation failures,
  missing mandatory configuration, or unsupported operations).
- Refuses automatic retries for non-idempotent external actions (messaging,
  payments, bookings) unless the caller explicitly guarantees idempotency.
- Respects provider ``Retry-After`` headers (seconds or HTTP-date), capped at
  ``max_delay``.
- Uses injectable ``sleep_fn`` so unit tests run instantly without real waits.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, TypeVar

logger = logging.getLogger("travelquote.retry")

T = TypeVar("T")

RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
NON_RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 405, 409, 422})

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_INITIAL_DELAY = 1.0
DEFAULT_BACKOFF_MULTIPLIER = 2.0
DEFAULT_MAX_DELAY = 8.0


class TransientError(RuntimeError):
    """Explicitly retryable temporary failure."""

    def __init__(self, message: str, *, retry_after: float | None = None, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.status_code = status_code


class PermanentError(RuntimeError):
    """Explicitly non-retryable permanent failure."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class RetryConfig:
    """Bounded exponential backoff configuration."""

    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    initial_delay: float = DEFAULT_INITIAL_DELAY
    backoff_multiplier: float = DEFAULT_BACKOFF_MULTIPLIER
    max_delay: float = DEFAULT_MAX_DELAY

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1.")
        if self.initial_delay < 0:
            raise ValueError("initial_delay must be >= 0.")
        if self.backoff_multiplier < 1:
            raise ValueError("backoff_multiplier must be >= 1.")
        if self.max_delay < 0:
            raise ValueError("max_delay must be >= 0.")

    @classmethod
    def from_env(cls) -> RetryConfig:
        """Load retry settings from environment variables with safe defaults."""
        def _parse_int(name: str, default: int) -> int:
            raw = os.getenv(name, "").strip()
            if not raw:
                return default
            try:
                val = int(raw)
                return val if val >= 1 else default
            except ValueError:
                return default

        def _parse_float(name: str, default: float) -> float:
            raw = os.getenv(name, "").strip()
            if not raw:
                return default
            try:
                val = float(raw)
                return val if val >= 0 else default
            except ValueError:
                return default

        return cls(
            max_attempts=_parse_int("RETRY_MAX_ATTEMPTS", DEFAULT_MAX_ATTEMPTS),
            initial_delay=_parse_float("RETRY_INITIAL_DELAY", DEFAULT_INITIAL_DELAY),
            backoff_multiplier=max(1.0, _parse_float("RETRY_BACKOFF_MULTIPLIER", DEFAULT_BACKOFF_MULTIPLIER)),
            max_delay=_parse_float("RETRY_MAX_DELAY", DEFAULT_MAX_DELAY),
        )


def parse_retry_after(value: Any) -> float | None:
    """Parse an HTTP Retry-After header value (seconds or HTTP-date) into seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value)) if value >= 0 else None
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


def _extract_status_code(exc: BaseException) -> int | None:
    """Safely extract an HTTP status code from an exception or its attached response."""
    if isinstance(exc, (TransientError, PermanentError)) and exc.status_code is not None:
        return exc.status_code
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and 100 <= val <= 599:
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        status = getattr(resp, "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599:
            return status
    return None


def _extract_retry_after(exc: BaseException) -> float | None:
    """Extract Retry-After delay from exception attribute or response headers."""
    if isinstance(exc, TransientError) and exc.retry_after is not None:
        return max(0.0, float(exc.retry_after))
    direct = getattr(exc, "retry_after", None)
    if direct is not None:
        parsed = parse_retry_after(direct)
        if parsed is not None:
            return parsed
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers and hasattr(headers, "get"):
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is not None:
            return parse_retry_after(raw)
    return None


def is_retryable_exception(exc: BaseException) -> bool:
    """Classify whether an exception represents a transient, retryable failure."""
    if isinstance(exc, PermanentError):
        return False
    if isinstance(exc, TransientError):
        return True

    # Never retry validation, config, permission, or missing-resource errors
    if isinstance(
        exc,
        (
            ValueError,
            TypeError,
            KeyError,
            PermissionError,
            FileNotFoundError,
            NotImplementedError,
            AssertionError,
        ),
    ):
        return False

    # Inspect explicit HTTP status codes first
    status_code = _extract_status_code(exc)
    if status_code is not None:
        if status_code in NON_RETRYABLE_HTTP_STATUS_CODES:
            return False
        if status_code in RETRYABLE_HTTP_STATUS_CODES:
            return True

    # Standard network/timeout exceptions
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    # Check exception class name safely without importing optional SDKs
    name = type(exc).__name__.lower()
    if any(
        tok in name
        for tok in (
            "authenticationerror",
            "autherror",
            "permissiondenied",
            "unauthorized",
            "invalidapi",
            "invalidargument",
            "badrequest",
            "notfound",
            "validationerror",
            "configurationerror",
        )
    ):
        return False

    if any(
        tok in name
        for tok in (
            "timeout",
            "connecterror",
            "networkerror",
            "ratelimit",
            "toomanyrequests",
            "serviceunavailable",
            "temporarilyunavailable",
            "apiconnection",
            "badgateway",
            "gatewaytimeout",
            "internalservererror",
        )
    ):
        return True

    return False


def compute_backoff_delay(
    attempt: int,
    config: RetryConfig,
    *,
    retry_after: float | None = None,
) -> float:
    """Compute bounded delay (in seconds) before retrying after failed attempt (1-indexed)."""
    if retry_after is not None:
        return min(max(0.0, retry_after), config.max_delay)
    exp_delay = config.initial_delay * (config.backoff_multiplier ** max(0, attempt - 1))
    return min(exp_delay, config.max_delay)


def retry_call(
    func: Callable[[], T],
    *,
    operation_name: str = "operation",
    config: RetryConfig | None = None,
    idempotent: bool = True,
    sleep_fn: Callable[[float], Any] = time.sleep,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
) -> T:
    """Execute ``func`` with bounded exponential backoff for transient errors.

    When ``idempotent=False``, the call is executed at most once to prevent
    duplicate external actions (messages, payments, bookings).
    """
    cfg = config if config is not None else RetryConfig.from_env()
    effective_max_attempts = cfg.max_attempts if idempotent else 1

    last_exc: BaseException | None = None
    for attempt in range(1, effective_max_attempts + 1):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            retryable = idempotent and is_retryable_exception(exc)
            if not retryable or attempt >= effective_max_attempts:
                if not idempotent and is_retryable_exception(exc):
                    logger.warning(
                        "Not retrying non-idempotent operation '%s' after %s",
                        operation_name,
                        type(exc).__name__,
                    )
                raise

            retry_after = _extract_retry_after(exc)
            delay = compute_backoff_delay(attempt, cfg, retry_after=retry_after)
            logger.warning(
                "Retrying transient failure for '%s' (attempt %d/%d, error=%s, delay=%.2fs)",
                operation_name,
                attempt,
                effective_max_attempts,
                type(exc).__name__,
                delay,
            )
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            if delay > 0:
                sleep_fn(delay)

    assert last_exc is not None  # pragma: no cover
    raise last_exc


__all__ = [
    "DEFAULT_BACKOFF_MULTIPLIER",
    "DEFAULT_INITIAL_DELAY",
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_MAX_DELAY",
    "NON_RETRYABLE_HTTP_STATUS_CODES",
    "PermanentError",
    "RETRYABLE_HTTP_STATUS_CODES",
    "RetryConfig",
    "TransientError",
    "compute_backoff_delay",
    "is_retryable_exception",
    "parse_retry_after",
    "retry_call",
]
