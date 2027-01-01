"""Unit tests for Day 13 bounded exponential backoff retry mechanisms.

Covers:
- Transient failure recovery within configured maximum attempts
- Raising the last error once maximum retry attempts are exhausted
- Skipping retries for permanent, validation, permission, missing-file, and 4xx/auth errors
- Honoring HTTP 429 Retry-After delays capped at max_delay
- Preventing automatic retries for non-idempotent operations
- LLM invocation retry recovery and empty response rejection (with mocked delays)
"""
from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.llm import invoke_llm_with_retry
from app.retry import (
    PermanentError,
    RetryConfig,
    TransientError,
    is_retryable_exception,
    parse_retry_after,
    retry_call,
)


class _FakeHTTPError(RuntimeError):
    def __init__(self, message: str, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        if retry_after is not None:
            self.retry_after = retry_after


def test_transient_failure_succeeds_after_retry():
    attempts = {"count": 0}
    delays: list[float] = []

    def flaky():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TimeoutError("temporary read timeout")
        return "ok"

    cfg = RetryConfig(max_attempts=3, initial_delay=1.0, backoff_multiplier=2.0, max_delay=8.0)
    result = retry_call(flaky, operation_name="test_flaky", config=cfg, sleep_fn=delays.append)
    assert result == "ok"
    assert attempts["count"] == 3
    assert delays == [1.0, 2.0]


def test_max_attempts_exhausted_raises_last_error():
    attempts = {"count": 0}
    delays: list[float] = []

    def always_down():
        attempts["count"] += 1
        raise ConnectionError("network unreachable")

    cfg = RetryConfig(max_attempts=3, initial_delay=1.0, backoff_multiplier=2.0, max_delay=8.0)
    with pytest.raises(ConnectionError):
        retry_call(always_down, operation_name="test_down", config=cfg, sleep_fn=delays.append)
    assert attempts["count"] == 3
    assert delays == [1.0, 2.0]


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("invalid customer input"),
        PermissionError("forbidden"),
        FileNotFoundError("missing file"),
        PermanentError("invalid api key", status_code=401),
        _FakeHTTPError("unauthorized", status_code=401),
        _FakeHTTPError("forbidden", status_code=403),
        _FakeHTTPError("bad request", status_code=400),
        _FakeHTTPError("not found", status_code=404),
    ],
)
def test_permanent_and_auth_failures_are_not_retried(exc: Exception):
    attempts = {"count": 0}
    delays: list[float] = []

    def fail_permanently():
        attempts["count"] += 1
        raise exc

    assert is_retryable_exception(exc) is False
    with pytest.raises(type(exc)):
        retry_call(fail_permanently, operation_name="test_perm", sleep_fn=delays.append)
    assert attempts["count"] == 1
    assert delays == []


def test_rate_limit_429_respects_retry_after_capped_at_max_delay():
    attempts = {"count": 0}
    delays: list[float] = []

    def rate_limited():
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise _FakeHTTPError("rate limited", status_code=429, retry_after="5")
        if attempts["count"] == 2:
            raise TransientError("still busy", retry_after=99.0, status_code=429)
        return "recovered"

    cfg = RetryConfig(max_attempts=3, initial_delay=1.0, backoff_multiplier=2.0, max_delay=8.0)
    assert retry_call(rate_limited, config=cfg, sleep_fn=delays.append) == "recovered"
    assert delays == [5.0, 8.0]
    assert parse_retry_after("3.5") == 3.5


def test_non_idempotent_operation_is_never_retried():
    attempts = {"count": 0}
    delays: list[float] = []

    def send_payment():
        attempts["count"] += 1
        raise TransientError("timeout after send", status_code=504)

    with pytest.raises(TransientError):
        retry_call(send_payment, operation_name="send_payment", idempotent=False, sleep_fn=delays.append)
    assert attempts["count"] == 1
    assert delays == []


def test_invoke_llm_with_retry_handles_transient_and_empty_responses():
    calls = {"count": 0}
    delays: list[float] = []

    class FlakyLLM:
        def invoke(self, _messages):
            calls["count"] += 1
            if calls["count"] == 1:
                raise _FakeHTTPError("service unavailable", status_code=503)
            return AIMessage(content="Hello traveller!")

    reply = invoke_llm_with_retry(
        FlakyLLM(),
        [HumanMessage(content="Hi")],
        config=RetryConfig(max_attempts=3, initial_delay=0.5, backoff_multiplier=2.0, max_delay=4.0),
        sleep_fn=delays.append,
    )
    assert reply.content == "Hello traveller!"
    assert calls["count"] == 2
    assert delays == [0.5]

    class EmptyLLM:
        def invoke(self, _messages):
            return None

    with pytest.raises(ValueError, match="empty"):
        invoke_llm_with_retry(EmptyLLM(), [HumanMessage(content="Hi")], sleep_fn=delays.append)


def test_invoke_llm_with_retry_accepts_tool_call_only_and_rejects_empty_aimessage():
    delays: list[float] = []

    class ToolCallOnlyLLM:
        def invoke(self, _messages):
            return AIMessage(
                content="",
                tool_calls=[{"name": "lookup_record", "args": {"query": "Munnar"}, "id": "call_1"}],
            )

    msg = invoke_llm_with_retry(ToolCallOnlyLLM(), [HumanMessage(content="find Munnar")], sleep_fn=delays.append)
    assert isinstance(msg, AIMessage)
    assert msg.tool_calls[0]["name"] == "lookup_record"

    class BlankAIMessageLLM:
        def invoke(self, _messages):
            return AIMessage(content="   ")

    with pytest.raises(ValueError, match="empty"):
        invoke_llm_with_retry(BlankAIMessageLLM(), [HumanMessage(content="Hi")], sleep_fn=delays.append)

    class UnsupportedTypeLLM:
        def invoke(self, _messages):
            return 12345

    with pytest.raises(ValueError, match="unsupported"):
        invoke_llm_with_retry(UnsupportedTypeLLM(), [HumanMessage(content="Hi")], sleep_fn=delays.append)
