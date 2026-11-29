"""Property 8: the API key never appears in the prompt or the backend logs.

**Validates: Requirements 4.2**

Two surfaces are checked for one non-empty ``api_key`` sentinel and one
Decision_Record drawn from the shared ``records()`` strategy:

* ``build_prompt`` output: the prompt is built from the record, ``include_text``
  and (optionally) a masked complaint only -- no ``cfg`` secret reaches it, so
  the key must never appear.
* ``GroqBackend`` log records: the backend is driven through a stubbed
  ``chat_factory`` (no network, no real ``langchain_groq``) on both the success
  and the failure path. Every emitted log record -- its rendered message and all
  of its attribute values -- is scanned, and the key sentinel must never appear.

The key is a distinctive sentinel so a leak is unambiguous, and the record is
drawn with no key anywhere in it (the strategy never produces this token).
"""
from __future__ import annotations

import logging

from hypothesis import given, settings
from hypothesis import strategies as st

from src.explain.config import NarratorConfig
from src.explain.groq_backend import GroqBackend, _log
from src.explain.narrator import build_prompt
from tests.explain.conftest import FakeClock
from tests.explain.strategies import records

# A distinctive, highly improbable sentinel for the secret key. The record
# strategy never emits this token, so any appearance in the prompt or a log
# record is a real leak.
_KEY_SENTINEL = "sk-SECRET-KEY-DO-NOT-LEAK-0xDEADBEEFCAFE"

# Non-empty API keys to draw from: the fixed sentinel plus sentinel-tagged
# variations, so the property holds for a family of non-empty keys rather than a
# single literal.
_api_keys = st.one_of(
    st.just(_KEY_SENTINEL),
    st.text(min_size=0, max_size=12).map(lambda s: _KEY_SENTINEL + s),
    st.text(min_size=0, max_size=12).map(lambda s: s + _KEY_SENTINEL),
)


class _StubChat:
    """Stub ChatGroq instance: ``invoke`` returns a fixed-content reply."""

    def __init__(self, **kwargs: object) -> None:
        # The real key is passed here as ``api_key``; the backend must still
        # never log it. We keep it to prove the key did flow through the seam.
        self.kwargs = kwargs

    def invoke(self, messages: object) -> object:
        return type("Msg", (), {"content": "ok"})()


class _RaisingChat:
    """Stub ChatGroq instance whose ``invoke`` raises, driving the failure log."""

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs

    def invoke(self, messages: object) -> object:
        raise ValueError("boom")


def _factory(cls):
    def factory(**kwargs: object):
        return cls(**kwargs)

    return factory


class _CaptureHandler(logging.Handler):
    """Collects every emitted record so the test can scan them for the key.

    Used in place of the function-scoped ``caplog`` fixture, which Hypothesis
    does not reset between generated inputs; a fresh handler per example keeps
    capture correctly scoped.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _record_contains(record: logging.LogRecord, needle: str) -> bool:
    """True when ``needle`` appears in the record's message or any attribute."""
    if needle in record.getMessage():
        return True
    for value in record.__dict__.values():
        try:
            if needle in str(value):
                return True
        except Exception:
            continue
    return False


# Feature: explain-groq-backend, Property 8: for any NarratorConfig with a
# non-empty api_key and any Decision_Record, build_prompt output and the backend
# log records contain no key
@settings(max_examples=120, deadline=None)
@given(record=records(),
       api_key=_api_keys,
       include_text=st.booleans(),
       masked_text=st.one_of(st.none(), st.text(max_size=200)))
def test_api_key_never_in_prompt_or_logs(record, api_key, include_text,
                                         masked_text):
    assert api_key  # precondition: the key is non-empty

    cfg = NarratorConfig(backend="groq", api_key=api_key,
                         include_text=include_text)

    # 1. build_prompt output must not contain the key.
    prompt = build_prompt(record, cfg, masked_text)
    assert _KEY_SENTINEL not in prompt

    # 2. Drive the backend through a stub on both the success and failure
    # paths, capturing every log record it emits, and assert the key never
    # appears in any of them. A per-example handler is attached directly to the
    # backend logger (not the function-scoped caplog fixture) so capture is
    # reset for every generated input.
    for chat_cls in (_StubChat, _RaisingChat):
        backend = GroqBackend(api_key=api_key, model="m", timeout_s=30.0,
                              clock=FakeClock().monotonic,
                              chat_factory=_factory(chat_cls))
        handler = _CaptureHandler()
        prev_level = _log.level
        _log.addHandler(handler)
        _log.setLevel(logging.DEBUG)
        try:
            backend.complete_text(prompt, max_tokens=256)
        except ValueError:
            pass  # the failure-path stub raises after logging
        finally:
            _log.removeHandler(handler)
            _log.setLevel(prev_level)

        assert handler.records, "expected the backend to emit a log record"
        for rec in handler.records:
            assert not _record_contains(rec, _KEY_SENTINEL), (
                f"api key leaked into a log record: {rec.getMessage()!r}")
