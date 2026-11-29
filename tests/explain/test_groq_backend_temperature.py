"""Property 2: temperature 0 and max_tokens are honoured (task 1.3).

**Validates: Requirements 1.6**

When ``complete_text`` reaches the ChatGroq call (no passed deadline), the
``ChatGroq`` instance is constructed with ``temperature == 0`` and
``max_tokens`` equal to the requested value. A stub ``chat_factory`` records the
constructor kwargs so the test runs with no network and no real
``langchain_groq``.
"""
from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from src.explain.groq_backend import GroqBackend


class _RecordingChat:
    """Stub ChatGroq: records the kwargs it was built with, replies with text."""

    last_kwargs: dict | None = None

    def __init__(self, **kwargs):
        type(self).last_kwargs = kwargs

    def invoke(self, messages):
        return type("Msg", (), {"content": "reply"})()


def _factory_and_record():
    """A fresh factory whose constructed instance kwargs are readable after."""
    record: dict = {}

    def factory(**kwargs):
        record["kwargs"] = kwargs
        return _RecordingChat(**kwargs)

    return factory, record


# Feature: explain-groq-backend, Property 2: ChatGroq is configured with
# temperature == 0 and the requested max_tokens
@settings(max_examples=100, deadline=None)
@given(prompt=st.text(), max_tokens=st.integers(min_value=256, max_value=4096))
def test_temperature_zero_and_max_tokens_honoured(prompt, max_tokens):
    factory, record = _factory_and_record()
    backend = GroqBackend(api_key="k", model="m", chat_factory=factory)

    backend.complete_text(prompt, max_tokens=max_tokens)

    kwargs = record["kwargs"]
    assert kwargs["temperature"] == 0
    assert kwargs["max_tokens"] == max_tokens
