"""Property test for GroqBackend's passed-deadline guard (explain-groq-backend).

A deadline that is already at or before the backend's clock reading must make
``complete_text`` raise ``TimeoutError`` *before* any ChatGroq instance is
constructed or invoked. The stub ``chat_factory`` records whether it was called
at all, and the fake clock lets the test place the deadline at or before "now"
deterministically with no real time or network.
"""
from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from src.explain.groq_backend import GroqBackend

# A non-empty key so construction does not trip the empty-key guard; its value
# is irrelevant to this property and is never used on the passed-deadline path.
_API_KEY = "test-key"


class _RecordingClock:
    """Fake clock returning a fixed reading, recording how often it was read."""

    def __init__(self, now: float) -> None:
        self.now = now
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        return self.now


class _RecordingFactory:
    """Stub ChatGroq factory recording whether it was ever constructed/invoked."""

    def __init__(self) -> None:
        self.constructed = False
        self.invoked = False

    def __call__(self, **kwargs: object) -> "_RecordingFactory":
        self.constructed = True
        return self

    def invoke(self, messages: object) -> object:
        self.invoked = True
        raise AssertionError("ChatGroq must not be invoked past a deadline")


# Feature: explain-groq-backend, Property 1: Passed deadline raises TimeoutError
# and never constructs/invokes ChatGroq
@settings(max_examples=200, deadline=None)
@given(
    prompt=st.text(max_size=64),
    max_tokens=st.integers(min_value=1, max_value=4096),
    now=st.floats(min_value=0.0, max_value=1e6, allow_nan=False,
                  allow_infinity=False),
    # How far the deadline sits at or before "now": 0 (exactly now) up to well
    # before it. A deadline <= clock() must trigger the guard.
    gap=st.floats(min_value=0.0, max_value=1e6, allow_nan=False,
                  allow_infinity=False),
)
def test_passed_deadline_raises_without_backend_call(
    prompt: str, max_tokens: int, now: float, gap: float
) -> None:
    """**Validates: Requirements 1.4**"""
    clock = _RecordingClock(now)
    factory = _RecordingFactory()
    backend = GroqBackend(
        api_key=_API_KEY,
        model="test-model",
        timeout_s=30.0,
        clock=clock,
        chat_factory=factory,
    )

    deadline = now - gap  # deadline <= clock() reading, so already passed

    try:
        backend.complete_text(prompt, max_tokens=max_tokens, deadline=deadline)
    except TimeoutError:
        pass
    else:
        raise AssertionError("expected TimeoutError for a passed deadline")

    # The ChatGroq stub was never constructed and never invoked.
    assert factory.constructed is False
    assert factory.invoked is False
