"""Property test for GroqBackend timeout mapping (task 1.4, design Property 3).

Property 3: A ChatGroq invocation timeout (its own timeout exception or one
induced by the deadline cap) surfaces from ``complete_text`` as ``TimeoutError``.

**Validates: Requirements 1.5**

The real ``langchain_groq`` is never imported: a stub ``chat_factory`` is
injected whose ``invoke`` raises a configurable timeout exception. The stub
exercises the two ways ``src/explain/groq_backend.py`` recognises a timeout:

* ``_is_timeout`` matches any exception whose class name (or that of any
  ``__cause__``/``__context__`` in its chain) contains "timeout"
  (case-insensitive);
* a bare ``TimeoutError`` from ``invoke`` is re-raised as ``TimeoutError``.

Both a plain per-call timeout and a deadline-capped one (a deadline still in the
future, so the pre-call guard does not fire) must surface the same way.
"""
from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.explain.groq_backend import GroqBackend

NOW = 1000.0


def _clock() -> float:
    """Fixed monotonic reading; deadlines are expressed relative to it."""
    return NOW


class _TimeoutChat:
    """Stub ChatGroq that raises ``exc`` from ``invoke`` (no network)."""

    def __init__(self, exc: BaseException, **_kwargs: object) -> None:
        self._exc = exc

    def invoke(self, _messages: object) -> object:
        raise self._exc


def _factory(exc: BaseException):
    return lambda **kwargs: _TimeoutChat(exc, **kwargs)


# Exception builders that ``_is_timeout`` / the ``except TimeoutError`` branch
# must each recognise as a timeout. Each takes a message and returns a raisable.
def _builtin_timeout(msg: str) -> BaseException:
    return TimeoutError(msg)


def _named_timeout(msg: str) -> BaseException:
    # A client exception whose class name mentions "timeout" (e.g. httpx.ReadTimeout,
    # APITimeoutError) — matched structurally by class name.
    exc_type = type("ReadTimeout", (Exception,), {})
    return exc_type(msg)


def _chained_timeout(msg: str) -> BaseException:
    # A generic wrapper whose *cause* is a timeout — matched by walking the chain.
    cause = type("ConnectTimeout", (Exception,), {})(msg)
    wrapper = RuntimeError("request failed")
    wrapper.__cause__ = cause
    return wrapper


_TIMEOUT_BUILDERS = st.sampled_from(
    [_builtin_timeout, _named_timeout, _chained_timeout])

_msgs = st.text(max_size=40)
_prompts = st.text(max_size=80)
_max_tokens = st.integers(min_value=256, max_value=4096)
# A deadline that is still in the future, so the pre-call guard does not fire
# and the timeout must come from the invocation itself.
_future_offsets = st.floats(min_value=0.1, max_value=120.0)


# Feature: explain-groq-backend, Property 3: A ChatGroq invocation timeout (own or deadline-induced) surfaces as TimeoutError
@settings(max_examples=200, deadline=None)
@given(builder=_TIMEOUT_BUILDERS, msg=_msgs, prompt=_prompts,
       max_tokens=_max_tokens, use_deadline=st.booleans(),
       offset=_future_offsets)
def test_invocation_timeout_becomes_timeout_error(
        builder, msg, prompt, max_tokens, use_deadline, offset):
    """**Validates: Requirements 1.5**"""
    backend = GroqBackend(api_key="k", model="m", timeout_s=30.0,
                          clock=_clock, chat_factory=_factory(builder(msg)))
    deadline = NOW + offset if use_deadline else None
    with pytest.raises(TimeoutError):
        backend.complete_text(prompt, max_tokens=max_tokens, deadline=deadline)
