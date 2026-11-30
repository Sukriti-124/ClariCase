"""Property-based tests for ``src.explain.groq_backend.GroqBackend``.

Each test here corresponds to a single correctness property from
``.kiro/specs/explain-groq-backend/design.md`` and uses a stub ``ChatGroq``
injected through the ``chat_factory`` seam plus a fake clock, so no network and
no real ``langchain_groq`` are required.
"""
from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from src.explain.groq_backend import GroqBackend
from tests.explain.conftest import FakeClock

# Unicode text without lone surrogates, which are not encodable as text.
_ALPHABET = st.characters(blacklist_categories=("Cs",))


class _StubMessage:
    """An ``AIMessage``-like reply object.

    When ``has_content`` is False the object exposes no ``content`` attribute at
    all, so ``getattr(message, "content", "")`` in the backend falls back to the
    empty-string default -- the "content absent" case.
    """

    def __init__(self, content: object, *, has_content: bool) -> None:
        if has_content:
            self.content = content


class _StubChat:
    """Stub ChatGroq instance: ``invoke`` returns a fixed reply message."""

    def __init__(self, message: _StubMessage) -> None:
        self._message = message

    def invoke(self, messages: object) -> _StubMessage:
        return self._message


def _factory_returning(message: _StubMessage):
    """A ``chat_factory`` that ignores kwargs and yields a stub chat."""

    def factory(**kwargs: object) -> _StubChat:
        return _StubChat(message)

    return factory


def _backend(message: _StubMessage) -> GroqBackend:
    # No deadline is passed, so the clock is never consulted; a fresh fake clock
    # keeps the backend free of real time without a function-scoped fixture.
    return GroqBackend(
        api_key="k", model="m", timeout_s=30.0, clock=FakeClock().monotonic,
        chat_factory=_factory_returning(message))


# A reply either carries a string ``content`` (possibly empty/unicode) or has no
# content attribute at all; the expected return value is the string verbatim, or
# "" when content is absent.
_present = st.text(_ALPHABET, max_size=400).map(
    lambda s: (_StubMessage(s, has_content=True), s))
_absent = st.just((_StubMessage(None, has_content=False), ""))
_reply = st.one_of(_present, _absent)


# Feature: explain-groq-backend, Property 4: complete_text returns the exact
# stub content, and empty string when content is absent, with no body parsing.
#
# **Validates: Requirements 1.3**
@settings(max_examples=200)
@given(message_and_expected=_reply,
       prompt=st.text(_ALPHABET, max_size=200),
       max_tokens=st.integers(min_value=16, max_value=4096))
def test_complete_text_returns_reply_content_unchanged(
        message_and_expected, prompt, max_tokens):
    message, expected = message_and_expected
    backend = _backend(message)

    result = backend.complete_text(prompt, max_tokens=max_tokens)

    assert result == expected
    assert isinstance(result, str)
