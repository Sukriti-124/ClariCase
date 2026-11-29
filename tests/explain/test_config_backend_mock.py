"""Property test: the mock backend stays usable without a key.

Feature: explain-groq-backend, Property 7.
"""
from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from src.agentic.llm import MockBackend
from src.explain import config as C
from src.explain import groq_backend as GB
from src.explain.narrator import Narrator

# EXPLAIN_BACKEND values that resolve to "mock": the literal and whitespace
# padding (parsing strips before matching). No other value may be used, so the
# resolved backend is always "mock" for this property.
_mock_backend_values = st.sampled_from(("mock", "  mock", "mock\t", " mock "))

# Keys drawn from empty/whitespace-only (treated as unset) and arbitrary
# non-empty strings: the mock backend must be enabled regardless.
_api_key_values = st.one_of(
    st.sampled_from(("", "   ", "\t", "\n")),
    st.text(min_size=1, max_size=24),
)

# Arbitrary model strings, including blank (falls back to the default model).
_model_values = st.one_of(st.sampled_from(("", "   ")), st.text(max_size=16))


class _ExplodingGroqBackend:
    """Stand-in for GroqBackend that fails if the mock path ever builds it."""

    def __init__(self, *args, **kwargs) -> None:  # pragma: no cover - must not run
        raise AssertionError(
            "GroqBackend was constructed on the mock path; _backend() must "
            "build a MockBackend without touching GroqBackend"
        )


# Feature: explain-groq-backend, Property 7: backend == mock with any (even
# empty) key yields an enabled config, and Narrator._backend() builds a
# MockBackend without constructing GroqBackend
@settings(max_examples=200, deadline=None)
@given(backend=_mock_backend_values, api_key=_api_key_values, model=_model_values)
def test_mock_backend_usable_without_key(
    backend: str, api_key: str, model: str
) -> None:
    """**Validates: Requirements 2.4**"""
    env = {
        "EXPLAIN_BACKEND": backend,
        "EXPLAIN_API_KEY": api_key,
        "EXPLAIN_MODEL": model,
    }
    cfg = C.load_config(env)

    # The mock backend resolves regardless of the (possibly empty) key, and the
    # config is enabled with no invalid settings recorded.
    assert cfg.backend == "mock"
    assert cfg.enabled is True
    assert cfg.invalid == ()

    # _backend() must build a MockBackend via get_backend("mock", ...) and never
    # construct a GroqBackend. Replace the lazily-imported GroqBackend with a
    # stand-in that raises if instantiated, proving it is never reached.
    original = GB.GroqBackend
    GB.GroqBackend = _ExplodingGroqBackend
    try:
        backend_obj = Narrator(cfg)._backend()
    finally:
        GB.GroqBackend = original

    assert isinstance(backend_obj, MockBackend)
