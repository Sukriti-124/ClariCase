"""Property test: the live explain backend always resolves to Groq.

Feature: explain-groq-backend, Property 5.
"""
from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from src.explain import config as C

# Values that must never be resolvable as the explain backend. They used to be
# accepted (openai_compat) or belong to the OpenAI ecosystem; after this feature
# only "groq" and "mock" are valid, and the live backend is always "groq".
_FORBIDDEN_BACKENDS = ("openai_compat", "openai", "azure_openai", "anthropic")

# A strategy over raw EXPLAIN_BACKEND text: the two accepted values, the
# forbidden/OpenAI-specific values, blank (unset -> default groq), and arbitrary
# text. Whitespace padding is mixed in so parsing's strip/empty handling is hit.
_backend_values = st.one_of(
    st.sampled_from(("groq", "mock", "")),
    st.sampled_from(_FORBIDDEN_BACKENDS),
    st.text(max_size=12),
).flatmap(lambda v: st.sampled_from((v, f"  {v}", f"{v}\t")))

# Keys: empty/whitespace (unset) and non-empty, so both the enabled and the
# disabled-without-key live outcomes are exercised.
_api_key_values = st.one_of(
    st.sampled_from(("", "   ", "\t")),
    st.text(min_size=1, max_size=16),
)

# Arbitrary model strings, including blank (falls back to the default model).
_model_values = st.one_of(st.sampled_from(("", "   ")), st.text(max_size=16))


def _explain_env(backend: str, api_key: str, model: str) -> dict[str, str]:
    """Build an EXPLAIN_* mapping, omitting blank-but-present entries sometimes."""
    return {
        "EXPLAIN_BACKEND": backend,
        "EXPLAIN_API_KEY": api_key,
        "EXPLAIN_MODEL": model,
    }


# Feature: explain-groq-backend, Property 5: any live (non-mock) EXPLAIN_*
# mapping resolves backend == groq; none resolves to openai_compat
@settings(max_examples=200, deadline=None)
@given(backend=_backend_values, api_key=_api_key_values, model=_model_values)
def test_live_explain_backend_always_resolves_to_groq(
    backend: str, api_key: str, model: str
) -> None:
    """**Validates: Requirements 2.1, 1.2**"""
    env = _explain_env(backend, api_key, model)
    cfg = C.load_config(env)

    # The resolved backend is only ever one of the two accepted values; an
    # OpenAI-compatible / OpenAI-specific backend can never be resolved.
    assert cfg.backend in C.BACKENDS
    assert cfg.backend in ("groq", "mock")
    assert cfg.backend not in _FORBIDDEN_BACKENDS

    # Any live (non-mock) resolved backend is Groq.
    if cfg.backend != "mock":
        assert cfg.backend == "groq"

    # The accepted set itself contains no OpenAI-specific backend.
    for forbidden in _FORBIDDEN_BACKENDS:
        assert forbidden not in C.BACKENDS
