"""Property test: an empty key with a live (groq) backend disables the Narrator.

Feature: explain-groq-backend, Property 6.
"""
from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from src.explain import config as C

# Ways EXPLAIN_BACKEND can resolve to the live "groq" backend: either explicitly
# "groq" (with optional surrounding whitespace, which parsing strips) or unset
# via a blank value (which falls back to the default backend, "groq").
_groq_backend_values = st.one_of(
    st.sampled_from(("groq", "  groq", "groq\t", " groq ")),
    st.sampled_from(("", "   ", "\t", "\n")),  # blank -> default backend (groq)
)

# Empty and whitespace-only keys all count as unset, so the groq key requirement
# is not satisfied.
_empty_key_values = st.sampled_from(("", " ", "   ", "\t", "\n", " \t \n "))

# Arbitrary model text, including blank (falls back to the default model); the
# model never affects the empty-key outcome.
_model_values = st.one_of(st.sampled_from(("", "   ")), st.text(max_size=16))


# Feature: explain-groq-backend, Property 6: backend == groq with
# empty/whitespace EXPLAIN_API_KEY yields a not-enabled config recording an
# api_key invalid reason
@settings(max_examples=200, deadline=None)
@given(backend=_groq_backend_values, api_key=_empty_key_values, model=_model_values)
def test_empty_key_with_groq_backend_disables_narrator(
    backend: str, api_key: str, model: str
) -> None:
    """**Validates: Requirements 2.3**"""
    env = {
        "EXPLAIN_BACKEND": backend,
        "EXPLAIN_API_KEY": api_key,
        "EXPLAIN_MODEL": model,
    }
    cfg = C.load_config(env)

    # Precondition for this property: the backend resolved to the live groq
    # backend and the key is blank (treated as unset).
    assert cfg.backend == "groq"
    assert cfg.api_key == ""

    # The config is not enabled and records an api_key invalid reason.
    assert not cfg.enabled
    invalid_settings = [setting for setting, _ in cfg.invalid]
    assert "api_key" in invalid_settings

    # The recorded reason never leaks the (blank) value and matches the rule.
    api_key_reasons = [reason for setting, reason in cfg.invalid if setting == "api_key"]
    assert api_key_reasons == ["required when backend is groq"]
