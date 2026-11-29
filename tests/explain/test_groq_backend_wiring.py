"""Wiring, signature, and absence example/smoke tests (task 6.3).

**Validates: Requirements 1.1, 1.2, 1.3, 5.1, 5.2**

These are example/smoke tests (not property-based). They check that the explain
path is actually wired to ``GroqBackend`` (Req 1.1), that ``GroqBackend``
satisfies the Narrator's ``Backend`` protocol by shape (Req 1.3), that the
backend never drags in the ``openai`` package or a raw OpenAI httpx call (Req
1.2), that importing the explain/agentic modules does not require
``langchain_groq`` -- the error surfaces only when a ``GroqBackend`` is
constructed-and-used (Req 5.2), and that ``langchain-groq`` is declared as a
dependency (Req 5.1).
"""
from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path

import pytest

from src.agentic.llm import Backend
from src.explain.config import NarratorConfig
from src.explain.groq_backend import GroqBackend
from src.explain.narrator import Narrator

_REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Req 1.1 - Narrator._backend() wires the live path to GroqBackend
# ---------------------------------------------------------------------------

def test_narrator_backend_builds_groq_backend():
    """A live (``backend="groq"``) config makes ``Narrator._backend()`` return a
    ``GroqBackend`` built from the config (Req 1.1)."""
    cfg = NarratorConfig(backend="groq", api_key="test-key", model="m",
                         timeout_s=12.0, base_url="https://api.groq.com/openai/v1")
    narrator = Narrator(cfg)

    backend = narrator._backend()

    assert isinstance(backend, GroqBackend)
    assert backend.model == "m"
    assert backend.timeout_s == 12.0
    assert backend.base_url is None
    # The backend is cached: a second call returns the same instance.
    assert narrator._backend() is backend


def test_real_path_chat_factory_resolves_to_chatgroq():
    """With no injected ``chat_factory`` the backend's real factory resolves to
    ``langchain_groq.ChatGroq`` (Req 1.1)."""
    pytest.importorskip("langchain_groq", exc_type=ImportError)
    from langchain_groq import ChatGroq

    backend = GroqBackend(api_key="k", model="m")  # chat_factory defaults to None

    assert backend._factory() is ChatGroq


# ---------------------------------------------------------------------------
# Req 1.3 - GroqBackend satisfies the Backend protocol by shape
# ---------------------------------------------------------------------------

def test_groq_backend_matches_backend_protocol_shape():
    """``GroqBackend`` exposes ``model``, ``complete`` and ``complete_text`` with
    the signatures the ``Backend`` protocol declares (Req 1.3)."""
    backend = GroqBackend(api_key="k", model="m")

    # model attribute present and a string.
    assert isinstance(backend.model, str)

    # complete(prompt) -> str
    assert callable(backend.complete)
    complete_params = list(inspect.signature(backend.complete).parameters)
    assert complete_params == ["prompt"]

    # complete_text(prompt, *, max_tokens, deadline=None) -> str
    assert callable(backend.complete_text)
    ct_sig = inspect.signature(backend.complete_text)
    ct_params = ct_sig.parameters
    assert list(ct_params) == ["prompt", "max_tokens", "deadline"]
    assert ct_params["prompt"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert ct_params["max_tokens"].kind is inspect.Parameter.KEYWORD_ONLY
    assert ct_params["deadline"].kind is inspect.Parameter.KEYWORD_ONLY
    assert ct_params["deadline"].default is None

    # The protocol's own members are each satisfied by the instance.
    for member in ("model", "complete", "complete_text"):
        assert hasattr(backend, member)
    # Duck-typed structural check against the declared protocol members.
    protocol_members = set(getattr(Backend, "__protocol_attrs__", {
        "model", "complete", "complete_text"}))
    assert protocol_members <= set(dir(backend))


# ---------------------------------------------------------------------------
# Req 1.2 - no OpenAI package, no raw OpenAI httpx call
# ---------------------------------------------------------------------------

def test_no_openai_after_complete_text(monkeypatch):
    """A full ``complete_text`` call through a stub factory never imports the
    ``openai`` package (Req 1.2)."""
    # Ensure a clean slate: openai must be absent before the call.
    monkeypatch.delitem(sys.modules, "openai", raising=False)

    class _StubChat:
        def __init__(self, **kwargs):
            pass

        def invoke(self, messages):
            return type("Msg", (), {"content": "ok"})()

    backend = GroqBackend(api_key="k", model="m", chat_factory=_StubChat)
    out = backend.complete_text("hello", max_tokens=256)

    assert out == "ok"
    assert "openai" not in sys.modules


def test_groq_backend_source_has_no_openai_httpx_call():
    """The ``GroqBackend`` source imports neither ``openai`` nor ``httpx`` and
    makes no raw OpenAI-compatible HTTP call (Req 1.2)."""
    src_path = _REPO_ROOT / "src" / "explain" / "groq_backend.py"
    text = src_path.read_text(encoding="utf-8")

    # No OpenAI client package and no hand-rolled httpx OpenAI call.
    assert "import openai" not in text
    assert "from openai" not in text
    assert "import httpx" not in text
    assert "chat/completions" not in text


# ---------------------------------------------------------------------------
# Req 5.2 - langchain_groq import is local; module import never needs it
# ---------------------------------------------------------------------------

def test_modules_import_without_langchain_groq(monkeypatch):
    """Importing ``src.explain.config``, ``src.explain.narrator`` and
    ``src.agentic.llm`` succeeds even when ``langchain_groq`` cannot be
    imported; the error appears only when a ``GroqBackend`` is actually used
    (Req 5.2)."""
    # Make langchain_groq unimportable: drop any cached copy and block future
    # imports by installing a finder that raises ImportError for it.
    monkeypatch.delitem(sys.modules, "langchain_groq", raising=False)

    import builtins
    real_builtins_import = builtins.__import__

    def _blocked_builtins_import(name, *args, **kwargs):
        if name == "langchain_groq" or name.startswith("langchain_groq."):
            raise ImportError("langchain_groq is unavailable (test)")
        return real_builtins_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_builtins_import)

    # Re-importing these modules must still succeed with langchain_groq blocked.
    for mod in ("src.agentic.llm", "src.explain.config",
                "src.explain.groq_backend", "src.explain.narrator"):
        sys.modules.pop(mod, None)
        importlib.import_module(mod)

    # Constructing a GroqBackend is fine (import is lazy); only when it needs the
    # ChatGroq factory (no stub) does the ImportError surface.
    from src.explain.groq_backend import GroqBackend as FreshGroqBackend

    backend = FreshGroqBackend(api_key="k", model="m")  # no chat_factory
    with pytest.raises(ImportError):
        backend._factory()


# ---------------------------------------------------------------------------
# Req 5.1 - langchain-groq declared in requirements.txt
# ---------------------------------------------------------------------------

def test_langchain_groq_in_requirements():
    """``langchain-groq`` is declared in ``requirements.txt`` (Req 5.1)."""
    text = (_REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    names = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        # Package name is the part before any version specifier / extras.
        for sep in ("==", ">=", "<=", "~=", "!=", ">", "<", "[", ";"):
            if sep in line:
                line = line.split(sep, 1)[0].strip()
        names.append(line.lower())
    assert "langchain-groq" in names
