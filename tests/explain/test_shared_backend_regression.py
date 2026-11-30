"""Regression guards for the shared httpx backend and the explain modules.

The explain-groq-backend feature introduces a Groq-only live backend for the
explain path while leaving ``src/agentic/llm.py`` (the shared
``OpenAICompatBackend`` and ``get_backend``) untouched, and deletes no
``src/explain/`` module. These example tests pin that contract:

* ``OpenAICompatBackend`` and ``get_backend("openai_compat")`` keep their
  current behaviour (Req 3.1, 3.3).
* The existing httpx-backend unit tests in ``test_llm_unit.py`` are still
  present and run as part of this suite (Req 3.1); this file does not modify
  them.
* Every module under ``src/explain/`` still imports (Req 3.2 - nothing deleted).

**Validates: Requirements 3.1, 3.2, 3.3**
"""
from __future__ import annotations

import importlib
import json
import pkgutil
from pathlib import Path

import httpx
import pytest

import src.explain as explain_pkg
from src.agentic import llm as L


# --- Req 3.1 / 3.3: the shared httpx backend is unchanged ------------------

def _backend(handler, clock, max_retries=5, timeout_s=30.0):
    """An OpenAICompatBackend wired to an in-memory transport (no network)."""
    return L.OpenAICompatBackend(
        base_url="http://llm.test/v1", api_key="k", model="m",
        timeout_s=timeout_s, max_retries=max_retries,
        clock=clock.monotonic, sleep=clock.sleep,
        transport=httpx.MockTransport(handler))


def _ok(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_openai_compat_backend_still_sends_openai_compatible_payload(fake_clock):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return _ok(" T02 ")

    b = _backend(handler, fake_clock)
    assert b.model == "m"
    # complete(): parsed/stripped reply, 16-token chooser payload at temp 0
    assert b.complete("p") == "T02"
    assert seen[0] == {"model": "m", "temperature": 0, "max_tokens": 16,
                       "messages": [{"role": "user", "content": "p"}]}
    # complete_text(): raw reply returned verbatim, honouring max_tokens
    assert b.complete_text("hi", max_tokens=1024) == " T02 "
    assert seen[1]["temperature"] == 0 and seen[1]["max_tokens"] == 1024
    assert seen[1]["messages"] == [{"role": "user", "content": "hi"}]


def test_openai_compat_backend_requires_a_key():
    with pytest.raises(RuntimeError):
        L.OpenAICompatBackend(api_key="")


def test_openai_compat_backend_deadline_already_passed_makes_no_call(fake_clock):
    calls = []
    b = _backend(lambda r: calls.append(r) or _ok("x"), fake_clock)
    with pytest.raises(TimeoutError):
        b.complete_text("p", max_tokens=256, deadline=fake_clock.now)
    assert calls == []


def test_get_backend_openai_compat_returns_the_shared_backend(fake_clock):
    b = L.get_backend("openai_compat", base_url="http://llm.test/v1",
                      api_key="k", model="m", clock=fake_clock.monotonic,
                      sleep=fake_clock.sleep,
                      transport=httpx.MockTransport(lambda r: _ok("z")))
    assert isinstance(b, L.OpenAICompatBackend)
    assert b.model == "m"
    assert b.complete("p") == "z"


def test_get_backend_mock_and_unknown_name_unchanged():
    assert isinstance(L.get_backend("mock"), L.MockBackend)
    with pytest.raises(ValueError):
        L.get_backend("no_such_backend")


# --- Req 3.1: the existing httpx-backend unit tests are retained -----------

def test_existing_llm_unit_test_module_is_present_and_importable():
    path = Path(__file__).with_name("test_llm_unit.py")
    assert path.is_file(), "tests/explain/test_llm_unit.py must be retained"
    mod = importlib.import_module("tests.explain.test_llm_unit")
    # A couple of the httpx-backend tests it owns, so a silent gutting is caught.
    for name in ("test_complete_text_payload_and_raw_reply",
                 "test_complete_payload_unchanged",
                 "test_deadline_already_passed_makes_no_call"):
        assert callable(getattr(mod, name, None)), f"{name} missing from test_llm_unit"


# --- Req 3.2: every src/explain module still imports -----------------------

def _explain_module_names():
    names = []
    for info in pkgutil.walk_packages(explain_pkg.__path__,
                                      prefix=explain_pkg.__name__ + "."):
        names.append(info.name)
    return sorted(names)


def test_every_src_explain_module_still_imports():
    names = _explain_module_names()
    # Sanity: discovery found the known modules, so an empty list can't pass.
    assert "src.explain.narrator" in names
    assert "src.explain.config" in names
    assert "src.explain.groq_backend" in names
    for name in names:
        importlib.import_module(name)  # ImportError here fails the test
