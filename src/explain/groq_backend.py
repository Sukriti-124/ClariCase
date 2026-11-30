"""Groq backend for the explain path, built on ``langchain_groq.ChatGroq``.

The Narrator depends on a small Backend protocol (``src/agentic/llm.py``):
``complete(prompt) -> str`` and
``complete_text(prompt, *, max_tokens, deadline=None) -> str``. This module's
:class:`GroqBackend` satisfies that protocol by calling Groq directly through
``langchain_groq.ChatGroq`` -- never the ``openai`` package nor a raw
OpenAI-compatible httpx call. It drops into ``Narrator._backend()`` in place of
the shared ``OpenAICompatBackend`` for the explain live path only; the shared
backend and its non-explain consumers are untouched.

The ``langchain_groq`` import is performed lazily inside the backend (Req 5.2),
so importing this module -- or ``src.explain.config`` / ``src.explain.narrator``
-- does not require ``langchain_groq``. The error only surfaces when a
``GroqBackend`` is actually constructed.

Deadline and timeout handling mirror ``OpenAICompatBackend`` so the Narrator's
behaviour is unchanged: a passed deadline raises ``TimeoutError`` before any
call, the per-call timeout is capped by the time remaining, and a transport
timeout surfaces as ``TimeoutError`` (Req 1.4, 1.5). Logging is additive and
guarded, recording only the model name, latency, and exception type -- never the
API key or the prompt body (Req 4.2).
"""
from __future__ import annotations

import time
from typing import Callable

from src.obs import logsetup

#: Module logger, a child of the shared ``claricase`` logger. Obtained at import
#: with no side effects; handlers are attached only when the app calls
#: ``logsetup.configure()``. Used purely for additive instrumentation.
_log = logsetup.get_logger(__name__)


#: Groq's native OpenAI-compatible endpoint. ``langchain_groq.ChatGroq`` already
#: targets this host and appends ``its own request path`` itself, so a
#: ``base_url`` pointing at Groq's own endpoint must NOT be forwarded: doing so
#: produces a doubled path (``/openai/v1/openai/v1/...``) and a 404. Only a
#: genuinely different base (e.g. a proxy) is passed through.
_GROQ_NATIVE_HOSTS = ("api.groq.com",)


def _effective_base_url(base_url: str | None) -> str | None:
    """Return the base_url to pass to ChatGroq, or ``None`` to use its default.

    A blank value, or any URL whose host is Groq's own endpoint, maps to
    ``None`` so ChatGroq uses its native Groq endpoint. Any other value is
    returned stripped, so a real custom base (proxy/gateway) still works.
    """
    if base_url is None:
        return None
    s = base_url.strip()
    if not s:
        return None
    try:
        from urllib.parse import urlparse
        host = (urlparse(s).hostname or "").lower()
    except Exception:
        host = ""
    if host in _GROQ_NATIVE_HOSTS:
        return None
    return s


def _log_llm_call(model: str, *, duration_ms: int,
                  exc: BaseException | None = None) -> None:
    """Emit one ``llm_call`` log line, never raising into the caller.

    Records only the model name and latency, plus the exception *type* on
    failure. It never logs the prompt body or the API key: neither is passed in,
    so neither can leak (Req 4.2). All logging is guarded so a logging fault
    cannot disturb the backend path. Mirrors the pattern in
    ``src/agentic/llm.py``.
    """
    try:
        fields: dict[str, object] = {"model": model, "duration_ms": duration_ms}
        if exc is None:
            _log.info("llm_call complete", extra={"step": "llm_call", **fields})
        else:
            fields["exc_type"] = type(exc).__name__
            _log.error("llm_call failed", exc_info=True,
                       extra={"step": "llm_call", **fields})
    except Exception:
        pass


class GroqBackend:
    """Backend protocol over ``langchain_groq.ChatGroq`` for the explain path.

    ``chat_factory`` is an injection seam for tests: when ``None`` the real
    ``ChatGroq`` is resolved (lazily) and used; a stub lets tests run with no
    network and no real ``langchain_groq``. The stub (or real class) is called
    with keyword arguments ``model``, ``api_key``, ``temperature``,
    ``max_tokens``, ``timeout``, ``max_retries`` (and ``base_url`` when set), and
    the result must expose ``invoke(messages)`` returning an object whose
    ``.content`` is the reply text.

    ``base_url`` defaults to ``None``, which lets ChatGroq use its own Groq
    endpoint; a supplied value is passed through. No OpenAI base URL is required
    (Req 2.5).
    """

    model: str

    def __init__(self, *, api_key: str, model: str,
                 timeout_s: float = 30.0,
                 base_url: str | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 chat_factory: Callable[..., object] | None = None) -> None:
        if not api_key:
            raise RuntimeError(
                "No API key: set EXPLAIN_API_KEY, or use EXPLAIN_BACKEND=mock "
                "for a dry run")
        self.model = model
        self._api_key = api_key           # never logged (Req 4.2)
        self.timeout_s = timeout_s
        self.base_url = _effective_base_url(base_url)
        self._clock = clock
        self._chat_factory = chat_factory

    def _factory(self) -> Callable[..., object]:
        """Resolve the ChatGroq factory, importing ``langchain_groq`` lazily.

        The import lives here (not at module scope) so importing this module or
        the Narrator/config modules does not require ``langchain_groq`` (Req
        5.2); the ``ImportError`` only appears when a backend call needs it.
        """
        if self._chat_factory is not None:
            return self._chat_factory
        from langchain_groq import ChatGroq
        return ChatGroq

    def _invoke(self, prompt: str, *, max_tokens: int,
                deadline: float | None) -> str:
        """Shared call path for ``complete`` and ``complete_text``.

        Raises ``TimeoutError`` when the deadline has already passed (before any
        ChatGroq construction or call) and when the underlying invocation times
        out; other exceptions propagate unchanged.
        """
        timeout = self.timeout_s
        if deadline is not None:
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise TimeoutError("narrator deadline reached")
            timeout = min(self.timeout_s, remaining)

        kwargs: dict[str, object] = {
            "model": self.model,
            "api_key": self._api_key,
            "temperature": 0,
            "max_tokens": max_tokens,
            "timeout": timeout,
            "max_retries": 0,
        }
        if self.base_url is not None:
            kwargs["base_url"] = self.base_url

        chat = self._factory()(**kwargs)
        try:
            message = chat.invoke([_human_message(prompt)])
        except TimeoutError:
            raise
        except Exception as exc:
            if _is_timeout(exc):
                raise TimeoutError(str(exc) or "request timed out") from exc
            raise
        content = getattr(message, "content", "")
        return content if isinstance(content, str) else ""

    def complete(self, prompt: str) -> str:
        """A short reply (``max_tokens=16``), stripped. Part of the protocol;
        not used by the explain live path, present for completeness."""
        t0 = time.perf_counter()
        try:
            out = self._invoke(prompt, max_tokens=16, deadline=None).strip()
        except Exception as exc:
            _log_llm_call(self.model,
                          duration_ms=int((time.perf_counter() - t0) * 1000),
                          exc=exc)
            raise
        _log_llm_call(self.model,
                      duration_ms=int((time.perf_counter() - t0) * 1000))
        return out

    def complete_text(self, prompt: str, *, max_tokens: int,
                      deadline: float | None = None) -> str:
        """Whole reply text, unparsed, at temperature 0.

        A passed deadline raises ``TimeoutError`` before any ChatGroq call (Req
        1.4); a request that exceeds the per-call timeout or the deadline cap
        raises ``TimeoutError`` (Req 1.5). The reply ``.content`` is returned
        verbatim (``""`` when absent), with no body parsing (Req 1.3).
        """
        t0 = time.perf_counter()
        try:
            out = self._invoke(prompt, max_tokens=max_tokens, deadline=deadline)
        except Exception as exc:
            _log_llm_call(self.model,
                          duration_ms=int((time.perf_counter() - t0) * 1000),
                          exc=exc)
            raise
        _log_llm_call(self.model,
                      duration_ms=int((time.perf_counter() - t0) * 1000))
        return out


def _human_message(prompt: str) -> object:
    """A ``HumanMessage`` for the prompt, importing ``langchain_core`` lazily so
    module import stays free of the langchain dependency (Req 5.2)."""
    from langchain_core.messages import HumanMessage
    return HumanMessage(content=prompt)


def _is_timeout(exc: BaseException) -> bool:
    """True when ``exc`` looks like a request/transport timeout from ChatGroq or
    its client, so it can be surfaced as ``TimeoutError`` (Req 1.5).

    ChatGroq wraps the underlying Groq/httpx client, whose timeout error types we
    do not import here (to keep the import local). We match structurally: the
    exception's class name, or that of any cause/context in its chain, mentions
    "timeout".
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if "timeout" in type(cur).__name__.lower():
            return True
        cur = cur.__cause__ or cur.__context__
    return False
