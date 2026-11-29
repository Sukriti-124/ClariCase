"""Shared logging setup for the ClariCase prediction pipeline.

This module is the single, reusable logging setup for every pipeline module
reachable from ``streamlit_app.py`` (Req 1.4). It must be importable from any
pipeline file *without side effects* so that importing it can never trigger a
circular import or configure logging as a surprise (Req 9.3). Handlers are only
attached when :func:`configure` is called explicitly.

Only the public surface, constants, and shared state live here for now. The
function bodies are filled in by later tasks:

- ``snippet``                       -> task 1.2
- correlation-id helpers            -> task 1.4
- correlation-id filter / formatters -> tasks 2.1-2.3
- ``configure`` / ``get_logger``    -> tasks 2.5-2.6
- ``log_step``                      -> task 3.1
"""

from __future__ import annotations

import contextvars
import datetime
import json
import logging
import os
import time
import uuid
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Iterator

# --- Constants -------------------------------------------------------------

#: Name of the application logger. Handlers attach here (not the root logger)
#: so library noise can be controlled separately (Req 1.3). Every module gets a
#: child of this logger via :func:`get_logger`.
LOGGER_NAME = "claricase"

#: Environment variable overriding the application log level (Req 10.2).
ENV_LOG_LEVEL = "CLARICASE_LOG_LEVEL"

#: Default level for the application logger when the env var is unset (Req 10.1).
DEFAULT_LOG_LEVEL = "INFO"

#: Environment variable overriding the log directory (Req 10.3).
ENV_LOG_DIR = "CLARICASE_LOG_DIR"

#: Default log directory when the env var is unset (Req 10.3).
DEFAULT_LOG_DIR = "logs/"

#: File name of the human-readable rotating log (Req 2.1).
TEXT_LOG_FILENAME = "streamlit_app.log"

#: File name of the JSON-lines rotating log (Req 2.2).
JSON_LOG_FILENAME = "streamlit_app.jsonl"

#: Per-file size bound before a rotating handler rolls over (Req 2.5). ~5 MB
#: keeps a single file small enough to read while holding a useful history.
LOG_MAX_BYTES = 5 * 1024 * 1024

#: Number of rotated backups each handler keeps (Req 2.5). A small cap bounds
#: total disk use to roughly ``(backupCount + 1) * maxBytes`` per file.
LOG_BACKUP_COUNT = 3

#: Marker attribute set on handlers attached by :func:`configure`. It is the
#: logger-level sentinel that, together with :data:`_configured`, makes repeat
#: calls idempotent even across Streamlit reruns that re-import this module or
#: reset the module flag (Req 1.2).
_HANDLER_SENTINEL = "_claricase_managed"

#: Format string for the human-readable log (Req 2.3). Each line carries a
#: timestamp, level, logger/module name, the correlation id (injected by
#: :class:`CorrelationIdFilter`), and the message. ``%(levelname)-5s`` pads the
#: level to a fixed width so the columns line up for reading by eye.
TEXT_FORMAT = "%(asctime)s %(levelname)-5s %(name)s [%(correlation_id)s] %(message)s"

# --- Shared state ----------------------------------------------------------

#: Module-level flag guarding :func:`configure` so repeated calls (for example
#: on Streamlit reruns) do not attach duplicate handlers (Req 1.2).
_configured: bool = False

#: Holds the correlation id for the complaint currently being processed. A
#: ContextVar keeps the id available to helpers deep in the call chain without
#: threading it through every signature (Req 4.1-4.3). ``None`` when no complaint
#: is in flight.
_correlation_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "claricase_correlation_id", default=None
)


# --- Logging filter --------------------------------------------------------


def _silence_handler_errors(handler: logging.Handler) -> logging.Handler:
    """Make ``handler`` swallow any write/emit error instead of surfacing it.

    Python already routes an exception raised inside ``Handler.emit`` through
    :meth:`logging.Handler.handleError`, which does not re-raise by default
    (it only prints to ``stderr`` when :data:`logging.raiseExceptions` is set).
    To guarantee a logging fault can never propagate into the pipeline (Req 9.1)
    we go one step further and replace ``handleError`` with a no-op, so even a
    write failure on a rotating file handler is silently dropped rather than
    printed or raised. The handler is returned for convenient chaining.
    """
    handler.handleError = lambda record: None  # type: ignore[assignment]
    return handler


class CorrelationIdFilter(logging.Filter):
    """Inject a ``correlation_id`` attribute onto every log record.

    The text format string references ``%(correlation_id)s``, which would raise
    a formatting error on any record that lacks the attribute. Attaching this
    filter to the handlers guarantees the attribute is always present: it reads
    the current id from the :data:`_correlation_id` ContextVar, falling back to
    a blank string when no complaint is in flight (Req 2.3, 4.4). A record that
    already carries a ``correlation_id`` (for example one set explicitly via
    ``extra=``) is left untouched.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        if not hasattr(record, "correlation_id"):
            record.correlation_id = _correlation_id.get() or ""
        return True


# --- Formatters ------------------------------------------------------------


def _text_formatter() -> logging.Formatter:
    """Build the human-readable log formatter (Req 2.3, 7.4).

    Returns a plain :class:`logging.Formatter` using :data:`TEXT_FORMAT`, which
    renders a timestamp, level, logger name, correlation id, and message. The
    ``correlation_id`` field is supplied by :class:`CorrelationIdFilter`, which
    must be attached to any handler using this formatter so the format string
    never fails on a record that lacks the attribute (Req 2.3, 4.4).

    Error records carry a traceback automatically: ``logging.Formatter`` appends
    the formatted ``exc_info`` after the message whenever a record was emitted
    with ``exc_info`` set (for example via ``logger.exception(...)`` or
    ``logger.error(..., exc_info=True)``), so the human-readable log includes the
    traceback for errors without any extra configuration (Req 7.4).
    """
    return logging.Formatter(TEXT_FORMAT)


#: Attribute names that every :class:`logging.LogRecord` carries. Anything on a
#: record that is *not* in this set is treated as an "extra" field (for example
#: something passed via ``logger.info(..., extra={...})``) and is merged into the
#: JSON object. The names are taken from ``logging.LogRecord.__init__`` plus the
#: attributes the logging machinery sets afterwards (``message``, ``asctime``);
#: ``correlation_id``, ``step``, and ``duration_ms`` are listed too because they
#: are promoted to top-level keys explicitly rather than treated as extras.
_STANDARD_LOGRECORD_ATTRS: frozenset[str] = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
        # Set by the logging machinery while formatting, not a user extra.
        "message",
        "asctime",
        # Promoted to dedicated top-level keys below, so never duplicated as an
        # extra field.
        "correlation_id",
        "step",
        "duration_ms",
    }
)


class JsonFormatter(logging.Formatter):
    """Render each log record as a single-line JSON object (Req 2.4, 7.4).

    The object always carries ``timestamp`` (ISO-8601, UTC), ``level``,
    ``logger``, ``message``, ``correlation_id``, ``step`` and ``duration_ms``.
    ``step`` and ``duration_ms`` are ``None`` when the record does not supply
    them (for example an ordinary log line that is not a timed pipeline step).

    Any attribute set on the record that is not part of the standard
    :class:`logging.LogRecord` surface is merged in as an extra field, so
    callers can attach ``team_id``, ``confidence``, ``route``, ``top_issue_id``,
    ``store`` and the like via ``extra={...}`` and have them appear in the JSON
    line (Req 2.4).

    When the record carries exception information, ``exc_type`` and
    ``exc_message`` are added (Req 7.4).

    The correlation id is read from the record when present (the
    :class:`CorrelationIdFilter` injects it), and falls back to the
    :data:`_correlation_id` ContextVar when the record lacks one or carries a
    blank value (Req 4.4).

    Serialisation uses ``default=str`` so any value that is not natively
    JSON-serialisable is coerced with :func:`str` rather than raising, ensuring
    one bad field can never break a whole log line.
    """

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        payload: dict[str, Any] = {
            "timestamp": self._iso_timestamp(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": self._correlation_id(record),
            "step": getattr(record, "step", None),
            "duration_ms": getattr(record, "duration_ms", None),
        }

        # Merge any non-standard record attributes as extra fields. These are
        # values supplied by callers via ``extra={...}``.
        for key, value in record.__dict__.items():
            if key in _STANDARD_LOGRECORD_ATTRS:
                continue
            if key.startswith("_"):
                continue
            payload[key] = value

        # On exception records, surface the type and message (Req 7.4). The
        # human-readable formatter keeps the full traceback; the JSON line keeps
        # the structured type/message.
        if record.exc_info:
            exc_type = record.exc_info[0]
            exc_value = record.exc_info[1]
            payload["exc_type"] = exc_type.__name__ if exc_type else None
            payload["exc_message"] = (
                str(exc_value) if exc_value is not None else None
            )

        # ``default=str`` coerces anything not natively serialisable so a single
        # bad field never breaks the line.
        return json.dumps(payload, default=str)

    @staticmethod
    def _iso_timestamp(record: logging.LogRecord) -> str:
        """Return the record's creation time as an ISO-8601 UTC string."""
        dt = datetime.datetime.fromtimestamp(
            record.created, tz=datetime.timezone.utc
        )
        # Millisecond precision keeps lines compact while staying sortable.
        return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    @staticmethod
    def _correlation_id(record: logging.LogRecord) -> str:
        """Correlation id for the record: use the one on the record when it is a
        non-blank string, otherwise fall back to the ContextVar (Req 4.4)."""
        cid = getattr(record, "correlation_id", None)
        if isinstance(cid, str) and cid:
            return cid
        return _correlation_id.get() or ""


def _json_formatter() -> logging.Formatter:
    """Build the JSON-lines log formatter (Req 2.4, 7.4).

    Returns a :class:`JsonFormatter`, which renders one JSON object per record
    with the structured keys described on that class. Unlike the text formatter
    it does not depend on :class:`CorrelationIdFilter`: it reads the correlation
    id from the record when present and otherwise falls back to the ContextVar,
    so a JSON handler stays correct even without the filter attached.
    """
    return JsonFormatter()


# --- Public API (bodies filled in by later tasks) --------------------------


def configure(*, level: str | None = None, log_dir: Path | None = None) -> None:
    """Attach the text and JSON rotating handlers to the ``claricase`` logger
    exactly once per process (Req 1.1, 1.2).

    The level is resolved from ``level`` when given, otherwise from
    :data:`ENV_LOG_LEVEL` (``CLARICASE_LOG_LEVEL``), defaulting to
    :data:`DEFAULT_LOG_LEVEL` (``INFO``) (Req 10.1, 10.2). The directory is
    resolved from ``log_dir`` when given, otherwise from :data:`ENV_LOG_DIR`
    (``CLARICASE_LOG_DIR``), defaulting to :data:`DEFAULT_LOG_DIR` (``logs/``)
    (Req 10.3); it is created if missing (Req 2.6).

    Two :class:`~logging.handlers.RotatingFileHandler` instances are attached to
    the named ``claricase`` logger: a text handler writing
    ``streamlit_app.log`` with :func:`_text_formatter`, and a JSON handler
    writing ``streamlit_app.jsonl`` with :func:`_json_formatter`. Both are
    size-bounded via :data:`LOG_MAX_BYTES`/:data:`LOG_BACKUP_COUNT` (Req 2.5),
    carry the :class:`CorrelationIdFilter`, and are tagged with the
    :data:`_HANDLER_SENTINEL` marker. The logger's level is set from the
    resolved level and ``propagate`` is turned off so the app's lines do not
    also flow to the root logger (Req 1.3, 2.1, 2.2).

    Idempotency is guarded two ways so repeated Streamlit reruns never add
    duplicate handlers (Req 1.2): the module-level :data:`_configured` flag
    short-circuits a second call in the same process, and a logger sentinel
    (any handler already carrying :data:`_HANDLER_SENTINEL`) short-circuits even
    when the module flag was reset, for example by a reload.

    Failure isolation (Req 9.1): every attached handler is wrapped by
    :func:`_silence_handler_errors` so a write error can never propagate into
    the pipeline. File-handler creation is wrapped in ``try``/``except``; if a
    rotating file handler cannot be created (for example the directory is not
    writable) the call does not raise but falls back to a
    :class:`logging.StreamHandler` and records that the fallback was used.
    """
    global _configured

    logger = logging.getLogger(LOGGER_NAME)

    # Logger sentinel: if a managed handler is already attached, this process
    # has configured the logger before (even if the module flag was reset by a
    # reload), so do nothing (Req 1.2).
    already_managed = any(
        getattr(handler, _HANDLER_SENTINEL, False) for handler in logger.handlers
    )
    if _configured or already_managed:
        _configured = True
        return

    # Resolve the level from the argument, then the env var, then the default
    # (Req 10.1, 10.2).
    resolved_level = level or os.environ.get(ENV_LOG_LEVEL) or DEFAULT_LOG_LEVEL

    # Resolve the directory from the argument, then the env var, then the
    # default (Req 10.3). Directory creation is best-effort: a failure here
    # must not raise into the pipeline, so it is handled with the file handlers
    # below (Req 9.1).
    resolved_dir = Path(
        log_dir or os.environ.get(ENV_LOG_DIR) or DEFAULT_LOG_DIR
    )

    correlation_filter = CorrelationIdFilter()

    def _file_handler(filename: str, formatter: logging.Formatter) -> logging.Handler:
        """Build a rotating file handler, or a stream-handler fallback.

        Creating the directory and opening the rotating file can fail (missing
        permissions, read-only filesystem). To keep :func:`configure` from ever
        raising (Req 9.1), any such failure falls back to a
        :class:`logging.StreamHandler` writing to ``stderr`` so logging still
        works without a file, and the fallback is noted on the returned handler.
        """
        try:
            resolved_dir.mkdir(parents=True, exist_ok=True)  # Req 2.6
            handler: logging.Handler = RotatingFileHandler(
                resolved_dir / filename,
                maxBytes=LOG_MAX_BYTES,
                backupCount=LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
        except Exception:
            # Fall back to a stream handler rather than raising (Req 9.1).
            handler = logging.StreamHandler()
            setattr(handler, "_claricase_fallback", True)
        handler.setFormatter(formatter)
        handler.addFilter(correlation_filter)
        setattr(handler, _HANDLER_SENTINEL, True)
        return _silence_handler_errors(handler)

    # Text handler -> streamlit_app.log (Req 2.1, 2.5), JSON handler ->
    # streamlit_app.jsonl (Req 2.2, 2.5); each isolated from write errors.
    text_handler = _file_handler(TEXT_LOG_FILENAME, _text_formatter())
    json_handler = _file_handler(JSON_LOG_FILENAME, _json_formatter())

    logger.addHandler(text_handler)
    logger.addHandler(json_handler)

    # Set the application logger's level and keep its lines off the root logger
    # so library noise stays separate (Req 1.3, 10.1).
    logger.setLevel(resolved_level)
    logger.propagate = False

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a child of the ``claricase`` logger for ``name`` (Req 1.3, 1.4).

    Every pipeline module calls ``logsetup.get_logger(__name__)`` so that its
    lines land on a child of the named ``claricase`` logger and propagate up to
    the handlers :func:`configure` attached there (Req 1.3, 1.4). Returning a
    child keeps each module's logger name distinct (so the source module is
    visible in each line) while sharing one set of handlers.

    ``name`` is normalised so the result always lives under the ``claricase``
    namespace:

    - ``None`` or an empty/blank name yields the ``claricase`` logger itself.
    - ``"claricase"`` or any ``"claricase.*"`` name is returned as-is (it is
      already in the namespace), avoiding a doubled ``claricase.claricase``
      prefix when a caller passes an already-qualified name.
    - Any other name (for example a module's ``__name__`` such as
      ``src.app.pii``) becomes ``claricase.<name>``.

    The returned logger carries no handlers of its own; it relies on
    propagation to the ``claricase`` parent, so a module may obtain its logger
    before or after :func:`configure` runs.
    """
    if not name or not name.strip():
        return logging.getLogger(LOGGER_NAME)
    if name == LOGGER_NAME or name.startswith(LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def new_correlation_id(tracking_id: str | None = None) -> str:
    """Set and return the current correlation id: the tracking id when given,
    otherwise a stable ``req-<8 hex>`` id (Req 4.1-4.3).

    When ``tracking_id`` is provided it becomes the correlation id so log records
    carry the complaint's tracking id (Req 4.2). When it is absent a temporary
    request id ``req-<8 hex>`` is generated; the id is stored in the ContextVar
    and returned, so the same id is reused for the rest of that complaint's steps
    (Req 4.1, 4.3).
    """
    if tracking_id:
        cid = tracking_id
    else:
        cid = f"req-{uuid.uuid4().hex[:8]}"
    set_correlation_id(cid)
    return cid


def set_correlation_id(cid: str | None) -> None:
    """Write the current correlation id into the ContextVar (Req 4.1)."""
    _correlation_id.set(cid)


def get_correlation_id() -> str | None:
    """Read the current correlation id from the ContextVar, or ``None`` when no
    complaint is in flight (Req 4.4)."""
    return _correlation_id.get()


@contextmanager
def log_step(logger: logging.Logger, step: str, **fields) -> Iterator[None]:
    """Record a pipeline step: start at DEBUG, then on exit log the step name,
    ``duration_ms``, and ``fields`` at INFO; on exception log at error with
    elapsed time and re-raise (Req 5.1-5.3, 7.1).

    On entry the step start is logged at DEBUG. The step is timed with a
    monotonic clock (:func:`time.perf_counter`) so wall-clock changes cannot
    skew the measurement. On a normal exit the step name, the elapsed
    ``duration_ms`` (a rounded-integer millisecond count), and any ``fields``
    the caller supplied are logged at INFO; ``step``, ``duration_ms`` and the
    extra fields are passed via ``extra=`` so the text formatter and the JSON
    formatter both pick them up as dedicated keys / extra fields (Req 5.1, 5.2).

    If the body raises, the elapsed time up to the failure is logged at ERROR
    with the step name, correlation id, and the exception type and message, then
    the original exception is re-raised unchanged (Req 5.3, 7.1). The error is
    logged with ``exc_info=True`` so the human-readable log gets a traceback and
    the JSON log gets ``exc_type``/``exc_message`` (Req 7.4).

    Every logging call this context manager makes is wrapped so a logging fault
    (a broken handler, a formatter error) can never raise into the pipeline
    (Req 9.1). Crucially, the ``finally`` block only swallows faults from the
    *logging* itself: the original exception from the step body is preserved and
    re-raised by the ``raise`` inside the ``except`` clause, so a logging
    failure can never mask or replace it.
    """
    # Log step start at DEBUG; guard so a logging fault cannot raise (Req 9.1).
    try:
        logger.debug("step start", extra={"step": step})
    except Exception:
        pass

    start = time.perf_counter()
    try:
        yield
    except Exception as exc:
        # Elapsed time up to the failure (Req 5.3).
        duration_ms = int(round((time.perf_counter() - start) * 1000))
        # Guard the error logging so a logging fault cannot mask or replace the
        # original exception (Req 9.1); the original exception is re-raised
        # below regardless of whether logging succeeded.
        try:
            logger.error(
                "step failed",
                exc_info=True,
                extra={
                    "step": step,
                    "duration_ms": duration_ms,
                    "correlation_id": get_correlation_id() or "",
                    "exc_type": type(exc).__name__,
                    "exc_message": str(exc),
                },
            )
        except Exception:
            pass
        # Re-raise the ORIGINAL exception unchanged (Req 7.1, 7.3).
        raise
    else:
        duration_ms = int(round((time.perf_counter() - start) * 1000))
        # Guard the success logging so a logging fault cannot raise into the
        # pipeline (Req 9.1).
        try:
            logger.info(
                "step complete",
                extra={"step": step, "duration_ms": duration_ms, **fields},
            )
        except Exception:
            pass


#: Trailing marker appended to a snippet when the text was truncated (Req 6.4).
TRUNCATION_MARKER = "..."


def snippet(text: str | None, limit: int = 160) -> str:
    """Return a single-line, log-safe snippet of already-masked ``text``,
    truncated to ``limit`` with a trailing marker when cut (Req 6.1, 6.4).

    Callers pass text that PII masking has already redacted; this helper only
    makes it log-safe. It collapses all whitespace runs (including newlines and
    tabs) into single spaces so a record can never span multiple log lines,
    then cuts the result to ``limit`` characters. The truncation marker is
    appended only when the collapsed text was actually longer than ``limit``.

    ``None`` input yields an empty string so callers need no guard of their own.
    """
    if text is None:
        return ""

    # Collapse every run of whitespace (newlines, tabs, repeated spaces) into a
    # single space and trim the ends, guaranteeing a single-line snippet.
    collapsed = " ".join(str(text).split())

    if len(collapsed) <= limit:
        return collapsed

    return collapsed[:limit] + TRUNCATION_MARKER
