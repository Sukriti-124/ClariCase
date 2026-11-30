"""Narrator: turns a Decision_Record into a Narration through an LLM backend.

This module currently holds the prompt builder (design §14, Req 11.4 to 11.7,
11.10). The prompt is plain text in a fixed order:

1. role and rules
2. the Narration JSON schema
3. ``<<<DECISION_RECORD`` block with ``canonical_json(hash_view(record))``
4. ``<<<COMPLAINT`` block with ``masked_text[:1500]``, only when
   ``cfg.include_text`` is true
5. the final instruction

The record block markers are parsed by ``MockBackend`` in
``src/agentic/llm.py``; keep their exact format.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from src.obs import logsetup

from src.explain.cache import ExplanationCache
from src.explain.config import MAX_RETRIES, PROMPT_VERSION, NarratorConfig
from src.explain.narration import (AGENT_MAX, CONSUMER_MAX, FACTS_MAX, PATH_MAX,
                                   Explanation, Narration, ValidationFailure,
                                   ValidationSummary, parse_narration)
from src.explain.record import DecisionRecord, canonical_json, hash_view, record_hash
from src.explain.store import AuditEntry, utc_now_iso
from src.explain.template import template_explanation
from src.explain.validator import ValidatorContext, default_context, validate

# Shared pipeline logger so narrate lines land in the same files as the rest of
# the pipeline (Req 3.6, 7.1). Additive only: never logs the API key or the
# prompt body (Property 3, Req 6.3).
logger = logsetup.get_logger(__name__)

__all__ = ["PROMPT_VERSION", "MAX_COMPLAINT_CHARS", "NARRATION_SCHEMA",
           "RECORD_OPEN", "RECORD_CLOSE", "COMPLAINT_OPEN", "COMPLAINT_CLOSE",
           "FINAL_INSTRUCTION", "build_prompt", "Narrator", "NarrationOutcome"]

MAX_COMPLAINT_CHARS = 1500           # Req 11.5

RECORD_OPEN = "<<<DECISION_RECORD"
RECORD_CLOSE = "DECISION_RECORD>>>"
COMPLAINT_OPEN = "<<<COMPLAINT"
COMPLAINT_CLOSE = "COMPLAINT>>>"

# Narration JSON schema (design §Data Models), bounds shared with narration.py.
NARRATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["consumer_summary", "agent_summary", "cited_facts"],
    "properties": {
        "consumer_summary": {"type": "string", "minLength": 1, "maxLength": CONSUMER_MAX},
        "agent_summary": {"type": "string", "minLength": 1, "maxLength": AGENT_MAX},
        "cited_facts": {
            "type": "array",
            "maxItems": FACTS_MAX,
            "items": {
                "type": "object",
                "required": ["path", "value"],
                "properties": {
                    "path": {"type": "string", "minLength": 1, "maxLength": PATH_MAX},
                    "value": {},
                },
            },
        },
    },
}

# The rules must not contain the literal record/complaint markers, so the
# Mock_Backend finds the real record block.
_RULES = (
    "You explain, in plain English, a complaint-routing decision that has "
    "already been made. Never change or second-guess the decision. Use only "
    "facts in the decision record below. Write both summaries as natural, "
    "readable sentences a person would say out loud, not a list of fields, "
    "codes or statistics.\n"
    "Write both summaries in one reply.\n"
    "consumer_summary: 2 to 4 sentences, at most 120 words, for the consumer. "
    "Explain in everyday language why their complaint was sent to this team "
    "and what the main issue is. Name the team by its exact name and name the "
    "rank-1 issue label exactly as written in the record (copy it "
    "verbatim; do not shorten or rephrase it). Say exactly \"auto-routed\" "
    "or \"sent to human review\". "
    "Use no numbers, no percentages, no model names, no team or issue codes "
    "(like T02 or T02_I002), and none of the words probability, score, "
    "threshold or confidence. Never mention other complaints.\n"
    "agent_summary: 3 to 5 plain-English sentences for a support agent. In "
    "the first sentence state the outcome using the exact phrase "
    "\"auto-routed\" or \"sent to human review\" and name the chosen team. "
    "Then explain, in prose, which words or phrases from the complaint drove "
    "the routing and the issue choice, weaving them in as short quotes. Do "
    "not write a list of sections, model names, scenarios or raw scores; "
    "describe the reasoning instead.\n"
    "QUOTING RULES (strict, breaking them discards your whole answer):\n"
    "- Put double quotes ONLY around a phrase that appears verbatim in the "
    "ALLOWED QUOTES list below, or a sentence copied verbatim from the "
    "complaint text. Quote nothing else: not team names, issue labels, "
    "codes, scenarios, field names or your own paraphrases.\n"
    "- Write team names and issue labels as plain words, NEVER inside "
    "quotation marks.\n"
    "- Copy an allowed quote exactly. Never add a prefix such as word__ or "
    "char__; those never belong in your text.\n"
    "- Do not put any number in quotes. Every number you write must be "
    "copied exactly from the decision record; when unsure, write no number.\n"
    "cited_facts: cite each record fact you rely on as {\"path\": "
    "\"...\", \"value\": ...}, where path is the dotted path of that "
    "value in the decision record (index list items, e.g. "
    "outcome.top_issues.0.label). Only cite paths that exist in the record; "
    "when unsure, cite fewer facts."
)


FINAL_INSTRUCTION = "Reply with one JSON object only."


_NGRAM_PREFIXES = ("word__", "char__")


def _clean_label(label: str) -> str:
    """Strip a vectorizer feature prefix (word__/char__) from a driver label."""
    for pre in _NGRAM_PREFIXES:
        if label.startswith(pre):
            return label[len(pre):]
    return label


def _allowed_quotes(record: dict) -> list:
    """Every phrase the validator accepts as a quote: each driver n-gram
    (prefix stripped) and each driver sentence, across all ok sections."""
    seen = []

    def add(phrase):
        if isinstance(phrase, str):
            s = phrase.strip()
            if s and s not in seen:
                seen.append(s)

    def from_list(drivers):
        if not isinstance(drivers, list):
            return
        for d in drivers:
            if not isinstance(d, dict):
                continue
            if d.get("kind") == "ngram" and isinstance(d.get("label"), str):
                add(_clean_label(d["label"]))
            elif d.get("kind") == "sentence" and isinstance(d.get("text"), str):
                add(d["text"])

    sections = record.get("sections") or {}
    for name in sorted(sections):
        sec = sections[name]
        if not isinstance(sec, dict):
            continue
        from_list(sec.get("drivers"))
        if name == "improved_model_1":
            det = sec.get("details") or {}
            issue = det.get("issue") if isinstance(det, dict) else None
            if isinstance(issue, dict):
                from_list(issue.get("drivers"))
    return seen

def _required_phrases(record: dict) -> dict:
    """Exact strings the consumer_summary must contain verbatim: the chosen
    team name and the rank-1 issue label (full form). Empty when absent."""
    out = {"team_name": "", "issue_label": ""}
    outcome = record.get("outcome") if isinstance(record, dict) else None
    if not isinstance(outcome, dict):
        return out
    team = outcome.get("chosen_team")
    if isinstance(team, dict) and isinstance(team.get("name"), str):
        out["team_name"] = team["name"]
    issues = outcome.get("top_issues")
    if isinstance(issues, list) and issues and isinstance(issues[0], dict):
        lab = issues[0].get("label") or issues[0].get("display_label")
        if isinstance(lab, str):
            out["issue_label"] = lab
    return out


def build_prompt(record: DecisionRecord | dict, cfg: NarratorConfig,
                 masked_text: str | None) -> str:
    """The Narrator prompt for one record (design §14, Req 11.4 to 11.7).

    The record is serialised with the Record_Serializer after dropping
    request_id, created_at and timings (``hash_view``). The complaint block is
    present only when ``cfg.include_text`` is true and holds at most the first
    1500 characters of ``masked_text``; the caller must pass the Masked_Text
    (Req 11.7). Nothing from ``cfg`` other than ``include_text`` is used, so the
    API key and Agent_Token never reach the prompt.
    """
    rec_obj = json.loads(canonical_json(hash_view(record)))
    quotes = _allowed_quotes(rec_obj)
    quotes_block = ("ALLOWED QUOTES (you may quote only these phrases, copied "
                    "exactly; plus whole sentences from the complaint text):\n"
                    + ("\n".join(f"- {q}" for q in quotes) if quotes
                       else "- (none: do not use any quotation marks)"))
    req = _required_phrases(rec_obj)
    required_block = (
        "REQUIRED WORDING: include both of these exact strings verbatim, "
        "woven naturally into your sentences (do not print the field names "
        "\"team name\" or \"issue label\"; use only the values themselves, which "
        "are allowed even if they contain otherwise-banned words):\n"
        f"- the team name, exactly: {req["team_name"]}\n"
        f"- the issue label, exactly: {req["issue_label"]}")
    parts = [
        _RULES,
        "Narration JSON schema:\n"
        + json.dumps(NARRATION_SCHEMA, sort_keys=True, separators=(",", ":")),
        f"{RECORD_OPEN}\n{canonical_json(hash_view(record))}\n{RECORD_CLOSE}",
        quotes_block,
        required_block,
    ]
    if cfg.include_text:
        text = (masked_text or "")[:MAX_COMPLAINT_CHARS]
        parts.append(f"{COMPLAINT_OPEN}\n{text}\n{COMPLAINT_CLOSE}")
    parts.append(FINAL_INSTRUCTION)
    return "\n\n".join(parts)


@dataclass
class NarrationOutcome:
    """Result of one ``Narrator.narrate`` call.

    ``audit`` holds one entry per backend reply or failure (Req 20.1, 20.5);
    the caller appends them to the Explanation_Store. ``backend_calls`` counts
    calls to ``backend.complete_text`` (0 on a cache hit).
    """
    explanation: Explanation
    audit: list[AuditEntry] = field(default_factory=list)
    backend_calls: int = 0


class Narrator:
    """Turns a Decision_Record into an Explanation (design section 14)."""

    def __init__(self, cfg: NarratorConfig, backend=None, prompt_cache=None,
                 explanation_cache: ExplanationCache | None = None, labels=None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.backend = backend
        self.prompt_cache = prompt_cache
        self.explanation_cache = explanation_cache
        self.labels = labels            # optional (team_names, issue_labels) mappings
        self.clock = clock

    # -- helpers -----------------------------------------------------------

    def _backend(self):
        if self.backend is None:
            c = self.cfg
            if c.backend == "mock":
                from src.agentic.llm import get_backend
                self.backend = get_backend("mock", mode=c.mock_mode, delay_s=c.mock_delay_s)
            else:  # "groq"
                from src.explain.groq_backend import GroqBackend
                self.backend = GroqBackend(
                    api_key=c.api_key, model=c.model, timeout_s=c.timeout_s,
                    base_url=c.base_url, clock=self.clock)
        return self.backend

    def _cache_model(self) -> str:
        # Mock modes must not share PromptCache entries.
        return self.cfg.model if self.cfg.backend != "mock" else f"mock-{self.cfg.mock_mode}"

    def _log_narrate(self, result: str, *, attempts: int, cache_hit: bool = False,
                     reason: str | None = None) -> None:
        """Log the outcome of one ``narrate`` call (Req 3.6, 7.1).

        ``result`` is one of ``parsed`` (the LLM reply was accepted), ``fallback``
        (a template was returned: disabled/no-key config, cache-independent
        rejection, parse error, or validator rejection), or ``failure`` (a
        backend error or timeout). ``attempts`` is the number of backend calls
        made; ``cache_hit`` marks an Explanation_Cache hit (no backend call).
        Guarded so a logging fault can never change narrate behaviour (Req 9.1,
        9.2). Never logs the API key or the prompt body (Property 3, Req 6.3):
        only the backend name, model, attempt count, and outcome are recorded.
        """
        try:
            cfg = self.cfg
            model = self.cfg.model if cfg.backend != "mock" else f"mock-{cfg.mock_mode}"
            logger.info(
                "narrate complete",
                extra={
                    "step": "narrate",
                    "backend": cfg.backend,
                    "model": model,
                    "attempts": attempts,
                    "cache_hit": cache_hit,
                    "result": result,
                    "reason": reason,
                },
            )
        except Exception:
            pass

    def _context(self, masked_text: str | None) -> ValidatorContext:
        ctx = default_context(masked_text, self.cfg.include_text, self.cfg.model)
        if self.labels is not None:
            teams, issues = self.labels
            ctx = ValidatorContext(masked_text=masked_text, include_text=self.cfg.include_text,
                                   team_names=teams, issue_labels=issues,
                                   narrator_model=self.cfg.model)
        return ctx

    # -- main --------------------------------------------------------------

    def narrate(self, record, masked_text: str | None, *, deadline: float) -> NarrationOutcome:
        cfg = self.cfg
        # Frozen deep copy: the decision cannot change (Req 11.9).
        if isinstance(record, DecisionRecord):
            rec = record.model_copy(deep=True)
        else:
            rec = DecisionRecord.model_validate(copy.deepcopy(record))
        h = record_hash(rec, cfg, masked_text)
        audit: list[AuditEntry] = []
        calls = 0

        def template(reason: str, failed=()) -> NarrationOutcome:
            return NarrationOutcome(
                template_explanation(rec, reason, failed, record_hash=h,
                                     created_at=utc_now_iso()), audit, calls)

        if not cfg.enabled:
            self._log_narrate("fallback", attempts=calls, reason="invalid_config")
            return template("invalid_config")
        if cfg.backend == "groq" and not cfg.api_key:
            self._log_narrate("fallback", attempts=calls, reason="no_api_key")
            return template("no_api_key")

        if self.explanation_cache is not None:
            try:
                cached = self.explanation_cache.get(h)
            except Exception:
                cached = None
            if cached is not None:
                self._log_narrate("parsed", attempts=calls, cache_hit=True)
                return NarrationOutcome(self._llm(cached, h), audit, 0)

        prompt = build_prompt(rec, cfg, masked_text)
        model = self._cache_model()
        psha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

        def log(source: str, **kw) -> None:
            audit.append(AuditEntry(
                request_id=rec.request_id, created_at=utc_now_iso(), backend=cfg.backend,
                model=model, prompt_version=PROMPT_VERSION, prompt_sha256=psha,
                record_hash=h, explanation_source=source, **kw))

        raw = None
        if self.prompt_cache is not None:
            try:
                raw = self.prompt_cache.get(model, prompt)
            except Exception:
                raw = None
        if raw is None:
            if self.clock() >= deadline:
                log("template", failure_reason="timeout")
                self._log_narrate("failure", attempts=calls, reason="timeout")
                return template("timeout")
            try:
                calls += 1
                raw = self._backend().complete_text(prompt, max_tokens=cfg.max_tokens,
                                                    deadline=deadline)
            except Exception as e:
                reason = "timeout" if isinstance(e, TimeoutError) else "backend_failure"
                log("template", failure_reason=f"{reason}: {type(e).__name__}")
                self._log_narrate("failure", attempts=calls,
                                  reason=f"{reason}: {type(e).__name__}")
                return template(reason)
            if self.prompt_cache is not None:
                try:
                    self.prompt_cache.put(model, prompt, raw)
                except Exception:
                    pass

        parsed = parse_narration(raw)
        failed: tuple = ()
        reason = "parse_error"
        accepted = False
        validation = None
        if parsed.ok:
            try:
                result = validate(parsed.narration, rec, self._context(masked_text))
                accepted, failed, reason = result.accepted, result.failed, "validator_rejection"
            except Exception:
                reason = "validator_rejection"
            validation = {"accepted": accepted,
                          "failed": [{"check": f.check, "offending": f.offending,
                                      "reason": f.reason} for f in failed]}
        if accepted:
            log("llm", raw_reply=raw, parsed=parsed.narration, validation=validation)
            if self.explanation_cache is not None:
                try:
                    self.explanation_cache.put(h, parsed.narration)
                except Exception:
                    pass
            self._log_narrate("parsed", attempts=calls)
            return NarrationOutcome(self._llm(parsed.narration, h), audit, calls)

        log("template", raw_reply=raw, parsed=parsed.narration if parsed.ok else None,
            parse_error=None if parsed.ok else "; ".join(parsed.errors),
            validation=validation, failure_reason=reason)
        if self.prompt_cache is not None:
            try:
                self.prompt_cache.delete(model, prompt)
            except Exception:
                pass
        self._log_narrate("fallback", attempts=calls, reason=reason)
        return template(reason, failed)

    @staticmethod
    def _llm(n: Narration, h: str) -> Explanation:
        return Explanation(
            consumer_summary=n.consumer_summary, agent_summary=n.agent_summary,
            cited_facts=list(n.cited_facts), source="llm", fallback_reason=None,
            validation=ValidationSummary(accepted=True, failed=[]),
            record_hash=h, created_at=utc_now_iso())