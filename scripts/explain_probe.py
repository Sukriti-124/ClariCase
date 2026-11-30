"""Iterate the Narrator prompt against the LIVE Groq LLM and the real validator.

Runs a complaint through the full explain pipeline exactly like the Streamlit
app (improved_model_1 + routing -> record -> narrate), then prints whether the
LLM narration was ACCEPTED or fell back, and lists every failed validator
check. Reads EXPLAIN_* from .streamlit/secrets.toml so it uses the real key.

    .venv/Scripts/python.exe scripts/explain_probe.py
    .venv/Scripts/python.exe scripts/explain_probe.py --text "my complaint ..."
"""
from __future__ import annotations

import sys, io
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import argparse
import tomllib
import pathlib
import uuid

from src.app.pii import mask
from src.improved_model_1.predict import load_model, predict
from src.explain.config import load_config
from src.explain.narrator import Narrator
from src.explain.labels import display_label
from src.explain.pipeline import explain_streamlit

MODEL_PATH = "docs/metrics/improved_model_1/model.joblib"

SAMPLES = [
    "A collection agency keeps calling me several times a day about a debt I already "
    "paid off. When I ask them to verify it in writing, they hang up and call back "
    "from a different number.",
    "My credit report shows a late payment from a loan I paid on time. I have the "
    "bank statement proving it cleared before the due date, but the bureau keeps "
    "rejecting my dispute without any explanation.",
    "My mortgage was sold to a new servicer and now my automatic payments are not "
    "applied correctly. They report me as late even though the money leaves my "
    "account on the first of every month.",
]


def _secrets() -> dict:
    raw = tomllib.loads(pathlib.Path(".streamlit/secrets.toml").read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not isinstance(v, dict)}


def run_one(text: str, bundle, cfg) -> bool:
    masked = mask(text)
    pred = predict(text, model=bundle)
    issues = pred["issue_top_k"][:3]
    outcome = {
        "chosen_team": {"id": pred["predicted_team_id"], "name": pred["predicted_team_name"]},
        "top_issues": [{"rank": n, "issue_id": i["issue_id"], "label": i["issue_label"],
                        "display_label": display_label(i["issue_label"]), "prob": i["confidence"]}
                       for n, i in enumerate(issues, 1)],
        "issue_order": "probability", "auto_route": pred["route"] == "auto",
        "route": pred["route"], "scenario": "primary_only",
    }
    narrator = Narrator(cfg)  # no caches: always a fresh LLM call
    res = explain_streamlit(
        request_id=str(uuid.uuid4()), raw_text=masked, masked_text=masked,
        vectorizer=bundle["vectorizer"], hsvm=bundle["model"],
        team_classes=bundle["team_classes"],
        served_issues=[i["issue_id"] for i in issues],
        confidence=pred["confidence"], global_threshold=bundle.get("global_threshold"),
        outcome=outcome, model_versions={"improved_model_1": pred["model_name"]},
        narrator=narrator, vectorizers={"improved_model_1": bundle["vectorizer"]})

    print("=" * 78)
    print("COMPLAINT:", text[:90], "...")
    print("ROUTED   :", pred["predicted_team_name"], "| route:", pred["route"])
    if res.narration is None:
        print("NO NARRATION:", res.error)
        return False
    expl = res.narration.explanation
    print("SOURCE   :", expl.source, "| fallback_reason:", expl.fallback_reason)
    print("-" * 78)
    print("CONSUMER :", expl.consumer_summary)
    print("-" * 78)
    print("AGENT    :", expl.agent_summary)
    print("-" * 78)
    for a in res.narration.audit:
        v = a.validation
        if isinstance(v, dict) and v.get("failed"):
            for f in v["failed"]:
                print("  FAIL:", f.get("check"), "|", repr(f.get("offending")), "|", f.get("reason"))
    return expl.source == "llm"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", help="single complaint to test")
    ap.add_argument("--n", type=int, default=3, help="how many samples to run")
    args = ap.parse_args(argv)

    cfg = load_config({}, _secrets())
    print("config: backend=%s model=%s enabled=%s base_url=%r" % (
        cfg.backend, cfg.model, cfg.enabled, cfg.base_url))
    bundle = load_model(MODEL_PATH)

    texts = [args.text] if args.text else SAMPLES[:args.n]
    accepted = 0
    for t in texts:
        if run_one(t, bundle, cfg):
            accepted += 1
    print("=" * 78)
    print(f"ACCEPTED (source=llm): {accepted}/{len(texts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
