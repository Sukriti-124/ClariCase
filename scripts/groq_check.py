"""Standalone Groq endpoint probe for the ClariCase Narrator.

Tests whether the configured Groq key + model actually work, in isolation
from the Streamlit app. Reads the same EXPLAIN_* names the Narrator uses, so
what passes here is what the app will use.

Credentials are read from the environment. Set them first, for example:

    $env:EXPLAIN_API_KEY = "gsk_..."
    $env:EXPLAIN_MODEL   = "openai/gpt-oss-120b"
    .venv/Scripts/python.exe scripts/groq_check.py

Options:
    --list    list the model ids your key can access, then exit
    --model X override EXPLAIN_MODEL for this run only

It sends one tiny chat request and prints OK + the reply, or the exact Groq
error (e.g. model_not_found). It never prints the API key.
"""
from __future__ import annotations

import argparse
import os
import sys

BASE_URL = os.environ.get("EXPLAIN_BASE_URL") or "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true",
                    help="list accessible model ids and exit")
    ap.add_argument("--model", help="override EXPLAIN_MODEL for this run")
    args = ap.parse_args(argv)

    key = os.environ.get("EXPLAIN_API_KEY")
    if not key:
        sys.exit("Set EXPLAIN_API_KEY first (and EXPLAIN_MODEL, or pass --model).")

    try:
        import httpx
    except ImportError:
        sys.exit("httpx is not installed: pip install httpx")

    headers = {"Authorization": f"Bearer {key}"}

    if args.list:
        try:
            r = httpx.get(f"{BASE_URL}/models", headers=headers, timeout=30.0)
            r.raise_for_status()
            ids = sorted(m["id"] for m in r.json().get("data", []))
            print(f"{len(ids)} model(s) your key can access:\n")
            for mid in ids:
                print(f"  {mid}")
            return 0
        except Exception as e:  # noqa: BLE001
            print(f"model list failed: {type(e).__name__}: {str(e)[:300]}", file=sys.stderr)
            return 2

    model = args.model or os.environ.get("EXPLAIN_MODEL") or DEFAULT_MODEL
    print(f"Testing model: {model}")
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 64,
        "messages": [{"role": "user",
                      "content": "Reply with exactly: ClariCase Groq endpoint OK"}],
    }
    try:
        r = httpx.post(f"{BASE_URL}/chat/completions", headers=headers,
                       json=payload, timeout=30.0)
    except Exception as e:  # noqa: BLE001
        print(f"request failed: {type(e).__name__}: {str(e)[:300]}", file=sys.stderr)
        return 2

    if r.status_code != 200:
        print(f"DENIED (HTTP {r.status_code}): {r.text[:400]}", file=sys.stderr)
        print("\nTip: if this says model_not_found, run with --list to see valid ids.")
        return 1

    reply = r.json()["choices"][0]["message"]["content"].strip()
    print("\nRESULT: endpoint OK")
    print(f"model replied: {reply[:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

