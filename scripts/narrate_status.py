import json, pathlib, sys

p = pathlib.Path("logs/streamlit_app.jsonl")
if not p.exists():
    sys.exit("no log file yet")

last = None
for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
    try:
        rec = json.loads(line)
    except Exception:
        continue
    if rec.get("message") == "narrate complete":
        last = rec

if last is None:
    print("No narrate lines yet - submit a complaint first.")
    raise SystemExit(0)

result = last.get("result")
attempts = last.get("attempts")
cache_hit = last.get("cache_hit")
reason = last.get("reason")
model = last.get("model")
ts = last.get("timestamp")

print(f"latest narrate @ {ts}")
print(f"  model={model} attempts={attempts} cache_hit={cache_hit} result={result} reason={reason}")
print()
if result == "parsed":
    print("  >>> LLM PATH  (explanation was AI-written and accepted)")
elif result == "failure":
    print(f"  >>> LLM CALLED BUT FAILED ({reason}) -> fell back to template")
elif result == "fallback":
    print(f"  >>> TEMPLATE FALLBACK, no LLM call ({reason})")
else:
    print("  >>> unknown result")
