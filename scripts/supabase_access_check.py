"""Standalone Supabase access probe for the complaints table.

Reads SUPABASE_URL / SUPABASE_KEY from the environment (same as
supabase_read.py). Reports the database role the key authenticates as (when
a helper RPC is available) and tests SELECT, INSERT, UPDATE and DELETE,
reporting which the current key/role is allowed to do. The INSERT uses a
throwaway tracking_id and is deleted at the end, so the table is left
unchanged.

Run from the repo root:
    python scripts/supabase_access_check.py

Optional role reporting: if you create this helper once in the Supabase SQL
editor, the probe will print the role your key maps to:

    create or replace function public.whoami()
      returns text language sql security invoker as $$ select current_user $$;
    grant execute on function public.whoami() to anon, authenticated, service_role;
"""
from __future__ import annotations

import os
import sys

TABLE = "complaints"
PROBE_ID = "CC-PROBE0"


def main() -> int:
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY")
    if not url or not key:
        sys.exit("Set SUPABASE_URL and SUPABASE_KEY first.")
    try:
        from supabase import create_client
    except ImportError:
        sys.exit("supabase-py is not installed: pip install supabase")

    client = create_client(url, key)

    # Role reporting (best-effort; needs the public.whoami() helper above).
    try:
        who = client.rpc("whoami", {}).execute().data
        print(f"\nDatabase role for this key: {who}")
    except Exception as e:  # noqa: BLE001
        print("\nDatabase role: unknown (create the public.whoami() helper in "
              "the docstring to see it).")
        print(f"  (reason: {str(e)[:120]})")

    results: dict[str, str] = {}

    # SELECT
    try:
        client.table(TABLE).select("tracking_id", count="exact", head=True).execute()
        results["SELECT"] = "OK"
    except Exception as e:  # noqa: BLE001
        results["SELECT"] = f"DENIED: {str(e)[:160]}"

    # INSERT (throwaway row)
    row = {
        "tracking_id": PROBE_ID,
        "complaint_text": "access probe - safe to delete",
        "team_id": "PROBE",
        "team_name": "Probe",
        "confidence": 0.0,
        "status": "Received",
    }
    inserted = False
    try:
        client.table(TABLE).insert(row).execute()
        results["INSERT"] = "OK"
        inserted = True
    except Exception as e:  # noqa: BLE001
        results["INSERT"] = f"DENIED: {str(e)[:160]}"

    # UPDATE (only meaningful if the probe row exists)
    if inserted:
        try:
            client.table(TABLE).update({"status": "Routed"}).eq(
                "tracking_id", PROBE_ID).execute()
            results["UPDATE"] = "OK"
        except Exception as e:  # noqa: BLE001
            results["UPDATE"] = f"DENIED: {str(e)[:160]}"

        # DELETE (cleanup + privilege test)
        try:
            client.table(TABLE).delete().eq("tracking_id", PROBE_ID).execute()
            results["DELETE"] = "OK"
        except Exception as e:  # noqa: BLE001
            results["DELETE"] = f"DENIED: {str(e)[:160]}"
            print("WARNING: probe row", PROBE_ID, "could not be deleted; remove it manually.")
    else:
        results["UPDATE"] = "SKIPPED (insert denied)"
        results["DELETE"] = "SKIPPED (insert denied)"

    print(f"\nSupabase access for table '{TABLE}' as the configured key:\n")
    for op in ("SELECT", "INSERT", "UPDATE", "DELETE"):
        print(f"  {op:7} {results.get(op)}")
    print()
    all_ok = all(results.get(op) == "OK" for op in ("SELECT", "INSERT", "UPDATE", "DELETE"))
    print("RESULT:", "all operations permitted - the app can run" if all_ok
          else "some operations DENIED - see the hint in the message above")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
