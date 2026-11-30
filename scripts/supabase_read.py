"""Read complaints from Supabase, standalone.

Set SUPABASE_URL and SUPABASE_KEY in the environment (or in a .env file at
the repo root), then run from the repo root:

    python scripts/supabase_read.py
    python scripts/supabase_read.py --limit 20
    python scripts/supabase_read.py --tracking-id CC-ABC234
    python scripts/supabase_read.py --count          # just the row count
    python scripts/supabase_read.py --csv out.csv    # dump all rows to CSV

This does not touch the app's config. It reads credentials only from the
environment, so it is a clean way to check whether the key and table
permissions work. It only reads; it never writes.

Use the service-role (secret) key. The public/anon key usually lacks table
privileges and fails with "permission denied for table complaints". Never
commit the key: keep it in the environment or a gitignored .env file.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

TABLE = "complaints"
PAGE_SIZE = 1000      # Supabase returns at most 1000 rows per request
ORDER_COLUMN = "submitted_at"


def make_client():
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY")
    if not url or not key:
        sys.exit(
            "Set SUPABASE_URL and SUPABASE_KEY in the environment "
            "(or a .env file) before running this script."
        )
    try:
        from supabase import create_client
    except ImportError:
        sys.exit("supabase-py is not installed: pip install supabase")
    return create_client(url, key)


def read_rows(client, limit: int) -> list[dict]:
    """Newest first, paged so a large table still comes back in full."""
    rows: list[dict] = []
    while len(rows) < limit:
        start = len(rows)
        end = min(start + PAGE_SIZE, limit) - 1   # range() end is inclusive
        page = (client.table(TABLE).select("*")
                .order(ORDER_COLUMN, desc=True)
                .range(start, end).execute().data)
        rows.extend(page)
        if len(page) < end - start + 1:           # short page = last page
            break
    return rows


def read_one(client, tracking_id: str) -> dict | None:
    rows = (client.table(TABLE).select("*")
            .eq("tracking_id", tracking_id).limit(1).execute().data)
    return rows[0] if rows else None


def total_count(client) -> int:
    # head=True fetches no rows, only the count header.
    resp = client.table(TABLE).select("*", count="exact", head=True).execute()
    return resp.count or 0


def print_row(row: dict) -> None:
    for key in ("tracking_id", "submitted_at", "team_id", "team_name",
                "confidence", "status", "route", "issue_id", "issue_label"):
        if key in row:
            print(f"  {key:14} {row[key]}")
    text = row.get("complaint_text")
    if text:
        snippet = text if len(text) <= 160 else text[:160] + "…"
        print(f"  {'complaint':14} {snippet}")
    print()


def to_csv(rows: list[dict], path: str) -> None:
    if not rows:
        print("no rows to write")
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=10,
                    help="max rows to read, newest first (default 10)")
    ap.add_argument("--tracking-id", help="read a single complaint by its ID")
    ap.add_argument("--count", action="store_true",
                    help="print only the total number of complaints")
    ap.add_argument("--csv", metavar="PATH",
                    help="write the rows to a CSV file instead of printing")
    args = ap.parse_args(argv)

    client = make_client()

    try:
        if args.tracking_id:
            row = read_one(client, args.tracking_id)
            if row is None:
                print(f"no complaint with tracking_id {args.tracking_id}")
                return 1
            print_row(row)
            return 0

        if args.count:
            print(f"{total_count(client)} complaints in {TABLE}")
            return 0

        rows = read_rows(client, args.limit)
    except Exception as e:  # noqa: BLE001 - report the API error plainly
        print(f"read failed: {type(e).__name__}: {str(e)[:500]}", file=sys.stderr)
        return 2

    print(f"read {len(rows)} row(s) from {TABLE} (newest first)\n")
    if args.csv:
        to_csv(rows, args.csv)
    else:
        for row in rows:
            print_row(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
