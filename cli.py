from __future__ import annotations

import argparse
import json
import sys

from agent.observability import CallObservability
from agent.store import OrderStore
from config.settings import Settings, list_tenants


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Voice Agent Operations CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    rep = sub.add_parser("report", help="Show daily call metrics, completion rate, latency, and cost")
    rep.add_argument("--date", default=None, help="UTC date YYYY-MM-DD (default: today)")
    rep.add_argument("--tenant", default=None, help="Filter by tenant_id")

    del_p = sub.add_parser("delete-transcript", help="Delete transcript & PII for a specific call_id")
    del_p.add_argument("call_id", help="Call ID to redact")

    purge_p = sub.add_parser("purge", help="Purge expired transcripts and drafts")
    purge_p.add_argument("--days", type=int, default=None, help="Retention days override")

    sub.add_parser("list-tenants", help="List configured tenant IDs")

    args = parser.parse_args(argv)
    settings = Settings()
    store = OrderStore(settings.sqlite_path())
    obs = CallObservability(settings, store)

    if args.command == "report":
        metrics = store.get_daily_metrics(date_prefix=args.date, tenant_id=args.tenant)
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command == "delete-transcript":
        ok = obs.delete_transcript(args.call_id)
        print(json.dumps({"call_id": args.call_id, "deleted": ok}))
        return 0 if ok else 1

    if args.command == "purge":
        count = obs.purge_expired(retention_days=args.days)
        print(json.dumps({"purged_records": count}))
        return 0

    if args.command == "list-tenants":
        print(json.dumps({"tenants": list_tenants()}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
