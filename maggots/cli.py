"""Diagnostics and job control."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from . import distributed
from .errors import MaggotsError
from .jobs import JobQueue
from .resources import runtime_report
from .store import Store


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="maggots")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="runtime diagnostics")
    sub.add_parser("distributed", help="process-group status")
    jobs = sub.add_parser("jobs")
    jobs.add_argument("--database", default=str(Path.home() / ".maggots" / "state.sqlite"))
    actions = jobs.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    for name in ("inspect", "cancel", "retry"):
        actions.add_parser(name).add_argument("job_id")
    args = parser.parse_args(argv)

    if args.command == "doctor":
        output = runtime_report()
    elif args.command == "distributed":
        output = distributed.status()
    else:
        try:
            queue = JobQueue(Store(args.database))
            if args.action == "list":
                output = [asdict(job) for job in queue.list()]
            else:
                call = {"inspect": queue.get, "cancel": queue.cancel, "retry": queue.retry}
                output = asdict(call[args.action](args.job_id))
        except (MaggotsError, RuntimeError) as exc:
            raise SystemExit(f"error: {exc}") from None
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
