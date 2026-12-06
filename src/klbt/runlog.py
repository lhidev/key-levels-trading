"""Append-only run log (runs.csv). Rows are never deleted or edited."""
from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime, timezone

from klbt.config import ROOT, config_hash

RUNS = ROOT / "runs.csv"
FIELDS = ["time_utc", "git_commit", "config_hash", "version", "period", "results"]


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def require_clean_tree() -> None:
    """Refuse to run on real data unless the code that runs is exactly the logged commit."""
    out = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    dirty = [l for l in out.splitlines() if not l[3:].startswith(("runs.csv", "reports/"))]
    if dirty:
        raise SystemExit("Working tree is dirty; commit first so runs.csv records the code that ran:\n"
                         + "\n".join(dirty))


def log_run(version: str, period: str, results: dict) -> dict:
    row = dict(time_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               git_commit=git_commit(), config_hash=config_hash(), version=version,
               period=period, results=json.dumps(results, sort_keys=True, default=str))
    new = not RUNS.exists()
    with open(RUNS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row
