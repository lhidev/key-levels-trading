"""Databento batch download for the approved NQ purchase.

Safety rules (from the user's purchase approval):
  * batch jobs only (no streaming), each submitted at most once;
  * always list existing jobs before submitting, never resubmit a job whose ID is recorded;
  * re-quote and refuse if the total exceeds the approved limit;
  * verify every downloaded file's SHA-256 against Databento's manifest.

The API key is read from DATABENTO_API_KEY. In the cloud container the proxy injects the real
key, so the variable may hold a placeholder. The key is never printed or written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from klbt.config import load_config, data_dir

PLACEHOLDER = "db-" + "x" * 29


def client():
    import databento as db
    return db.Historical(key=os.environ.get("DATABENTO_API_KEY") or PLACEHOLDER)


def job_specs(cfg: dict) -> list[dict]:
    p = cfg["data"]["futures"]["purchase"]
    return [dict(dataset=p["dataset"], symbols=p["symbols"], stype_in=p["stype_in"], schema=s,
                 start=p["start"], end=p["end"]) for s in p["schemas"]]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_done(c, job_ids: list[str], timeout_s: int = 7200, poll_s: int = 30) -> None:
    t0 = time.time()
    while True:
        states = {j["id"]: j["state"] for j in c.batch.list_jobs(
            states=["queued", "processing", "done", "expired"], since="2025-01-01")}
        pending = [i for i in job_ids if states.get(i) != "done"]
        print(time.strftime("%H:%M:%S"), {i: states.get(i) for i in job_ids}, flush=True)
        if any(states.get(i) == "expired" for i in job_ids):
            sys.exit("A job has expired; its files can no longer be downloaded.")
        if not pending:
            return
        if time.time() - t0 > timeout_s:
            sys.exit("Timed out waiting for jobs.")
        time.sleep(poll_s)


def download_and_verify(c, job_id: str, out_root: Path) -> list[dict]:
    files = c.batch.list_files(job_id)
    out_dir = out_root / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    have_all = all((out_dir / f["filename"]).exists() and
                   sha256(out_dir / f["filename"]) == f["hash"].split(":", 1)[-1] for f in files)
    if not have_all:
        c.batch.download(job_id=job_id, output_dir=out_root)
    report = []
    for f in files:
        path = out_dir / f["filename"]
        expected = f["hash"].split(":", 1)[-1]
        got = sha256(path) if path.exists() else None
        ok = got == expected and path.stat().st_size == f["size"]
        report.append(dict(job_id=job_id, file=f["filename"], size=f["size"], sha256=got, ok=ok))
        print(("OK  " if ok else "BAD ") + f"{job_id}/{f['filename']} {f['size']:,} bytes", flush=True)
    if not all(r["ok"] for r in report):
        sys.exit(f"Checksum/size mismatch in job {job_id}. Do not use these files.")
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true",
                    help="never submit; wait for and download the recorded jobs")
    args = ap.parse_args(argv)
    cfg = load_config()
    c = client()
    ddir = data_dir(cfg)
    jobs_file = ddir / "databento_jobs.json"
    recorded = cfg["data"]["futures"]["purchase"]["job_ids"]  # schema -> job id, committed in config
    if not args.download_only:
        missing = [s for s in job_specs(cfg) if s["schema"] not in recorded]
        if missing:
            sys.exit("Submitting is disabled in this module: jobs were submitted once on 2026-12-06 "
                     "and are recorded in config.yaml / PLAN.md. Use --download-only.")
    ids = list(recorded.values())
    wait_done(c, ids)
    report = []
    for jid in ids:
        report += download_and_verify(c, jid, ddir / "raw" / "databento")
    (ddir / "raw" / "databento" / "verification.json").write_text(json.dumps(report, indent=2))
    print("All files verified.")


if __name__ == "__main__":
    main()
