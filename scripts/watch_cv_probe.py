#!/usr/bin/env python3
"""Automated watcher: waits for `casmi26-paired-cv-probe`, downloads `paired_cv_cache.pkl`, runs local ablations."""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SLUG_PROBE = "casmi26-paired-cv-probe"
SLUG_V17 = "casmi26-titan-v17-dreams-union"
OUT_PKL = REPO / "data/cache/paired_cv_cache.pkl"
OUT_TXT = REPO / "data/cache/paired_cv_ablations.txt"


def _status(slug: str) -> str:
    r = subprocess.run(
        ["kaggle", "kernels", "status", f"redaelkrouchni2/{slug}"],
        capture_output=True, text=True, check=False,
    )
    return (r.stdout + r.stderr).strip()


def _fetch_log_tail(slug: str, n_lines: int = 30) -> str:
    tok = (Path.home() / ".kaggle/access_token").read_text().strip()
    url = f"https://www.kaggle.com/api/v1/kernels/output?userName=redaelkrouchni2&kernelSlug={slug}"
    d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})).read())
    lines = d.get("log", "").splitlines()
    return "\n".join(lines[-n_lines:])


def main() -> None:
    t0 = time.time()
    max_wait_s = 7200
    while time.time() - t0 < max_wait_s:
        st_p = _status(SLUG_PROBE)
        st_17 = _status(SLUG_V17)
        print(f"[{int(time.time()-t0):4d}s] probe={st_p} | v17={st_17}", flush=True)
        if "COMPLETE" in st_p:
            break
        if "ERROR" in st_p or "CANCEL" in st_p:
            print("=== PROBE FAILED ===\n" + _fetch_log_tail(SLUG_PROBE, 40), flush=True)
            raise SystemExit(1)
        time.sleep(90)
    else:
        raise SystemExit("Timed out after 7200s waiting for casmi26-paired-cv-probe")

    # Fetch paired_cv_cache.pkl directly from kernel output files API
    tok = (Path.home() / ".kaggle/access_token").read_text().strip()
    url = f"https://www.kaggle.com/api/v1/kernels/output?userName=redaelkrouchni2&kernelSlug={SLUG_PROBE}"
    d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})).read())
    files = d.get("files", [])
    hit = [f for f in files if f.get("fileName") == "paired_cv_cache.pkl"]
    if hit and hit[0].get("url"):
        OUT_PKL.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(hit[0]["url"], OUT_PKL)
    else:
        tmp_dl = Path("/tmp/probe_dl")
        tmp_dl.mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "kernels", "output", f"redaelkrouchni2/{SLUG_PROBE}", "-p", str(tmp_dl)], check=True)
        (tmp_dl / "paired_cv_cache.pkl").replace(OUT_PKL)
    print(f"[DOWNLOADED] {OUT_PKL} ({OUT_PKL.stat().st_size/1e6:.2f} MB)", flush=True)

    res = subprocess.run(["python3", str(REPO / "scripts/run_paired_cv_ablations.py")], capture_output=True, text=True, check=True)
    OUT_TXT.write_text(res.stdout, encoding="utf-8")
    print(res.stdout, flush=True)


if __name__ == "__main__":
    main()
