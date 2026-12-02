"""
Autonomous Kaggle Monitor & Auto-Submitter for Enveda CASMI 2026.
1. Automatically submits redaelkrouchni2/casmi26-podium-v66-trineural (v2) once daily quota resets (00:01 UTC).
2. Monitors all PENDING submissions until every submission finishes scoring, logging updates to kaggle_monitor.log.
"""

import datetime
import os
import subprocess
import time
from pathlib import Path

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
PODIUM_KERNEL = "redaelkrouchni2/casmi26-podium-v66-trineural"
PODIUM_VER = "2"
PODIUM_MSG = "Podium Tri-Neural v2 (NLC+NPX0.38+ICE+GL + ours_v120 + ChemBERTa-2 + MIST-CF 100%-adduct)"
LOG_PATH = Path("kaggle_monitor.log")


def log(msg: str) -> None:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def run_kaggle(args: list[str]) -> tuple[int, str]:
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = "KGAT_c05f5d6010d99d62018c01a8f29bd538"
    p = subprocess.run(["kaggle"] + args, capture_output=True, text=True, env=env)
    return p.returncode, (p.stdout + "\n" + p.stderr).strip()


def main() -> None:
    podium_submitted = False
    last_snapshot = ""
    log("Started Kaggle Monitor & Auto-Submitter.")

    # Up to 12 hours max watch
    for tick in range(240):
        # 1. Try submitting Podium v2 after 00:01 UTC
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        if not podium_submitted and (now_utc.hour == 0 and now_utc.minute >= 1 or now_utc.hour >= 1):
            rc, out = run_kaggle([
                "competitions", "submit", "-c", COMP,
                "-k", PODIUM_KERNEL, "-v", PODIUM_VER,
                "-f", "submission.csv", "-m", PODIUM_MSG,
            ])
            log(f"Auto-submit Podium v2 (rc={rc}): {out}")
            if rc == 0 and "Submission ref:" in out:
                podium_submitted = True

        # 2. Check all submissions
        rc, out = run_kaggle(["competitions", "submissions", "-c", COMP])
        if rc == 0:
            if out != last_snapshot:
                log("Submissions updated:\n" + out)
                last_snapshot = out
            pending_count = out.count("SubmissionStatus.PENDING")
            if podium_submitted and pending_count == 0:
                log("ALL submissions scored and Podium v2 complete! Exiting monitor cleanly.")
                break
        else:
            log(f"Warning: kaggle submissions check returned rc={rc}: {out}")

        time.sleep(180)


if __name__ == "__main__":
    main()
