"""
Autonomous GPU Slot & Submission Orchestrator:
- Watches Podium Tri-Neural v3 and Podium v4 R1Unlock.
- Submits each to the competition as soon as its Kaggle GPU run reaches COMPLETE.
- Immediately launches DreaMS v3 real 100k-molecule GPU training as soon as a GPU slot frees up.
"""

import datetime
import os
import subprocess
import time

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
K_V3 = "redaelkrouchni2/casmi26-podium-v66-trineural"
K_V4 = "redaelkrouchni2/casmi26-podium-v4-r1unlock"
DREAMS_DIR = "/home/antigravity/REDA-android/enveda-casmi-2026-molecule-id-from/kaggle/casmi-dreams-finetune"


def log(msg: str) -> None:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S UTC")
    print(f"[{ts}] {msg}", flush=True)


def run_k(args: list[str]) -> tuple[int, str]:
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = "KGAT_c05f5d6010d99d62018c01a8f29bd538"
    p = subprocess.run(["kaggle"] + args, capture_output=True, text=True, env=env)
    return p.returncode, (p.stdout + " " + p.stderr).strip()


def main() -> None:
    v3_done = False
    v4_done = False
    dreams_pushed = False
    log("Orchestrator started: waiting for v3/v4 to complete...")

    for _ in range(90):  # up to ~45 minutes
        if not v3_done:
            rc, st = run_k(["kernels", "status", K_V3])
            if "COMPLETE" in st:
                log(f"v3 COMPLETE! Submitting {K_V3} v3...")
                rc2, out2 = run_k([
                    "competitions", "submit", "-c", COMP,
                    "-k", K_V3, "-v", "3", "-f", "submission.csv",
                    "-m", "Clean Tri-Neural v3 (0.34*v1 + 0.33*v80 + 0.33*ours_v120 + NLC + NPX0.38 + ICE/GL)",
                ])
                log(f"v3 submit (rc={rc2}): {out2}")
                v3_done = True
            elif "ERROR" in st:
                log(f"v3 ERROR: {st}")
                v3_done = True

        if not v4_done:
            rc, st = run_k(["kernels", "status", K_V4])
            if "COMPLETE" in st:
                log(f"v4 COMPLETE! Submitting {K_V4} v1...")
                rc2, out2 = run_k([
                    "competitions", "submit", "-c", COMP,
                    "-k", K_V4, "-v", "1", "-f", "submission.csv",
                    "-m", "Podium v4 R1Unlock (VT Quad-Neural +v120 + Class-2 R1 ICE/GL Unlock + NLC_RANK1=True)",
                ])
                log(f"v4 submit (rc={rc2}): {out2}")
                v4_done = True
            elif "ERROR" in st:
                log(f"v4 ERROR: {st}")
                v4_done = True

        if (v3_done or v4_done) and not dreams_pushed:
            log("GPU slot freed! Pushing real DreaMS 201M 100k-molecule training v3...")
            rc, out = run_k(["kernels", "push", "-p", DREAMS_DIR])
            log(f"DreaMS v3 push (rc={rc}): {out}")
            if rc == 0 and "successfully pushed" in out:
                dreams_pushed = True

        if v3_done and v4_done and dreams_pushed:
            log("ALL 3 ACTIONS COMPLETE (v3 submitted, v4 submitted, DreaMS v3 launched on GPU)!")
            break

        time.sleep(30)


if __name__ == "__main__":
    main()
