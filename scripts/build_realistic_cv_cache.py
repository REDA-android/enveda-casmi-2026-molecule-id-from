#!/usr/bin/env python3
"""Realistic base-ranking benchmark cache (offline) built from the 250-NP panel `main_candidates.parquet`.

Each panel molecule appears in 3 scenarios. We re-weight them to mimic the CASMI test mix and cache per-list
arrays (ranker score, lib_max, polarity, truth rank) in `data/cache/realistic_cv_cache.pkl` so each ablation is seconds.

Strata (decomposed reporting): strong (lib_max >= 0.825), weak ESI+ , weak ESI- (or mixed), and out-of-pool
(scenario `structure_removed_from_pool`). Zero popularity feature is ever used.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data/external/np_panel"
OUT = ROOT / "data/cache/realistic_cv_cache.pkl"
# Scenario weights -> ~64% weak overall, ~45% out-of-pool-like (the user's 50-60% target is met for weak)
SCEN_W = {"reference_in_other_libraries": 0.40, "structure_in_pool_no_reference": 0.15, "structure_removed_from_pool": 0.45}
TAU = 0.825


def rr(order_truth: np.ndarray) -> float:
    idx = np.where(order_truth[:25])[0]
    return 1.0 / (idx[0] + 1) if len(idx) else 0.0


def build() -> list[dict]:
    mc = pd.read_parquet(PANEL / "main_candidates.parquet", columns=["scenario", "molecule", "rank", "candidate_key", "ranker_score", "is_truth", "lib_max"])
    pn = pd.read_parquet(PANEL / "panel.parquet", columns=["molecule", "modes"])
    pos_only = dict(zip(pn.molecule.astype(str), pn.modes.astype(str) == "positive"))
    recs = []
    for (sc, mol), g in mc.groupby(["scenario", "molecule"], sort=False, observed=True):
        g = g.sort_values("rank", kind="mergesort")
        recs.append(dict(
            scenario=str(sc), mol=str(mol), lib_max=float(g.lib_max.iloc[0]), pos_only=bool(pos_only.get(str(mol), False)),
            score=g.ranker_score.to_numpy(np.float64), truth=g.is_truth.to_numpy(bool), n=len(g),
        ))
    return recs


def strata(r: dict) -> list[str]:
    s = ["all"]
    if r["scenario"] == "structure_removed_from_pool":
        s.append("out_of_pool")
    if r["lib_max"] >= TAU:
        s.append("strong")
    else:
        s.append("weak_esi_pos" if r["pos_only"] else "weak_esi_neg_or_mixed")
    return s


def weighted_report(recs: list[dict], per_list_rr: np.ndarray, label: str) -> dict:
    out = {}
    for name in ("all", "strong", "weak_esi_pos", "weak_esi_neg_or_mixed", "out_of_pool"):
        num = den = 0.0
        for r, v in zip(recs, per_list_rr):
            if name in strata(r):
                w = SCEN_W[r["scenario"]]
                num += w * v
                den += w
        out[name] = num / den if den else float("nan")
    return out


def main() -> None:
    recs = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(recs, OUT.open("wb"))
    base = np.array([rr(r["truth"]) for r in recs])
    share = {n: sum(SCEN_W[r["scenario"]] for r in recs if n in strata(r)) / sum(SCEN_W[r["scenario"]] for r in recs) for n in ("strong", "weak_esi_pos", "weak_esi_neg_or_mixed", "out_of_pool")}
    print(f"cached {len(recs)} lists -> {OUT}")
    print("weighted stratum shares:", {k: round(v, 3) for k, v in share.items()})
    rep = weighted_report(recs, base, "base")
    print("BASE MRR@25:", {k: round(v, 4) for k, v in rep.items()})

    # Premise check for STRAT: where does the truth sit in the weak group, by stratum?
    print("\nTruth-rank distribution of the base list (share of lists):")
    for name in ("strong", "weak_esi_pos", "weak_esi_neg_or_mixed", "out_of_pool"):
        rk = []
        for r in recs:
            if name in strata(r):
                t = np.where(r["truth"])[0]
                rk.append(t[0] + 1 if len(t) else 999)
        rk = np.array(rk)
        print(f"  {name:22s} n={len(rk):4d} R1={np.mean(rk == 1):.3f} R2-4={np.mean((rk >= 2) & (rk <= 4)):.3f} R5-25={np.mean((rk >= 5) & (rk <= 25)):.3f} miss={np.mean(rk > 25):.3f}")

    # Rank-1 lock premise: is the base score margin (top1 - top2) predictive of rank-1 correctness?
    print("\nRank-1 confidence (score margin top1-top2) vs rank-1 correctness:")
    marg = np.array([r["score"][0] - r["score"][1] if r["n"] > 1 else 0.0 for r in recs])
    ok1 = np.array([bool(r["truth"][0]) for r in recs])
    qs = np.quantile(marg, [0, 0.25, 0.5, 0.75, 1.0])
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (marg >= lo) & (marg <= hi)
        print(f"  margin [{lo:6.2f},{hi:6.2f}] n={m.sum():4d} P(rank1 correct)={ok1[m].mean():.3f}")


if __name__ == "__main__":
    main()
