#!/usr/bin/env python3
"""Step 1 — Failure-Mode Forensics on 250-NP Benchmark (Exact Buckets A / B / C).

Stratifies all queries across all 3 CASMI 2026 regimes into:
  - Rank 1 (Already solved)
  - Bucket A: Rank 2-5 (Near-miss isomers — splits into Same-Formula vs Diff-Formula)
  - Bucket B: Rank 6-25 (Calibration / scoring mismatch)
  - Bucket C: Rank >25 or Missing (Blind spots)
Quantifies exact maximum theoretical MRR@25 headroom per bucket before any modeling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def run_forensics() -> None:
    mc = pd.read_parquet("data/external/np_panel/main_candidates.parquet")
    panel = pd.read_parquet("data/external/np_panel/panel.parquet")
    mc["molecule"] = mc["molecule"].astype(str)
    mc["candidate_key"] = mc["candidate_key"].astype(str)
    mc["formula"] = mc["formula"].astype(str)

    print("=== FAILURE-MODE FORENSICS (250 timsTOF Natural Products, Exact MRR@25) ===")
    for scen, sdf in mc.groupby("scenario", observed=True):
        n_q = 0
        mrr_sum = 0.0
        b_r1 = 0
        b_a, b_a_samef, gain_a = 0, 0, 0.0
        b_b, b_b_samef, gain_b = 0, 0, 0.0
        b_c, b_c_in_mc, gain_c = 0, 0, 0.0

        for mol, g in sdf.groupby("molecule", sort=False):
            n_q += 1
            g = g.sort_values("rank", kind="mergesort")
            seen = set()
            rank_pos = 0
            truth_rank = None
            top1_form = ""
            truth_form = ""
            for ck, is_t, fm in zip(g["candidate_key"], g["is_truth"].to_numpy(dtype=bool), g["formula"]):
                if ck in seen:
                    continue
                seen.add(ck)
                rank_pos += 1
                if rank_pos == 1:
                    top1_form = fm
                if is_t:
                    truth_rank = rank_pos
                    truth_form = fm
                    break
            if truth_rank is None:
                b_c += 1
                gain_c += 1.0
            elif truth_rank == 1:
                b_r1 += 1
                mrr_sum += 1.0
            elif 2 <= truth_rank <= 5:
                b_a += 1
                if truth_form == top1_form:
                    b_a_samef += 1
                rr = 1.0 / truth_rank
                mrr_sum += rr
                gain_a += 1.0 - rr
            elif 6 <= truth_rank <= 25:
                b_b += 1
                if truth_form == top1_form:
                    b_b_samef += 1
                rr = 1.0 / truth_rank
                mrr_sum += rr
                gain_b += 1.0 - rr
            else:
                b_c += 1
                b_c_in_mc += 1
                gain_c += 1.0

        print(f"\n[{scen}] N={n_q} | Base MRR@25 = {mrr_sum/n_q:.5f} | Rank-1 = {b_r1}/{n_q} ({100*b_r1/n_q:.1f}%)")
        print(f"  Bucket A (Rank 2-5)   : {b_a:3d}/{n_q} (same-formula={b_a_samef}/{b_a}) | Max ΔMRR@25 = +{gain_a/n_q:.5f}")
        print(f"  Bucket B (Rank 6-25)  : {b_b:3d}/{n_q} (same-formula={b_b_samef}/{b_b}) | Max ΔMRR@25 = +{gain_b/n_q:.5f}")
        print(f"  Bucket C (Rank>25/Mis): {b_c:3d}/{n_q} (in_mc_tail={b_c_in_mc}/{b_c}) | Max ΔMRR@25 = +{gain_c/n_q:.5f}")

    # Also check Bucket C on Out-of-Pool vs PubChem candidate coverage!
    p_cov = int((panel["n_truth_rows_pubchem"] > 0).sum())
    print(f"\n[PUBCHEM COVERAGE ON 250 NPs] Truth present in PubChem window: {p_cov}/250 ({100*p_cov/250:.1f}%)")
    print(f"  Median PubChem window size: {panel['n_pubchem_window'].median():.0f} | Median pool window: {panel['n_pool_window'].median():.0f}")


if __name__ == "__main__":
    run_forensics()
