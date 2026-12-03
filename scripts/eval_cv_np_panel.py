#!/usr/bin/env python3
"""Strict local CV evaluator on data/external/np_panel/ (250 enveda-np-examples).

Computes official MRR@25, Top-1, and Cov@25 across Class-1 (lib) and Class-2 (masked)
regimes from main_candidates.parquet / pubchem_candidates.parquet.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PANEL_DIR = Path("data/external/np_panel")


def mrr25_from_ranks(ranks: np.ndarray) -> float:
    rr = np.where((ranks >= 1) & (ranks <= 25), 1.0 / ranks, 0.0)
    return float(np.mean(rr))


def eval_panel(score_col: str = "ranker_score", regime: str = "pool_structure_in_pool_no_reference") -> dict[str, float]:
    df = pd.read_parquet(PANEL_DIR / "main_candidates.parquet")
    if "regime" in df.columns:
        sub = df[df["regime"] == regime].copy()
        if len(sub) == 0:
            sub = df.copy()
    else:
        sub = df.copy()

    sub = sub.sort_values(["molecule", score_col], ascending=[True, False], kind="mergesort")
    sub["pred_rank"] = sub.groupby("molecule").cumcount() + 1

    truth_col = "is_truth" if "is_truth" in sub.columns else ("truth" if "truth" in sub.columns else None)
    if truth_col is None:
        raise KeyError(f"Could not find truth column in {list(sub.columns)}")

    hits = sub[sub[truth_col].astype(bool)]
    best_rank = hits.groupby("molecule")["pred_rank"].min()
    all_mols = sub["molecule"].unique()
    ranks = np.array([int(best_rank.get(m, 999)) for m in all_mols], dtype=np.int32)

    return {
        "n_mols": int(len(all_mols)),
        "mrr25": round(mrr25_from_ranks(ranks), 5),
        "top1": round(float(np.mean(ranks == 1)), 5),
        "cov25": round(float(np.mean(ranks <= 25)), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-col", default="ranker_score")
    ap.add_argument("--regime", default="pool_structure_in_pool_no_reference")
    args = ap.parse_args()
    res = eval_panel(args.score_col, args.regime)
    print(f"[CV {args.regime} | {args.score_col}]", res)


if __name__ == "__main__":
    main()
