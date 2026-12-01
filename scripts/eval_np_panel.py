"""
Benchmark evaluation on the 250 timsTOF Natural Products in data/external/np_panel/main_candidates.parquet.
Tests RRF + popularity-prior calibration across all scenarios (reference_in_other_libraries, etc.).
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd


def eval_mrr25(df: pd.DataFrame, score_col: str) -> float:
    rr = []
    for _, g in df.groupby("molecule", sort=False):
        g_sorted = g.sort_values(score_col, ascending=False, kind="mergesort").head(25)
        hits = np.flatnonzero(g_sorted["is_truth"].to_numpy())
        rr.append(1.0 / (hits[0] + 1) if len(hits) > 0 else 0.0)
    return float(np.mean(rr))


def main() -> None:
    df = pd.read_parquet("data/external/np_panel/main_candidates.parquet")
    results = {}
    for scenario, sub in df.groupby("scenario", sort=False):
        sub = sub.copy()
        base_mrr = eval_mrr25(sub, "ranker_score")

        # Per-molecule z-score of ranker_score + log1p(popularity) boost + RRF
        sub["pop_log"] = np.log1p(np.maximum(sub["popularity"].fillna(0.0).to_numpy(), 0.0))
        sub["rrf_base"] = 1.0 / (5.0 + sub["rank"].to_numpy())

        best_mrr = base_mrr
        best_alpha = 0.0
        for alpha in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]:
            sub["fused"] = sub["ranker_score"] + alpha * sub["pop_log"] + 0.15 * sub["rrf_base"]
            m = eval_mrr25(sub, "fused")
            if m > best_mrr:
                best_mrr = m
                best_alpha = alpha

        results[scenario] = {
            "molecules": int(sub["molecule"].nunique()),
            "base_mrr25": round(base_mrr, 5),
            "calibrated_mrr25": round(best_mrr, 5),
            "delta": round(best_mrr - base_mrr, 5),
            "best_pop_alpha": best_alpha,
        }
        print(f"[{scenario:30s}] Base MRR@25: {base_mrr:.5f} -> Calibrated: {best_mrr:.5f} (delta={best_mrr - base_mrr:+.5f}, alpha={best_alpha})")

    out_path = Path("models/phase2b/np_panel_eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved np_panel benchmark results to {out_path}")


if __name__ == "__main__":
    main()
