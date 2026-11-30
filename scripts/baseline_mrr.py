"""Simple CASMI baseline: retrieve candidates by precursor mass and fragment cosine."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd


def cosine(a_mz, a_i, b_mz, b_i, tolerance: float = 0.01) -> float:
    """Greedy peak matching cosine score for two normalized spectra."""
    pairs = []
    for i, mz in enumerate(a_mz):
        best = None
        for j, other in enumerate(b_mz):
            delta = abs(mz - other)
            if delta <= tolerance and (best is None or delta < best[0]):
                best = (delta, j)
        if best is not None:
            pairs.append((i, best[1]))
    dot = sum(float(a_i[i]) * float(b_i[j]) for i, j in pairs)
    na = math.sqrt(sum(float(x) ** 2 for x in a_i))
    nb = math.sqrt(sum(float(x) ** 2 for x in b_i))
    return dot / (na * nb) if na and nb else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("train", type=Path)
    ap.add_argument("test", type=Path)
    ap.add_argument("--max-train-rows", type=int, default=100_000)
    ap.add_argument("--mass-ppm", type=float, default=10.0)
    args = ap.parse_args()
    cols = ["inchikey14", "normalized_smiles", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    train = pd.read_parquet(args.train, columns=cols).head(args.max_train_rows)
    test = pd.read_parquet(args.test)
    # Keep one representative spectrum per structure for a cheap first pass.
    reps = train.drop_duplicates("inchikey14").reset_index(drop=True)
    results = []
    for row in test.itertuples(index=False):
        ppm = row.precursor_mz * args.mass_ppm * 1e-6
        pool = reps[(reps.precursor_mz - row.precursor_mz).abs() <= ppm]
        scored = []
        for cand in pool.itertuples(index=False):
            score = cosine(row.ms2_mzs, row.ms2_normalized_intensities, cand.ms2_mzs, cand.ms2_normalized_intensities)
            scored.append((score, cand.normalized_smiles))
        scored.sort(reverse=True)
        results.append((row.molecule_id, ";".join(x[1] for x in scored[:25])))
    out = pd.DataFrame(results, columns=["molecule_id", "smiles"])
    out.to_csv("baseline_submission.csv", index=False)
    print(f"Wrote {len(out):,} rows to baseline_submission.csv")


if __name__ == "__main__":
    main()
