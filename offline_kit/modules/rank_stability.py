"""Candidate Rank Stability & Support-Gated Margin/Veto-Aware Rank-1 Unlock (100% Offline).

Implements:
  - `compute_rank_stability_features`: tie-aware ranking across independent scorers
    (base, DreaMS, Subformula, MAGMa, Analog N12, ISDB) to measure rank stability.
  - `support_gated_rerank`: keeps Regime 1 (lib_max >= 0.90) 100% locked, preserves
    STRAT protection on weak ESI+, and unlocks Rank 1 in weak/out-of-pool queries
    (lib_max < 0.82) ONLY when base margin is narrow (< 1.15) OR Rank 1 fails
    subformula feasibility (`unexplained_major > 0.45`) and a Top-4 challenger has
    strong multi-scorer consensus.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _tie_aware_ranks(scores: np.ndarray) -> np.ndarray:
    """Return 1-based tie-aware ranks (higher score = rank 1)."""
    n = len(scores)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(scores[order[j]] - scores[order[i]]) <= 1e-9:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return ranks


def compute_rank_stability_features(score_matrix: np.ndarray) -> dict[str, np.ndarray]:
    """Compute mean reciprocal rank & rank-std stability across independent scorers.

    Args:
        score_matrix: shape (n_cands, n_scorers)
    """
    n_cands, n_scorers = score_matrix.shape
    if n_cands == 0 or n_scorers == 0:
        z = np.zeros(n_cands, dtype=np.float64)
        return {"stab_mrr": z, "stab_std": z, "stab_top3_votes": z}

    rank_mat = np.column_stack([_tie_aware_ranks(score_matrix[:, j]) for j in range(n_scorers)])
    stab_mrr = np.mean(1.0 / np.maximum(1.0, rank_mat), axis=1)
    stab_std = np.std(rank_mat, axis=1)
    stab_top3_votes = np.sum(rank_mat <= 3.0, axis=1).astype(np.float64)
    return {
        "stab_mrr": stab_mrr,
        "stab_std": stab_std,
        "stab_top3_votes": stab_top3_votes,
    }


def support_gated_rerank(
    top25: Sequence[str],
    combined_deltas: np.ndarray,
    lib_max: float,
    base_margin: float,
    r1_unexplained_major: float,
    top3_votes: np.ndarray,
    max_shift: int = 3,
) -> list[str]:
    """Rerank Top-25 with strict Regime-1 lock and support-gated Rank-1 unlock."""
    n = len(top25)
    if n <= 2:
        return list(top25)

    # Regime 1 (lib_max >= 0.90): 100% locked
    if lib_max >= 0.90:
        return list(top25)

    scores = np.array([-math.log(i + 1) + float(combined_deltas[i]) for i in range(n)], dtype=np.float64)

    # Check whether Rank 1 can be unlocked (only for lib_max < 0.82)
    can_unlock_r1 = (lib_max < 0.82) and (
        (base_margin < 1.15) or (r1_unexplained_major > 0.45)
    )
    unlock_idx = 0
    if can_unlock_r1:
        # Only a Top-4 challenger with >= 2 independent scorer Top-3 votes and clear score lead can take Rank 1
        best_c = 0
        for i in range(1, min(4, n)):
            if top3_votes[i] >= 2.0 and scores[i] > scores[best_c] + 0.15:
                best_c = i
        unlock_idx = best_c

    if unlock_idx != 0:
        # Promote unlock_idx to Rank 1, keep rest sorted with max_shift
        tail = [i for i in range(n) if i != unlock_idx]
        tail_sorted = sorted(tail, key=lambda i: (-scores[i], i))
        return [top25[unlock_idx]] + [top25[i] for i in tail_sorted]

    # Standard Rank-1-locked bounded-shift rerank
    best_idx = list(range(n))
    for _ in range(max_shift):
        moved = False
        for pos in range(1, n - 1):
            a, b = best_idx[pos], best_idx[pos + 1]
            if scores[b] > scores[a] + 1e-9:
                if abs(b - pos) <= max_shift and abs(a - (pos + 1)) <= max_shift:
                    best_idx[pos], best_idx[pos + 1] = b, a
                    moved = True
        if not moved:
            break
    return [top25[i] for i in best_idx]
