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


def _tie_aware_ranks_and_counts(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 1-based tie-aware ranks and tie-block sizes (higher score = rank 1)."""
    n = len(scores)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    counts = np.ones(n, dtype=np.int64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(scores[order[j]] - scores[order[i]]) <= 1e-9:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        sz = j - i
        for k in range(i, j):
            ranks[order[k]] = avg_r
            counts[order[k]] = sz
        i = j
    return ranks, counts


def _tie_aware_ranks(scores: np.ndarray) -> np.ndarray:
    """Return 1-based tie-aware ranks (higher score = rank 1)."""
    ranks, _ = _tie_aware_ranks_and_counts(scores)
    return ranks


def compute_rank_stability_features(score_matrix: np.ndarray) -> dict[str, np.ndarray]:
    """Compute mean reciprocal rank, rank-std, and Leave-One-Expert-Out stability across active scorers.

    Flat/constant (`ptp <= 1e-8`) or all-non-finite columns are excluded, and large tied blocks
    (`tie_size >= 4`, e.g. same-formula isomers or unscored zeros) never inflate `stab_top3_votes`.

    Args:
        score_matrix: shape (n_cands, n_scorers)
    """
    arr = np.asarray(score_matrix, dtype=np.float64)
    if arr.ndim != 2:
        n_cands = len(arr) if arr.ndim == 1 else 0
        z = np.zeros(n_cands, dtype=np.float64)
        return {
            "stab_mrr": z,
            "stab_std": z,
            "stab_top3_votes": z,
            "stab_loeo_min_mrr": z,
            "stab_loeo_agreement": z,
        }

    n_cands, n_scorers = arr.shape
    if n_cands == 0 or n_scorers == 0:
        z = np.zeros(n_cands, dtype=np.float64)
        return {
            "stab_mrr": z,
            "stab_std": z,
            "stab_top3_votes": z,
            "stab_loeo_min_mrr": z,
            "stab_loeo_agreement": z,
        }

    active_cols: list[np.ndarray] = []
    active_tie_counts: list[np.ndarray] = []
    for j in range(n_scorers):
        col = arr[:, j].copy()
        finite_mask = np.isfinite(col)
        if np.sum(finite_mask) < 2:
            continue
        col_f = col[finite_mask]
        if float(np.ptp(col_f)) <= 1e-8:
            continue
        if not np.all(finite_mask):
            col[~finite_mask] = float(np.min(col_f)) - 1.0
        rk_j, tc_j = _tie_aware_ranks_and_counts(col)
        active_cols.append(rk_j)
        active_tie_counts.append(tc_j)

    m_act = len(active_cols)
    if m_act == 0:
        z = np.zeros(n_cands, dtype=np.float64)
        return {
            "stab_mrr": z,
            "stab_std": z,
            "stab_top3_votes": z,
            "stab_loeo_min_mrr": z,
            "stab_loeo_agreement": z,
        }

    rank_mat = np.column_stack(active_cols)
    tie_mat = np.column_stack(active_tie_counts)
    rr_mat = 1.0 / np.maximum(1.0, rank_mat)
    stab_mrr = np.mean(rr_mat, axis=1)
    stab_std = np.std(rank_mat, axis=1)
    stab_top3_votes = np.sum((rank_mat <= 3.0) & (tie_mat <= 3), axis=1).astype(np.float64)

    if m_act >= 2:
        sum_rr = np.sum(rr_mat, axis=1)
        loeo_mean_rr = (sum_rr[:, None] - rr_mat) / float(m_act - 1)
        stab_loeo_min_mrr = np.min(loeo_mean_rr, axis=1)
        loeo_top3_hits = np.zeros(n_cands, dtype=np.float64)
        for k in range(m_act):
            rk_k, tc_k = _tie_aware_ranks_and_counts(loeo_mean_rr[:, k])
            loeo_top3_hits += ((rk_k <= 3.0) & (tc_k <= 3)).astype(np.float64)
        stab_loeo_agreement = loeo_top3_hits / float(m_act)
    else:
        stab_loeo_min_mrr = np.zeros(n_cands, dtype=np.float64)
        stab_loeo_agreement = np.zeros(n_cands, dtype=np.float64)

    return {
        "stab_mrr": stab_mrr,
        "stab_std": stab_std,
        "stab_top3_votes": stab_top3_votes,
        "stab_loeo_min_mrr": stab_loeo_min_mrr,
        "stab_loeo_agreement": stab_loeo_agreement,
    }


def compute_family_rank_product(family_scores: Sequence[np.ndarray]) -> np.ndarray:
    """Compute z-scored geometric log-rank-product consensus across orthogonal model families.

    Implements the multi-family rank-product aggregation (`mean_f(-log(rank_f))`) so that
    correlated features inside one family never drown out independent evidence families.
    """
    if not family_scores:
        return np.zeros(0, dtype=np.float64)
    n_cands = len(family_scores[0])
    if n_cands <= 1:
        return np.zeros(n_cands, dtype=np.float64)

    log_ranks: list[np.ndarray] = []
    for raw in family_scores:
        col = np.asarray(raw, dtype=np.float64)
        if len(col) != n_cands:
            continue
        fin = np.isfinite(col)
        if int(np.sum(fin)) < 2:
            continue
        col_f = col[fin]
        if float(np.ptp(col_f)) <= 1e-8:
            continue
        if not np.all(fin):
            col = col.copy()
            col[~fin] = float(np.min(col_f)) - 1.0
        rk, _ = _tie_aware_ranks_and_counts(col)
        log_ranks.append(-np.log(np.maximum(1.0, rk)))

    if not log_ranks:
        return np.zeros(n_cands, dtype=np.float64)

    rp_raw = np.mean(np.column_stack(log_ranks), axis=1)
    sd = float(np.std(rp_raw))
    if sd <= 1e-8 or not np.isfinite(sd):
        return np.zeros(n_cands, dtype=np.float64)
    return np.nan_to_num(np.clip((rp_raw - float(np.mean(rp_raw))) / sd, -4.0, 4.0), nan=0.0, posinf=0.0, neginf=0.0)


def compute_same_formula_isomer_consensus(
    cand_smiles: Sequence[str],
    expert_weights_and_scores: Sequence[tuple[float, np.ndarray]],
    mol_cache: dict[str, Any] | None = None,
) -> np.ndarray:
    """Zero-centered same-formula isomer consensus across active fragmentation/forward experts.

    Scores each candidate strictly relative to same-formula isomers in `cand_smiles` (candidates
    whose molecular formula is unique in the shortlist receive `0.0`, eliminating formula bias).
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    n = len(cand_smiles)
    out = np.zeros(n, dtype=np.float64)
    if n < 2 or not expert_weights_and_scores:
        return out

    active: list[tuple[float, np.ndarray]] = []
    for w, raw in expert_weights_and_scores:
        if float(w) <= 0.0:
            continue
        arr = np.asarray(raw, dtype=np.float64)
        if len(arr) != n:
            continue
        fin = np.isfinite(arr)
        if int(np.sum(fin)) < 2 or float(np.ptp(arr[fin])) <= 1e-8:
            continue
        active.append((float(w), np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)))
    if not active:
        return out

    w_sum = sum(w for w, _ in active)
    comb = np.zeros(n, dtype=np.float64)
    for w, arr in active:
        comb += (w / max(w_sum, 1e-12)) * arr

    cache = mol_cache if mol_cache is not None else {}
    by_form: dict[str, list[int]] = {}
    for idx, sm in enumerate(cand_smiles):
        mol = cache.get(sm) if sm in cache else Chem.MolFromSmiles(str(sm))
        if sm not in cache:
            cache[sm] = mol
        if mol is None:
            continue
        form = rdMolDescriptors.CalcMolFormula(mol)
        by_form.setdefault(form, []).append(idx)

    for idxs in by_form.values():
        if len(idxs) < 2:
            continue
        sub = comb[idxs]
        sd = float(np.std(sub))
        if sd > 1e-8 and np.isfinite(sd):
            z_sub = np.clip((sub - float(np.mean(sub))) / sd, -3.0, 3.0)
            for k_i, orig_i in enumerate(idxs):
                out[orig_i] = float(z_sub[k_i])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def support_gated_rerank(
    top25: Sequence[str],
    combined_deltas: np.ndarray,
    lib_max: float,
    base_margin: float,
    r1_unexplained_major: float,
    top3_votes: np.ndarray,
    max_shift: int = 3,
    loeo_min_mrr: np.ndarray | None = None,
    min_votes: float = 2.0,
) -> list[str]:
    """Rerank Top-25 with strict Regime-1 lock, LOEO-guarded Rank-1 unlock, and bounded max_shift."""
    n = len(top25)
    if n <= 2:
        return list(top25)

    # Regime 1 (lib_max >= 0.90): 100% locked
    if lib_max >= 0.90:
        return list(top25)

    shift_lim = max(1, int(max_shift))
    scores = np.array(
        [
            -math.log(i + 1) + (float(combined_deltas[i]) if np.isfinite(combined_deltas[i]) else 0.0)
            for i in range(n)
        ],
        dtype=np.float64,
    )
    votes = np.where(np.isfinite(top3_votes), top3_votes, 0.0)
    loeo = (
        np.where(np.isfinite(loeo_min_mrr), loeo_min_mrr, 0.0)
        if loeo_min_mrr is not None and len(loeo_min_mrr) == n
        else None
    )

    # Check whether Rank 1 can be unlocked (only for lib_max < 0.82)
    can_unlock_r1 = (lib_max < 0.82) and (
        (base_margin < 1.15) or (r1_unexplained_major > 0.45)
    )
    unlock_idx = 0
    if can_unlock_r1:
        best_c = 0
        r1_loeo = float(loeo[0]) if loeo is not None else 0.0
        for i in range(1, min(1 + shift_lim, n)):
            if votes[i] >= float(min_votes) and scores[i] > scores[best_c] + 0.15:
                if loeo is not None and float(loeo[i]) < r1_loeo - 0.05:
                    continue
                best_c = i
        unlock_idx = best_c

    placed = [unlock_idx]
    remaining = [i for i in range(n) if i != unlock_idx]
    for pos in range(1, n):
        min_rem = remaining[0]
        if pos >= min_rem + shift_lim:
            chosen = min_rem
        else:
            eligible = [i for i in remaining if i <= pos + shift_lim]
            chosen = max(eligible, key=lambda idx: (float(scores[idx]), -idx)) if eligible else min_rem
        placed.append(chosen)
        remaining.remove(chosen)
    return [top25[i] for i in placed]

