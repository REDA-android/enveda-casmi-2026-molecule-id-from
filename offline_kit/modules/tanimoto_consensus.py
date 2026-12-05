"""Offline Intra-Query Calibration & Morgan-2048 Tanimoto Structural Consensus Diffusion."""
from __future__ import annotations

import numpy as np


def calibrate_intra_query(
    vals: np.ndarray,
    valid_mask: np.ndarray | None = None,
    clip_z: float = 3.0,
    temp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute intra-query z-score and temperature-scaled softmax probability."""
    arr = np.asarray(vals, dtype=np.float64)
    m = np.ones(len(arr), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    z = np.zeros_like(arr)
    prob = np.zeros_like(arr)
    if int(m.sum()) < 2:
        return z, prob
    sub = arr[m]
    sd = float(np.std(sub))
    if np.isfinite(sd) and sd > 1e-6:
        z_sub = np.clip((sub - float(np.mean(sub))) / sd, -clip_z, clip_z)
        z[m] = z_sub
        ex = np.exp(np.clip((z_sub - float(np.max(z_sub))) / max(temp, 1e-6), -20.0, 0.0))
        prob[m] = ex / (float(np.sum(ex)) + 1e-12)
    return z, prob


def compute_intra_query_features(
    vals: np.ndarray,
    valid_mask: np.ndarray | None = None,
    clip_z: float = 3.5,
    temp: float = 1.0,
) -> dict[str, np.ndarray]:
    """Per-spectrum cross-modal calibration: z-score, softmax prob, margin-to-top1, margin-to-top2, rank-percentile."""
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    z, prob = calibrate_intra_query(arr, valid_mask=valid_mask, clip_z=clip_z, temp=temp)
    m1 = np.zeros(n, dtype=np.float64)
    m2 = np.zeros(n, dtype=np.float64)
    rpct = np.full(n, 0.5, dtype=np.float64)
    m = np.ones(n, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    idx = np.where(m)[0]
    if len(idx) >= 2:
        z_sub = z[idx]
        ord_desc = np.argsort(-z_sub, kind="mergesort")
        top1_v = float(z_sub[ord_desc[0]])
        top2_v = float(z_sub[ord_desc[1]])
        m1[idx] = z_sub - top1_v
        m2[idx] = z_sub - top2_v
        ranks = np.empty(len(idx), dtype=np.float64)
        ranks[ord_desc] = np.arange(len(idx), dtype=np.float64) / max(1, len(idx) - 1)
        rpct[idx] = 1.0 - ranks  # 1.0 = best, 0.0 = worst
    return {"z": z, "prob": prob, "margin_top1": m1, "margin_top2": m2, "rank_pct": rpct}


def tanimoto_consensus_rerank(
    smiles_list: list[str],
    base_scores: np.ndarray,
    top_k: int = 100,
    alpha: float = 0.20,
    temp: float = 1.0,
    lock_rank1: bool = True,
) -> tuple[list[int], np.ndarray]:
    """Boost candidates supported by a dense cluster of high-scoring Morgan-2048 neighbors."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    n_all = len(smiles_list)
    n = min(n_all, top_k)
    if n <= 2:
        return list(range(n_all)), np.zeros(n_all, dtype=np.float64)

    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [mgen.GetFingerprint(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else None for s in smiles_list[:n]]

    sc = np.asarray(base_scores[:n], dtype=np.float64)
    z_base, weights = calibrate_intra_query(sc, temp=temp)
    if float(np.sum(weights)) <= 1e-12:
        weights = np.ones(n, dtype=np.float64) / n

    cons = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if fps[i] is None:
            continue
        sims = np.zeros(n, dtype=np.float64)
        for j in range(n):
            if i != j and fps[j] is not None:
                sims[j] = DataStructs.TanimotoSimilarity(fps[i], fps[j])
        cons[i] = float(np.dot(sims, weights))

    z_cons, _ = calibrate_intra_query(cons, clip_z=3.0)
    fused = z_base + alpha * z_cons
    full_z_cons = np.zeros(n_all, dtype=np.float64)
    full_z_cons[:n] = z_cons

    if lock_rank1:
        tail = sorted(range(1, n), key=lambda i: (-fused[i], i))
        return [0] + tail + list(range(n, n_all)), full_z_cons
    return sorted(range(n), key=lambda i: (-fused[i], i)) + list(range(n, n_all)), full_z_cons
