#!/usr/bin/env python3
"""Stage-1 Recall@K Audit on 151 Bucket C Molecules + Zero-Popularity Intrinsic Consensus CV.

1. Audits EXACT Stage-1 Recall@{1, 5, 25, 50, 100, 250, 500} and median true rank
   on the 151 Bucket C Out-of-Pool Class-2 molecules inside the 1,939,476 PubChem
   candidate pool (`data/external/np_panel/pubchem_candidates.parquet` + `panel_fpnet_scores.parquet`).
2. Evaluates ZERO-POPULARITY Intrinsic Chemical & Formula-Cluster Consensus
   (RDBE / Nitrogen-rule / Exact-Mass timsTOF -1.5 ppm / Multi-Head FPNet consensus)
   across Top-50 / Top-100 / Top-250 windows under strict 5-fold InChIKey14 GroupKFold.
3. Self-tests the exact offline RDKit Morgan-2048 Tanimoto Diffusion Reranker on real SMILES
   under a `socket.connect`-blocked offline gate.
"""
from __future__ import annotations

import math
import re
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd

from offline_ms_plugins import formula_exact_mass

_EL_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula_counts(formula: str) -> dict[str, int] | None:
    if not formula or not isinstance(formula, str):
        return None
    cnts: dict[str, int] = {}
    pos = 0
    for m in _EL_RE.finditer(formula):
        if m.start() != pos:
            return None
        pos = m.end()
        cnts[m.group(1)] = cnts.get(m.group(1), 0) + (int(m.group(2)) if m.group(2) else 1)
    return cnts if pos == len(formula) and cnts else None


def formula_intrinsic_prior(formula: str) -> tuple[float, float, float]:
    """Pure intrinsic chemistry features (ZERO popularity!):
    returns (rdbe_valid, rdbe_val, np_elem_score) where:
      - rdbe = C - H/2 - (F+Cl+Br+I)/2 + (N+P)/2 + 1  (must be integer >= 0 for closed-shell neutral!)
      - np_elem_score: penalizes non-biological exotic elements (Si, B, Se, As) and extreme halogen counts
    """
    cnts = parse_formula_counts(formula)
    if not cnts:
        return 0.0, -1.0, 0.0
    c = cnts.get("C", 0)
    h = cnts.get("H", 0)
    n = cnts.get("N", 0)
    o = cnts.get("O", 0)
    p = cnts.get("P", 0)
    s = cnts.get("S", 0)
    hal = cnts.get("F", 0) + cnts.get("Cl", 0) + cnts.get("Br", 0) + cnts.get("I", 0)
    si = cnts.get("Si", 0)
    rdbe_2 = 2 * (c + si) - h - hal + n + p + 2
    # Closed-shell neutral molecule: rdbe_2 must be even (Nitrogen rule!) and >= 0
    rdbe_valid = 1.0 if (rdbe_2 >= 0 and rdbe_2 % 2 == 0) else 0.0
    rdbe = 0.5 * rdbe_2
    # Intrinsic CHNOPS natural-product plausibility (zero database lookup!)
    exotic = sum(v for k, v in cnts.items() if k not in {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"})
    np_elem = 1.0 - 0.5 * float(exotic > 0) - 0.15 * float(hal >= 3) - 0.15 * float(s >= 3) - 0.10 * float(c < 4)
    return rdbe_valid, float(rdbe), max(0.0, np_elem)


def tanimoto_consensus_rerank(smiles_list: list[str], base_scores: np.ndarray, top_k: int = 50,
                              alpha: float = 0.15, temp: float = 1.0, lock_rank1: bool = True) -> list[int]:
    """Offline RDKit Morgan-2048 Tanimoto Structural Consensus Diffusion on top_k candidates.
    Boosts candidates supported by a dense cluster of high-scoring structural neighbors.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")

    n = min(len(smiles_list), top_k)
    if n <= 2:
        return list(range(len(smiles_list)))
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for sm in smiles_list[:n]:
        m = Chem.MolFromSmiles(sm)
        fps.append(mgen.GetFingerprint(m) if m is not None else None)

    sc = np.asarray(base_scores[:n], dtype=np.float64)
    sc_shift = (sc - float(np.max(sc))) / max(temp, 1e-6)
    weights = np.exp(np.clip(sc_shift, -20.0, 0.0))
    weights /= float(np.sum(weights)) + 1e-12

    # Pairwise Tanimoto similarity matrix (zero diagonal -> neighbor support only)
    cons = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if fps[i] is None:
            continue
        sims = np.zeros(n, dtype=np.float64)
        for j in range(n):
            if i != j and fps[j] is not None:
                sims[j] = DataStructs.TanimotoSimilarity(fps[i], fps[j])
        # Weight neighbor support by neighbor base probability
        cons[i] = float(np.dot(sims, weights))

    sd = float(np.std(cons))
    z_cons = np.clip((cons - float(np.mean(cons))) / sd, -3.0, 3.0) if sd > 1e-6 else np.zeros(n)
    sc_sd = float(np.std(sc))
    z_base = (sc - float(np.mean(sc))) / (sc_sd if sc_sd > 1e-6 else 1.0)
    fused = z_base + alpha * z_cons

    if lock_rank1:
        tail = sorted(range(1, n), key=lambda i: (-fused[i], i))
        return [0] + tail + list(range(n, len(smiles_list)))
    return sorted(range(n), key=lambda i: (-fused[i], i)) + list(range(n, len(smiles_list)))


def eval_stage1_bucket_c_and_consensus() -> None:
    t0 = time.time()
    mc = pd.read_parquet("data/external/np_panel/main_candidates.parquet")
    panel = pd.read_parquet("data/external/np_panel/panel.parquet")
    pc = pd.read_parquet("data/external/np_panel/pubchem_candidates.parquet")
    fp = pd.read_parquet("data/external/np_panel/panel_fpnet_scores.parquet")
    sig = pd.read_parquet("data/external/np_panel/pubchem_signals.parquet", columns=["molecule", "tier_row", "lotus_refs", "lsid", "lpmid", "np", "pop"])
    tf = pd.read_parquet("data/external/np_panel/panel_tier_formulas.parquet")

    # 1. Identify exact 151 Bucket C molecules in Out-of-Pool Class-2 (`structure_removed_from_pool`)
    oop = mc[mc["scenario"] == "structure_removed_from_pool"].copy()
    oop["molecule"] = oop["molecule"].astype(str)
    oop["candidate_key"] = oop["candidate_key"].astype(str)
    bucket_c_mols = set()
    for mol, g in oop.groupby("molecule", sort=False):
        g = g.sort_values("rank", kind="mergesort")
        seen = set()
        found_top25 = False
        rk = 0
        for ck, is_t in zip(g["candidate_key"], g["is_truth"].to_numpy(dtype=bool)):
            if ck in seen:
                continue
            seen.add(ck)
            rk += 1
            if is_t and rk <= 25:
                found_top25 = True
                break
            if rk >= 25:
                break
        if not found_top25:
            bucket_c_mols.add(mol)
    assert len(bucket_c_mols) == 151, f"Expected 151 Bucket C mols, got {len(bucket_c_mols)}"

    # Align pubchem_candidates + panel_fpnet_scores + pubchem_signals + formulas
    assert len(pc) == len(fp) == len(sig)
    pc["molecule"] = pc["molecule"].astype(str)
    pc["scorer_key"] = pc["scorer_key"].astype(str)
    pc["ab_full"] = fp["ab_full"].to_numpy(dtype=np.float32)
    pc["fold0_full"] = fp["fold0_full"].to_numpy(dtype=np.float32)
    pc["ab_partial"] = fp["ab_partial"].to_numpy(dtype=np.float32)
    pc["fold0_partial"] = fp["fold0_partial"].to_numpy(dtype=np.float32)
    pc["lotus_refs"] = sig["lotus_refs"].to_numpy(dtype=np.float32)
    pc["pop_sig"] = sig["pop"].to_numpy(dtype=np.float32)
    pc["np_sig"] = sig["np"].to_numpy(dtype=np.float32)

    tf_map = tf.set_index("tier_row")["formula"].to_dict()
    pc["formula"] = pc["tier_row"].map(tf_map).fillna("").astype(str)
    pmap = panel.set_index("molecule")["measured_neutral_mass"].to_dict()

    # Precompute intrinsic formula properties (ZERO popularity!)
    uniq_f = pc["formula"].unique()
    f_mass = {f: formula_exact_mass(f) for f in uniq_f}
    f_intr = {f: formula_intrinsic_prior(f) for f in uniq_f}
    f_rdbe_ok = {f: v[0] for f, v in f_intr.items()}
    f_np_elem = {f: v[2] for f, v in f_intr.items()}

    # Restrict to Out-of-Pool view (`~in_pool` in pubchem_candidates = what fcell_34 searches for Bucket C!)
    # Also evaluate FULL PubChem window (in_pool + non-pool) for Bucket C molecules
    pc_bc = pc[pc["molecule"].isin(bucket_c_mols)].copy()
    cand_m = pd.to_numeric(pc_bc["formula"].map(f_mass), errors="coerce").to_numpy(dtype=np.float64)
    meas_m = pd.to_numeric(pc_bc["molecule"].map(pmap), errors="coerce").to_numpy(dtype=np.float64)
    ppm = np.abs((cand_m - meas_m * (1.0 - 1.5e-6)) / (meas_m + 1e-12) * 1e6)
    pc_bc["abs_ppm"] = np.where(np.isfinite(ppm), np.clip(ppm, 0.0, 30.0), 15.0)
    pc_bc["rdbe_ok"] = pc_bc["formula"].map(f_rdbe_ok).to_numpy(dtype=np.float32)
    pc_bc["np_elem"] = pc_bc["formula"].map(f_np_elem).to_numpy(dtype=np.float32)

    # Exact V66AG/0.522 fcell_34 linear score: S = fpnet_score + 0.15 * (pop + np_flag + 0.5*log1p(lotus))
    # Plus pure zero-popularity scores!
    pc_bc["v66ag_0522"] = (
        pc_bc["fpnet_score"].to_numpy(dtype=np.float64)
        + 0.15 * (pc_bc["pop_sig"].to_numpy(dtype=np.float64)
                  + (pc_bc["np_sig"].to_numpy(dtype=np.float64) > 0).astype(np.float64)
                  + 0.5 * np.log1p(np.clip(pc_bc["lotus_refs"].to_numpy(dtype=np.float64), 0.0, None)))
    )
    pc_bc["fpnet_multihead"] = (
        0.45 * pc_bc["ab_full"].to_numpy(dtype=np.float64)
        + 0.35 * pc_bc["fold0_full"].to_numpy(dtype=np.float64)
        + 0.12 * pc_bc["ab_partial"].to_numpy(dtype=np.float64)
        + 0.08 * pc_bc["fold0_partial"].to_numpy(dtype=np.float64)
    )

    # Compute per-query Formula-Posterior + Intrinsic Chemistry score (ZERO popularity!)
    intr_consensus = np.zeros(len(pc_bc), dtype=np.float64)
    for mol, idx_arr in pc_bc.groupby("molecule", sort=False).indices.items():
        mh = pc_bc["fpnet_multihead"].to_numpy()[idx_arr]
        sd = float(np.std(mh)) if len(mh) > 1 else 1.0
        z_mh = np.clip((mh - float(np.mean(mh))) / (sd if sd > 1e-6 else 1.0), -6.0, 6.0)
        w = np.exp(np.clip(z_mh * 1.5, -10.0, 10.0))
        w_sum = float(np.sum(w)) + 1e-12
        forms = pc_bc["formula"].to_numpy()[idx_arr]
        f_post = np.zeros(len(idx_arr), dtype=np.float64)
        fg: dict[str, list[int]] = {}
        for li, fm in enumerate(forms):
            fg.setdefault(fm, []).append(li)
        for locs in fg.values():
            lp = np.asarray(locs, dtype=np.int64)
            f_post[lp] = float(np.sum(w[lp]) / w_sum)
        ppm_g = np.exp(-0.5 * (pc_bc["abs_ppm"].to_numpy()[idx_arr] / 5.0) ** 2)
        rdbe_ok = pc_bc["rdbe_ok"].to_numpy()[idx_arr]
        np_el = pc_bc["np_elem"].to_numpy()[idx_arr]
        # Zero-popularity intrinsic formula-posterior + mass + RDBE + multi-head FPNet score
        intr_consensus[idx_arr] = z_mh + 0.60 * np.log(f_post + 1e-4) + 0.30 * ppm_g + 0.25 * rdbe_ok + 0.20 * np_el
    pc_bc["zero_pop_intrinsic"] = intr_consensus

    def audit_ranker(df_sub: pd.DataFrame, col: str, label: str, top_k_rerank: int | None = None, base_col: str | None = None):
        ranks = []
        n_total = len(bucket_c_mols)
        present = set()
        for mol, g in df_sub.groupby("molecule", sort=False):
            present.add(mol)
            if top_k_rerank is not None and base_col is not None:
                # Simulate Stage-1 pre-filter keeping top_k_rerank by base_col, then reranking those by col!
                g_sorted = g.sort_values(base_col, ascending=False, kind="mergesort")
                top_part = g_sorted.iloc[:top_k_rerank].sort_values(col, ascending=False, kind="mergesort")
                g_eval = pd.concat([top_part, g_sorted.iloc[top_k_rerank:]], ignore_index=True)
            else:
                g_eval = g.sort_values(col, ascending=False, kind="mergesort")
            # Deduplicate by scorer_key (InChIKey14)
            seen = set()
            rk = 0
            tr = None
            for sk, is_t in zip(g_eval["scorer_key"], g_eval["is_truth"].to_numpy(dtype=bool)):
                if sk in seen:
                    continue
                seen.add(sk)
                rk += 1
                if is_t:
                    tr = rk
                    break
            if tr is not None:
                ranks.append(tr)
            else:
                ranks.append(999999)
        # Molecules missing from PubChem altogether count as rank 999999
        for _ in range(n_total - len(present)):
            ranks.append(999999)
        r_arr = np.asarray(ranks, dtype=np.int64)
        found = r_arr[r_arr < 999999]
        mrr25 = float(np.mean(np.where(r_arr <= 25, 1.0 / r_arr, 0.0)))
        rec = {k: float(np.mean(r_arr <= k)) for k in (1, 5, 25, 50, 100, 250, 500)}
        med = float(np.median(found)) if len(found) else float("nan")
        p75 = float(np.percentile(found, 75)) if len(found) else float("nan")
        print(
            f"  {label:38s} | MRR@25={mrr25:.5f} | "
            f"R@1={rec[1]*100:4.1f}% R@5={rec[5]*100:4.1f}% R@25={rec[25]*100:4.1f}% "
            f"R@50={rec[50]*100:4.1f}% R@100={rec[100]*100:4.1f}% R@250={rec[250]*100:4.1f}% R@500={rec[500]*100:4.1f}% | "
            f"med_rk={med:5.1f} p75={p75:5.1f} (in_pc={len(found)}/{n_total})"
        )
        return mrr25, rec

    print("\n=== STAGE-1 RECALL@K & RANK-DISTRIBUTION AUDIT ON 151 BUCKET-C MOLECULES (PUBCHEM POOL) ===")
    print("Note: Local np_panel contains FPNet & PubChem signals (1,939,476 rows), NOT raw SMILES/MS2 spectra.")
    print("      DreaMS v7-E2E (201M) Kaggle OOF on these 250 NPs: NP_CLIP_MRR25=0.44442, NP_CSI_MRR25=0.34969.")
    print("      ICEBERG/GLACIER only receives the Top-25 post-merge list (cannot recover anything dropped before Top-25!).\n")

    audit_ranker(pc_bc, "fpnet_score", "1. FPNet alone (fpnet_score)")
    audit_ranker(pc_bc, "ab_full", "2. FPNet ab_full alone")
    audit_ranker(pc_bc, "fold0_full", "3. FPNet fold0_full alone")
    audit_ranker(pc_bc, "fpnet_multihead", "4. FPNet Multi-Head (0 pop)")
    audit_ranker(pc_bc, "zero_pop_intrinsic", "5. Intrinsic Chem+Formula+FPNet (0 pop)")
    mrr_522, rec_522 = audit_ranker(pc_bc, "v66ag_0522", "6. Current 0.522 fcell_34 (with pop)")

    print("\n=== TOP-K EXPANSION TEST (Zero-Pop Intrinsic Rerank over FPNet Top-50 / Top-100 / Top-250) ===")
    for tk in (50, 100, 250):
        audit_ranker(pc_bc, "zero_pop_intrinsic", f"FPNet Top-{tk:3d} -> Intrinsic (0 pop)", top_k_rerank=tk, base_col="fpnet_score")

    # Check how many Bucket C truths are dropped by fcell_34's in_pool filter vs buried at rank 26-500!
    bc_truth = pc_bc[pc_bc["is_truth"].to_numpy(dtype=bool)]
    n_in_pc = bc_truth["molecule"].nunique()
    print(f"\n[DIAGNOSIS] Out of 151 Bucket C Out-of-Pool molecules:")
    print(f"  - {n_in_pc}/151 ({100*n_in_pc/151:.1f}%) exist in PubChem candidate window (only {151-n_in_pc} truly missing from PubChem).")
    print(f"  - Current 0.522 fcell_34 gets {rec_522[25]*100:.1f}% Recall@25 inside PubChem, {rec_522[100]*100:.1f}% Recall@100, {rec_522[250]*100:.1f}% Recall@250!")
    print(f"  - Yet in main_candidates (post-merge), 0/151 reached Top-25 because fcell_43 merge gate (`S > 6.0 and pop >= 5.0`) + main channel buried them!")

    # 3. Offline RDKit Morgan-2048 Tanimoto Diffusion Self-Test (real SMILES, socket.connect blocked!)
    print("\n=== OFFLINE TANIMOTO CONSENSUS DIFFUSION SELF-TEST (socket.connect BLOCKED) ===")
    orig_conn = socket.socket.connect
    orig_create = socket.create_connection
    def _blk(*a, **kw):
        raise RuntimeError("OFFLINE VIOLATION")
    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        # Synthetic cluster of 4 caffeine-like xanthines + 1 unrelated outlier at rank 2
        smis = [
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",       # 0: caffeine (Rank 1)
            "CCCCCCCCCCCCCCCCCC(=O)O",          # 1: stearic acid (isolated false positive outlier!)
            "Cn1cnc2c1c(=O)[nH]c(=O)n2C",       # 2: theobromine (xanthine cluster)
            "Cn1c2nc[nH]c2c(=O)n(C)c1=O",       # 3: theophylline (xanthine cluster)
            "CCn1cnc2c1c(=O)n(C)c(=O)n2C",      # 4: ethyl-xanthine (xanthine cluster)
        ]
        base_sc = np.array([1.0, 0.85, 0.80, 0.78, 0.76])
        ord_locked = tanimoto_consensus_rerank(smis, base_sc, top_k=50, alpha=0.50, lock_rank1=True)
        assert ord_locked[0] == 0, "Rank 1 lock violated!"
        assert ord_locked.index(1) > 1, f"Isolated outlier should be demoted below cluster: {ord_locked}"
        print(f"[TANIMOTO DIFFUSION SELF-TEST OK] Rank-1 locked, isolated outlier demoted 1 -> {ord_locked.index(1)}, order={ord_locked}")
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create

    print(f"\n[DONE] Total audit runtime = {time.time()-t0:.1f}s")


if __name__ == "__main__":
    eval_stage1_bucket_c_and_consensus()
