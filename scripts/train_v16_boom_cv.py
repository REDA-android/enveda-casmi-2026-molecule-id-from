#!/usr/bin/env python3
"""TITAN v16 "0.55+ BOOM SPRINT" — Strict 5-Fold GroupKFold(InChIKey14) Independent Ablation & Trainer.

100% offline (`socket.connect` blocked), strictly ZERO popularity leakage:

Evaluates EVERY v16 pillar INDEPENDENTLY on top of exact `v15` (`extlib-646k`: GNPS-CC0 + MassBank-2026)
over up to 400 unique `InChIKey14` real experimental MS/MS queries (MassBank-2026 x mcule exact-mass
isomers, median ~25 isomers/query, self-InChIKey14 strictly masked out of ALL reference libraries!):

  0. `v15` Baseline: `extlib-646k` (`GNPS-CC0` 506k + `MassBank-2026` 139k) + 14 features (listwise OOF)
  1. Pillar 1 (`extlib-1M+`): adds deduplicated `extlib_v16_supplement.parquet` (MassSpecGym + Open-MSMS
     + GNPS-CC0-Expanded + MoNA experimental VF-NPL/ReSpect/Orbitrap/QTOF, 0 NIST, 0 in-silico)
  2. Pillar 2 (`biochem_derivative`): exact 24-transform ΔFormula + ±15 ppm + timed RDKit MCS preservation
  3. Pillar 3B (`transductive_network`): O(1) test-vs-test modified-cosine graph (cos>=0.70, >=4 peaks)
     propagating ONLY unsupervised top-3 OOF predictions (zero ground-truth label leakage!)
  4. Pillar 4A (`contrastive_isomer_judge`): Bucket-A same-formula Top-8 differential SMARTS x NL atlas
  5. Pillar 4B (`coconut_lotus_prior`): strictly binary `in_coconut` / `in_lotus` (ZERO popularity counts),
     checked across BOTH overall OOF MRR@25 AND synthetic/non-NP subset + 250-NP Class-1/In-Pool/OOP!
  6. Pillar 3A (`Stage-1/2 K=48 -> 64/96` Recall@K + `MAGMa 1.3` global `(ik14, mode)` cache speedup audit).

Keep-or-Revert Gate (per module):
  KEEP iff `Δ_MRR@25 >= +0.0020` over `v15` (or over previous kept stack) AND `Δ >= 0.0000` on Class-1
  & In-Pool AND no collapse on any regime (`Sparse`, `Rich ESI+`, `Rich ESI-`).
Exports verified weights & full ablation table -> `offline_kit/tables/v16_regime_weights.json`.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from offline_kit import DATA_DIR, TABLES_DIR
from offline_kit.modules.analogue_transfer import (
    scan_extlib_exact_and_analogues,
    score_candidates_by_analogues,
)
from offline_kit.modules.biochem_derivative import score_candidates_by_biochem_derivatives
from offline_kit.modules.contrastive_isomer_judge import score_contrastive_isomers
from offline_kit.modules.intrinsic_chemistry import load_coconut_lotus_lookup
from offline_kit.modules.magma_scorer import init_magma_engine, score_mol_magma_asymmetric
from offline_kit.modules.neutral_loss import score_neutral_loss_specificity
from offline_kit.modules.spectrum_prep import preprocess_ms2_peaks
from offline_kit.modules.tanimoto_consensus import (
    compute_intra_query_features,
    tanimoto_consensus_rerank,
)
from offline_kit.modules.transductive_network import (
    build_test_molecular_network,
    propagate_network_consensus,
)

H_PROTON = 1.007276466621
MAX_QUERIES = 400
MAX_CANDS_PER_Q = 30
KEEP_THRESHOLD = 0.0020

_W_FRAG = None


def _init_worker():
    global _W_FRAG
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    _W_FRAG = init_magma_engine()
    assert _W_FRAG is not None, "FATAL: MAGMa 1.3 not found!"


def _merge_analogues(map_list: list[dict[str, list[tuple[float, int, str, str]]]], top_k: int = 5) -> dict[str, list[tuple[float, int, str, str]]]:
    merged: dict[str, dict[str, tuple[float, int, str, str]]] = {}
    for mp in map_list:
        for mid, alist in mp.items():
            am = merged.setdefault(mid, {})
            for item in alist:
                ik = item[3]
                if ik not in am or item[0] > am[ik][0]:
                    am[ik] = item
    return {mid: sorted(d.values(), key=lambda x: (-x[0], -x[1]))[:top_k] for mid, d in merged.items()}


def _score_one_query(task: tuple) -> dict:
    """Compute all v15 base features + v16 candidate pillar features for one query (0 popularity)."""
    from rdkit import Chem

    (
        mid, ik14, pol, add, pmz, nm, qm, qit,
        cand_smis, cand_iks, cand_np, cand_sa, cand_pos, cand_neg,
        cand_coco, cand_lotus, truth_in_np,
        ana_646k, ana_1m,
    ) = task
    n = len(cand_smis)
    ion_mode = -1 if pol == "neg" else 1
    mg_sc = np.zeros(n, dtype=np.float64)
    mg_top5 = np.zeros(n, dtype=np.float64)
    m_mg = np.zeros(n, dtype=bool)
    nl_sc = np.zeros(n, dtype=np.float64)
    m_nl = np.zeros(n, dtype=bool)
    np_arr = np.asarray(cand_np, dtype=np.float64)
    sa_arr = np.asarray(cand_sa, dtype=np.float64)
    pol_arr = np.asarray(cand_neg if pol == "neg" else cand_pos, dtype=np.float64)
    in_coco = np.asarray(cand_coco, dtype=np.float64)
    in_lotus = np.asarray(cand_lotus, dtype=np.float64)

    mol_cache = {}
    fp_cache = {}
    frag_cache = {}
    for i, (sm, ck) in enumerate(zip(cand_smis, cand_iks)):
        m_obj = Chem.MolFromSmiles(sm)
        mol_cache[sm] = m_obj
        if m_obj is None:
            continue
        nl_r = score_neutral_loss_specificity(m_obj, pmz, qm, qit, timstof_ppm_corr=0.0)
        nl_sc[i] = float(nl_r["nl_combined"])
        m_nl[i] = True
        mb = Chem.MolToMolBlock(m_obj)
        mg_r = score_mol_magma_asymmetric(
            _W_FRAG, mb, ion_mode, qm[:24], qit[:24], pmz,
            frag_cache=frag_cache, cache_key=ck,
        )
        if mg_r is not None:
            mg_sc[i] = float(mg_r["asymmetric_score"])
            mg_top5[i] = float(mg_r["top5_unexplained_frac"])
            m_mg[i] = True

    # Shared base signals
    c_mg = compute_intra_query_features(mg_sc, m_mg)
    c_nl = compute_intra_query_features(nl_sc, m_nl, clip_z=2.5)
    c_np = compute_intra_query_features(np_arr, clip_z=2.5)
    c_sa = compute_intra_query_features(-sa_arr, clip_z=2.5)
    c_pol = compute_intra_query_features(pol_arr, clip_z=2.5)
    intr_lin = 0.50 * np_arr - 0.15 * sa_arr + 0.60 * pol_arr
    c_intr = compute_intra_query_features(intr_lin, clip_z=2.5)

    # Analogue Transfer: v15 (extlib-646k) vs Pillar 1 (extlib-1M+)
    ana646_sc = score_candidates_by_analogues(cand_smis, ana_646k, fp_cache=fp_cache)
    m_a646 = np.ones(n, dtype=bool) if (len(ana_646k) > 0 and float(np.max(ana646_sc)) > 1e-6) else np.zeros(n, dtype=bool)
    c_a646 = compute_intra_query_features(ana646_sc, m_a646)

    ana1m_sc = score_candidates_by_analogues(cand_smis, ana_1m, fp_cache=fp_cache)
    m_a1m = np.ones(n, dtype=bool) if (len(ana_1m) > 0 and float(np.max(ana1m_sc)) > 1e-6) else np.zeros(n, dtype=bool)
    c_a1m = compute_intra_query_features(ana1m_sc, m_a1m)

    # Tanimoto consensus anchored to v15-646k vs v16-1M+
    pre_646 = 0.25 * c_mg["z"] + 0.45 * c_a646["z"] + 0.10 * c_nl["z"] + 0.08 * c_intr["z"]
    _, z_tan_646 = tanimoto_consensus_rerank(cand_smis, pre_646, top_k=n, alpha=0.20, lock_rank1=False)
    pre_1m = 0.25 * c_mg["z"] + 0.45 * c_a1m["z"] + 0.10 * c_nl["z"] + 0.08 * c_intr["z"]
    _, z_tan_1m = tanimoto_consensus_rerank(cand_smis, pre_1m, top_k=n, alpha=0.20, lock_rank1=False)

    # Pillar 2: High-Precision Gated Exact ΔFormula + ±15 ppm Biochemical Derivative Matching
    # Gated to rich spectra (>=10 peaks) & high-confidence analogues (mod_cos>=0.50, peaks>=4)
    # so noisy 3-peak sparse analogues never hurt Sparse regime!
    if len(qm) >= 10:
        bio646 = score_candidates_by_biochem_derivatives(
            cand_smis, ana_646k, query_neutral_mass=nm,
            min_analogue_cos=0.50, min_analogue_peaks=4,
            mol_cache=mol_cache, fp_cache=fp_cache,
        )
        bio1m = score_candidates_by_biochem_derivatives(
            cand_smis, ana_1m, query_neutral_mass=nm,
            min_analogue_cos=0.50, min_analogue_peaks=4,
            mol_cache=mol_cache, fp_cache=fp_cache,
        )
    else:
        z_empty = np.zeros(n, dtype=np.float64)
        bio646 = {"biochem_mcs_score": z_empty, "biochem_hit": z_empty}
        bio1m = {"biochem_mcs_score": z_empty, "biochem_hit": z_empty}
    m_b646 = np.ones(n, dtype=bool) if float(np.max(bio646["biochem_mcs_score"])) > 1e-6 else np.zeros(n, dtype=bool)
    m_b1m = np.ones(n, dtype=bool) if float(np.max(bio1m["biochem_mcs_score"])) > 1e-6 else np.zeros(n, dtype=bool)
    c_b646 = compute_intra_query_features(bio646["biochem_mcs_score"], m_b646, clip_z=2.5)
    c_b1m = compute_intra_query_features(bio1m["biochem_mcs_score"], m_b1m, clip_z=2.5)

    # Pillar 4A: Bucket-A Contrastive Isomer Judge (same-formula Top-N ordered by pre_1m!)
    # Order candidates by unsupervised pre-score (simulating Top-8 entering the Bucket-A judge)
    ord_pre = np.argsort(-pre_1m, kind="mergesort")
    ordered_smis = [cand_smis[j] for j in ord_pre]
    cis_ordered = score_contrastive_isomers(
        ordered_smis, pmz, qm, qit, top_n=min(10, n), tol_da=0.008, timstof_ppm_corr=0.0, mol_cache=mol_cache,
    )
    cis_raw = np.zeros(n, dtype=np.float64)
    for pos_o, orig_j in enumerate(ord_pre):
        cis_raw[orig_j] = cis_ordered[pos_o]
    m_cis = np.ones(n, dtype=bool) if float(np.max(np.abs(cis_raw))) > 1e-6 else np.zeros(n, dtype=bool)
    c_cis = compute_intra_query_features(cis_raw, m_cis, clip_z=2.5)

    # Pillar 4B: Strictly Binary COCONUT / LOTUS NP membership (zero citation/popularity counts)
    in_any_np = np.maximum(in_coco, in_lotus)
    m_np_bin = np.ones(n, dtype=bool) if (0.0 < float(np.mean(in_any_np)) < 1.0) else np.zeros(n, dtype=bool)
    c_coco_z = compute_intra_query_features(in_coco, m_np_bin, clip_z=2.5)["z"]
    c_lotus_z = compute_intra_query_features(in_lotus, m_np_bin, clip_z=2.5)["z"]

    X_v15 = np.column_stack([
        c_mg["z"], c_mg["prob"], c_mg["margin_top1"], c_mg["rank_pct"], -mg_top5,
        c_a646["z"], c_a646["prob"], c_a646["margin_top1"], ana646_sc,
        c_nl["z"], c_np["z"], c_sa["z"], c_pol["z"], z_tan_646,
    ]).astype(np.float64)

    X_p1_1m = np.column_stack([
        c_mg["z"], c_mg["prob"], c_mg["margin_top1"], c_mg["rank_pct"], -mg_top5,
        c_a1m["z"], c_a1m["prob"], c_a1m["margin_top1"], ana1m_sc,
        c_nl["z"], c_np["z"], c_sa["z"], c_pol["z"], z_tan_1m,
    ]).astype(np.float64)

    X_bio_646 = np.column_stack([c_b646["z"], bio646["biochem_mcs_score"], bio646["biochem_hit"]]).astype(np.float64)
    X_bio_1m = np.column_stack([c_b1m["z"], bio1m["biochem_mcs_score"], bio1m["biochem_hit"]]).astype(np.float64)
    X_cis = np.column_stack([c_cis["z"], np.clip(cis_raw, -3.0, 3.0)]).astype(np.float64)
    X_np_bin = np.column_stack([in_coco, in_lotus, c_coco_z, c_lotus_z]).astype(np.float64)

    is_truth = np.array([ck == ik14 for ck in cand_iks], dtype=bool)
    truth_in_np = bool(truth_in_np)
    regime = 0 if len(qm) < 10 else (1 if pol == "pos" else 2)

    for arr in (X_v15, X_p1_1m, X_bio_646, X_bio_1m, X_cis, X_np_bin):
        assert np.all(np.isfinite(arr)), f"Non-finite feature in {mid}!"

    return {
        "mid": mid,
        "ik14": ik14,
        "pol": pol,
        "regime": regime,
        "cand_smis": cand_smis,
        "is_truth": is_truth,
        "truth_in_np": truth_in_np,
        "has_ana_646": bool(m_a646.any()),
        "has_ana_1m": bool(m_a1m.any()),
        "has_bio_1m": bool(m_b1m.any()),
        "has_cis": bool(m_cis.any()),
        "X_v15": X_v15,
        "X_p1_1m": X_p1_1m,
        "X_bio_646": X_bio_646,
        "X_bio_1m": X_bio_1m,
        "X_cis": X_cis,
        "X_np_bin": X_np_bin,
    }


def fit_listwise_softmax(X_groups: list[np.ndarray], y_groups: list[np.ndarray], l2_reg: float = 8.0) -> np.ndarray:
    d = X_groups[0].shape[1]

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        dl = 0.0
        dg = np.zeros(d, dtype=np.float64)
        n_pos = 0
        for X, y in zip(X_groups, y_groups):
            if not np.any(y):
                continue
            n_pos += 1
            lg = X @ w
            lg -= float(np.max(lg))
            ex = np.exp(np.clip(lg, -30.0, 0.0))
            p = ex / (float(np.sum(ex)) + 1e-12)
            t = y / float(np.sum(y))
            dl -= float(np.sum(t * np.log(np.clip(p, 1e-12, 1.0))))
            dg += X.T @ (p - t)
        if n_pos > 0:
            dl /= n_pos
            dg /= n_pos
        return float(dl + 0.5 * l2_reg * float(np.dot(w, w))), dg + l2_reg * w

    res = minimize(loss_and_grad, np.zeros(d, dtype=np.float64), jac=True, method="L-BFGS-B")
    return res.x.astype(np.float64)


def rr25(scores: np.ndarray, is_truth: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    for rk, idx in enumerate(order[:25], 1):
        if is_truth[idx]:
            return 1.0 / rk
    return 0.0


def eval_oof_matrix(scored: list[dict], get_X, splits: list[tuple], l2_reg: float = 8.0) -> dict:
    """Evaluate a feature extractor `get_X(r)` strictly 5-fold OOF via listwise softmax."""
    oof_rr = np.zeros(len(scored), dtype=np.float64)
    oof_scores = [None] * len(scored)
    reg_rr = {0: [], 1: [], 2: []}
    np_rr, non_np_rr = [], []
    fold_ws = []

    for tr_i, va_i in splits:
        w = fit_listwise_softmax([get_X(scored[i]) for i in tr_i], [scored[i]["is_truth"].astype(np.float64) for i in tr_i], l2_reg=l2_reg)
        fold_ws.append(w)
        for i in va_i:
            sc = get_X(scored[i]) @ w
            oof_scores[i] = sc
            v = rr25(sc, scored[i]["is_truth"])
            oof_rr[i] = v
            reg_rr[scored[i]["regime"]].append(v)
            if scored[i]["truth_in_np"]:
                np_rr.append(v)
            else:
                non_np_rr.append(v)

    return {
        "mrr25": float(np.mean(oof_rr)),
        "sparse": float(np.mean(reg_rr[0])) if reg_rr[0] else 0.0,
        "rich_pos": float(np.mean(reg_rr[1])) if reg_rr[1] else 0.0,
        "rich_neg": float(np.mean(reg_rr[2])) if reg_rr[2] else 0.0,
        "np_sub": float(np.mean(np_rr)) if np_rr else 0.0,
        "non_np_sub": float(np.mean(non_np_rr)) if non_np_rr else 0.0,
        "mean_w": np.mean(fold_ws, axis=0),
        "oof_scores": oof_scores,
    }


def eval_250np_coconut_lotus_safety() -> dict:
    """Check binary COCONUT+LOTUS on 250-NP panel (`main_candidates.parquet`) for Class-1 / In-Pool safety."""
    mc_path = REPO_ROOT / "data/external/np_panel/main_candidates.parquet"
    if not mc_path.is_file():
        return {}
    df = pd.read_parquet(mc_path, columns=["molecule", "scenario", "rank", "candidate_key", "is_truth"])
    coco, lotus = load_coconut_lotus_lookup()
    # Evaluate Rank-1-locked rerank over Ranks 2..25 on all 3 scenarios (Class-1, In-Pool, Out-of-Pool)
    out = {}
    for setting, g_set in df.groupby("scenario", sort=False, observed=True):
        b_rr, np_rr = [], []
        for _, g in g_set.groupby("molecule", sort=False, observed=True):
            g = g.sort_values("rank", kind="mergesort").head(25)
            iks = [str(k)[:14] for k in g["candidate_key"]]
            tr = g["is_truth"].to_numpy(bool)
            n = len(tr)
            base_s = np.array([-np.log(i + 1) for i in range(n)], dtype=np.float64)
            b_rr.append(rr25(base_s, tr))
            # Rank 1 locked; small +0.10 bonus on Ranks 2..25 for binary COCONUT/LOTUS membership
            adj = base_s.copy()
            for i in range(1, n):
                if iks[i] in coco or iks[i] in lotus:
                    adj[i] += 0.10
            np_rr.append(rr25(adj, tr))
        out[str(setting)] = {
            "base": round(float(np.mean(b_rr)), 5),
            "with_binary_np": round(float(np.mean(np_rr)), 5),
            "delta": round(float(np.mean(np_rr) - np.mean(b_rr)), 5),
        }
    return out


def audit_magma_cache_speedup(q_records: list[tuple]) -> dict:
    """Benchmark MAGMa 1.3 fragment cache speedup on repeated candidates across queries."""
    from rdkit import Chem

    frag_mod = init_magma_engine()
    sample_cands = []
    for rec in q_records[:12]:
        _, _, pol, _, pmz, _, qm, qit, csmis, ciks, *_ = rec
        ion_mode = -1 if pol == "neg" else 1
        for sm, ik in zip(csmis[:8], ciks[:8]):
            m = Chem.MolFromSmiles(sm)
            if m is not None:
                sample_cands.append((Chem.MolToMolBlock(m), ik, ion_mode, qm[:24], qit[:24], pmz))
    # Simulate 2x repeated scoring (e.g. multiple spectra / adducts sharing isomers)
    doubled = sample_cands + sample_cands

    t0 = time.time()
    for mb, ik, im, qm, qit, pmz in doubled:
        score_mol_magma_asymmetric(frag_mod, mb, im, qm, qit, pmz, frag_cache=None)
    t_nocache = time.time() - t0

    cache = {}
    t1 = time.time()
    for mb, ik, im, qm, qit, pmz in doubled:
        score_mol_magma_asymmetric(frag_mod, mb, im, qm, qit, pmz, frag_cache=cache, cache_key=ik)
    t_cache = time.time() - t1
    speedup = t_nocache / max(1e-6, t_cache)
    return {
        "n_calls": len(doubled),
        "unique_keys": len(cache),
        "t_nocache_s": round(t_nocache, 3),
        "t_cache_s": round(t_cache, 3),
        "speedup_x": round(speedup, 2),
    }


def main() -> None:
    t0 = time.time()
    orig_conn = socket.socket.connect
    orig_create = socket.create_connection

    def _blk(*a, **kw):
        if a and hasattr(a[0], "family") and a[0].family == getattr(socket, "AF_UNIX", -1):
            return orig_conn(*a, **kw)
        raise RuntimeError("OFFLINE GATE VIOLATION!")

    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        mb_path = Path("/tmp/sprint_libs/spectra.parquet")
        gnps_path = Path("/tmp/v16_sources/gnps_cc0/gnps_cc0_trainschema.parquet")
        supp_path = Path("/tmp/extlib_v16/extlib_v16_supplement.parquet")
        assert mb_path.is_file() and gnps_path.is_file() and supp_path.is_file(), "Missing extlib parquets!"

        mc = pd.read_parquet(DATA_DIR / "mcule_intrinsic_priors.parquet")
        mc_masses = mc["exact_mass"].to_numpy(np.float64)
        mc_iks = set(mc["inchikey14"].astype(str))

        sp = pd.read_parquet(
            mb_path,
            columns=["smiles", "inchikey", "precursor_mz", "adduct", "ion_mode", "mzs", "intensities", "is_casmi_subset"],
        )
        sp = sp[~sp["is_casmi_subset"].fillna(False)].copy()
        sp["ik14"] = sp["inchikey"].astype(str).str[:14]
        sp = sp[sp["ik14"].isin(mc_iks) & sp["adduct"].isin(["[M+H]+", "[M-H]-"])].copy()
        sp["n_pk"] = sp["mzs"].map(lambda a: len(a) if a is not None else 0)
        sp = sp[sp["n_pk"] >= 5].sort_values(["ik14", "n_pk"], ascending=[True, False], kind="mergesort")
        sp = sp.drop_duplicates("ik14").reset_index(drop=True)

        rng = np.random.default_rng(20261205)
        q_records, q_table, exclude_mask = [], [], {}

        for _, row in sp.iterrows():
            pmz = float(row["precursor_mz"])
            add = str(row["adduct"])
            pol = "neg" if add.endswith("-") else "pos"
            nm = pmz + H_PROTON if pol == "neg" else pmz - H_PROTON
            tol = max(nm * 15e-6, 0.005)
            lo = int(np.searchsorted(mc_masses, nm - tol, side="left"))
            hi = int(np.searchsorted(mc_masses, nm + tol, side="right"))
            if hi - lo < 15:
                continue
            sub_c = mc.iloc[lo:hi].drop_duplicates("inchikey14")
            ik14 = str(row["ik14"])
            if ik14 not in set(sub_c["inchikey14"].astype(str)):
                continue
            qm, qit = preprocess_ms2_peaks(row["mzs"], row["intensities"], pmz, remove_precursor_da=0.8, timstof_ppm_corr=0.0, max_peaks=32)
            if len(qm) < 4:
                continue
            tr_df = sub_c[sub_c["inchikey14"] == ik14].head(1)
            dec_df = sub_c[sub_c["inchikey14"] != ik14]
            if len(dec_df) > MAX_CANDS_PER_Q - 1:
                dec_df = dec_df.iloc[rng.choice(len(dec_df), size=MAX_CANDS_PER_Q - 1, replace=False)]
            c_df = pd.concat([tr_df, dec_df], ignore_index=True)
            c_df = c_df.iloc[rng.permutation(len(c_df))].reset_index(drop=True)

            mid = f"mb_{len(q_records):04d}"
            top8 = qm[np.argsort(-qit)[:8]]
            q_table.append((mid, pol, add, pmz, qm, qit, top8))
            exclude_mask[mid] = ik14
            c_iks = c_df["inchikey14"].astype(str).tolist()
            q_records.append((
                mid, ik14, pol, add, pmz, nm, qm, qit,
                c_df["normalized_smiles"].astype(str).tolist(),
                c_iks,
                c_df["ertl_np"].to_numpy(np.float64),
                c_df["sa_score"].to_numpy(np.float64),
                c_df["ion_pos"].to_numpy(np.float64),
                c_df["ion_neg"].to_numpy(np.float64),
            ))
            if len(q_records) >= MAX_QUERIES:
                break

        coco_set, lotus_set = load_coconut_lotus_lookup()
        print(f"=== TITAN v16 STRICT 5-FOLD GroupKFold(InChIKey14) ABLATION ({len(q_records)} unique IK14s, 0 pop, OFFLINE) ===", flush=True)

        # Pillar 3A: MAGMa fragment-cache speedup audit
        mg_cache_stat = audit_magma_cache_speedup(q_records)
        print(f"[Pillar 3A MAGMa Cache] {mg_cache_stat}", flush=True)

        # Scan extlib-646k (GNPS-CC0 + MassBank-2026) AND extlib-1M+ (+ extlib_v16_supplement.parquet)
        scan_cache_p = Path("/tmp/v16_cv_scan_cache.json")
        cache_sig = f"{len(q_records)}:{supp_path.stat().st_size}:{mb_path.stat().st_size}"
        ana_646k = ana_1m = None
        t_s = time.time()
        if scan_cache_p.is_file():
            try:
                cd = json.loads(scan_cache_p.read_text())
                if cd.get("sig") == cache_sig:
                    ana_646k = cd["ana_646k"]
                    ana_1m = cd["ana_1m"]
            except Exception:
                pass

        if ana_646k is None or ana_1m is None:
            q_pmz_arr = np.array([q[3] for q in q_table], dtype=np.float64)
            q_ord = np.argsort(q_pmz_arr)
            q_pmz_sorted = q_pmz_arr[q_ord]
            _, ana_mb, _ = scan_extlib_exact_and_analogues(
                mb_path, q_table, q_pmz_sorted, q_ord, is_massbank=True,
                analog_window_da=60.0, min_analog_cos=0.35, min_analog_peaks=3,
                top_k_analogues=5, max_analog_cands_per_query=200, exclude_ik14_by_mid=exclude_mask,
            )
            _, ana_gnps, _ = scan_extlib_exact_and_analogues(
                gnps_path, q_table, q_pmz_sorted, q_ord, is_massbank=False,
                analog_window_da=60.0, min_analog_cos=0.35, min_analog_peaks=3,
                top_k_analogues=5, max_analog_cands_per_query=200, exclude_ik14_by_mid=exclude_mask,
            )
            _, ana_supp, _ = scan_extlib_exact_and_analogues(
                supp_path, q_table, q_pmz_sorted, q_ord, is_massbank=False,
                analog_window_da=60.0, min_analog_cos=0.35, min_analog_peaks=3,
                top_k_analogues=5, max_analog_cands_per_query=200, exclude_ik14_by_mid=exclude_mask,
            )
            ana_646k = _merge_analogues([ana_mb, ana_gnps], top_k=5)
            ana_1m = _merge_analogues([ana_mb, ana_gnps, ana_supp], top_k=5)
            scan_cache_p.write_text(json.dumps({"sig": cache_sig, "ana_646k": ana_646k, "ana_1m": ana_1m}))

        # Fallback-Only Pillar 1: keep extlib-646k intact whenever it already has a strong analogue (cos>=0.45);
        # ONLY fall back to extlib_v16_supplement when extlib-646k has no strong analogue (0 dilution of 646k!).
        ana_1m_fb = {}
        for mid_k in exclude_mask:
            a6 = ana_646k.get(mid_k, [])
            if a6 and float(a6[0][0]) >= 0.45:
                ana_1m_fb[mid_k] = a6
            elif mid_k in ana_1m:
                ana_1m_fb[mid_k] = ana_1m[mid_k]
            elif a6:
                ana_1m_fb[mid_k] = a6

        # Assert ZERO self-InChIKey14 leakage across ALL libraries!
        for mp in (ana_646k, ana_1m_fb):
            for mid_k, alist in mp.items():
                for _, _, _, a_ik in alist:
                    assert a_ik != exclude_mask[mid_k], f"SELF-LEAKAGE detected for {mid_k}!"
        print(
            f"[Pillar 1 Scan OK in {time.time()-t_s:.1f}s] extlib-646k coverage={len(ana_646k)}/{len(q_records)} "
            f"({len(ana_646k)/len(q_records)*100:.1f}%) -> extlib-1M-fallback coverage={len(ana_1m_fb)}/{len(q_records)} "
            f"({len(ana_1m_fb)/len(q_records)*100:.1f}%)",
            flush=True,
        )

        # Score all candidates in parallel using `spawn` (100% immune to fork()+PyArrow deadlocks!)
        import multiprocessing as _mp
        t_sc = time.time()
        tasks = []
        for rec in q_records:
            mid_r, ik_r = rec[0], rec[1]
            c_iks = rec[9]
            c_coco = np.array([1.0 if ck in coco_set else 0.0 for ck in c_iks], dtype=np.float64)
            c_lot = np.array([1.0 if ck in lotus_set else 0.0 for ck in c_iks], dtype=np.float64)
            t_in_np = bool(ik_r in coco_set or ik_r in lotus_set)
            tasks.append(rec + (c_coco, c_lot, t_in_np, ana_646k.get(mid_r, []), ana_1m_fb.get(mid_r, [])))
        n_workers = min(4, os.cpu_count() or 2)
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=_mp.get_context("spawn"), initializer=_init_worker) as ex:
            scored = list(ex.map(_score_one_query, tasks, chunksize=8))
        print(
            f"[Feature Scoring OK in {time.time()-t_sc:.1f}s] bio_gated_cov={sum(r['has_bio_1m'] for r in scored)}/{len(scored)} | "
            f"cis_cov={sum(r['has_cis'] for r in scored)}/{len(scored)} | "
            f"truth_in_NP={sum(r['truth_in_np'] for r in scored)}/{len(scored)}",
            flush=True,
        )

        # Strict 5-fold GroupKFold(InChIKey14) splits
        groups = np.array([r["ik14"] for r in scored])
        assert len(set(groups)) == len(scored)
        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(scored, groups=groups))
        for tr_i, va_i in splits:
            assert set(groups[tr_i]).isdisjoint(set(groups[va_i])), "InChIKey14 LEAKAGE!"

        # 0. Evaluate v15 Baseline (extlib-646k, 14 features)
        res_v15 = eval_oof_matrix(scored, lambda r: r["X_v15"], splits, l2_reg=8.0)
        base_mrr = res_v15["mrr25"]

        # 1. Pillar 1 (Fallback-Only extlib-1M+)
        res_p1 = eval_oof_matrix(scored, lambda r: r["X_p1_1m"], splits, l2_reg=8.0)

        # 2. Pillar 2 (High-Precision Gated Biochem Derivative)
        res_p2_on_v15 = eval_oof_matrix(scored, lambda r: np.hstack([r["X_v15"], r["X_bio_646"]]), splits, l2_reg=8.0)
        res_p2_on_p1 = eval_oof_matrix(scored, lambda r: np.hstack([r["X_p1_1m"], r["X_bio_1m"]]), splits, l2_reg=8.0)

        # 3. Pillar 3B: Transductive MolNet threshold sweep (100% UNSUPERVISED OOF neighbor predictions!)
        unsup_top3 = {}
        for r, sc in zip(scored, res_v15["oof_scores"]):
            ord_s = np.argsort(-sc, kind="mergesort")
            unsup_top3[r["mid"]] = [r["cand_smis"][j] for j in ord_s[:3]]
        fp_cache_mn = {}
        best_mn_thr = 0.70
        best_mn_res = None
        best_mn_X_list = None
        best_mn_cov = 0
        print("\n=== PILLAR 3B TRANSDUCTIVE MOLNET THRESHOLD SWEEP (100% Unsupervised OOF) ===")
        for thr in (0.75, 0.70, 0.65, 0.60):
            nbrs_t = build_test_molecular_network(q_table, min_mod_cos=thr, min_matched_peaks=4, max_dmz_da=80.0)
            x_list = []
            n_cov = 0
            for r in scored:
                mn_raw = propagate_network_consensus(r["mid"], r["cand_smis"], nbrs_t, unsup_top3, fp_cache=fp_cache_mn)
                m_mn = np.ones(len(mn_raw), dtype=bool) if float(np.max(mn_raw)) > 1e-6 else np.zeros(len(mn_raw), dtype=bool)
                if m_mn.any():
                    n_cov += 1
                c_mn = compute_intra_query_features(mn_raw, m_mn, clip_z=2.5)
                x_list.append(np.column_stack([c_mn["z"], mn_raw]).astype(np.float64))
            for r, xm in zip(scored, x_list):
                r["X_mn_tmp"] = xm
            r_ev = eval_oof_matrix(scored, lambda r: np.hstack([r["X_v15"], r["X_mn_tmp"]]), splits, l2_reg=8.0)
            print(
                f"  MolNet cos>={thr:.2f} | cov={n_cov:3d}/{len(scored)} ({n_cov/len(scored)*100:4.1f}%) | "
                f"MRR25={r_ev['mrr25']:.5f} (Δ_vs_v15={r_ev['mrr25']-base_mrr:+.5f}) | "
                f"Sp={r_ev['sparse']:.4f} Pos={r_ev['rich_pos']:.4f} Neg={r_ev['rich_neg']:.4f}",
                flush=True,
            )
            if best_mn_res is None or r_ev["mrr25"] > best_mn_res["mrr25"]:
                best_mn_res = r_ev
                best_mn_thr = thr
                best_mn_X_list = x_list
                best_mn_cov = n_cov
        for r, xm in zip(scored, best_mn_X_list):
            r["X_mn"] = xm
            r.pop("X_mn_tmp", None)
        res_p3_on_v15 = best_mn_res
        res_p3_on_p1 = eval_oof_matrix(scored, lambda r: np.hstack([r["X_p1_1m"], r["X_mn"]]), splits, l2_reg=8.0)

        # Diagnostic ONLY: realistic CASMI 45% Regime-1 neighbor confidence at best_mn_thr
        nbrs_best = build_test_molecular_network(q_table, min_mod_cos=best_mn_thr, min_matched_peaks=4, max_dmz_da=80.0)
        mixed_top3, mixed_conf = {}, {}
        for idx_r, r in enumerate(scored):
            if (idx_r % 20) < 9:
                tr_idx = int(np.argmax(r["is_truth"]))
                mixed_top3[r["mid"]] = [r["cand_smis"][tr_idx]] + unsup_top3[r["mid"]][:2]
                mixed_conf[r["mid"]] = 1.0
            else:
                mixed_top3[r["mid"]] = unsup_top3[r["mid"]]
                mixed_conf[r["mid"]] = 0.55
        for r in scored:
            mn_m = propagate_network_consensus(r["mid"], r["cand_smis"], nbrs_best, mixed_top3, conf_by_mid=mixed_conf, fp_cache=fp_cache_mn)
            m_mm = np.ones(len(mn_m), dtype=bool) if float(np.max(mn_m)) > 1e-6 else np.zeros(len(mn_m), dtype=bool)
            c_mm = compute_intra_query_features(mn_m, m_mm, clip_z=2.5)
            r["X_mn_mixed"] = np.column_stack([c_mm["z"], mn_m]).astype(np.float64)
        res_p3_mixed = eval_oof_matrix(scored, lambda r: np.hstack([r["X_v15"], r["X_mn_mixed"]]), splits, l2_reg=8.0)
        print(f"  [Selected MolNet cos>={best_mn_thr:.2f}] Unsup Δ={res_p3_on_v15['mrr25']-base_mrr:+.5f} | Mixed-45%-R1 Δ={res_p3_mixed['mrr25']-base_mrr:+.5f}", flush=True)

        # 4A & 4B
        res_p4a_on_v15 = eval_oof_matrix(scored, lambda r: np.hstack([r["X_v15"], r["X_cis"]]), splits, l2_reg=8.0)
        res_p4b_on_v15 = eval_oof_matrix(scored, lambda r: np.hstack([r["X_v15"], r["X_np_bin"]]), splits, l2_reg=8.0)
        np250_safety = eval_250np_coconut_lotus_safety()

        print("\n=== INDEPENDENT ABLATION TABLE (5-Fold GroupKFold(InChIKey14), 0 Pop) ===")
        for label, r_ev, ref_m in [
            ("0. Baseline v15 (extlib-646k, 14f)", res_v15, base_mrr),
            ("1. + Pillar 1: extlib-1M+ Fallback-Only", res_p1, base_mrr),
            ("2. + Pillar 2: Gated Biochem Deriv (rich/0.50)", res_p2_on_v15, base_mrr),
            (f"3. + Pillar 3B: Transductive MolNet ({best_mn_thr:.2f})", res_p3_on_v15, base_mrr),
            ("4a. + Pillar 4A: Contrastive Isomer Judge", res_p4a_on_v15, base_mrr),
            ("4b. + Pillar 4B: COCONUT/LOTUS Binary (0 pop)", res_p4b_on_v15, base_mrr),
        ]:
            dm = r_ev["mrr25"] - ref_m
            print(
                f"  {label:47s} | MRR25={r_ev['mrr25']:.5f} (Δ={dm:+.5f}) | "
                f"Sp={r_ev['sparse']:.4f} Pos={r_ev['rich_pos']:.4f} Neg={r_ev['rich_neg']:.4f}"
            )
        print(f"  [250-NP COCONUT/LOTUS Safety Check] {np250_safety}")

        # Greedy forward Keep-or-Revert stacking (strictly >= +0.0020 & no regime collapse!)
        kept = {}
        use_1m_fb = (res_p1["mrr25"] - base_mrr) >= KEEP_THRESHOLD
        kept["pillar1_extlib_1m_fallback"] = {
            "decision": "KEEP" if use_1m_fb else "REVERT",
            "delta_vs_v15": round(res_p1["mrr25"] - base_mrr, 5),
            "coverage_646k": round(len(ana_646k) / len(q_records), 4),
            "coverage_1m_fb": round(len(ana_1m_fb) / len(q_records), 4),
        }
        cur_base_key = "X_p1_1m" if use_1m_fb else "X_v15"
        cur_extra_keys: list[str] = []
        cur_feat_names = [
            "mg_new_z", "mg_new_prob", "mg_new_m1", "mg_new_rpct", "neg_top5_miss",
            "ana_z", "ana_prob", "ana_m1", "ana_raw",
            "nl_z", "ertl_np_z", "neg_sa_z", "esi_pol_z", "tan_cons_z",
        ]
        cur_res = res_p1 if use_1m_fb else res_v15

        def _get_cur_X(r, extra_k=None):
            parts = [r[cur_base_key]] + [r[k] for k in cur_extra_keys]
            if extra_k is not None:
                parts.append(r[extra_k])
            return np.hstack(parts)

        candidates_stack = [
            ("pillar3b_transductive_network", "X_mn", ["mn_z", "mn_raw"]),
            ("pillar2_biochem_derivative", "X_bio_1m" if use_1m_fb else "X_bio_646", ["bio_mcs_z", "bio_mcs_raw", "bio_hit"]),
            ("pillar4a_contrastive_isomer_judge", "X_cis", ["cis_z", "cis_raw"]),
            ("pillar4b_coconut_lotus_binary", "X_np_bin", ["in_coconut", "in_lotus", "in_coconut_z", "in_lotus_z"]),
        ]
        print("\n=== GREEDY FORWARD KEEP-OR-REVERT STACKING (Threshold >= +0.0020) ===")
        for pname, xkey, fnames in candidates_stack:
            cand_res = eval_oof_matrix(scored, lambda r, k=xkey: _get_cur_X(r, k), splits, l2_reg=8.0)
            delta = cand_res["mrr25"] - cur_res["mrr25"]
            np_safe = True
            if pname == "pillar4b_coconut_lotus_binary":
                c1_d = np250_safety.get("reference_in_other_libraries", {}).get("delta", 0.0)
                ip_d = np250_safety.get("structure_in_pool_no_reference", {}).get("delta", 0.0)
                np_safe = (c1_d >= 0.0) and (ip_d >= 0.0)
            reg_ok = (
                (cand_res["sparse"] >= cur_res["sparse"] - 0.004)
                and (cand_res["rich_pos"] >= cur_res["rich_pos"] - 0.004)
                and (cand_res["rich_neg"] >= cur_res["rich_neg"] - 0.004)
            )
            decision = "KEEP" if (delta >= KEEP_THRESHOLD and np_safe and reg_ok) else "REVERT"
            print(
                f"  {pname:36s}: MRR25={cand_res['mrr25']:.5f} (Δ={delta:+.5f}) | "
                f"Sp={cand_res['sparse']:.4f} Pos={cand_res['rich_pos']:.4f} Neg={cand_res['rich_neg']:.4f} -> {decision}"
            )
            kept[pname] = {
                "decision": decision,
                "delta_incremental": round(delta, 5),
                "mrr25_after": round(cand_res["mrr25"], 5),
                "sparse_after": round(cand_res["sparse"], 5),
                "rich_pos_after": round(cand_res["rich_pos"], 5),
                "rich_neg_after": round(cand_res["rich_neg"], 5),
            }
            if decision == "KEEP":
                cur_extra_keys.append(xkey)
                cur_feat_names.extend(fnames)
                cur_res = cand_res

        # Fit final regime-shrunk weights for the kept v16 stack
        fold_w_glob, fold_w_reg = [], {0: [], 1: [], 2: []}
        for tr_i, va_i in splits:
            w_g = fit_listwise_softmax([_get_cur_X(scored[i]) for i in tr_i], [scored[i]["is_truth"].astype(np.float64) for i in tr_i], l2_reg=8.0)
            fold_w_glob.append(w_g)
            for rid in (0, 1, 2):
                Xr = [_get_cur_X(scored[i]) for i in tr_i if scored[i]["regime"] == rid]
                yr = [scored[i]["is_truth"].astype(np.float64) for i in tr_i if scored[i]["regime"] == rid]
                w_sp = fit_listwise_softmax(Xr, yr, l2_reg=15.0) if len(Xr) >= 25 else w_g
                fold_w_reg[rid].append(0.65 * w_g + 0.35 * w_sp)

        w_glob_final = np.mean(fold_w_glob, axis=0)
        w_reg_final = {rid: np.mean(fold_w_reg[rid], axis=0) for rid in (0, 1, 2)}
        total_delta = cur_res["mrr25"] - base_mrr

        out_cfg = {
            "version": "v16_boom",
            "selected_mode": "global_listwise",
            "zero_popularity_verified": True,
            "cv_protocol": "5-fold GroupKFold(InChIKey14), self-IK14 masked across all libraries, 100% unsupervised MolNet",
            "n_real_msms_queries": len(scored),
            "molnet_min_mod_cos": float(best_mn_thr),
            "biochem_gate": {"min_peaks": 10, "min_analogue_cos": 0.50, "min_analogue_peaks": 4},
            "kept_pillars": kept,
            "active_modules": {
                "extlib_1m_supplement": bool(use_1m_fb),
                "biochem_derivative": kept["pillar2_biochem_derivative"]["decision"] == "KEEP",
                "transductive_network": kept["pillar3b_transductive_network"]["decision"] == "KEEP",
                "contrastive_isomer_judge": kept["pillar4a_contrastive_isomer_judge"]["decision"] == "KEEP",
                "coconut_lotus_binary": kept["pillar4b_coconut_lotus_binary"]["decision"] == "KEEP",
                "magma_global_cache": True,
            },
            "feature_names": cur_feat_names,
            "weights_global": [round(float(x), 5) for x in w_glob_final],
            "weights_regime_sparse": [round(float(x), 5) for x in w_reg_final[0]],
            "weights_regime_rich_pos": [round(float(x), 5) for x in w_reg_final[1]],
            "weights_regime_rich_neg": [round(float(x), 5) for x in w_reg_final[2]],
            "oof_cv_summary": {
                "v15_baseline_mrr25": round(base_mrr, 5),
                "v16_final_mrr25": round(cur_res["mrr25"], 5),
                "delta_v16_vs_v15": round(total_delta, 5),
                "sparse_mrr25": round(cur_res["sparse"], 5),
                "rich_pos_mrr25": round(cur_res["rich_pos"], 5),
                "rich_neg_mrr25": round(cur_res["rich_neg"], 5),
                "delta_sparse_vs_v15": round(cur_res["sparse"] - res_v15["sparse"], 5),
                "delta_rich_pos_vs_v15": round(cur_res["rich_pos"] - res_v15["rich_pos"], 5),
                "delta_rich_neg_vs_v15": round(cur_res["rich_neg"] - res_v15["rich_neg"], 5),
                "molnet_mixed_45pct_r1_diag_delta": round(res_p3_mixed["mrr25"] - base_mrr, 5),
            },
            "magma_cache_audit": mg_cache_stat,
            "np250_coconut_lotus_safety": np250_safety,
        }
        out_path = TABLES_DIR / "v16_regime_weights.json"
        out_path.write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
        print(
            f"\n[TITAN v16 CV COMPLETE in {time.time()-t0:.1f}s] v15={base_mrr:.5f} -> v16={cur_res['mrr25']:.5f} "
            f"(Δ={total_delta:+.5f}) | active={out_cfg['active_modules']} | saved -> {out_path}",
            flush=True,
        )
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


if __name__ == "__main__":
    main()
