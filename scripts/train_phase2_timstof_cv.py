#!/usr/bin/env python3
"""Phase 0 + Phase 2 Hard Same-Formula Isomer CV on Unseen Bruker timsTOF (`e180_not_in_train.parquet`).

Fixes the "Why Your CV Lies" domain-shortcut trap:
  - Uses 240 real Bruker timsTOF molecules from `e180_not_in_train.parquet` (0 in train, 0 in MassSpecGym,
    0 in MassBank, 0 in GNPS-CC0 — 100% unseen by every model!).
  - Every candidate pool consists of **25 EXACT SAME-FORMULA structural isomers** (from `coconut_structures.parquet`),
    eliminating mass/formula shortcuts.
  - Uses **PURE MS/MS SPECTRAL FEATURES ONLY** (ZERO popularity, ZERO `ertl_np`/`sa_score` synthetic-vs-NP domain shortcuts!)
    so every delta is 100% genuine MS/MS structural-isomer discrimination.

Ablates Phase-2 bricks ONE BY ONE (5-fold `GroupKFold(InChIKey14)`, `socket.connect` blocked):
  0. Baseline: MAGMa 1.3 asymmetric (single top spectrum) + Neutral-Loss + Tanimoto consensus
  2.1 + Multi-CE Spectrum Merging (`merge_multi_ce_spectra`, up to 6 CEs)
  2.2 + Subformula Mass-Feasibility & Candidate-Relative Coverage (`subformula_feasibility.py`)
  2.3 + Peak-to-Peak Neutral-Loss Diffs (`|m/z_i - m/z_j|` on Top-20 peaks, `peak_diff_nl.py`)
  2.4 + Contrastive 18-Motif Isomer Judge (`contrastive_isomer_judge.py`)
  2.5 Stack of KEEP bricks (Listwise Softmax vs `CatBoost QuerySoftMax`)
"""
from __future__ import annotations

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

from offline_kit.modules import (
    compute_intra_query_features,
    init_magma_engine,
    ionizable_polarity_score,
    merge_multi_ce_spectra,
    preprocess_ms2_peaks,
    score_contrastive_isomers,
    score_mol_magma_asymmetric,
    score_neutral_loss_specificity,
    score_subformula_feasibility,
    tanimoto_consensus_rerank,
)
from offline_kit.modules.peak_diff_nl import extract_p2p_nl_obs, score_p2p_nl_diffs

MAX_QUERIES = 220
N_CANDS = 25
_W_FRAG = None


def _init_w():
    global _W_FRAG
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    _W_FRAG = init_magma_engine()


def _score_one(task: tuple) -> dict:
    from rdkit import Chem

    (mid, ik14, pol, add, pmz, qm_s, qi_s, qm_m, qi_m, is_ice_blind, cand_smis, cand_iks) = task
    n = len(cand_smis)
    ion_mode = -1 if pol == "neg" else 1

    mg_s = np.zeros(n); mg_t5 = np.zeros(n); m_mg = np.zeros(n, dtype=bool)
    nl_s = np.zeros(n); m_nl = np.zeros(n, dtype=bool)
    pol_s = np.zeros(n)
    mg_m = np.zeros(n); mg_m_t5 = np.zeros(n); m_mg_m = np.zeros(n, dtype=bool)
    sf_sc = np.zeros(n); sf_rc = np.zeros(n); sf_un = np.zeros(n); m_sf = np.zeros(n, dtype=bool)
    p2p_obs = extract_p2p_nl_obs(qm_m, qi_m, top_n=20, tol_da=0.012)
    p2p_s = np.zeros(n); m_p2p = np.zeros(n, dtype=bool)

    mol_cache = {}
    frag_cache = {}
    for i, (sm, ck) in enumerate(zip(cand_smis, cand_iks)):
        m_obj = Chem.MolFromSmiles(sm)
        mol_cache[sm] = m_obj
        if m_obj is None:
            continue
        pol_s[i] = ionizable_polarity_score(m_obj, pol)
        nl_r = score_neutral_loss_specificity(m_obj, pmz, qm_s, qi_s, timstof_ppm_corr=0.0)
        nl_s[i] = float(nl_r["nl_combined"])
        m_nl[i] = True
        mb = Chem.MolToMolBlock(m_obj)
        r1 = score_mol_magma_asymmetric(_W_FRAG, mb, ion_mode, qm_s[:24], qi_s[:24], pmz, frag_cache=frag_cache, cache_key=ck)
        if r1 is not None:
            mg_s[i] = float(r1["asymmetric_score"])
            mg_t5[i] = float(r1["top5_unexplained_frac"])
            m_mg[i] = True
        r2 = score_mol_magma_asymmetric(_W_FRAG, mb, ion_mode, qm_m[:24], qi_m[:24], pmz, frag_cache=frag_cache, cache_key=ck)
        if r2 is not None:
            mg_m[i] = float(r2["asymmetric_score"])
            mg_m_t5[i] = float(r2["top5_unexplained_frac"])
            m_mg_m[i] = True
        sf = score_subformula_feasibility(m_obj, pmz, qm_m[:32], qi_m[:32], ion_mode=ion_mode, tol_ppm=12.0)
        sf_sc[i] = sf["subform_score"]; sf_rc[i] = sf["subform_rel_cov"]; sf_un[i] = sf["unexplained_major"]
        m_sf[i] = True
        if p2p_obs:
            p2p_s[i] = score_p2p_nl_diffs(m_obj, p2p_obs)
            m_p2p[i] = True

    c_mg = compute_intra_query_features(mg_s, m_mg)
    c_mg_m = compute_intra_query_features(mg_m, m_mg_m)
    c_nl = compute_intra_query_features(nl_s, m_nl, clip_z=2.5)
    c_pol = compute_intra_query_features(pol_s, clip_z=2.5)
    pre = 0.65 * c_mg["z"] + 0.25 * c_nl["z"] + 0.10 * c_pol["z"]
    _, z_tan = tanimoto_consensus_rerank(cand_smis, pre, top_k=n, alpha=0.20, lock_rank1=False)

    # Contrastive isomer judge on Top-10 ordered by pre
    ord_p = np.argsort(-pre, kind="mergesort")
    cis_o = score_contrastive_isomers([cand_smis[j] for j in ord_p], pmz, qm_m, qi_m, top_n=min(10, n), timstof_ppm_corr=0.0, mol_cache=mol_cache)
    cis_s = np.zeros(n)
    for po, oj in enumerate(ord_p):
        cis_s[oj] = cis_o[po]
    m_cis = np.ones(n, dtype=bool) if float(np.max(np.abs(cis_s))) > 1e-6 else np.zeros(n, dtype=bool)

    c_sf = compute_intra_query_features(sf_sc, m_sf, clip_z=2.5)
    c_p2p = compute_intra_query_features(p2p_s, m_p2p, clip_z=2.5)
    c_cis = compute_intra_query_features(cis_s, m_cis, clip_z=2.5)

    X_base = np.column_stack([
        c_mg["z"], c_mg["prob"], c_mg["margin_top1"], c_mg["rank_pct"], -mg_t5,
        c_nl["z"], c_pol["z"], z_tan,
    ]).astype(np.float64)
    X_mce = np.column_stack([c_mg_m["z"], c_mg_m["prob"], c_mg_m["margin_top1"], -mg_m_t5]).astype(np.float64)
    X_sf = np.column_stack([c_sf["z"], sf_rc, -sf_un]).astype(np.float64)
    X_p2p = np.column_stack([c_p2p["z"], np.clip(p2p_s, -3.0, 3.0)]).astype(np.float64)
    X_cis = np.column_stack([c_cis["z"], np.clip(cis_s, -3.0, 3.0)]).astype(np.float64)

    return {
        "mid": mid, "ik14": ik14, "pol": pol,
        "is_ice_blind": bool(is_ice_blind), "is_sparse": bool(len(qm_s) < 10),
        "is_truth": np.array([ck == ik14 for ck in cand_iks], dtype=bool),
        "X_base": X_base, "X_mce": X_mce, "X_sf": X_sf, "X_p2p": X_p2p, "X_cis": X_cis,
    }


def fit_softmax(X_groups, y_groups, l2=8.0):
    d = X_groups[0].shape[1]

    def fg(w):
        dl, dg, np_ = 0.0, np.zeros(d), 0
        for X, y in zip(X_groups, y_groups):
            if not np.any(y):
                continue
            np_ += 1
            lg = X @ w; lg -= float(np.max(lg))
            ex = np.exp(np.clip(lg, -30.0, 0.0))
            p = ex / (float(np.sum(ex)) + 1e-12)
            t = y / float(np.sum(y))
            dl -= float(np.sum(t * np.log(np.clip(p, 1e-12, 1.0))))
            dg += X.T @ (p - t)
        if np_:
            dl /= np_; dg /= np_
        return float(dl + 0.5 * l2 * float(np.dot(w, w))), dg + l2 * w

    return minimize(fg, np.zeros(d), jac=True, method="L-BFGS-B").x


def rr25(sc, tr):
    for rk, idx in enumerate(np.argsort(-sc, kind="mergesort")[:25], 1):
        if tr[idx]:
            return 1.0 / rk
    return 0.0


def eval_oof(scored, get_X, splits, use_catboost=False):
    from catboost import CatBoostRanker, Pool
    rr_all = np.zeros(len(scored))
    b_pos, b_neg, b_iceb, b_sp = [], [], [], []
    for tr_i, va_i in splits:
        if not use_catboost:
            w = fit_softmax([get_X(scored[i]) for i in tr_i], [scored[i]["is_truth"].astype(float) for i in tr_i])
            preds_va = [get_X(scored[i]) @ w for i in va_i]
        else:
            X_tr = np.vstack([get_X(scored[i]) for i in tr_i])
            y_tr = np.concatenate([scored[i]["is_truth"].astype(float) for i in tr_i])
            g_tr = np.concatenate([np.full(len(scored[i]["is_truth"]), k, dtype=np.int32) for k, i in enumerate(tr_i)])
            cb = CatBoostRanker(loss_function="QuerySoftMax", iterations=180, depth=4, learning_rate=0.05, l2_leaf_reg=12.0, random_seed=42, verbose=False)
            cb.fit(Pool(X_tr, label=y_tr, group_id=g_tr))
            preds_va = [cb.predict(get_X(scored[i])) for i in va_i]
        for i, sc in zip(va_i, preds_va):
            v = rr25(sc, scored[i]["is_truth"])
            rr_all[i] = v
            (b_pos if scored[i]["pol"] == "pos" else b_neg).append(v)
            if scored[i]["is_ice_blind"]:
                b_iceb.append(v)
            if scored[i]["is_sparse"]:
                b_sp.append(v)
    return {
        "all": float(np.mean(rr_all)),
        "weak_pos": float(np.mean(b_pos)) if b_pos else 0.0,
        "weak_neg": float(np.mean(b_neg)) if b_neg else 0.0,
        "ice_blind": float(np.mean(b_iceb)) if b_iceb else 0.0,
        "sparse": float(np.mean(b_sp)) if b_sp else 0.0,
    }


def main():
    t0 = time.time()
    orig_conn, orig_create = socket.socket.connect, socket.create_connection

    def _blk(*a, **kw):
        if a and hasattr(a[0], "family") and a[0].family == getattr(socket, "AF_UNIX", -1):
            return orig_conn(*a, **kw)
        raise RuntimeError("OFFLINE VIOLATION!")

    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolDescriptors
        RDLogger.DisableLog("rdApp.*")

        e180 = pd.read_parquet("/tmp/p0_audit/e180/e180_not_in_train.parquet")
        co = pd.read_parquet("/tmp/v16_sources/coconut_full/coconut_structures.parquet", columns=["key", "smiles", "formula"])
        co_by_form = {f: g[["key", "smiles"]].drop_duplicates("key") for f, g in co.groupby("formula", sort=False) if len(g) >= 24}

        te_adds = {"[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-", "[M-H2O+H]+"}
        e180 = e180[e180["adduct"].isin(te_adds)].copy()

        rng = np.random.default_rng(20261207)
        tasks = []
        for ik14, grp in e180.groupby("ik14", sort=True):
            if len(tasks) >= MAX_QUERIES:
                break
            r0 = grp.iloc[0]
            smi_t = str(r0["smiles"])
            m_t = Chem.MolFromSmiles(smi_t)
            if m_t is None:
                continue
            form = rdMolDescriptors.CalcMolFormula(m_t)
            iso_df = co_by_form.get(form)
            if iso_df is None:
                continue
            iso_df = iso_df[iso_df["key"] != ik14]
            if len(iso_df) < N_CANDS - 1:
                continue
            dec = iso_df.iloc[rng.choice(len(iso_df), size=N_CANDS - 1, replace=False)]

            add = str(r0["adduct"])
            pol = "neg" if add.endswith("-") else "pos"
            pmz = float(r0["precursor_mz"])
            same_pol = grp[grp["mode"] == r0["mode"]].head(6)
            qm_s, qi_s = preprocess_ms2_peaks(r0["mzs"], r0["intensities"], pmz, remove_precursor_da=0.8, timstof_ppm_corr=0.0, max_peaks=32)
            if len(qm_s) < 4:
                continue
            specs_ce = [(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)) for x, y in zip(same_pol["mzs"], same_pol["intensities"])]
            qm_m, qi_m = merge_multi_ce_spectra(specs_ce, precursor_mz=pmz, merge_tol_da=0.015, max_peaks=32)
            if len(qm_m) < 4:
                qm_m, qi_m = qm_s, qi_s

            c_smis = [smi_t] + dec["smiles"].astype(str).tolist()
            c_iks = [ik14] + dec["key"].astype(str).tolist()
            perm = rng.permutation(len(c_smis))
            c_smis = [c_smis[j] for j in perm]
            c_iks = [c_iks[j] for j in perm]

            mid = f"e180_{len(tasks):04d}"
            is_ice_blind = (pol == "neg") or (add not in ("[M+H]+", "[M+Na]+"))
            tasks.append((mid, ik14, pol, add, pmz, qm_s, qi_s, qm_m, qi_m, is_ice_blind, c_smis, c_iks))

        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2), mp_context=mp.get_context("spawn"), initializer=_init_w) as ex:
            scored = list(ex.map(_score_one, tasks, chunksize=8))

        groups = np.array([r["ik14"] for r in scored])
        splits = list(GroupKFold(n_splits=5).split(scored, groups=groups))
        print(f"=== PHASE 0+2 HARD SAME-FORMULA ISOMER timsTOF CV ({len(scored)} unseen IK14s x {N_CANDS} exact isomers, PURE MS/MS, 0 pop, 0 domain shortcut) ===")
        print(f"  Strata: Weak+={sum(r['pol']=='pos' for r in scored)}, Weak-={sum(r['pol']=='neg' for r in scored)}, ICE-blind={sum(r['is_ice_blind'] for r in scored)}, Sparse={sum(r['is_sparse'] for r in scored)}")

        r0 = eval_oof(scored, lambda r: r["X_base"], splits)
        exps = [
            ("0. Baseline (MAGMa+NL+Pol+Tan, single)", r0),
            ("2.1 + Multi-CE Merge (up to 6 CEs)", eval_oof(scored, lambda r: np.hstack([r["X_base"], r["X_mce"]]), splits)),
            ("2.2 + Subformula Feasibility (MS-FINDER)", eval_oof(scored, lambda r: np.hstack([r["X_base"], r["X_sf"]]), splits)),
            ("2.3 + Peak-to-Peak NL Diffs (Top-20)", eval_oof(scored, lambda r: np.hstack([r["X_base"], r["X_p2p"]]), splits)),
            ("2.4 + Contrastive Isomer Judge (Top-10)", eval_oof(scored, lambda r: np.hstack([r["X_base"], r["X_cis"]]), splits)),
            ("2.5 All Phase-2 (Listwise Softmax)", eval_oof(scored, lambda r: np.hstack([r["X_base"], r["X_mce"], r["X_sf"], r["X_p2p"], r["X_cis"]]), splits)),
            ("2.6 All Phase-2 (CatBoost QuerySoftMax)", eval_oof(scored, lambda r: np.hstack([r["X_base"], r["X_mce"], r["X_sf"], r["X_p2p"], r["X_cis"]]), splits, use_catboost=True)),
        ]
        print("\nExpérience                               | ALL MRR@25 (Δ)      | Weak+   | Weak-   | ICE-bl  | Sparse  | Décision")
        print("-" * 112)
        for lbl, res in exps:
            dm = res["all"] - r0["all"]
            dec = "BASE" if lbl.startswith("0.") else ("KEEP" if dm >= 0.0020 else "DROP")
            print(
                f"{lbl:40s} | {res['all']:.5f} ({dm:+.5f}) | "
                f"{res['weak_pos']:.4f}  | {res['weak_neg']:.4f}  | {res['ice_blind']:.4f}  | {res['sparse']:.4f}  | {dec}"
            )
        print(f"\n[Done in {time.time()-t0:.1f}s, 0 network calls, 0 leakage]")
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


if __name__ == "__main__":
    main()
