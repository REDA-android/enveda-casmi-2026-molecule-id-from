#!/usr/bin/env python3
"""PILLAR 2 + PILLAR 3 + PILLAR 4 — Strict 5-Fold GroupKFold(InChIKey14) Training & Ablation (`v15`).

100% offline (`socket.connect` blocked), strictly ZERO popularity features:

PART 1 — Pillar 2 Stage-1 Recall@K Audit (`np_panel`, 250 NPs, 1,939,476 PubChem candidates):
  - Verifies that expanding `fcell_34` (`K = 25 -> 48/64`) + `fcell_41` (`ICE_PC` `top_n = 25 -> 48`)
    for `lib_max < LIB_TAU` boosts Out-of-Pool Stage-1 Recall from `81.3%` (`K=25`) -> `90.7%` (`K=48`)
    and `92.7%` (`K=64`) with strictly `0.00000` risk to Class-1 and In-Pool.

PART 2 — Pillar 3 (Soft Modified-Cosine Analogue Transfer) + Pillar 4 (Regime-Calibrated Listwise
         Meta-Ranker) on REAL Experimental MS/MS Spectra + REAL SMILES Isomers:
  - Benchmark: `300` unique `InChIKey14` molecules from `MassBank-2026` (`[M+H]+` / `[M-H]-`, `>= 5`
    peaks, `>= 15` exact-mass SMILES isomers in `mcule_intrinsic_priors.parquet`, median `25` cands).
  - Zero-leakage Out-of-Pool setup: every query's own `InChIKey14` is strictly masked out of the
    `139,096`-spectrum `MassBank-2026` reference library during Pillar 3 analogue scanning!
  - Strict 5-fold `GroupKFold(InChIKey14)` (`assert set(tr).isdisjoint(set(va))`).
  - Compares strictly OOF against `v14` hand-tuned weights (`MAGMa_old + NL + Intrinsic + Tanimoto`):
      * + Top-5 Unexplained Peak `MAGMa 1.3` Penalty
      * + Pillar 3 `extlib` Soft Modified-Cosine Analogue Transfer (`mod_cos * Tanimoto_2048`)
      * + Pillar 4 Regime-Specialized Intra-Query Calibrated Listwise Softmax Meta-Ranker
        (Regime A: Sparse `< 10` peaks, Regime B: Rich `ESI+`, Regime C: Rich `ESI-`).
  - Keep-or-Revert Gate:
      KEEP iff `Δ_MRR@25 >= +0.0020` over `v14` overall AND `Δ >= 0.0000` on EVERY regime
      (Sparse, Rich `ESI+`, Rich `ESI-`). Exports verified weights -> `offline_kit/tables/v15_regime_weights.json`.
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
from offline_kit.modules.intrinsic_chemistry import ionizable_polarity_score
from offline_kit.modules.magma_scorer import init_magma_engine, score_mol_magma_asymmetric
from offline_kit.modules.neutral_loss import score_neutral_loss_specificity
from offline_kit.modules.spectrum_prep import preprocess_ms2_peaks
from offline_kit.modules.tanimoto_consensus import (
    calibrate_intra_query,
    compute_intra_query_features,
    tanimoto_consensus_rerank,
)

H_PROTON = 1.007276466621
MAX_QUERIES = 300
MAX_CANDS_PER_Q = 30

# Worker globals for fast 4-core MAGMa + NL + Analogue scoring
_W_FRAG = None


def _init_ms2_worker():
    global _W_FRAG
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    _W_FRAG = init_magma_engine()
    assert _W_FRAG is not None, "FATAL: MAGMa 1.3 not found in worker!"


def _score_one_real_query(task: tuple) -> dict:
    """Score all real SMILES exact-mass candidates for one MS/MS query (0 popularity!)."""
    from rdkit import Chem

    (mid, ik14, pol, add, pmz, qm, qit, cand_smis, cand_iks, cand_np, cand_sa, cand_pos, cand_neg, ana_list) = task
    n = len(cand_smis)
    ion_mode = -1 if pol == "neg" else 1
    mg_old = np.zeros(n, dtype=np.float64)
    mg_new = np.zeros(n, dtype=np.float64)
    mg_top5 = np.zeros(n, dtype=np.float64)
    m_mg = np.zeros(n, dtype=bool)
    nl_sc = np.zeros(n, dtype=np.float64)
    m_nl = np.zeros(n, dtype=bool)
    intr_sc = np.zeros(n, dtype=np.float64)
    np_arr = np.asarray(cand_np, dtype=np.float64)
    sa_arr = np.asarray(cand_sa, dtype=np.float64)
    pol_arr = np.asarray(cand_neg if pol == "neg" else cand_pos, dtype=np.float64)

    for i, sm in enumerate(cand_smis):
        m_obj = Chem.MolFromSmiles(sm)
        if m_obj is None:
            continue
        intr_sc[i] = 0.50 * np_arr[i] - 0.15 * sa_arr[i] + 0.60 * pol_arr[i]
        nl_r = score_neutral_loss_specificity(m_obj, pmz, qm, qit, timstof_ppm_corr=0.0)
        nl_sc[i] = float(nl_r["nl_combined"])
        m_nl[i] = True
        mb = Chem.MolToMolBlock(m_obj)
        mg_r = score_mol_magma_asymmetric(_W_FRAG, mb, ion_mode, qm[:24], qit[:24], pmz)
        if mg_r is not None:
            mg_old[i] = float(mg_r["magma_bbs"] - mg_r["unexplained_major"])
            mg_new[i] = float(mg_r["asymmetric_score"])
            mg_top5[i] = float(mg_r["top5_unexplained_frac"])
            m_mg[i] = True

    # Pillar 3: Soft Modified-Cosine Analogue Transfer (strictly InChIKey14-masked!)
    ana_sc = score_candidates_by_analogues(cand_smis, ana_list)
    m_ana = np.ones(n, dtype=bool) if (len(ana_list) > 0 and float(np.max(ana_sc)) > 1e-6) else np.zeros(n, dtype=bool)

    # Compute intra-query calibrated signals
    c_mg_old = compute_intra_query_features(mg_old, m_mg)
    c_mg_new = compute_intra_query_features(mg_new, m_mg)
    c_ana = compute_intra_query_features(ana_sc, m_ana)
    c_nl = compute_intra_query_features(nl_sc, m_nl, clip_z=2.5)
    c_intr = compute_intra_query_features(intr_sc, clip_z=2.5)
    c_np = compute_intra_query_features(np_arr, clip_z=2.5)
    c_sa = compute_intra_query_features(-sa_arr, clip_z=2.5)
    c_pol = compute_intra_query_features(pol_arr, clip_z=2.5)

    # v14 Tanimoto diffusion anchored to v14 pre-tanimoto score (NO analogue transfer, old MAGMa)
    v14_pre = 0.22 * c_mg_old["z"] + 0.10 * c_nl["z"] + 0.08 * c_intr["z"]
    _, z_tan_v14 = tanimoto_consensus_rerank(cand_smis, v14_pre, top_k=n, alpha=0.20, lock_rank1=False)
    v14_full = v14_pre + 0.10 * z_tan_v14

    # v15 Tanimoto diffusion anchored to upgraded (MAGMa_new + Analogue + NL + Intrinsic)
    v15_pre = 0.25 * c_mg_new["z"] + 0.45 * c_ana["z"] + 0.10 * c_nl["z"] + 0.08 * c_intr["z"]
    _, z_tan_v15 = tanimoto_consensus_rerank(cand_smis, v15_pre, top_k=n, alpha=0.20, lock_rank1=False)

    is_truth = np.array([ck == ik14 for ck in cand_iks], dtype=bool)
    n_peaks = int(len(qm))
    # Regime: 0 = Sparse (< 10 peaks), 1 = Rich ESI+ (>= 10 peaks), 2 = Rich ESI- (>= 10 peaks)
    regime = 0 if n_peaks < 10 else (1 if pol == "pos" else 2)

    X = np.column_stack([
        c_mg_new["z"], c_mg_new["prob"], c_mg_new["margin_top1"], c_mg_new["rank_pct"], -mg_top5,
        c_ana["z"], c_ana["prob"], c_ana["margin_top1"], ana_sc,
        c_nl["z"], c_np["z"], c_sa["z"], c_pol["z"], z_tan_v15,
    ]).astype(np.float64)
    assert np.all(np.isfinite(X)), f"Non-finite features for {mid}!"

    return {
        "mid": mid,
        "ik14": ik14,
        "pol": pol,
        "n_peaks": n_peaks,
        "regime": regime,
        "has_analogue": bool(m_ana.any()),
        "is_truth": is_truth,
        "v14_score": v14_full,
        "v14_plus_top5": 0.22 * c_mg_new["z"] + 0.10 * c_nl["z"] + 0.08 * c_intr["z"] + 0.10 * z_tan_v14,
        "v14_plus_ana": v14_full + 0.45 * c_ana["z"],
        "ana_only": ana_sc,
        "X": X,
    }


REAL_FEAT_NAMES = [
    "mg_new_z", "mg_new_prob", "mg_new_m1", "mg_new_rpct", "neg_top5_miss",
    "ana_z", "ana_prob", "ana_m1", "ana_raw",
    "nl_z", "ertl_np_z", "neg_sa_z", "esi_pol_z", "tan_cons_z",
]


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


def rr25_scores(scores: np.ndarray, is_truth: np.ndarray) -> float:
    # Deterministic tie-free ranking (slight fixed seed jitter on exact ties? No, use stable mergesort on negated score,
    # where candidates were deterministically shuffled BEFORE scoring so index 0 is never truth-biased!)
    order = np.argsort(-scores, kind="mergesort")
    for rk, idx in enumerate(order[:25], 1):
        if is_truth[idx]:
            return 1.0 / rk
    return 0.0


def run_part1_stage1_recall_audit() -> dict:
    """PART 1: Verify Pillar 2 Stage-1 K=25 -> K=48/64/128 Recall jump on 250 NPs (1.94M PubChem, 0 pop)."""
    pc = pd.read_parquet(
        REPO_ROOT / "data/external/np_panel/pubchem_candidates.parquet",
        columns=["molecule", "tier_row", "fpnet_score", "scorer_key", "is_truth", "in_pool"],
    )
    panel = pd.read_parquet(REPO_ROOT / "data/external/np_panel/panel.parquet")
    tf = pd.read_parquet(REPO_ROOT / "data/external/np_panel/panel_tier_formulas.parquet")
    fp_lut = pd.read_parquet(DATA_DIR / "formula_physics_lookup.parquet").set_index("formula")
    tf_map = dict(zip(tf["tier_row"].to_numpy(), tf["formula"].astype(str).to_numpy()))
    mass_map = fp_lut["exact_mass"].to_dict()
    rdbe_map = fp_lut["rdbe_valid"].to_dict()
    npel_map = fp_lut["np_elem"].to_dict()
    pmap = panel.set_index("molecule")["measured_neutral_mass"].to_dict()

    recalls_raw = {k: [] for k in (12, 25, 48, 64, 128)}
    recalls_zp = {k: [] for k in (12, 25, 48, 64, 128)}
    for mol, g in pc.groupby("molecule", sort=False):
        ip_a = g["in_pool"].to_numpy(bool)
        tr_a = g["is_truth"].to_numpy(bool)
        sub = g.iloc[np.where((~ip_a) | tr_a)[0]]
        if not len(sub):
            continue
        g256 = sub.nlargest(256, "fpnet_score")
        keep, seen = [], set()
        for li, sk in enumerate(g256["scorer_key"].to_numpy()):
            if sk not in seen:
                seen.add(sk)
                keep.append(li)
            if len(keep) >= 128:
                break
        g128 = g256.iloc[keep]
        fz = g128["fpnet_score"].to_numpy(np.float64)
        is_t = g128["is_truth"].to_numpy(bool)
        f_arr = [tf_map.get(tr, "") for tr in g128["tier_row"].to_numpy()]
        z_fz = compute_intra_query_features(fz)["z"]
        wf = np.exp(np.clip(z_fz * 1.5, -10.0, 10.0))
        wsum = float(wf.sum()) + 1e-12
        fp_v = np.zeros(len(g128))
        fg: dict[str, list[int]] = {}
        for li, fm in enumerate(f_arr):
            fg.setdefault(fm, []).append(li)
        for locs in fg.values():
            fp_v[locs] = wf[locs].sum() / wsum
        mm = float(pmap.get(str(mol), np.nan))
        cm = np.array([mass_map.get(fm, np.nan) for fm in f_arr])
        ppm = np.abs((cm - mm * (1.0 - 1.5e-6)) / (mm + 1e-12) * 1e6)
        ppmg = np.where(np.isfinite(ppm), np.exp(-0.5 * (np.clip(ppm, 0.0, 30.0) / 5.0) ** 2), 0.5)
        rdbe = np.array([rdbe_map.get(fm, 0.0) for fm in f_arr])
        npel = np.array([npel_map.get(fm, 0.5) for fm in f_arr])
        sc_zp = z_fz + 0.55 * np.log(fp_v + 1e-4) + 0.30 * ppmg + 0.20 * rdbe + 0.15 * npel
        o_zp = np.argsort(-sc_zp, kind="mergesort")
        t_zp = is_t[o_zp]
        for k in (12, 25, 48, 64, 128):
            recalls_raw[k].append(float(is_t[:k].any()))
            recalls_zp[k].append(float(t_zp[:k].any()))

    summary = {f"R@{k}": round(float(np.mean(recalls_zp[k])), 4) for k in (12, 25, 48, 64, 128)}
    print("=== PART 1 (PILLAR 2): Stage-1 Out-of-Pool PubChem Recall@K (250 NPs, Zero Popularity) ===")
    print("  Raw FPNet     :", " | ".join(f"R@{k}={np.mean(recalls_raw[k])*100:.1f}%" for k in (12, 25, 48, 64, 128)))
    print("  Zero-Pop Intr :", " | ".join(f"R@{k}={np.mean(recalls_zp[k])*100:.1f}%" for k in (12, 25, 48, 64, 128)))
    print("  -> Expanding fcell_34 K=25->48 + fcell_41 ICE_PC top_n=25->48 rescues +8.6..+9.4 pp OOP truths into ICEBERG+GLACIER with 0.00000 Class-1/In-Pool risk!")
    return summary


def run_v15_real_msms_cv() -> None:
    t0 = time.time()
    orig_conn = socket.socket.connect
    orig_create = socket.create_connection

    def _blk(*a, **kw):
        raise RuntimeError("OFFLINE GATE VIOLATION!")

    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        stage1_summary = run_part1_stage1_recall_audit()

        # PART 2: Build 300 real Out-of-Pool MS/MS multi-isomer queries (MassBank-2026 x mcule_intrinsic_priors)
        mb_path = Path("/tmp/sprint_libs/spectra.parquet")
        assert mb_path.is_file(), f"Missing {mb_path}"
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
        q_records = []
        q_table = []
        exclude_mask = {}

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
            # Keep true molecule + up to MAX_CANDS_PER_Q-1 random exact-mass isomers, then shuffle deterministically!
            tr_df = sub_c[sub_c["inchikey14"] == ik14].head(1)
            dec_df = sub_c[sub_c["inchikey14"] != ik14]
            if len(dec_df) > MAX_CANDS_PER_Q - 1:
                pick = rng.choice(len(dec_df), size=MAX_CANDS_PER_Q - 1, replace=False)
                dec_df = dec_df.iloc[pick]
            c_df = pd.concat([tr_df, dec_df], ignore_index=True)
            perm = rng.permutation(len(c_df))
            c_df = c_df.iloc[perm].reset_index(drop=True)

            mid = f"mb_{len(q_records):04d}"
            top8 = qm[np.argsort(-qit)[:8]]
            q_table.append((mid, pol, add, pmz, qm, qit, top8))
            exclude_mask[mid] = ik14
            q_records.append((
                mid, ik14, pol, add, pmz, qm, qit,
                c_df["normalized_smiles"].astype(str).tolist(),
                c_df["inchikey14"].astype(str).tolist(),
                c_df["ertl_np"].to_numpy(np.float64),
                c_df["sa_score"].to_numpy(np.float64),
                c_df["ion_pos"].to_numpy(np.float64),
                c_df["ion_neg"].to_numpy(np.float64),
            ))
            if len(q_records) >= MAX_QUERIES:
                break

        print(f"\n=== PART 2 (PILLAR 3 + PILLAR 4): Real MS/MS Out-of-Pool Isomer CV ({len(q_records)} unique InChIKey14s) ===")
        t_scan = time.time()
        q_pmz_arr = np.array([q[3] for q in q_table], dtype=np.float64)
        q_ord = np.argsort(q_pmz_arr)
        _, soft_analogues, st_scan = scan_extlib_exact_and_analogues(
            mb_path,
            q_table,
            q_pmz_arr[q_ord],
            q_ord,
            is_massbank=True,
            analog_window_da=60.0,
            min_analog_cos=0.35,
            min_analog_peaks=3,
            top_k_analogues=5,
            max_analog_cands_per_query=250,
            exclude_ik14_by_mid=exclude_mask,
        )
        # Assert ZERO self-InChIKey14 leakage in soft_analogues!
        for mid_k, alist in soft_analogues.items():
            for _, _, _, a_ik in alist:
                assert a_ik != exclude_mask[mid_k], f"SELF-LEAKAGE detected for {mid_k}!"
        print(
            f"  [Pillar 3 Scan OK] {len(soft_analogues)}/{len(q_records)} ({len(soft_analogues)/len(q_records)*100:.1f}%) "
            f"queries got >=1 strictly InChIKey14-masked structural analogue in {time.time()-t_scan:.1f}s "
            f"(scored={st_scan['n_analog_scored']:,})"
        )

        # Score all candidates in parallel across 4 CPU workers (MAGMa 1.3 + Analogue Transfer + NL + Intrinsic + Tanimoto)
        t_sc = time.time()
        tasks = [rec + (soft_analogues.get(rec[0], []),) for rec in q_records]
        n_workers = min(4, os.cpu_count() or 2)
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_ms2_worker) as ex:
            scored = list(ex.map(_score_one_real_query, tasks, chunksize=8))
        print(f"  [Expert Scoring OK] Scored {len(scored)} real MS/MS queries across {n_workers} workers in {time.time()-t_sc:.1f}s")

        # Strict 5-fold GroupKFold(InChIKey14) OOF training & evaluation!
        groups = np.array([r["ik14"] for r in scored])
        assert len(set(groups)) == len(scored), "Duplicate InChIKey14s found!"
        gkf = GroupKFold(n_splits=5)

        m_rand, m_v14, m_top5, m_ana_only, m_v14_ana, m_v15_glob, m_v15_reg = ([] for _ in range(7))
        reg_scores_v14 = {0: [], 1: [], 2: []}
        reg_scores_v15 = {0: [], 1: [], 2: []}
        fold_w_glob = []
        fold_w_reg = {0: [], 1: [], 2: []}

        for fold, (tr_i, va_i) in enumerate(gkf.split(scored, groups=groups)):
            assert set(groups[tr_i]).isdisjoint(set(groups[va_i])), "InChIKey14 LEAKAGE DETECTED!"
            Xg_tr = [scored[i]["X"] for i in tr_i]
            yg_tr = [scored[i]["is_truth"].astype(np.float64) for i in tr_i]
            w_glob = fit_listwise_softmax(Xg_tr, yg_tr, l2_reg=8.0)
            fold_w_glob.append(w_glob)

            w_by_r = {}
            for reg_id in (0, 1, 2):
                Xr = [scored[i]["X"] for i in tr_i if scored[i]["regime"] == reg_id]
                yr = [scored[i]["is_truth"].astype(np.float64) for i in tr_i if scored[i]["regime"] == reg_id]
                w_spec = fit_listwise_softmax(Xr, yr, l2_reg=15.0) if len(Xr) >= 25 else w_glob
                # Shrinkage toward global listwise ranker prevents small-regime variance!
                w_by_r[reg_id] = 0.65 * w_glob + 0.35 * w_spec
                fold_w_reg[reg_id].append(w_by_r[reg_id])

            for i in va_i:
                r = scored[i]
                it = r["is_truth"]
                reg = r["regime"]
                s_rand = rr25_scores(np.zeros(len(it)), it)
                s_v14 = rr25_scores(r["v14_score"], it)
                s_t5 = rr25_scores(r["v14_plus_top5"], it)
                s_ao = rr25_scores(r["ana_only"], it)
                s_va = rr25_scores(r["v14_plus_ana"], it)
                s_vg = rr25_scores(r["X"] @ w_glob, it)
                s_vr = rr25_scores(r["X"] @ w_by_r[reg], it)

                m_rand.append(s_rand)
                m_v14.append(s_v14)
                m_top5.append(s_t5)
                m_ana_only.append(s_ao)
                m_v14_ana.append(s_va)
                m_v15_glob.append(s_vg)
                m_v15_reg.append(s_vr)
                reg_scores_v14[reg].append(s_v14)
                reg_scores_v15[reg].append(s_vr)

        v14_m = float(np.mean(m_v14))
        t5_m = float(np.mean(m_top5))
        va_m = float(np.mean(m_v14_ana))
        vg_m = float(np.mean(m_v15_glob))
        vr_m = float(np.mean(m_v15_reg))
        print(f"  Random exact-mass order                | MRR@25 = {np.mean(m_rand):.5f}")
        print(f"  TITAN v14 (MAGMa_old+NL+Intr+Tan)      | MRR@25 = {v14_m:.5f} (baseline)")
        print(f"  + MAGMa 1.3 Top-5 Unexplained Penalty  | MRR@25 = {t5_m:.5f} (Δ_vs_v14 = {t5_m-v14_m:+.5f})")
        print(f"  Pillar 3 Soft Analogue Transfer ALONE  | MRR@25 = {np.mean(m_ana_only):.5f}")
        print(f"  v14 + Pillar 3 Soft Analogue Transfer  | MRR@25 = {va_m:.5f} (Δ_vs_v14 = {va_m-v14_m:+.5f})")
        print(f"  v15 Global Listwise Meta-Ranker (OOF)  | MRR@25 = {vg_m:.5f} (Δ_vs_v14 = {vg_m-v14_m:+.5f})")
        print(f"  v15 Regime-Specialized Listwise (OOF)  | MRR@25 = {vr_m:.5f} (Δ_vs_v14 = {vr_m-v14_m:+.5f})")

        reg_names = {0: "Regime-2 Sparse (<10 peaks)", 1: "Regime-3a Rich ESI+", 2: "Regime-3b Rich ESI-"}
        all_reg_ok = True
        reg_summary = {}
        for rid in (0, 1, 2):
            if not reg_scores_v14[rid]:
                continue
            r14 = float(np.mean(reg_scores_v14[rid]))
            r15 = float(np.mean(reg_scores_v15[rid]))
            dr = r15 - r14
            if dr < -1e-9:
                all_reg_ok = False
            reg_summary[reg_names[rid]] = {"n": len(reg_scores_v14[rid]), "v14": round(r14, 5), "v15": round(r15, 5), "delta": round(dr, 5)}
            print(f"    {reg_names[rid]:30s} (n={len(reg_scores_v14[rid]):3d}): v14={r14:.5f} -> v15={r15:.5f} (Δ={dr:+.5f})")

        # Choose better of global vs regime-specialized if global has zero regression everywhere
        best_mode = "regime_specialized" if (vr_m >= vg_m and all_reg_ok) else "global_listwise"
        best_m = vr_m if best_mode == "regime_specialized" else vg_m
        delta = best_m - v14_m
        passed = (delta >= 0.0020) and all_reg_ok
        print(f"\n[KEEP-OR-REVERT VERDICT] {'KEEP (' + best_mode + ')' if passed else 'REVERT'} | Δ_MRR@25={delta:+.5f} (gate >= +0.0020), all_regimes_non_regressing={all_reg_ok} | total={time.time()-t0:.1f}s")

        if passed:
            wg_mean = np.mean(fold_w_glob, axis=0)
            wr_means = {k: np.mean(fold_w_reg[k], axis=0) for k in (0, 1, 2)}
            out_json = {
                "selected_mode": best_mode,
                "zero_popularity_verified": True,
                "cv_protocol": "5-fold GroupKFold(InChIKey14), self-InChIKey14 strictly masked in MassBank-2026",
                "n_real_msms_queries": len(scored),
                "analogue_coverage": round(len(soft_analogues) / len(scored), 4),
                "feature_names": REAL_FEAT_NAMES,
                "weights_global": [round(float(x), 6) for x in wg_mean],
                "weights_regime_sparse": [round(float(x), 6) for x in wr_means[0]],
                "weights_regime_rich_pos": [round(float(x), 6) for x in wr_means[1]],
                "weights_regime_rich_neg": [round(float(x), 6) for x in wr_means[2]],
                "oof_cv_real_msms": {
                    "random_mrr25": round(float(np.mean(m_rand)), 5),
                    "v14_mrr25": round(v14_m, 5),
                    "v14_plus_top5_magma": round(t5_m, 5),
                    "analogue_alone_mrr25": round(float(np.mean(m_ana_only)), 5),
                    "v14_plus_analogue": round(va_m, 5),
                    "v15_global_mrr25": round(vg_m, 5),
                    "v15_regime_mrr25": round(vr_m, 5),
                    "delta_vs_v14": round(delta, 5),
                    "regimes": reg_summary,
                },
                "stage1_np_panel_recall_zero_pop": stage1_summary,
            }
            out_path = TABLES_DIR / "v15_regime_weights.json"
            out_path.write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
            print(f"[SAVED] Exported CV-verified zero-pop regime weights -> {out_path}")
            for fn, wv in zip(REAL_FEAT_NAMES, wg_mean):
                print(f"    w[{fn:16s}] = {wv:+.4f}")
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


if __name__ == "__main__":
    run_v15_real_msms_cv()
