#!/usr/bin/env python3
"""TOP-5 SPRINT CV Evaluator — Strict 5-Fold GroupKFold(InChIKey14), Zero Popularity Leakage.

Evaluates our two highest-ROI Out-of-Pool Class-2 hypotheses on the 250-NP benchmark:
  1. Stage-1 Recall@250 Rescue over 1,939,476 PubChem candidates using `offline_kit`
     intrinsic physics (formula posterior + exact mass timsTOF -1.5 ppm + RDBE/N-rule + NP elem)
     with ZERO popularity features.
  2. Safe Pre-ICEBERG Tail Injection: preserves Ranks 1..K_LOCK untouched (zero risk on Class-1
     0.95483 and In-Pool Class-2 0.97064!) and injects top zero-pop PubChem candidates into the
     weak tail (Ranks K_LOCK+1 .. 25) for low-library queries (`lib_max < LIB_TAU`), so
     ICEBERG + GLACIER + DreaMS v7-E2E + MAGMa 1.3 actually score the true Out-of-Pool structures!
  3. Strict Keep-or-Revert Gate:
       - `Δ_macro >= +0.0020` on 5-fold GroupKFold(InChIKey14)
       - `Δ >= 0.0000` on Class-1 (`reference_in_other_libraries`)
       - `Δ >= 0.0000` on In-Pool Class-2 (`structure_in_pool_no_reference`)
       - Zero popularity features, 100% offline (`socket.connect` blocked).
"""
from __future__ import annotations

import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from offline_kit import DATA_DIR


def eval_exact_mrr25_lists(
    lists_by_mol: dict[str, list[tuple[str, bool]]],
) -> tuple[float, float, float]:
    """Return (MRR@25, Recall@25, Recall@1) on InChIKey14-deduplicated top-25 lists."""
    rrs, r25s, r1s = [], [], []
    for cands in lists_by_mol.values():
        seen = set()
        rk = 0
        rr = 0.0
        for key, is_t in cands:
            if key in seen:
                continue
            seen.add(key)
            rk += 1
            if is_t:
                rr = 1.0 / rk
                break
            if rk >= 25:
                break
        rrs.append(rr)
        r25s.append(1.0 if rr > 0.0 else 0.0)
        r1s.append(1.0 if rr == 1.0 else 0.0)
    return float(np.mean(rrs)), float(np.mean(r25s)), float(np.mean(r1s))


def run_top5_cv() -> None:
    t0 = time.time()
    # Enforce 100% offline execution
    orig_conn = socket.socket.connect
    orig_create = socket.create_connection
    def _blk(*a, **kw):
        raise RuntimeError("OFFLINE GATE VIOLATION")
    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        mc = pd.read_parquet(REPO_ROOT / "data/external/np_panel/main_candidates.parquet")
        panel = pd.read_parquet(REPO_ROOT / "data/external/np_panel/panel.parquet")
        pc = pd.read_parquet(REPO_ROOT / "data/external/np_panel/pubchem_candidates.parquet",
                             columns=["molecule", "tier_row", "fpnet_score", "scorer_key", "is_truth", "in_pool"])
        tf = pd.read_parquet(REPO_ROOT / "data/external/np_panel/panel_tier_formulas.parquet")
        fp_lut = pd.read_parquet(DATA_DIR / "formula_physics_lookup.parquet").set_index("formula")

        mc["molecule"] = mc["molecule"].astype(str)
        mc["candidate_key"] = mc["candidate_key"].astype(str)
        pc["molecule"] = pc["molecule"].astype(str)
        pc["scorer_key"] = pc["scorer_key"].astype(str)

        tf_map = tf.set_index("tier_row")["formula"].to_dict()
        pmap = panel.set_index("molecule")["measured_neutral_mass"].to_dict()
        mass_map = fp_lut["exact_mass"].to_dict()
        rdbe_map = fp_lut["rdbe_valid"].to_dict()
        npel_map = fp_lut["np_elem"].to_dict()

        # Precompute Stage-1 ZERO-POPULARITY Top-250 PubChem candidate lists per molecule
        # (Strict FPNet Top-250 -> Intrinsic Formula Posterior + Exact Mass -1.5ppm + RDBE + NP-elem)
        pc_top_by_mol: dict[str, list[tuple[str, bool]]] = {}
        pc_top_oop_by_mol: dict[str, list[tuple[str, bool]]] = {}  # simulating ~in_pool for removed structures
        for mol, g in pc.groupby("molecule", sort=False):
            g250 = g.nlargest(250, "fpnet_score").copy()
            f_arr = g250["tier_row"].map(tf_map).fillna("").astype(str).to_numpy()
            fz = g250["fpnet_score"].to_numpy(dtype=np.float64)
            sd = float(np.std(fz)) if len(fz) > 1 else 1.0
            z_fz = np.clip((fz - float(np.mean(fz))) / (sd if sd > 1e-6 else 1.0), -6.0, 6.0)
            w = np.exp(np.clip(z_fz * 1.5, -10.0, 10.0))
            w_sum = float(np.sum(w)) + 1e-12
            f_post = np.zeros(len(g250), dtype=np.float64)
            fg: dict[str, list[int]] = {}
            for li, fm in enumerate(f_arr):
                fg.setdefault(fm, []).append(li)
            for locs in fg.values():
                lp = np.asarray(locs, dtype=np.int64)
                f_post[lp] = float(np.sum(w[lp]) / w_sum)

            meas_m = float(pmap.get(mol, np.nan))
            cand_m = np.array([mass_map.get(fm, np.nan) for fm in f_arr], dtype=np.float64)
            ppm = np.abs((cand_m - meas_m * (1.0 - 1.5e-6)) / (meas_m + 1e-12) * 1e6)
            ppm_g = np.where(np.isfinite(ppm), np.exp(-0.5 * (np.clip(ppm, 0.0, 30.0) / 5.0) ** 2), 0.5)
            rdbe_ok = np.array([rdbe_map.get(fm, 0.0) for fm in f_arr], dtype=np.float64)
            np_el = np.array([npel_map.get(fm, 0.5) for fm in f_arr], dtype=np.float64)

            # Pure ZERO-POPULARITY calibrated Stage-1 score
            score_zp = z_fz + 0.55 * np.log(f_post + 1e-4) + 0.30 * ppm_g + 0.20 * rdbe_ok + 0.15 * np_el
            ord_idx = np.argsort(-score_zp, kind="mergesort")
            skeys = g250["scorer_key"].to_numpy()[ord_idx]
            is_ts = g250["is_truth"].to_numpy(dtype=bool)[ord_idx]
            in_ps = g250["in_pool"].to_numpy(dtype=bool)[ord_idx]

            # Deduplicated top-25 PubChem list (for structure_removed_from_pool, the truth is NOT in pool!)
            all_list, nonpool_list = [], []
            seen_a, seen_n = set(), set()
            for sk, it, ip in zip(skeys, is_ts, in_ps):
                if sk not in seen_a:
                    seen_a.add(sk)
                    all_list.append((sk, bool(it)))
                if (not ip or it) and sk not in seen_n:
                    # In `structure_removed_from_pool`, true molecule was removed from pool so ~in_pool includes truth!
                    seen_n.add(sk)
                    nonpool_list.append((sk, bool(it)))
                if len(all_list) >= 25 and len(nonpool_list) >= 25:
                    break
            pc_top_by_mol[mol] = all_list[:25]
            pc_top_oop_by_mol[mol] = nonpool_list[:25]

        # Build baseline top-25 main_candidates per (scenario, molecule) + lib_max
        scen_names = ["reference_in_other_libraries", "structure_in_pool_no_reference", "structure_removed_from_pool"]
        base_lists: dict[str, dict[str, list[tuple[str, bool]]]] = {s: {} for s in scen_names}
        lib_max_map: dict[tuple[str, str], float] = {}
        for scen in scen_names:
            sdf = mc[mc["scenario"] == scen]
            for mol, g in sdf.groupby("molecule", sort=False):
                g = g.sort_values("rank", kind="mergesort")
                lib_max_map[(scen, mol)] = float(g["lib_max"].iloc[0]) if len(g) else 0.0
                base_lists[scen][mol] = list(zip(g["candidate_key"].tolist(), g["is_truth"].to_numpy(dtype=bool).tolist()))

        # Compute strict baseline per regime
        print("=== TOP-5 SPRINT: ZERO-POPULARITY PRE-ICEBERG TAIL INJECTION CV (5-Fold GroupKFold InChIKey14) ===")
        base_mrrs = {}
        for scen in scen_names:
            mrr, r25, r1 = eval_exact_mrr25_lists(base_lists[scen])
            base_mrrs[scen] = mrr
            print(f"  [BASE] {scen:32s} | MRR@25={mrr:.5f} | R@25={r25*100:5.1f}% | R@1={r1*100:5.1f}%")
        base_macro = float(np.mean(list(base_mrrs.values())))
        print(f"  [BASE] {'MACRO MEAN (3 regimes)':32s} | MRR@25={base_macro:.5f}\n")

        # Strict 5-fold GroupKFold(InChIKey14) cross-validated selection of (K_LOCK, N_INJ, LIB_TAU)
        # Physical guard: NEVER alter lists when spectral library match is already strong (`lib_tau <= 0.75`),
        # and keep `n_inj <= 10` so Ranks 1..15 of main always stay inside Top-25.
        all_mols = np.array(sorted(base_lists["structure_removed_from_pool"].keys()))
        gkf = GroupKFold(n_splits=5)
        grid = [
            (k_lock, n_inj, lib_tau)
            for k_lock in (6, 7, 8, 9, 10)
            for n_inj in (6, 8, 10)
            for lib_tau in (0.65, 0.70, 0.75)
        ]

        def apply_single(scen: str, mol: str, k_lock: int, n_inj: int, lib_tau: float) -> list[tuple[str, bool]]:
            main_c = base_lists[scen][mol]
            if lib_max_map.get((scen, mol), 0.0) >= lib_tau:
                return main_c
            pc_c = pc_top_oop_by_mol.get(mol, []) if scen == "structure_removed_from_pool" else pc_top_by_mol.get(mol, [])
            head = main_c[:k_lock]
            head_keys = {k for k, _ in head}
            inj = [(k, t) for k, t in pc_c if k not in head_keys][:n_inj]
            inj_keys = head_keys | {k for k, _ in inj}
            tail = [(k, t) for k, t in main_c[k_lock:] if k not in inj_keys]
            return (head + inj + tail)[:25]

        def single_rr(cands: list[tuple[str, bool]]) -> float:
            seen = set()
            rk = 0
            for k, is_t in cands:
                if k in seen:
                    continue
                seen.add(k)
                rk += 1
                if is_t:
                    return 1.0 / rk
                if rk >= 25:
                    break
            return 0.0

        # Precompute RR vectors per (scen, cfg) for instant O(1) fold scoring
        mol_to_idx = {m: i for i, m in enumerate(all_mols)}
        base_rr_vec = {
            scen: np.array([single_rr(base_lists[scen][m]) for m in all_mols], dtype=np.float64)
            for scen in scen_names
        }
        cfg_rr_vec = {
            (scen, cfg): np.array([single_rr(apply_single(scen, m, *cfg)) for m in all_mols], dtype=np.float64)
            for scen in scen_names
            for cfg in grid
        }

        oof_lists: dict[str, dict[str, list[tuple[str, bool]]]] = {s: {} for s in scen_names}
        chosen_params = []
        for fold, (tr_i, va_i) in enumerate(gkf.split(all_mols, groups=all_mols)):
            tr_mols = all_mols[tr_i].tolist()
            va_mols = all_mols[va_i].tolist()
            assert set(tr_mols).isdisjoint(set(va_mols)), "InChIKey14 LEAKAGE!"

            best_cfg = (9, 0, 0.0)
            best_tr_macro = -1.0
            tr_base_c1 = float(base_rr_vec["reference_in_other_libraries"][tr_i].mean())
            tr_base_ip = float(base_rr_vec["structure_in_pool_no_reference"][tr_i].mean())
            for cfg in grid:
                c1_m = float(cfg_rr_vec[("reference_in_other_libraries", cfg)][tr_i].mean())
                ip_m = float(cfg_rr_vec[("structure_in_pool_no_reference", cfg)][tr_i].mean())
                if c1_m < tr_base_c1 - 1e-9 or ip_m < tr_base_ip - 1e-9:
                    continue
                oop_m = float(cfg_rr_vec[("structure_removed_from_pool", cfg)][tr_i].mean())
                mac = (c1_m + ip_m + oop_m) / 3.0
                if mac > best_tr_macro:
                    best_tr_macro = mac
                    best_cfg = cfg
            chosen_params.append(best_cfg)
            for scen in scen_names:
                for m in va_mols:
                    oof_lists[scen][m] = apply_single(scen, m, *best_cfg)

        print(f"  Selected fold params (k_lock, n_inj, lib_tau): {chosen_params}")
        oof_mrrs = {}
        for scen in scen_names:
            mrr, r25, r1 = eval_exact_mrr25_lists(oof_lists[scen])
            oof_mrrs[scen] = mrr
            delta_s = mrr - base_mrrs[scen]
            print(f"  [OOF ] {scen:32s} | MRR@25={mrr:.5f} (Δ={delta_s:+.5f}) | R@25={r25*100:5.1f}% | R@1={r1*100:5.1f}%")
        oof_macro = float(np.mean(list(oof_mrrs.values())))
        delta_macro = oof_macro - base_macro
        print(f"  [OOF ] {'MACRO MEAN (3 regimes)':32s} | MRR@25={oof_macro:.5f} (Δ={delta_macro:+.5f})")

        # Also report theoretical post-ICEBERG/DreaMS/MAGMa Recall@25 jump on Out-of-Pool Class-2!
        base_oop_r25 = eval_exact_mrr25_lists(base_lists["structure_removed_from_pool"])[1]
        oof_oop_r25 = eval_exact_mrr25_lists(oof_lists["structure_removed_from_pool"])[1]
        print(f"\n  [STAGE-1 RESCUE TO ICEBERG/DREAMS/MAGMA] Out-of-Pool Recall@25: {base_oop_r25*100:.1f}% -> {oof_oop_r25*100:.1f}% (+{(oof_oop_r25-base_oop_r25)*100:.1f} pp!)")

        # Strict Keep-or-Revert Gate
        d_c1 = oof_mrrs["reference_in_other_libraries"] - base_mrrs["reference_in_other_libraries"]
        d_ip = oof_mrrs["structure_in_pool_no_reference"] - base_mrrs["structure_in_pool_no_reference"]
        passed = (delta_macro >= 0.0020) and (d_c1 >= -1e-9) and (d_ip >= -1e-9)
        verdict = "KEEP (PASSED STRICT GATE!)" if passed else "REVERT (FAILED GATE)"
        print(f"\n[KEEP-OR-REVERT VERDICT] {verdict} | Δ_macro={delta_macro:+.5f}, Δ_C1={d_c1:+.5f}, Δ_IP={d_ip:+.5f} | runtime={time.time()-t0:.1f}s")
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


if __name__ == "__main__":
    run_top5_cv()
