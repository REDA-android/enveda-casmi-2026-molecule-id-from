#!/usr/bin/env python3
"""End-to-End 3-Regime Simulator for V66AG fcell_34 PubChem Meta-Ranker + fcell_43 Merge/Promote.

Simulates the EXACT `fcell_34` -> `fcell_43` (`merge` + `promote`) interaction across ALL 3
CASMI 2026 regimes on `data/external/np_panel/`:
  1. `reference_in_other_libraries` (Class-1)
  2. `structure_in_pool_no_reference` (Class-2 in-pool — checks ZERO false-promotion regression!)
  3. `structure_removed_from_pool` (Class-2 out-of-pool — measures true Class-2 breakthrough!)

Strictly uses OUT-OF-FOLD predictions from the 5-fold zero-leakage PubChem Meta-Ranker!
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import GroupKFold

from train_fcell34_pubchem_ranker import build_fcell34_features, mol_zscore

PANEL_DIR = Path("data/external/np_panel")
MOD_DIR = Path("models/fcell34_pubchem_ranker")

LIB_TAU = 0.9
REL_TH = 600.0
S_TAU = 6.0
POP_TAU = 5.0
SLOTS_AGG = [2, 4, 6, 8, 10]
SLOTS_GENTLE = [4, 8, 12, 16, 20]


def merge(base_keys: list[str], pc_keys: list[str], slots: list[int], n: int = 25) -> list[str]:
    bk = set(base_keys)
    pcs = [k for k in pc_keys if k not in bk]
    out: list[str] = []
    bi = pj = 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base_keys):
            out.append(base_keys[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out


def promote(base_keys: list[str], pc_keys: list[str], slots: list[int], n: int = 25) -> list[str]:
    usual = merge(base_keys, pc_keys, slots, n=n)
    if not pc_keys:
        return usual
    top = pc_keys[0]
    return ([top] + [x for x in usual if x != top])[:n]


def score_lists(pred_map: dict[str, list[str]], truth_map: dict[str, str]) -> dict[str, float]:
    mrrs, t1, t5, c25 = [], [], [], []
    for m, tk in truth_map.items():
        lst = pred_map.get(m, [])[:25]
        if tk in lst:
            r = lst.index(tk) + 1
            mrrs.append(1.0 / r)
            t1.append(1.0 if r == 1 else 0.0)
            t5.append(1.0 if r <= 5 else 0.0)
            c25.append(1.0)
        else:
            mrrs.append(0.0); t1.append(0.0); t5.append(0.0); c25.append(0.0)
    return {
        "n": len(truth_map),
        "mrr25": round(float(np.mean(mrrs)), 5),
        "top1": round(float(np.mean(t1)), 5),
        "top5": round(float(np.mean(t5)), 5),
        "cov25": round(float(np.mean(c25)), 5),
    }


def main() -> None:
    mc = pd.read_parquet(PANEL_DIR / "main_candidates.parquet")
    pc = pd.read_parquet(PANEL_DIR / "pubchem_candidates.parquet",
                         columns=["molecule", "fpnet_score", "partial_score", "scorer_key", "is_truth", "in_pool"])
    ps = pd.read_parquet(PANEL_DIR / "pubchem_signals.parquet", columns=["lsid", "lpmid", "np", "lotus_refs"])
    df = pd.concat([pc.reset_index(drop=True), ps.reset_index(drop=True)], axis=1)
    df["raw_pop"] = df["lsid"].fillna(0.0) + df["lpmid"].fillna(0.0)

    # Compute best_pool_fz per molecule BEFORE filtering (exact fcell_34 semantics)
    pool_fz_all = df[df["in_pool"]].groupby("molecule")["fpnet_score"].max().to_dict()
    pool_fz_removed = df[df["in_pool"] & (~df["is_truth"])].groupby("molecule")["fpnet_score"].max().to_dict()

    # Exact inference union
    g = df.groupby("molecule", sort=False)
    keep = (g["fpnet_score"].rank(ascending=False, method="first") <= 150) | (g["raw_pop"].rank(ascending=False, method="first") <= 150)
    df = df.loc[keep].sort_values("molecule", kind="mergesort").reset_index(drop=True)

    X_df, feat_cols = build_fcell34_features(df)
    X = X_df.to_numpy(dtype=np.float32)
    y = df["is_truth"].astype(np.int32).to_numpy()
    mols = df["molecule"].to_numpy()
    mol_s = df["molecule"]

    # Reconstruct STRICT OOF predictions using saved fold models
    oof_lgb = np.zeros(len(df), dtype=np.float64)
    oof_cat = np.zeros(len(df), dtype=np.float64)
    oof_xgb = np.zeros(len(df), dtype=np.float64)
    for fold, (_, va) in enumerate(GroupKFold(n_splits=5).split(X, y, mols)):
        b_lgb = lgb.Booster(model_file=str(MOD_DIR / f"lgb_fold{fold}.txt"))
        oof_lgb[va] = b_lgb.predict(X[va])
        m_cat = CatBoostRanker(); m_cat.load_model(str(MOD_DIR / f"cat_fold{fold}.cbm"))
        oof_cat[va] = m_cat.predict(Pool(X[va], group_id=mols[va]))
        m_xgb = xgb.Booster(); m_xgb.load_model(str(MOD_DIR / f"xgb_fold{fold}.json"))
        oof_xgb[va] = m_xgb.predict(xgb.DMatrix(X[va]))

    # Baseline V66AG linear score (lam=0.15)
    v66_sc = X_df["v66_lin"].to_numpy(dtype=np.float64)
    z_lgb = mol_zscore(mol_s, oof_lgb)
    z_cat = mol_zscore(mol_s, oof_cat)
    z_xgb = mol_zscore(mol_s, oof_xgb)
    z_v66 = mol_zscore(mol_s, v66_sc)
    meta_z = 0.80 * (0.45 * z_lgb + 0.30 * z_xgb + 0.25 * z_cat) + 0.20 * z_v66

    # Map meta_z onto the exact same molecule-wise (mean, std) scale as v66_sc so S_TAU=6.0 stays calibrated!
    s_v66 = pd.Series(v66_sc, index=df.index)
    v66_mu = s_v66.groupby(mol_s).transform("mean").to_numpy()
    v66_sd = s_v66.groupby(mol_s).transform("std").replace(0.0, 1.0).fillna(1.0).to_numpy()
    meta_S = v66_mu + meta_z * v66_sd

    df["v66_sc"] = v66_sc
    df["meta_S"] = meta_S
    df["v66_prior"] = X_df["v66_prior"].to_numpy()

    # Build truth map from main_candidates (truth key per molecule)
    truth_map = {}
    for _, r in mc[mc["is_truth"]].drop_duplicates("molecule").iterrows():
        truth_map[str(r["molecule"])] = str(r["candidate_key"])
    for _, r in df[df["is_truth"]].drop_duplicates("molecule").iterrows():
        truth_map.setdefault(str(r["molecule"]), str(r["scorer_key"]))

    # Pre-group PubChem df by molecule
    pc_by_mol = {str(m): grp for m, grp in df.groupby("molecule", sort=False)}

    print("=== END-TO-END 3-REGIME SIMULATION (V66AG fcell_34 -> fcell_43) ===")
    for scenario in ["reference_in_other_libraries", "structure_in_pool_no_reference", "structure_removed_from_pool"]:
        sub_mc = mc[mc["scenario"] == scenario].sort_values(["molecule", "rank"])
        base_map = {}
        for m, grp in sub_mc.groupby("molecule", sort=False):
            base_map[str(m)] = (grp["candidate_key"].astype(str).tolist(), float(grp["lib_max"].iloc[0]))

        # Mode: 'base_only', 'v66_linear', 'meta_ranker'
        results = {}
        for mode in ["base_only", "v66_linear", "meta_ranker"]:
            preds = {}
            n_prom = 0
            for m, (bkeys, lib_max) in base_map.items():
                if mode == "base_only" or lib_max >= LIB_TAU or m not in pc_by_mol:
                    preds[m] = bkeys[:25]
                    continue
                gpc = pc_by_mol[m]
                # Exclude in_pool keys EXCEPT in 'structure_removed_from_pool' where truth was removed from pool!
                if scenario == "structure_removed_from_pool":
                    non_pool = gpc[(~gpc["in_pool"]) | (gpc["is_truth"])]
                    best_pool = float(pool_fz_removed.get(m, np.nan))
                else:
                    non_pool = gpc[~gpc["in_pool"]]
                    best_pool = float(pool_fz_all.get(m, np.nan))
                if non_pool.empty:
                    preds[m] = bkeys[:25]
                    continue
                score_col = "v66_sc" if mode == "v66_linear" else "meta_S"
                # Deduplicate by scorer_key keeping max score
                ranked = non_pool.sort_values(score_col, ascending=False, kind="mergesort").drop_duplicates("scorer_key").head(25)
                pc_keys = ranked["scorer_key"].astype(str).tolist()
                fz_top = float(non_pool["fpnet_score"].max())
                raw_top = float(ranked["fpnet_score"].iloc[0])
                S_top = float(ranked[score_col].iloc[0])
                pop_top = float(ranked["v66_prior"].iloc[0])
                rel = (fz_top - best_pool) if np.isfinite(best_pool) else 1e9
                cand_rel = (raw_top - best_pool) if np.isfinite(best_pool) else 1e9
                slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE
                do_prom = (S_top > S_TAU and pop_top >= POP_TAU) or (cand_rel > 150.0)
                if do_prom:
                    n_prom += 1
                    preds[m] = promote(bkeys, pc_keys, slots, n=25)
                else:
                    preds[m] = merge(bkeys, pc_keys, slots, n=25)
            # Evaluate on molecules present in base_map & truth_map
            eval_truth = {m: truth_map[m] for m in base_map if m in truth_map}
            res = score_lists(preds, eval_truth)
            res["promoted"] = n_prom
            results[mode] = res
        print(f"\nRegime: {scenario}")
        for mode, r in results.items():
            print(f"  {mode:14s}: MRR@25={r['mrr25']:.5f} | Top1={r['top1']:.5f} | Top5={r['top5']:.5f} | Cov25={r['cov25']:.5f} | prom={r['promoted']}")
        d_mrr = results["meta_ranker"]["mrr25"] - results["v66_linear"]["mrr25"]
        print(f"  >>> DELTA (meta_ranker - v66_linear): {d_mrr:+.5f} MRR@25 <<<")


if __name__ == "__main__":
    main()
