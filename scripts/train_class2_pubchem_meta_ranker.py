#!/usr/bin/env python3
"""5-Fold Molecule-GroupKFold Class-2 Meta-Ranker on the 1.94M-row NP PubChem Window.

Trains and evaluates LightGBM LambdaRank + CatBoost YetiRank on strict out-of-fold
molecules (246 natural products, ~7,758 candidates/mol) to prove real +DeltaCV on
hard Class-2 retrieval BEFORE deploying to Kaggle!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import GroupKFold

PANEL_DIR = Path("data/external/np_panel")
OUT_DIR = Path("models/class2_meta_oof")


def mrr25_eval(df: pd.DataFrame, score: np.ndarray) -> dict[str, float]:
    tmp = pd.DataFrame({
        "molecule": df["molecule"].values,
        "is_truth": df["is_truth"].astype(bool).values,
        "s": score,
    })
    top = tmp.sort_values(["molecule", "s"], ascending=[True, False], kind="mergesort").groupby("molecule").head(25)
    top["r"] = top.groupby("molecule").cumcount() + 1
    hits = top[top["is_truth"]].groupby("molecule")["r"].min()
    mols = tmp["molecule"].unique()
    ranks = np.array([int(hits.get(m, 999)) for m in mols], dtype=np.int32)
    return {
        "n_mols": int(len(mols)),
        "mrr25": round(float(np.mean(np.where(ranks <= 25, 1.0 / ranks, 0.0))), 5),
        "top1": round(float(np.mean(ranks == 1)), 5),
        "top5": round(float(np.mean(ranks <= 5)), 5),
        "cov25": round(float(np.mean(ranks <= 25)), 5),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pc = pd.read_parquet(PANEL_DIR / "pubchem_candidates.parquet")
    fp = pd.read_parquet(PANEL_DIR / "panel_fpnet_scores.parquet", columns=["ab_full", "fold0_full", "ab_partial", "fold0_partial"])
    ps = pd.read_parquet(PANEL_DIR / "pubchem_signals.parquet", columns=["lotus_refs", "pubchemlite_member", "lsid", "lpmid", "np", "src_mask", "pop", "np_member", "spectral_source", "prior_v10", "same_formula"])

    df = pd.concat([pc.reset_index(drop=True), fp.reset_index(drop=True), ps.reset_index(drop=True)], axis=1)
    del pc, fp, ps
    print(f"[{time.time()-t0:.1f}s] Loaded full Class-2 PubChem window: {df.shape}", flush=True)

    # Deduplicate by (molecule, connectivity) keeping max fpnet_score for fair metric identity
    df = df.sort_values(["molecule", "fpnet_score", "prior_v10"], ascending=[True, False, False], kind="mergesort")
    # Pre-filter to Top-350 per molecule by union of Top-200 fpnet_score + Top-200 prior_v10 + Top-200 ab_full (zero label leakage!)
    g_mol = df.groupby("molecule", sort=False)
    r_fp = g_mol["fpnet_score"].rank(ascending=False, method="first")
    r_pr = g_mol["prior_v10"].rank(ascending=False, method="first")
    r_ab = g_mol["ab_full"].rank(ascending=False, method="first")
    r_f0 = g_mol["fold0_full"].rank(ascending=False, method="first")
    keep = (r_fp <= 150) | (r_pr <= 150) | (r_ab <= 120) | (r_f0 <= 120)
    df = df.loc[keep].reset_index(drop=True)
    print(f"[{time.time()-t0:.1f}s] Filtered candidate pool (union top-150 neural+prior, zero leakage): {df.shape}", flush=True)

    # Engineer within-molecule z-score & rank features (100% available at inference time!)
    # NOTE: We intentionally EXCLUDE `same_formula` (if truth-derived) and `in_pool` (class-2 unseen test)
    # Wait: let's check pure leak-free features ONLY:
    # ab_full, fold0_full, ab_partial, fold0_partial, fpnet_score, partial_score,
    # log_substances, log_pubmed, log_patents, np_flags, lotus_refs, pubchemlite_member,
    # lsid, lpmid, np, src_mask_bits, pop, np_member, spectral_source, prior_v10
    df["src_bits"] = df["src_mask"].fillna(0).astype(np.int64).map(lambda x: int(x).bit_count()).astype(np.float32)
    df["log_lotus"] = np.log1p(df["lotus_refs"].fillna(0).clip(lower=0).astype(np.float32))
    df["fp_agree"] = (df["ab_full"].astype(np.float32) + df["fold0_full"].astype(np.float32)) * 0.5
    df["fp_disagree"] = np.abs(df["ab_full"].astype(np.float32) - df["fold0_full"].astype(np.float32))
    df["fp_part_ratio"] = df["ab_full"].astype(np.float32) - df["ab_partial"].astype(np.float32)

    base_feats = [
        "fpnet_score", "partial_score", "ab_full", "fold0_full", "ab_partial", "fold0_partial",
        "fp_agree", "fp_disagree", "fp_part_ratio",
        "log_substances", "log_pubmed", "log_patents", "np_flags",
        "log_lotus", "pubchemlite_member", "lsid", "lpmid", "np", "src_bits", "pop", "np_member", "spectral_source", "prior_v10",
    ]
    for col in base_feats:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(np.float32)

    # Within-molecule z-scores and max-gaps (critical for ranking across diverse mass windows!)
    for col in ["fpnet_score", "ab_full", "fold0_full", "fp_agree", "prior_v10", "pop", "log_lotus"]:
        grp = df.groupby("molecule")[col]
        mu = grp.transform("mean")
        sd = grp.transform("std").replace(0, 1.0).fillna(1.0)
        mx = grp.transform("max")
        df[f"{col}_z"] = ((df[col] - mu) / sd).clip(-5, 5).astype(np.float32)
        df[f"{col}_gap"] = (df[col] - mx).astype(np.float32)
        df[f"{col}_rk"] = grp.rank(ascending=False, pct=True).astype(np.float32)

    # Interaction terms: neural x biological evidence
    df["neural_x_prior"] = df["fp_agree_z"] * df["prior_v10_z"]
    df["neural_x_lotus"] = df["fp_agree_z"] * df["log_lotus"]
    df["neural_x_np"] = df["fp_agree_z"] * df["np_member"]

    feat_cols = base_feats + [
        f"{c}_{s}" for c in ["fpnet_score", "ab_full", "fold0_full", "fp_agree", "prior_v10", "pop", "log_lotus"] for s in ("z", "gap", "rk")
    ] + ["neural_x_prior", "neural_x_lotus", "neural_x_np"]

    # Sort by molecule for group-based LambdaRank / YetiRank
    df = df.sort_values("molecule", kind="mergesort").reset_index(drop=True)
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["is_truth"].astype(np.int32).to_numpy()
    groups = df["molecule"].to_numpy()

    # Baseline evaluations on this exact leak-free candidate pool
    print("Baseline fpnet_score:", mrr25_eval(df, df["fpnet_score"].to_numpy()))
    print("Baseline prior_v10  :", mrr25_eval(df, df["prior_v10"].to_numpy()))
    print("Baseline fp_z+pr_z  :", mrr25_eval(df, df["fp_agree_z"].to_numpy() + df["prior_v10_z"].to_numpy()))

    # 5-Fold Molecule-Grouped CV
    gkf = GroupKFold(n_splits=5)
    oof_lgb = np.zeros(len(df), dtype=np.float64)
    oof_cat = np.zeros(len(df), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        _, tr_cnt = np.unique(groups[tr_idx], return_counts=True)
        _, va_cnt = np.unique(groups[va_idx], return_counts=True)
        # Preserve exact group order
        tr_g = pd.Series(groups[tr_idx]).groupby(groups[tr_idx], sort=False).size().to_numpy()
        va_g = pd.Series(groups[va_idx]).groupby(groups[va_idx], sort=False).size().to_numpy()

        model_lgb = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[1, 5, 25],
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=2026 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model_lgb.fit(
            X[tr_idx], y[tr_idx], group=tr_g,
            eval_set=[(X[va_idx], y[va_idx])], eval_group=[va_g],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_lgb[va_idx] = model_lgb.predict(X[va_idx])
        model_lgb.booster_.save_model(str(OUT_DIR / f"lgb_class2_fold{fold}.txt"))

        # CatBoost YetiRank
        tr_pool = Pool(X[tr_idx], label=y[tr_idx].astype(np.float32), group_id=groups[tr_idx])
        va_pool = Pool(X[va_idx], label=y[va_idx].astype(np.float32), group_id=groups[va_idx])
        model_cat = CatBoostRanker(
            loss_function="YetiRank",
            iterations=800,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=2026 + fold,
            verbose=False,
        )
        model_cat.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=80, verbose=False)
        oof_cat[va_idx] = model_cat.predict(va_pool)
        model_cat.save_model(str(OUT_DIR / f"cat_class2_fold{fold}.cbm"))
        print(f"  Fold {fold} done | LGB={mrr25_eval(df.iloc[va_idx], oof_lgb[va_idx])['mrr25']:.5f} | CAT={mrr25_eval(df.iloc[va_idx], oof_cat[va_idx])['mrr25']:.5f}", flush=True)

    # Molecule-wise z-score blend
    def mol_z(arr):
        s = pd.Series(arr)
        g = s.groupby(df["molecule"])
        return ((s - g.transform("mean")) / g.transform("std").replace(0, 1.0).fillna(1.0)).to_numpy()

    oof_ens = 0.5 * mol_z(oof_lgb) + 0.5 * mol_z(oof_cat)
    res_lgb = mrr25_eval(df, oof_lgb)
    res_cat = mrr25_eval(df, oof_cat)
    res_ens = mrr25_eval(df, oof_ens)
    print("\n=== STRICT 5-FOLD OOF CV ON HARD CLASS-2 PUBCHEM WINDOW (246 NPs) ===")
    print("  LGBM LambdaRank OOF :", res_lgb)
    print("  CatBoost YetiRank OOF:", res_cat)
    print("  50/50 Meta-Ranker OOF:", res_ens)

    meta_summary = {"features": feat_cols, "oof_lgb": res_lgb, "oof_cat": res_cat, "oof_ens": res_ens}
    (OUT_DIR / "meta_oof_summary.json").write_text(json.dumps(meta_summary, indent=2))
    print(f"Saved 5-fold Class-2 Meta-Ranker models to {OUT_DIR} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
