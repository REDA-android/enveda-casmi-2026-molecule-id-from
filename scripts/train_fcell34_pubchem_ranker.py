#!/usr/bin/env python3
"""Train 100% Zero-Leakage, Zero-Shift 5-Fold PubChem Meta-Ranker for V66AG fcell_34.

Uses ONLY the exact 7 raw signals already available in `probe_core2.py` (`fcell_34`)
on hidden `test.parquet`:
  - `fpnet_score` (`fz`), `partial_score` (`sc1`)
  - `lsid` (`window_priors['ls']`), `lpmid` (`window_priors['lp']`)
  - `np` (`window_priors['np']`), `lotus_refs` (`window_priors['lotus']`)
  - `pop` (`lsid + lpmid`)

Explicitly EXCLUDES `spectral_source`, `src_mask`, `in_pool`, `same_formula`, and
`prior_v10` so there is ZERO train/test leakage onto unseen Class-2 test molecules.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import GroupKFold

PANEL_DIR = Path("data/external/np_panel")
OUT_DIR = Path("models/fcell34_pubchem_ranker")


def build_fcell34_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Deterministic feature builder shared 1:1 with Kaggle fcell_34 inference."""
    out = pd.DataFrame(index=df.index)
    fz = pd.to_numeric(df["fpnet_score"], errors="coerce").fillna(-1e4).astype(np.float32)
    sc1 = pd.to_numeric(df["partial_score"], errors="coerce").fillna(-1e4).astype(np.float32)
    ls = pd.to_numeric(df["lsid"], errors="coerce").fillna(0.0).astype(np.float32)
    lp = pd.to_numeric(df["lpmid"], errors="coerce").fillna(0.0).astype(np.float32)
    np_f = pd.to_numeric(df["np"], errors="coerce").fillna(0.0).astype(np.float32)
    lot = np.log1p(pd.to_numeric(df["lotus_refs"], errors="coerce").fillna(0.0).clip(lower=0.0).astype(np.float32))
    pop = (ls + lp).astype(np.float32)

    out["fpnet_score"] = fz
    out["partial_score"] = sc1
    out["fp_part_diff"] = (fz - sc1).astype(np.float32)
    out["lsid"] = ls
    out["lpmid"] = lp
    out["np_flag"] = (np_f > 0).astype(np.float32)
    out["np_cnt"] = np_f
    out["log_lotus"] = lot
    out["pop"] = pop
    out["v66_prior"] = (pop + 1.0 * (np_f > 0).astype(np.float32) + 0.5 * lot).astype(np.float32)

    mol = df["molecule"]
    z_cols = ["fpnet_score", "partial_score", "pop", "lsid", "lpmid", "log_lotus", "v66_prior"]
    for c in z_cols:
        grp = out[c].groupby(mol)
        mu = grp.transform("mean")
        sd = grp.transform("std").replace(0.0, 1.0).fillna(1.0)
        mx = grp.transform("max")
        out[f"{c}_z"] = ((out[c] - mu) / sd).clip(-5.0, 5.0).astype(np.float32)
        out[f"{c}_gap"] = (out[c] - mx).astype(np.float32)
        out[f"{c}_rk"] = grp.rank(ascending=False, pct=True).astype(np.float32)

    out["v66_lin"] = (out["fpnet_score_z"] + 0.15 * out["v66_prior"]).astype(np.float32)
    out["fp_x_pop"] = (out["fpnet_score_z"] * out["pop_z"]).astype(np.float32)
    out["fp_x_lotus"] = (out["fpnet_score_z"] * out["log_lotus"]).astype(np.float32)
    out["fp_x_np"] = (out["fpnet_score_z"] * out["np_flag"]).astype(np.float32)
    out["pop_x_lotus"] = (out["pop_z"] * out["log_lotus"]).astype(np.float32)

    feat_cols = list(out.columns)
    return out, feat_cols


def mrr25_eval(mols: np.ndarray, truth: np.ndarray, score: np.ndarray) -> dict[str, float]:
    tmp = pd.DataFrame({"m": mols, "y": truth.astype(bool), "s": score})
    top = tmp.sort_values(["m", "s"], ascending=[True, False], kind="mergesort").groupby("m").head(25)
    top["r"] = top.groupby("m").cumcount() + 1
    hits = top[top["y"]].groupby("m")["r"].min()
    uniq = tmp["m"].unique()
    rk = np.array([int(hits.get(m, 999)) for m in uniq], dtype=np.int32)
    return {
        "n_mols": int(len(uniq)),
        "mrr25": round(float(np.mean(np.where(rk <= 25, 1.0 / rk, 0.0))), 5),
        "top1": round(float(np.mean(rk == 1)), 5),
        "top5": round(float(np.mean(rk <= 5)), 5),
        "cov25": round(float(np.mean(rk <= 25)), 5),
    }


def mol_zscore(mols: pd.Series, arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr, index=mols.index)
    g = s.groupby(mols)
    return ((s - g.transform("mean")) / g.transform("std").replace(0.0, 1.0).fillna(1.0)).to_numpy(dtype=np.float64)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pc = pd.read_parquet(PANEL_DIR / "pubchem_candidates.parquet", columns=["molecule", "fpnet_score", "partial_score", "is_truth"])
    ps = pd.read_parquet(PANEL_DIR / "pubchem_signals.parquet", columns=["lsid", "lpmid", "np", "lotus_refs"])
    df = pd.concat([pc.reset_index(drop=True), ps.reset_index(drop=True)], axis=1)
    df["raw_pop"] = df["lsid"].fillna(0.0) + df["lpmid"].fillna(0.0)

    # Exact inference-time candidate union: Top-150 fpnet_score UNION Top-150 raw_pop
    g = df.groupby("molecule", sort=False)
    keep = (g["fpnet_score"].rank(ascending=False, method="first") <= 150) | (g["raw_pop"].rank(ascending=False, method="first") <= 150)
    df = df.loc[keep].sort_values("molecule", kind="mergesort").reset_index(drop=True)
    print(f"[{time.time()-t0:.1f}s] Zero-shift union candidate pool: {df.shape} across {df['molecule'].nunique()} NPs", flush=True)

    X_df, feat_cols = build_fcell34_features(df)
    X = X_df.to_numpy(dtype=np.float32)
    y = df["is_truth"].astype(np.int32).to_numpy()
    mols = df["molecule"].to_numpy()
    mol_s = df["molecule"]

    v66_lin = X_df["v66_lin"].to_numpy(dtype=np.float64)
    v66_25 = (X_df["fpnet_score_z"] + 0.25 * X_df["v66_prior"]).to_numpy(dtype=np.float64)
    print("Baseline V66AG (lam=0.15):", mrr25_eval(mols, y, v66_lin))
    print("Baseline V66AG (lam=0.25):", mrr25_eval(mols, y, v66_25))

    oof_lgb = np.zeros(len(df), dtype=np.float64)
    oof_cat = np.zeros(len(df), dtype=np.float64)
    oof_xgb = np.zeros(len(df), dtype=np.float64)

    gkf = GroupKFold(n_splits=5)
    for fold, (tr, va) in enumerate(gkf.split(X, y, mols)):
        tr_g = pd.Series(mols[tr]).groupby(mols[tr], sort=False).size().to_numpy()
        va_g = pd.Series(mols[va]).groupby(mols[va], sort=False).size().to_numpy()

        # 1. LightGBM LambdaRank
        m_lgb = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[1, 5, 25],
            n_estimators=700,
            learning_rate=0.025,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=2026 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        m_lgb.fit(
            X[tr], y[tr], group=tr_g,
            eval_set=[(X[va], y[va])], eval_group=[va_g],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_lgb[va] = m_lgb.predict(X[va])
        m_lgb.booster_.save_model(str(OUT_DIR / f"lgb_fold{fold}.txt"))

        # 2. CatBoost YetiRank
        tr_pool = Pool(X[tr], label=y[tr].astype(np.float32), group_id=mols[tr])
        va_pool = Pool(X[va], label=y[va].astype(np.float32), group_id=mols[va])
        m_cat = CatBoostRanker(
            loss_function="YetiRank",
            iterations=900,
            learning_rate=0.035,
            depth=5,
            l2_leaf_reg=6.0,
            random_seed=2026 + fold,
            verbose=False,
        )
        m_cat.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=80, verbose=False)
        oof_cat[va] = m_cat.predict(va_pool)
        m_cat.save_model(str(OUT_DIR / f"cat_fold{fold}.cbm"))

        # 3. XGBoost rank:ndcg
        dtr = xgb.DMatrix(X[tr], label=y[tr])
        dtr.set_group(tr_g)
        dva = xgb.DMatrix(X[va], label=y[va])
        dva.set_group(va_g)
        m_xgb = xgb.train(
            params={
                "objective": "rank:ndcg",
                "eval_metric": "ndcg@25",
                "eta": 0.03,
                "max_depth": 4,
                "min_child_weight": 20,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
                "seed": 2026 + fold,
                "tree_method": "hist",
            },
            dtrain=dtr,
            num_boost_round=700,
            evals=[(dva, "val")],
            early_stopping_rounds=60,
            verbose_eval=False,
        )
        oof_xgb[va] = m_xgb.predict(dva)
        m_xgb.save_model(str(OUT_DIR / f"xgb_fold{fold}.json"))

        print(
            f"  Fold {fold} | LGB={mrr25_eval(mols[va], y[va], oof_lgb[va])['mrr25']:.5f} "
            f"| CAT={mrr25_eval(mols[va], y[va], oof_cat[va])['mrr25']:.5f} "
            f"| XGB={mrr25_eval(mols[va], y[va], oof_xgb[va])['mrr25']:.5f}",
            flush=True,
        )

    z_lgb = mol_zscore(mol_s, oof_lgb)
    z_cat = mol_zscore(mol_s, oof_cat)
    z_xgb = mol_zscore(mol_s, oof_xgb)
    z_v66 = mol_zscore(mol_s, v66_lin)

    ens_3 = 0.45 * z_lgb + 0.30 * z_xgb + 0.25 * z_cat
    ens_safe = 0.80 * ens_3 + 0.20 * z_v66

    res = {
        "n_features": len(feat_cols),
        "features": feat_cols,
        "baseline_v66_lam015": mrr25_eval(mols, y, v66_lin),
        "baseline_v66_lam025": mrr25_eval(mols, y, v66_25),
        "oof_lgb": mrr25_eval(mols, y, oof_lgb),
        "oof_cat": mrr25_eval(mols, y, oof_cat),
        "oof_xgb": mrr25_eval(mols, y, oof_xgb),
        "oof_3model_ens": mrr25_eval(mols, y, ens_3),
        "oof_safe_blend_80_20": mrr25_eval(mols, y, ens_safe),
        "weights": {"lgb": 0.45, "xgb": 0.30, "cat": 0.25, "v66_anchor": 0.20},
    }
    print("\n=== STRICT 5-FOLD OOF ZERO-LEAKAGE fcell_34 RESULTS ===")
    for k, v in res.items():
        if isinstance(v, dict) and "mrr25" in v:
            print(f"  {k:24s}: {v}")
    (OUT_DIR / "summary.json").write_text(json.dumps(res, indent=2))
    print(f"Saved 15 models (5x LGB + 5x CAT + 5x XGB) to {OUT_DIR} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
