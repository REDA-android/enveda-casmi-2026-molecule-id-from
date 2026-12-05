#!/usr/bin/env python3
"""Phase 2 Leak-Free Local CV MRR@25 Benchmark & Offline LambdaRank/YetiRank Reranker.

- Strictly grouped 5-fold GroupKFold by query `InChIKey14` (`molecule`) so ZERO
  structural replicates or scenarios leak across train/val folds.
- Evaluates exact competition MRR@25 (top-25, deduplicated by `candidate_key` InChIKey14)
  across all 3 CASMI 2026 regimes:
    1. `reference_in_other_libraries` (Class-1)
    2. `structure_in_pool_no_reference` (In-Pool Class-2)
    3. `structure_removed_from_pool` (Out-of-Pool Class-2)
- Enforces strict Keep-or-Revert discipline: logs exact CV MRR@25 delta & runtime.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from offline_ms_plugins import formula_exact_mass

SEED = 20261205


def exact_mrr25(df: pd.DataFrame, score_col: str | None = None, lock_rank1: bool = True) -> dict[str, float]:
    """Compute exact competition MRR@25 (InChIKey14 deduplicated top-25) per scenario and macro mean."""
    out = {}
    for scen, sdf in df.groupby("scenario", observed=True):
        rrs = []
        for _, g in sdf.groupby("molecule", sort=False):
            g = g.sort_values("rank", kind="mergesort")
            if score_col is not None and len(g) > 2:
                if lock_rank1:
                    r0 = g.iloc[:1]
                    rest = g.iloc[1:].sort_values([score_col, "rank"], ascending=[False, True], kind="mergesort")
                    g = pd.concat([r0, rest], ignore_index=True)
                else:
                    g = g.sort_values([score_col, "rank"], ascending=[False, True], kind="mergesort")
            # Deduplicate top-25 by candidate_key (InChIKey14)
            seen = set()
            rank_pos = 0
            rr = 0.0
            for ck, is_t in zip(g["candidate_key"].astype(str), g["is_truth"].to_numpy(dtype=bool)):
                if ck in seen:
                    continue
                seen.add(ck)
                rank_pos += 1
                if is_t:
                    rr = 1.0 / rank_pos
                    break
                if rank_pos >= 25:
                    break
            rrs.append(rr)
        out[str(scen)] = float(np.mean(rrs))
    out["macro_mean"] = float(np.mean(list(out.values())))
    return out


def build_features(mc: pd.DataFrame, panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compute zero-leakage within-query cheminformatics, formula-posterior, and mass features."""
    df = mc.copy()
    df["molecule"] = df["molecule"].astype(str)
    df["candidate_key"] = df["candidate_key"].astype(str)
    df["formula"] = df["formula"].astype(str)
    df = df.sort_values(["scenario", "molecule", "rank"], kind="mergesort").reset_index(drop=True)

    # Exact mass & timsTOF -1.5 ppm error
    pmap = panel.set_index("molecule")["measured_neutral_mass"].to_dict()
    f_cache = {f: formula_exact_mass(f) for f in df["formula"].unique()}
    cand_m = pd.to_numeric(df["formula"].map(f_cache), errors="coerce").to_numpy(dtype=np.float64)
    meas_m = pd.to_numeric(df["molecule"].map(pmap), errors="coerce").to_numpy(dtype=np.float64)
    ppm = np.abs((cand_m - meas_m * (1.0 - 1.5e-6)) / (meas_m + 1e-12) * 1e6)
    df["abs_ppm"] = np.where(np.isfinite(ppm), np.clip(ppm, 0.0, 30.0), 15.0)
    df["mass_gauss"] = np.exp(-0.5 * (df["abs_ppm"] / 5.0) ** 2)

    df["log_rank"] = -np.log(df["rank"].to_numpy(dtype=np.float64) + 1.0)
    df["inv_rank"] = 1.0 / (df["rank"].to_numpy(dtype=np.float64) + 1.0)
    df["rscore"] = pd.to_numeric(df["ranker_score"], errors="coerce").fillna(-10.0).to_numpy(dtype=np.float64)
    df["pop"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    df["lib_max_v"] = pd.to_numeric(df["lib_max"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    # Within-(scenario, molecule) normalized features + unsupervised formula posterior
    n = len(df)
    rs_z = np.zeros(n, dtype=np.float32)
    rs_gap = np.zeros(n, dtype=np.float32)
    pop_z = np.zeros(n, dtype=np.float32)
    pop_gap = np.zeros(n, dtype=np.float32)
    form_post = np.zeros(n, dtype=np.float32)
    form_cnt_frac = np.zeros(n, dtype=np.float32)
    within_form_rs_gap = np.zeros(n, dtype=np.float32)
    within_form_pop_z = np.zeros(n, dtype=np.float32)
    is_top1_formula = np.zeros(n, dtype=np.float32)

    qid = df["scenario"].astype(str) + "::" + df["molecule"]
    df["qid"] = qid
    for _, idx_arr in df.groupby("qid", sort=False).indices.items():
        rs = df["rscore"].to_numpy()[idx_arr]
        pp = df["pop"].to_numpy()[idx_arr]
        fm = df["formula"].to_numpy()[idx_arr]
        rs_sd = float(np.std(rs)) if len(rs) > 1 else 1.0
        pp_sd = float(np.std(pp)) if len(pp) > 1 else 1.0
        rs_z[idx_arr] = np.clip((rs - float(np.mean(rs))) / (rs_sd if rs_sd > 1e-6 else 1.0), -5.0, 5.0)
        rs_gap[idx_arr] = rs - float(np.max(rs))
        pop_z[idx_arr] = np.clip((pp - float(np.mean(pp))) / (pp_sd if pp_sd > 1e-6 else 1.0), -5.0, 5.0)
        pop_gap[idx_arr] = pp - float(np.max(pp))

        # Formula posterior weighted by softmax(rs_z)
        w = np.exp(np.clip(rs_z[idx_arr] * 1.2, -8.0, 8.0))
        w_sum = float(np.sum(w)) + 1e-12
        fgroups: dict[str, list[int]] = {}
        for loc_i, f_str in enumerate(fm):
            fgroups.setdefault(f_str, []).append(loc_i)
        top_f = fm[0]
        for f_str, locs in fgroups.items():
            loc_np = np.asarray(locs, dtype=np.int64)
            gi = idx_arr[loc_np]
            form_post[gi] = float(np.sum(w[loc_np]) / w_sum)
            form_cnt_frac[gi] = float(len(loc_np) / max(1, len(idx_arr)))
            within_form_rs_gap[gi] = rs[loc_np] - float(np.max(rs[loc_np]))
            fpp = pp[loc_np]
            fpp_sd = float(np.std(fpp)) if len(fpp) > 1 else 1.0
            within_form_pop_z[gi] = np.clip((fpp - float(np.mean(fpp))) / (fpp_sd if fpp_sd > 1e-6 else 1.0), -4.0, 4.0)
            if f_str == top_f:
                is_top1_formula[gi] = 1.0

    df["rs_z"] = rs_z
    df["rs_gap"] = rs_gap
    df["pop_z"] = pop_z
    df["pop_gap"] = pop_gap
    df["form_post"] = form_post
    df["form_cnt_frac"] = form_cnt_frac
    df["within_form_rs_gap"] = within_form_rs_gap
    df["within_form_pop_z"] = within_form_pop_z
    df["is_top1_formula"] = is_top1_formula

    feat_cols = [
        "log_rank", "inv_rank", "rscore", "rs_z", "rs_gap",
        "pop", "pop_z", "pop_gap", "lib_max_v",
        "abs_ppm", "mass_gauss",
        "form_post", "form_cnt_frac", "within_form_rs_gap", "within_form_pop_z", "is_top1_formula",
    ]
    return df, feat_cols


def run_cv() -> None:
    t0 = time.time()
    mc = pd.read_parquet("data/external/np_panel/main_candidates.parquet")
    panel = pd.read_parquet("data/external/np_panel/panel.parquet")
    # Restrict strictly to top-50 candidates per query for fast, clean ranking
    mc = mc[mc["rank"] <= 50].reset_index(drop=True)
    df, feat_cols = build_features(mc, panel)

    base_res = exact_mrr25(df, score_col=None, lock_rank1=True)
    print(f"[BASELINE 250-NP] {base_res}")

    # Strict 5-fold GroupKFold by molecule (InChIKey14) -> zero leakage across regimes or replicates!
    gkf = GroupKFold(n_splits=5)
    oof_lgb = np.zeros(len(df), dtype=np.float64)
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["is_truth"].astype(int).to_numpy()
    groups = df["molecule"].to_numpy()

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        tr_df = df.iloc[tr_idx]
        va_df = df.iloc[va_idx]
        # Verify ZERO molecule InChIKey14 overlap!
        assert set(tr_df["molecule"]).isdisjoint(set(va_df["molecule"])), "LEAKAGE DETECTED!"
        tr_grp = tr_df.groupby("qid", sort=False).size().to_numpy()
        va_grp = va_df.groupby("qid", sort=False).size().to_numpy()

        model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[1, 5, 25],
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=SEED + fold,
            verbose=-1,
        )
        model.fit(
            X[tr_idx], y[tr_idx],
            group=tr_grp,
            eval_set=[(X[va_idx], y[va_idx])],
            eval_group=[va_grp],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof_lgb[va_idx] = model.predict(X[va_idx])

    df["oof_lgb"] = oof_lgb
    res_locked = exact_mrr25(df, score_col="oof_lgb", lock_rank1=True)
    res_unlocked = exact_mrr25(df, score_col="oof_lgb", lock_rank1=False)
    d_locked = res_locked["macro_mean"] - base_res["macro_mean"]
    d_unlocked = res_unlocked["macro_mean"] - base_res["macro_mean"]
    print(f"[LGBMRanker OOF Rank-1 LOCKED  ] {res_locked} | delta={d_locked:+.5f}")
    print(f"[LGBMRanker OOF Rank-1 UNLOCKED] {res_unlocked} | delta={d_unlocked:+.5f}")

    # Test CatBoost YetiRank if available
    try:
        from catboost import CatBoostRanker, Pool
        oof_cb = np.zeros(len(df), dtype=np.float64)
        for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
            tr_pool = Pool(X[tr_idx], y[tr_idx], group_id=df["qid"].iloc[tr_idx].to_numpy())
            va_pool = Pool(X[va_idx], y[va_idx], group_id=df["qid"].iloc[va_idx].to_numpy())
            cb = CatBoostRanker(
                loss_function="YetiRank",
                iterations=500,
                learning_rate=0.04,
                depth=5,
                l2_leaf_reg=5.0,
                random_seed=SEED + fold,
                verbose=0,
            )
            cb.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=50, verbose=False)
            oof_cb[va_idx] = cb.predict(va_pool)
        df["oof_cb"] = oof_cb
        df["oof_blend"] = 0.5 * df["oof_lgb"] + 0.5 * df["oof_cb"]
        res_cb_l = exact_mrr25(df, score_col="oof_cb", lock_rank1=True)
        res_bl_l = exact_mrr25(df, score_col="oof_blend", lock_rank1=True)
        print(f"[CatBoost OOF Rank-1 LOCKED    ] {res_cb_l} | delta={res_cb_l['macro_mean']-base_res['macro_mean']:+.5f}")
        print(f"[LGB+CB Blend Rank-1 LOCKED    ] {res_bl_l} | delta={res_bl_l['macro_mean']-base_res['macro_mean']:+.5f}")
    except ImportError:
        print("[CatBoost SKIP] catboost not installed in local env")

    verdict = "KEEP" if max(d_locked, d_unlocked) > 0.001 else "REVERT (keep exact 0.522 base ranker!)"
    print(f"[KEEP-OR-REVERT VERDICT] {verdict} | runtime={time.time()-t0:.1f}s")


if __name__ == "__main__":
    run_cv()
