#!/usr/bin/env python3
"""Save the Shift-Proof Zero-Popularity Spectral Bayesian Arbiter + Set-Transformer Bundle.

Packages:
  - 5-fold Listwise Set-Transformer checkpoints (`set_transformer_fold0..4.pt`, 0.85746 OOF MRR@25)
  - 5-fold Zero-Popularity Spectral Arbiter LightGBM + Logistic Regression (`spec_arbiter_fold0..4.txt`, `spec_arbiter_lr.json`)
  - Exact feature schemas & calibrated thresholds (`bundle_meta.json`)

into `models/apex_v3_bundle/` ready for Kaggle dataset upload (`redaelkrouchni2/casmi26-apex-v3-settransformer-arbiter`).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from train_fcell43_bayesian_arbiter import (
    LIB_TAU, POP_TAU, REL_TH, S_TAU, SLOTS_AGG, SLOTS_GENTLE,
    merge_lists, mrr_of_list, promote_lists,
)

PANEL_DIR = Path("data/external/np_panel")
STF_DIR = Path("models/apex_fcell34_v2")
OUT_DIR = Path("models/apex_v3_bundle")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in range(5):
        shutil.copy2(STF_DIR / f"set_transformer_fold{f}.pt", OUT_DIR / f"set_transformer_fold{f}.pt")

    mc = pd.read_parquet(PANEL_DIR / "main_candidates.parquet")
    pc_raw = pd.read_parquet(PANEL_DIR / "pubchem_candidates.parquet",
                             columns=["molecule", "fpnet_score", "is_truth", "in_pool"])
    oof = pd.read_parquet(STF_DIR / "oof_predictions.parquet")

    pool_fz_all = pc_raw[pc_raw["in_pool"]].groupby("molecule")["fpnet_score"].max().to_dict()
    pool_fz_rem = pc_raw[pc_raw["in_pool"] & (~pc_raw["is_truth"])].groupby("molecule")["fpnet_score"].max().to_dict()

    s_v66 = oof["v66_lin"]
    mu_v = s_v66.groupby(oof["molecule"]).transform("mean")
    sd_v = s_v66.groupby(oof["molecule"]).transform("std").replace(0.0, 1.0).fillna(1.0)
    stf_z = oof.groupby("molecule")["oof_stf"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
    oof["stf_S"] = (mu_v + stf_z * sd_v).astype(np.float64)
    oof["stf_prob"] = oof.groupby("molecule")["oof_stf"].transform(
        lambda x: np.exp(x - x.max()) / np.exp(x - x.max()).sum()
    )

    truth_map = {}
    for _, r in mc[mc["is_truth"]].drop_duplicates("molecule").iterrows():
        truth_map[str(r["molecule"])] = str(r["candidate_key"])
    for _, r in oof[oof["is_truth"]].drop_duplicates("molecule").iterrows():
        truth_map.setdefault(str(r["molecule"]), str(r["scorer_key"]))

    pc_by_mol = {str(m): grp for m, grp in oof.groupby("molecule", sort=False)}
    scenarios = ["reference_in_other_libraries", "structure_in_pool_no_reference", "structure_removed_from_pool"]

    recs = []
    for sc in scenarios:
        sub_mc = mc[mc["scenario"] == sc].sort_values(["molecule", "rank"])
        for m, grp in sub_mc.groupby("molecule", sort=False):
            m = str(m)
            if m not in truth_map:
                continue
            tk = truth_map[m]
            bkeys = grp["candidate_key"].astype(str).tolist()
            bscs = grp["ranker_score"].to_numpy(dtype=np.float64)
            bforms = grp["formula"].astype(str).tolist()
            lib_max = float(grp["lib_max"].iloc[0])
            main_s1 = float(bscs[0]) if len(bscs) >= 1 else -10.0
            main_s2 = float(bscs[1]) if len(bscs) >= 2 else main_s1 - 5.0
            main_s5 = float(bscs[min(4, len(bscs) - 1)]) if len(bscs) >= 1 else -10.0

            if lib_max >= LIB_TAU or m not in pc_by_mol:
                mb = mrr_of_list(bkeys, tk)
                recs.append(dict(scenario=sc, molecule=m, elig=False, mrr_v66=mb, m0=mb, m1=mb, m2=mb))
                continue
            gpc = pc_by_mol[m]
            if sc == "structure_removed_from_pool":
                non_pool = gpc[(~gpc["in_pool"]) | (gpc["is_truth"])]
                best_pool = float(pool_fz_rem.get(m, np.nan))
            else:
                non_pool = gpc[~gpc["in_pool"]]
                best_pool = float(pool_fz_all.get(m, np.nan))
            if non_pool.empty:
                mb = mrr_of_list(bkeys, tk)
                recs.append(dict(scenario=sc, molecule=m, elig=False, mrr_v66=mb, m0=mb, m1=mb, m2=mb))
                continue

            rk_v66 = non_pool.sort_values("v66_lin", ascending=False, kind="mergesort").drop_duplicates("scorer_key").head(25)
            v66_keys = rk_v66["scorer_key"].astype(str).tolist()
            fz_top = float(non_pool["fpnet_score"].max())
            rel = (fz_top - best_pool) if np.isfinite(best_pool) else 1000.0
            v66_crel = (float(rk_v66["fpnet_score"].iloc[0]) - best_pool) if np.isfinite(best_pool) else 1000.0
            v66_slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE
            v66_prom = (float(rk_v66["v66_lin"].iloc[0]) > S_TAU and float(rk_v66["v66_prior"].iloc[0]) >= POP_TAU) or (v66_crel > 150.0)
            lst_v66 = promote_lists(bkeys, v66_keys, v66_slots) if v66_prom else merge_lists(bkeys, v66_keys, v66_slots)

            rk_stf = non_pool.sort_values("oof_stf", ascending=False, kind="mergesort").drop_duplicates("scorer_key").head(25)
            stf_keys = rk_stf["scorer_key"].astype(str).tolist()
            stf_crel = (float(rk_stf["fpnet_score"].iloc[0]) - best_pool) if np.isfinite(best_pool) else 1000.0
            stf_S1 = float(rk_stf["stf_S"].iloc[0])
            stf_p1 = float(rk_stf["stf_prob"].iloc[0])
            stf_p2 = float(rk_stf["stf_prob"].iloc[1]) if len(rk_stf) >= 2 else 0.0

            m0 = mrr_of_list(merge_lists(bkeys, stf_keys, SLOTS_GENTLE), tk)
            m1 = mrr_of_list(merge_lists(bkeys, stf_keys, SLOTS_AGG), tk)
            m2 = mrr_of_list(promote_lists(bkeys, stf_keys, SLOTS_AGG), tk)

            recs.append(dict(
                scenario=sc, molecule=m, elig=True,
                mrr_v66=mrr_of_list(lst_v66, tk), m0=m0, m1=m1, m2=m2,
                y_prom=int(m2 > m1 + 1e-6),
                lib_max=lib_max, main_s1=main_s1, main_m12=main_s1 - main_s2, main_m15=main_s1 - main_s5,
                rel=float(np.clip(rel, -2000, 2000)), crel=float(np.clip(stf_crel, -2000, 2000)),
                stf_p1=stf_p1, stf_pmargin=stf_p1 - stf_p2, stf_S1=stf_S1,
                pc_form_post=float(rk_stf["form_post"].iloc[0]),
                same_f=1.0 if (bforms and str(rk_stf["formula"].iloc[0]) == bforms[0]) else 0.0,
            ))

    rdf = pd.DataFrame(recs)
    elig = rdf[rdf["elig"]].reset_index(drop=True)
    fcols = ["lib_max", "main_s1", "main_m12", "main_m15", "rel", "crel", "stf_p1", "stf_pmargin", "stf_S1", "pc_form_post", "same_f"]
    X = elig[fcols].to_numpy(np.float32)
    y = elig["y_prom"].to_numpy(np.int32)
    mols = elig["molecule"].to_numpy()

    lr_models = []
    oof_p = np.zeros(len(elig))
    for fold, (tr, va) in enumerate(GroupKFold(5).split(X, y, mols)):
        clf = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.03, num_leaves=7, min_child_samples=25,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
            random_state=42 + fold, verbose=-1,
        )
        clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(40, verbose=False)])
        clf.booster_.save_model(str(OUT_DIR / f"spec_arbiter_fold{fold}.txt"))

        sc = StandardScaler()
        Xtr_s = sc.fit_transform(X[tr])
        lr = LogisticRegression(C=0.5, max_iter=500).fit(Xtr_s, y[tr])
        oof_p[va] = 0.55 * clf.predict_proba(X[va])[:, 1] + 0.45 * lr.predict_proba(sc.transform(X[va]))[:, 1]
        lr_models.append({
            "mean": sc.mean_.tolist(),
            "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(),
            "intercept": float(lr.intercept_[0]),
        })

    pmap = dict(zip(zip(elig["scenario"], elig["molecule"]), oof_p))
    rdf["p"] = [pmap.get((s, m), 0.0) for s, m in zip(rdf["scenario"], rdf["molecule"])]
    rdf["mrr_spec_arb"] = np.where(rdf["p"] >= 0.45, rdf["m2"], np.where(rdf["p"] >= 0.20, rdf["m1"], rdf["m0"]))

    stf_sum = json.loads((STF_DIR / "summary.json").read_text())
    meta = {
        "stf_features": stf_sum["features"],
        "stf_oof": stf_sum["oof_set_transformer"],
        "arbiter_features": fcols,
        "tau_prom": 0.45,
        "tau_agg": 0.20,
        "w_lgb": 0.55,
        "w_lr": 0.45,
        "lr_models": lr_models,
        "oof_3regime": {
            s: {
                "v66ag": round(float(rdf[rdf["scenario"] == s]["mrr_v66"].mean()), 5),
                "spec_arbiter": round(float(rdf[rdf["scenario"] == s]["mrr_spec_arb"].mean()), 5),
            }
            for s in scenarios
        },
        "mean_3regime": {
            "v66ag": round(float(rdf["mrr_v66"].mean()), 5),
            "spec_arbiter": round(float(rdf["mrr_spec_arb"].mean()), 5),
            "delta": round(float(rdf["mrr_spec_arb"].mean() - rdf["mrr_v66"].mean()), 5),
        },
    }
    (OUT_DIR / "bundle_meta.json").write_text(json.dumps(meta, indent=2))
    print("Saved APEX v3 bundle to", OUT_DIR, "| mean_3regime:", meta["mean_3regime"])


if __name__ == "__main__":
    main()
