"""
Phase 2b: 5-Fold GroupKFold XGBoost Ranker (rank:ndcg)
+ 4-Model Optuna RRF & Z-Score Ensemble (CatBoost + LightGBM + XGBoost + MLP)
+ Export Kaggle dataset bundle to models/kaggle_bundle/.
"""

from pathlib import Path
import json
import shutil
import numpy as np
import optuna
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from train_phase1_gbdt import compute_group_mrr, make_group_sizes
from train_phase2_ensemble import query_zscore, query_rrf


optuna.logging.set_verbosity(optuna.logging.WARNING)


def main() -> None:
    p1_dir = Path("models/phase1")
    p2_dir = Path("models/phase2")
    out_dir = Path("models/phase2b")
    bundle_dir = Path("models/kaggle_bundle")
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    d_raw = np.load("data/external/ranker_features/rank_train.npz")
    X = np.nan_to_num(d_raw["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Y = d_raw["Y"].astype(np.int32)
    M = d_raw["M"].astype(np.int32)
    G = d_raw["G"].astype(np.int64)
    QID = G * 2 + M
    sort_idx = np.argsort(QID, kind="mergesort")
    X, Y, M, G, QID = X[sort_idx], Y[sort_idx], M[sort_idx], G[sort_idx], QID[sort_idx]

    p1 = np.load(p1_dir / "oof_phase1.npz")
    p2 = np.load(p2_dir / "oof_phase2.npz")
    oof_lgb = p1["oof_lgb"]
    oof_cat = p1["oof_cat"]
    oof_mlp = p2["oof_mlp"]

    oof_xgb = np.zeros(len(Y), dtype=np.float64)
    gkf = GroupKFold(n_splits=5)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, Y, groups=G)):
        X_tr, Y_tr, Q_tr = X[tr_idx], Y[tr_idx], QID[tr_idx]
        X_va, Y_va, Q_va = X[va_idx], Y[va_idx], QID[va_idx]

        tr_groups = make_group_sizes(Q_tr)
        va_groups = make_group_sizes(Q_va)

        xgb_path = out_dir / f"xgb_fold{fold}.json"
        model = xgb.XGBRanker(
            objective="rank:ndcg",
            eval_metric="ndcg@25",
            n_estimators=800,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            tree_method="hist",
            early_stopping_rounds=50,
            random_state=42 + fold,
            n_jobs=-1,
        )
        model.fit(
            X_tr, Y_tr,
            group=tr_groups,
            eval_set=[(X_va, Y_va)],
            eval_group=[va_groups],
            verbose=False,
        )
        oof_xgb[va_idx] = model.predict(X_va)
        model.save_model(str(xgb_path))

        f_mrr = compute_group_mrr(Y_va, oof_xgb[va_idx], Q_va)
        print(f"Fold {fold} | XGBRanker MRR@25: {f_mrr:.5f}")

    # Precompute query-standardized scores
    z_lgb = query_zscore(oof_lgb, QID)
    z_cat = query_zscore(oof_cat, QID)
    z_xgb = query_zscore(oof_xgb, QID)
    z_mlp = query_zscore(oof_mlp, QID)

    # 150-trial Optuna optimization on 4-model ensemble
    def objective(trial: optuna.Trial) -> float:
        w_lgb = trial.suggest_float("w_lgb", 0.0, 2.0)
        w_cat = trial.suggest_float("w_cat", 0.0, 2.0)
        w_xgb = trial.suggest_float("w_xgb", 0.0, 2.0)
        w_mlp = trial.suggest_float("w_mlp", 0.0, 2.0)
        w_rrf = trial.suggest_float("w_rrf", 0.0, 2.5)
        k_rrf = trial.suggest_float("k_rrf", 1.5, 30.0)

        r_lgb = query_rrf(oof_lgb, QID, k_rrf)
        r_cat = query_rrf(oof_cat, QID, k_rrf)
        r_xgb = query_rrf(oof_xgb, QID, k_rrf)
        r_mlp = query_rrf(oof_mlp, QID, k_rrf)

        z_blend = w_lgb * z_lgb + w_cat * z_cat + w_xgb * z_xgb + w_mlp * z_mlp
        r_blend = w_lgb * r_lgb + w_cat * r_cat + w_xgb * r_xgb + w_mlp * r_mlp
        total = z_blend + w_rrf * r_blend

        m_all = compute_group_mrr(Y, total, QID)
        m_c2 = compute_group_mrr(Y[M == 1], total[M == 1], QID[M == 1])
        return 0.5 * m_all + 0.5 * m_c2

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=150)
    bp = study.best_params

    r_lgb = query_rrf(oof_lgb, QID, bp["k_rrf"])
    r_cat = query_rrf(oof_cat, QID, bp["k_rrf"])
    r_xgb = query_rrf(oof_xgb, QID, bp["k_rrf"])
    r_mlp = query_rrf(oof_mlp, QID, bp["k_rrf"])
    oof_ens4 = (
        bp["w_lgb"] * z_lgb + bp["w_cat"] * z_cat + bp["w_xgb"] * z_xgb + bp["w_mlp"] * z_mlp
        + bp["w_rrf"] * (bp["w_lgb"] * r_lgb + bp["w_cat"] * r_cat + bp["w_xgb"] * r_xgb + bp["w_mlp"] * r_mlp)
    )

    def report(name: str, preds: np.ndarray) -> dict:
        m_all = compute_group_mrr(Y, preds, QID)
        m_c1 = compute_group_mrr(Y[M == 0], preds[M == 0], QID[M == 0])
        m_c2 = compute_group_mrr(Y[M == 1], preds[M == 1], QID[M == 1])
        print(f"[{name:18s}] Overall MRR@25: {m_all:.5f} | Class-1 (M=0): {m_c1:.5f} | Class-2 (M=1): {m_c2:.5f}")
        return {"overall": m_all, "class1": m_c1, "class2": m_c2}

    metrics = {
        "lgb": report("LightGBM", oof_lgb),
        "catboost": report("CatBoost", oof_cat),
        "xgboost": report("XGBoost", oof_xgb),
        "mlp": report("MLP", oof_mlp),
        "optuna_4model_ens": report("Optuna 4-Model Ens", oof_ens4),
        "best_params": bp,
    }

    np.savez_compressed(out_dir / "oof_phase2b.npz", oof_xgb=oof_xgb, oof_ens4=oof_ens4)
    (out_dir / "metrics_phase2b.json").write_text(json.dumps(metrics, indent=2))

    # Package clean Kaggle bundle (all fold models + optuna weights)
    for src in list(p1_dir.glob("lgb_fold*.txt")) + list(p1_dir.glob("cat_fold*.cbm")) + list(p2_dir.glob("mlp_fold*.joblib")) + list(out_dir.glob("xgb_fold*.json")):
        shutil.copy2(src, bundle_dir / src.name)
    (bundle_dir / "optuna_weights.json").write_text(json.dumps(metrics, indent=2))
    print(f"Packaged {len(list(bundle_dir.iterdir()))} files into {bundle_dir}")


if __name__ == "__main__":
    main()
