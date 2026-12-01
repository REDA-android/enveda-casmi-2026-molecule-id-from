"""
Phase 2: 5-Fold GroupKFold MLP Ranker (with per-query feature normalization)
+ Optuna optimization of RRF & score-fusion weights combining LightGBM, CatBoost, and MLP.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import optuna
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler

from train_phase1_gbdt import compute_group_mrr


optuna.logging.set_verbosity(optuna.logging.WARNING)


def query_zscore(scores: np.ndarray, qids: np.ndarray) -> np.ndarray:
    """Standardize scores within each query group."""
    out = np.zeros_like(scores, dtype=np.float64)
    boundaries = np.flatnonzero(np.diff(qids) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(qids)]))
    for s, e in zip(starts, ends):
        v = scores[s:e]
        std = v.std()
        out[s:e] = (v - v.mean()) / (std if std > 1e-8 else 1.0)
    return out


def query_rrf(scores: np.ndarray, qids: np.ndarray, k_rrf: float = 10.0) -> np.ndarray:
    """Compute Reciprocal Rank score 1 / (k_rrf + rank) within each query group."""
    out = np.zeros_like(scores, dtype=np.float64)
    boundaries = np.flatnonzero(np.diff(qids) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(qids)]))
    for s, e in zip(starts, ends):
        order = np.argsort(-scores[s:e], kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(order) + 1, dtype=np.float64)
        out[s:e] = 1.0 / (k_rrf + ranks)
    return out


def main() -> None:
    p1_dir = Path("models/phase1")
    out_dir = Path("models/phase2")
    out_dir.mkdir(parents=True, exist_ok=True)

    d_raw = np.load("data/external/ranker_features/rank_train.npz")
    X = d_raw["X"].astype(np.float32)
    Y = d_raw["Y"].astype(np.int32)
    M = d_raw["M"].astype(np.int32)
    G = d_raw["G"].astype(np.int64)
    QID = G * 2 + M
    sort_idx = np.argsort(QID, kind="mergesort")
    X, Y, M, G, QID = X[sort_idx], Y[sort_idx], M[sort_idx], G[sort_idx], QID[sort_idx]

    p1 = np.load(p1_dir / "oof_phase1.npz")
    oof_lgb = p1["oof_lgb"]
    oof_cat = p1["oof_cat"]

    # Replace NaNs/Infs cleanly
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # 5-fold GroupKFold MLPClassifier
    oof_mlp = np.zeros(len(Y), dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, Y, groups=G)):
        scaler = RobustScaler()
        X_tr = np.clip(scaler.fit_transform(X[tr_idx]), -10.0, 10.0)
        X_va = np.clip(scaler.transform(X[va_idx]), -10.0, 10.0)

        mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=1e-3,
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=35,
            early_stopping=True,
            n_iter_no_change=6,
            random_state=42 + fold,
        )
        mlp.fit(X_tr, Y[tr_idx])
        oof_mlp[va_idx] = mlp.predict_proba(X_va)[:, 1]
        joblib.dump({"scaler": scaler, "mlp": mlp}, out_dir / f"mlp_fold{fold}.joblib")

        f_mrr = compute_group_mrr(Y[va_idx], oof_mlp[va_idx], QID[va_idx])
        print(f"Fold {fold} | MLP MRR@25: {f_mrr:.5f}")

    # Precompute query-normalized scores and RRF scores
    z_lgb = query_zscore(oof_lgb, QID)
    z_cat = query_zscore(oof_cat, QID)
    z_mlp = query_zscore(oof_mlp, QID)

    # Optimize weights with Optuna targeting Class-2 (novel natural products) + Overall MRR@25
    def objective(trial: optuna.Trial) -> float:
        w_lgb = trial.suggest_float("w_lgb", 0.0, 2.0)
        w_cat = trial.suggest_float("w_cat", 0.0, 2.0)
        w_mlp = trial.suggest_float("w_mlp", 0.0, 2.0)
        w_rrf = trial.suggest_float("w_rrf", 0.0, 2.0)
        k_rrf = trial.suggest_float("k_rrf", 2.0, 30.0)

        r_lgb = query_rrf(oof_lgb, QID, k_rrf)
        r_cat = query_rrf(oof_cat, QID, k_rrf)
        r_mlp = query_rrf(oof_mlp, QID, k_rrf)

        z_blend = w_lgb * z_lgb + w_cat * z_cat + w_mlp * z_mlp
        rrf_blend = w_lgb * r_lgb + w_cat * r_cat + w_mlp * r_mlp
        total = z_blend + w_rrf * rrf_blend

        m_all = compute_group_mrr(Y, total, QID)
        m_c2 = compute_group_mrr(Y[M == 1], total[M == 1], QID[M == 1])
        return 0.5 * m_all + 0.5 * m_c2

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=120)
    bp = study.best_params

    r_lgb = query_rrf(oof_lgb, QID, bp["k_rrf"])
    r_cat = query_rrf(oof_cat, QID, bp["k_rrf"])
    r_mlp = query_rrf(oof_mlp, QID, bp["k_rrf"])
    oof_ens = (
        bp["w_lgb"] * z_lgb + bp["w_cat"] * z_cat + bp["w_mlp"] * z_mlp
        + bp["w_rrf"] * (bp["w_lgb"] * r_lgb + bp["w_cat"] * r_cat + bp["w_mlp"] * r_mlp)
    )

    def report(name: str, preds: np.ndarray) -> dict:
        m_all = compute_group_mrr(Y, preds, QID)
        m_c1 = compute_group_mrr(Y[M == 0], preds[M == 0], QID[M == 0])
        m_c2 = compute_group_mrr(Y[M == 1], preds[M == 1], QID[M == 1])
        print(f"[{name:16s}] Overall MRR@25: {m_all:.5f} | Class-1 (M=0): {m_c1:.5f} | Class-2 (M=1): {m_c2:.5f}")
        return {"overall": m_all, "class1": m_c1, "class2": m_c2}

    metrics = {
        "lgb": report("LightGBM", oof_lgb),
        "catboost": report("CatBoost", oof_cat),
        "mlp": report("MLP", oof_mlp),
        "optuna_ensemble": report("Optuna Ensemble", oof_ens),
        "best_params": bp,
    }

    np.savez_compressed(out_dir / "oof_phase2.npz", oof_mlp=oof_mlp, oof_ens=oof_ens)
    (out_dir / "metrics_phase2.json").write_text(json.dumps(metrics, indent=2))
    print("Best Optuna params:", json.dumps(bp, indent=2))
    print(f"Saved Phase 2 models and ensemble metrics to {out_dir}")


if __name__ == "__main__":
    main()
