"""
Phase 1: 5-Fold GroupKFold Training of LightGBM (LambdaRank) & CatBoost (YetiRank)
on prvsiyan/casmi26-ranker-features (142,762 rows, 31 features, 819 molecules x 2 modes).
Computes exact out-of-fold MRR@25 for Overall, Class-1 (M=0), and Class-2 (M=1).
"""

from pathlib import Path
import json
import numpy as np
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
from catboost import CatBoostRanker, Pool


def compute_group_mrr(y_true: np.ndarray, scores: np.ndarray, qids: np.ndarray, k: int = 25) -> float:
    """Compute exact MRR@K across query groups."""
    rr_list = []
    # Find group boundaries (qids are contiguous after sorting by qid)
    unique_qids, start_idx = np.unique(qids, return_index=True)
    # Sort start_idx just in case
    order = np.argsort(start_idx)
    start_idx = start_idx[order]
    end_idx = np.append(start_idx[1:], len(qids))

    for s, e in zip(start_idx, end_idx):
        y_g = y_true[s:e]
        sc_g = scores[s:e]
        if y_g.sum() == 0:
            rr_list.append(0.0)
            continue
        rank_order = np.argsort(-sc_g, kind="mergesort")
        y_sorted = y_g[rank_order[:k]]
        pos = np.flatnonzero(y_sorted > 0)
        if len(pos) > 0:
            rr_list.append(1.0 / (pos[0] + 1))
        else:
            rr_list.append(0.0)
    return float(np.mean(rr_list))


def make_group_sizes(qids: np.ndarray) -> np.ndarray:
    """Compute contiguous group sizes for LightGBM."""
    _, counts = np.unique(qids, return_counts=True)
    # Preserve exact order of appearance
    boundaries = np.flatnonzero(np.diff(qids) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(qids)]))
    return ends - starts


def main() -> None:
    data_path = Path("data/external/ranker_features/rank_train.npz")
    out_dir = Path("models/phase1")
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(data_path)
    X = d["X"].astype(np.float32)
    Y = d["Y"].astype(np.int32)
    M = d["M"].astype(np.int32)
    G = d["G"].astype(np.int64)

    # Unique query ID = G * 2 + M (1,638 distinct queries)
    QID = G * 2 + M
    # Ensure rows are sorted by QID so group blocks are strictly contiguous
    sort_idx = np.argsort(QID, kind="mergesort")
    X, Y, M, G, QID = X[sort_idx], Y[sort_idx], M[sort_idx], G[sort_idx], QID[sort_idx]

    print(f"Loaded X={X.shape}, positives={Y.sum()}, unique molecules={len(np.unique(G))}, queries={len(np.unique(QID))}")

    oof_lgb = np.zeros(len(Y), dtype=np.float64)
    oof_cat = np.zeros(len(Y), dtype=np.float64)

    gkf = GroupKFold(n_splits=5)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, Y, groups=G)):
        X_tr, Y_tr, Q_tr = X[tr_idx], Y[tr_idx], QID[tr_idx]
        X_va, Y_va, Q_va = X[va_idx], Y[va_idx], QID[va_idx]

        tr_groups = make_group_sizes(Q_tr)
        va_groups = make_group_sizes(Q_va)

        # 1. LightGBM LambdaRank (resume if checkpoint exists)
        lgb_path = out_dir / f"lgb_fold{fold}.txt"
        if lgb_path.exists():
            booster = lgb.Booster(model_file=str(lgb_path))
            oof_lgb[va_idx] = booster.predict(X_va)
        else:
            lgb_model = lgb.LGBMRanker(
                objective="lambdarank",
                metric="ndcg",
                eval_at=[1, 5, 25],
                n_estimators=800,
                learning_rate=0.03,
                num_leaves=31,
                subsample_for_bin=50000,
                colsample_bytree=0.8,
                subsample=0.8,
                min_child_samples=30,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42 + fold,
                n_jobs=-1,
                verbose=-1,
            )
            lgb_model.fit(
                X_tr, Y_tr,
                group=tr_groups,
                eval_set=[(X_va, Y_va)],
                eval_group=[va_groups],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            oof_lgb[va_idx] = lgb_model.predict(X_va)
            lgb_model.booster_.save_model(str(lgb_path))

        # 2. CatBoost YetiRank (resume if checkpoint exists)
        val_pool = Pool(data=X_va, label=Y_va, group_id=Q_va)
        cat_path = out_dir / f"cat_fold{fold}.cbm"
        cat_model = CatBoostRanker(
            loss_function="YetiRank",
            iterations=800,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=42 + fold,
            thread_count=-1,
            verbose=False,
        )
        if cat_path.exists():
            cat_model.load_model(str(cat_path))
        else:
            train_pool = Pool(data=X_tr, label=Y_tr, group_id=Q_tr)
            cat_model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=50, verbose=False)
            cat_model.save_model(str(cat_path))
        oof_cat[va_idx] = cat_model.predict(val_pool)

        f_lgb = compute_group_mrr(Y_va, oof_lgb[va_idx], Q_va)
        f_cat = compute_group_mrr(Y_va, oof_cat[va_idx], Q_va)
        print(f"Fold {fold} | LGB MRR@25: {f_lgb:.5f} | CatBoost MRR@25: {f_cat:.5f}")

    # Evaluate overall, Class-1 (M==0), Class-2 (M==1)
    def report(name: str, preds: np.ndarray) -> dict:
        m_all = compute_group_mrr(Y, preds, QID)
        m_c1 = compute_group_mrr(Y[M == 0], preds[M == 0], QID[M == 0])
        m_c2 = compute_group_mrr(Y[M == 1], preds[M == 1], QID[M == 1])
        print(f"[{name:12s}] Overall MRR@25: {m_all:.5f} | Class-1 (M=0): {m_c1:.5f} | Class-2 (M=1): {m_c2:.5f}")
        return {"overall": m_all, "class1": m_c1, "class2": m_c2}

    metrics = {
        "lgb": report("LightGBM", oof_lgb),
        "catboost": report("CatBoost", oof_cat),
        "blend_50_50": report("Blend 50/50", 0.5 * oof_lgb + 0.5 * oof_cat),
    }

    np.savez_compressed(
        out_dir / "oof_phase1.npz",
        oof_lgb=oof_lgb,
        oof_cat=oof_cat,
        Y=Y,
        M=M,
        G=G,
        QID=QID,
    )
    (out_dir / "metrics_phase1.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved Phase 1 models and OOF predictions to {out_dir}")


if __name__ == "__main__":
    main()
