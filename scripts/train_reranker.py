"""
Supervised LightGBM Re-Ranker for Enveda CASMI 2026.
Combines multi-channel scores (Dual-Neural, Analog, MetFrag, PubChem) with RDKit descriptors.
"""

from typing import List, Dict, Any
import numpy as np
import lightgbm as lgb
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


def extract_rdkit_features(smiles: str) -> List[float]:
    """Extract fast physicochemical descriptors for a candidate SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [0.0] * 6
    return [
        float(Descriptors.MolWt(mol)),
        float(Descriptors.MolLogP(mol)),
        float(rdMolDescriptors.CalcNumRings(mol)),
        float(rdMolDescriptors.CalcNumHBD(mol)),
        float(rdMolDescriptors.CalcNumHBA(mol)),
        float(rdMolDescriptors.CalcTPSA(mol)),
    ]


def build_feature_matrix(candidates: List[Dict[str, Any]]) -> np.ndarray:
    """Build feature matrix from multi-channel scores and RDKit descriptors."""
    rows = []
    for c in candidates:
        base_feats = [
            float(c.get("neural_score", 0.0)),
            float(c.get("analog_score", 0.0)),
            float(c.get("metfrag_score", 0.0)),
            float(c.get("pubchem_prior", 0.0)),
            float(c.get("ppm_delta", 0.0)),
            1.0 / (1.0 + float(c.get("rrf_rank", 25))),
        ]
        rdkit_feats = extract_rdkit_features(c.get("smiles", ""))
        rows.append(base_feats + rdkit_feats)
    return np.asarray(rows, dtype=np.float32)


def train_lambdarank(X: np.ndarray, y: np.ndarray, groups: List[int]) -> lgb.LGBMRanker:
    """Train a LightGBM LambdaRank model optimized for top-25 ranking."""
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    ranker.fit(X, y, group=groups)
    return ranker


if __name__ == "__main__":
    # Synthetic verification test
    rng = np.random.default_rng(42)
    sample_smiles = ["CCO", "CCN", "c1ccccc1", "CC(=O)O", "CC(=O)N"]
    cands = []
    labels = []
    groups = []
    for q in range(20):
        groups.append(len(sample_smiles))
        for idx, smi in enumerate(sample_smiles):
            is_true = 1 if idx == 0 else 0
            cands.append({
                "smiles": smi,
                "neural_score": (0.9 if is_true else 0.2) + rng.normal(0, 0.05),
                "analog_score": (0.8 if is_true else 0.3) + rng.normal(0, 0.05),
                "metfrag_score": (0.7 if is_true else 0.2) + rng.normal(0, 0.05),
                "pubchem_prior": 0.5,
                "ppm_delta": rng.uniform(0, 5),
                "rrf_rank": idx + 1,
            })
            labels.append(is_true)

    X = build_feature_matrix(cands)
    y = np.asarray(labels, dtype=np.int32)
    model = train_lambdarank(X, y, groups)
    preds = model.predict(X[:5])
    print("Top-1 predicted index for query 0:", int(np.argmax(preds)))
    assert int(np.argmax(preds)) == 0
    print("train_reranker.py verification PASSED!")
