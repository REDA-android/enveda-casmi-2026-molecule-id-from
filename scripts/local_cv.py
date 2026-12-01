"""
Official MRR@25 evaluation metric for Enveda CASMI 2026.
Uses RDKit tautomer canonicalization and InChIKey-14 connectivity matching.
"""

from typing import List, Optional, Sequence
import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


_TAUTOMER_ENUM = rdMolStandardize.TautomerEnumerator()


def smiles_to_inchikey14(smiles: str) -> Optional[str]:
    """Convert SMILES to tautomer-canonical InChIKey-14."""
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    try:
        canon_mol = _TAUTOMER_ENUM.Canonicalize(mol)
        ik = Chem.MolToInchiKey(canon_mol)
        return ik[:14] if ik and len(ik) >= 14 else None
    except Exception:
        return None


def compute_mrr_at_k(
    ground_truth_ik14: Sequence[str],
    predicted_smiles_lists: Sequence[List[str]],
    k: int = 25,
) -> float:
    """Compute Mean Reciprocal Rank @ K."""
    assert len(ground_truth_ik14) == len(predicted_smiles_lists)
    rr_sum = 0.0
    for gt_ik, preds in zip(ground_truth_ik14, predicted_smiles_lists):
        seen_ik = set()
        rank = 0
        for smi in preds[:k]:
            ik = smiles_to_inchikey14(smi)
            if ik is None or ik in seen_ik:
                continue
            seen_ik.add(ik)
            rank += 1
            if ik == gt_ik:
                rr_sum += 1.0 / rank
                break
    return rr_sum / max(len(ground_truth_ik14), 1)


if __name__ == "__main__":
    # Quick unit test of MRR@25
    gt = ["LFQSCWFLJHTTHZ", "XLYOFNOQVPJJNP"]  # Ethanol, Water
    preds = [
        ["CCO", "CCN", "CCC"],          # Rank 1 -> 1.0
        ["CCO", "O", "CCN"],            # Rank 2 -> 0.5
    ]
    score = compute_mrr_at_k(gt, preds, k=25)
    print(f"Unit test MRR@25: {score:.4f} (expected 0.7500)")
    assert abs(score - 0.75) < 1e-6
    print("local_cv.py verification PASSED!")
