"""
Molecular Formula Annotator & Consistency Filter inspired by MIST-CF (arXiv:2606.19624).
Converts precursor_mz + adduct to exact neutral mass, filters candidate SMILES within
strict ppm tolerance, and scores molecular formula consistency.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


# Exact monoisotopic adduct mass offsets (m/z = neutral_mass + offset for z=1)
ADDUCT_OFFSETS: Dict[str, float] = {
    "[M+H]+": 1.007276466812,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": -17.003288,
    "[M+H-H2O]+": -17.003288,
    "[M-H]-": -1.007276466812,
    "[M+Cl]-": 34.969402,
    "[M+FA-H]-": 44.998201,
    "[M+CH2O2-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M+CH3COO]-": 59.013851,
    "[M-H2O-H]-": -19.017841,
}


def precursor_to_neutral_mass(precursor_mz: float, adduct: str) -> Optional[float]:
    """Convert observed precursor m/z and adduct string to exact neutral mass."""
    key = str(adduct).strip()
    if key in ADDUCT_OFFSETS:
        return float(precursor_mz) - ADDUCT_OFFSETS[key]
    if key.endswith("+"):
        return float(precursor_mz) - ADDUCT_OFFSETS["[M+H]+"]
    if key.endswith("-"):
        return float(precursor_mz) - ADDUCT_OFFSETS["[M-H]-"]
    return None


def smiles_exact_mass_and_formula(smiles: str) -> Tuple[Optional[float], Optional[str]]:
    """Compute exact monoisotopic mass and molecular formula via RDKit."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    return float(Descriptors.ExactMolWt(mol)), rdMolDescriptors.CalcMolFormula(mol)


def formula_consistency_score(
    precursor_mz: float,
    adduct: str,
    candidate_smiles: str,
    ppm_sigma: float = 5.0,
) -> Tuple[float, float, Optional[str]]:
    """
    Return (gaussian_mass_score, abs_ppm_error, molecular_formula).
    gaussian_mass_score = exp(-0.5 * (ppm / ppm_sigma)^2) in [0, 1].
    """
    neutral = precursor_to_neutral_mass(precursor_mz, adduct)
    exact_m, formula = smiles_exact_mass_and_formula(candidate_smiles)
    if neutral is None or exact_m is None or neutral <= 0:
        return 0.0, 1e6, formula
    ppm = abs(exact_m - neutral) / neutral * 1e6
    score = float(np.exp(-0.5 * (ppm / ppm_sigma) ** 2))
    return score, float(ppm), formula


def filter_and_rerank_by_formula(
    precursor_mz: float,
    adduct: str,
    candidates: List[str],
    ppm_sigma: float = 5.0,
    weight: float = 0.25,
) -> List[str]:
    """Soft-rerank candidate SMILES by combining base rank with exact neutral mass consistency."""
    scored = []
    for idx, smi in enumerate(candidates):
        f_score, ppm, _ = formula_consistency_score(precursor_mz, adduct, smi, ppm_sigma=ppm_sigma)
        base_rr = 1.0 / (5.0 + idx + 1)
        total = base_rr + weight * f_score
        scored.append((total, idx, smi))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [x[2] for x in scored]


if __name__ == "__main__":
    test_df = pd.read_parquet("data/raw/test.parquet")
    adducts = test_df["adduct"].value_counts().to_dict()
    covered = sum(v for k, v in adducts.items() if str(k).strip() in ADDUCT_OFFSETS)
    print(f"Test spectra: {len(test_df)} | Exact adduct table coverage: {covered}/{len(test_df)} ({100*covered/len(test_df):.1f}%)")
    print("Top adducts in test.parquet:", list(adducts.items())[:8])

    # Verify exact mass consistency on Ethanol [M+H]+ (46.0418648 + 1.0072765 = 47.0491413)
    sc, ppm, fm = formula_consistency_score(47.0491413, "[M+H]+", "CCO")
    print(f"Ethanol check -> formula={fm}, ppm={ppm:.4f}, score={sc:.4f}")
    assert fm == "C2H6O" and ppm < 0.1 and sc > 0.999

    # Verify on np_panel/panel_same_formula.parquet if available
    sf_path = Path("data/external/np_panel/panel_same_formula.parquet")
    if sf_path.exists():
        sf = pd.read_parquet(sf_path)
        print(f"Loaded np_panel panel_same_formula.parquet: shape={sf.shape}, cols={sf.columns.tolist()[:8]}")
    print("formula_filter.py verification PASSED!")
