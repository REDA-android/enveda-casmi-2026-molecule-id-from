"""Peak-to-Peak Neutral-Loss Diffs (|m/z_i - m/z_j| on Top-20 peaks) + MS-FINDER HR-Rule Feasibility (100% Offline).

Implements Phase 2 orthogonal intra-spectrum features:
  - Scans pairwise differences `|m/z_i - m/z_j|` across the top-20 most intense MS/MS peaks
    for 14 diagnostic biochemical / structural neutral losses (hexose 162.0528, glucuronide 176.0321,
    deoxyhexose 146.0579, pentose 132.0423, SO3 79.9568, HPO3 79.9663, C2H2O 42.0106, CO2 43.9898,
    CO 27.9949, H2O 18.0106, NH3 17.0265, CH3OH 32.0262, CH2 14.0157, H2 2.0157).
  - Scores SMARTS-consistent presence/absence on each candidate structure (asymmetric bonus/veto, 0 pop).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem

# (name, exact_delta_mz, smarts_pattern, weight)
_P2P_DIFF_RULES: list[tuple[str, float, str, float]] = [
    ("hexose", 162.05282, "[#6]1[#6]([OX2H])[#6]([OX2H])[#6]([OX2H])[#6]([#6][OX2H])[OX2]1", 1.5),
    ("glucuronide", 176.03209, "[#6]1[#6]([OX2H])[#6]([OX2H])[#6]([OX2H])[#6]([CX3](=O)[OX2H])[OX2]1", 1.6),
    ("deoxyhexose", 146.05791, "[#6]1[#6]([OX2H])[#6]([OX2H])[#6]([OX2H])[#6]([CH3])[OX2]1", 1.4),
    ("pentose", 132.04226, "[#6]1[#6]([OX2H])[#6]([OX2H])[#6]([OX2H])[#6][OX2]1", 1.3),
    ("HexNAc", 203.07937, "[#6]1[#6]([NX3H1][CX3](=O)[CH3])[#6]([OX2H])[#6]([OX2H])[#6]([#6][OX2H])[OX2]1", 1.4),
    ("galloyl", 152.01096, "Oc1cc(C(=O)[OX2])cc(O)c1O", 1.5),
    ("caffeoyl", 162.03169, "Oc1ccc(/C=C/C(=O)[OX2])cc1O", 1.4),
    ("coumaroyl", 146.03678, "Oc1ccc(/C=C/C(=O)[OX2])cc1", 1.3),
    ("feruloyl", 176.04734, "COc1cc(/C=C/C(=O)[OX2])ccc1O", 1.3),
    ("malonyl", 86.00039, "[OX2][CX3](=O)[CH2][CX3](=O)[OX2H1,OX1-]", 1.4),
    ("SO3", 79.95682, "[#16X4](=[OX1])(=[OX1])[OX2]", 1.6),
    ("HPO3", 79.96633, "[#15X4](=[OX1])([OX2])[OX2]", 1.6),
    ("C2H2O", 42.01056, "[CH3][CX3](=O)[#7,#8]", 1.1),
    ("CO2", 43.98983, "[CX3](=O)[OX2]", 1.0),
    ("CH3OH", 32.02621, "[OX2][CH3]", 0.9),
    ("CO", 27.99491, "[#6]=[OX1]", 0.7),
    ("H2O", 18.01056, "[OX2H]", 0.6),
    ("NH3", 17.02655, "[NX3;H2,H1;!$(NC=O)]", 1.0),
    ("HF", 20.00623, "[#6][F]", 1.2),
    ("CH3_rad", 15.02348, "[OX2,NX3][CH3]", 0.8),
    ("CH2", 14.01565, "[CH2,CH3]", 0.4),
    ("H2", 2.01565, "[#6H2,#6H3]", 0.3),
]
_COMPILED_P2P = [(n, dm, Chem.MolFromSmarts(sm), w) for n, dm, sm, w in _P2P_DIFF_RULES]


def extract_p2p_nl_obs(
    ms2_mzs: np.ndarray,
    ms2_intens: np.ndarray,
    top_n: int = 20,
    tol_da: float = 0.012,
) -> dict[str, float]:
    """Extract observed peak-to-peak neutral-loss difference weights from top-N MS2 peaks."""
    if len(ms2_mzs) < 2:
        return {}
    order = np.argsort(-ms2_intens)[:top_n]
    m = np.asarray(ms2_mzs, dtype=np.float64)[order]
    it = np.asarray(ms2_intens, dtype=np.float64)[order]
    it = it / max(float(np.max(it)), 1e-12)

    obs: dict[str, float] = {}
    k = len(m)
    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(m[i] - m[j])
            if diff < 1.5 or diff > 210.0:
                continue
            pair_w = float(np.sqrt(it[i] * it[j]))
            for name, dm, _, _ in _COMPILED_P2P:
                if abs(diff - dm) <= tol_da:
                    if pair_w > obs.get(name, 0.0):
                        obs[name] = pair_w
    return obs


def score_p2p_nl_diffs(
    mol_or_smiles: Any,
    p2p_obs: dict[str, float],
) -> float:
    """Score candidate SMARTS consistency with observed peak-to-peak neutral-loss diffs."""
    if not p2p_obs:
        return 0.0
    mol = Chem.MolFromSmiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    if mol is None:
        return 0.0
    score = 0.0
    for name, _, pat, w in _COMPILED_P2P:
        obs_w = p2p_obs.get(name, 0.0)
        if obs_w <= 0.0 or pat is None:
            continue
        has_motif = mol.HasSubstructMatch(pat)
        if has_motif:
            score += w * obs_w
        elif w >= 1.0:
            # Asymmetric penalty only on high-specificity diagnostic losses (SO3, HPO3, sugars, NH3, CO2, acetyl)
            score -= 0.45 * w * obs_w
    return float(score)
