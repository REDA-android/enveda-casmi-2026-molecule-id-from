"""Offline Bucket-A Contrastive Isomer Judge (Pillar 4A, Zero Popularity Leakage).

For Top-N candidates sharing the exact same molecular formula, identifies functional-group motifs
that ACTUALLY DIFFER across the isomer group (0 < group_mean < 1) and scores whether the query
MS/MS spectrum exhibits (or notably lacks) the exact diagnostic neutral losses linked to those
differentiating substructures in `neutral_losses_atlas.json`.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

# Diagnostic functional-group motifs coupled to exact neutral losses (Da):
# (name, smarts, tuple_of_diagnostic_neutral_losses_da, weight, is_high_reliability_conjugate)
_CONTRASTIVE_MOTIFS: list[tuple[str, str, tuple[float, ...], float, bool]] = [
    ("hexose_O_glycoside", "[OX2]([#6])[CX4]1[OX2][CX4]([CX4][OX2H1])[CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[OX2H1]", (162.052824, 180.063388), 2.0, True),
    ("glucuronide", "[CX4]1[OX2][CX4]([CX3](=O)[OX2H1,OX1-])[CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[OX2]", (176.032088, 194.042653), 2.2, True),
    ("rhamnoside_deoxyhexose", "[OX2]([#6])[CX4]1[OX2][CX4]([CH3])[CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[OX2H1]", (146.057909, 164.068473), 1.8, True),
    ("pentoside", "[OX2]([#6])[CX4]1[OX2][CX4][CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[OX2H1]", (132.042259, 150.052824), 1.8, True),
    ("sulfate_ester", "[OX2][SX4](=O)(=O)[OX2H1,OX1-]", (79.956815, 97.967379), 2.1, True),
    ("phosphate_ester", "[OX2][PX4](=O)([OX2H1,OX1-])[OX2H1,OX1-]", (79.966331, 97.976896), 2.0, True),
    ("carboxylic_acid", "[CX3](=O)[OX2H1,OX1-]", (43.989829, 46.005479), 1.3, False),
    ("aliphatic_hydroxyl", "[CX4][OX2H1]", (18.010565,), 1.0, False),
    ("phenol_oh", "c[OX2H1]", (27.994915, 18.010565), 0.8, False),
    ("methoxy_group", "[OX2]([#6])[CH3]", (15.023475, 30.010565, 31.018390, 32.026215), 1.2, False),
    ("acetyl_ketene", "[CX3](=O)[CH3]", (42.010565, 60.021129), 1.2, False),
    ("primary_sec_amine", "[NX3;H2,H1;!$(NC=O);!$(NS=O)]", (17.026549,), 1.2, False),
    ("amide_group", "[CX3](=O)[NX3;H2,H1]", (17.026549, 43.005814, 45.021464), 1.0, False),
    ("nitro_group", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]", (29.997989, 45.992903, 47.000728), 1.4, False),
    ("methyl_ester", "[CX3](=O)[OX2][CH3]", (32.026215, 58.005479, 60.021129), 1.2, False),
    ("aromatic_nitrogen", "[nX2,nX3]", (27.010899,), 0.9, False),
    ("sulfoxide_sulfone", "[SX3,SX4](=O)", (47.966986, 63.961900), 1.3, False),
    ("chloro_substituent", "[Cl]", (35.976678,), 1.2, False),
    ("bromo_substituent", "[Br]", (78.918338, 79.926162), 1.3, False),
    ("benzoyl_ester", "[CX3](=O)c1ccccc1", (122.036779, 105.034040), 1.4, False),
    ("benzyl_tropylium", "[OX2,NX3][CH2]c1ccccc1", (91.054775, 92.062600), 1.2, False),
    ("indole_core", "c1ccc2[nH]ccc2c1", (), 1.2, False),
    ("phosphocholine", "[OX2][PX4](=O)([OX2,OX1-])[OX2][CH2][CH2][NX4+]([CH3])([CH3])[CH3]", (183.066044,), 1.6, False),
    ("flavonoid_57_diOH_RDA", "Oc1cc(O)c2c(=O)cc(-[#6])oc2c1", (), 1.8, False),
    ("galloyl_ester", "Oc1cc(C(=O)[OX2][#6])cc(O)c1O", (152.010959, 170.021524), 1.9, True),
    ("caffeoyl_ester", "Oc1ccc(/C=C/C(=O)[OX2][#6])cc1O", (162.031694, 180.042259), 1.7, True),
    ("coumaroyl_ester", "Oc1ccc(/C=C/C(=O)[OX2][#6])cc1", (146.036779, 164.047344), 1.6, True),
    ("feruloyl_ester", "COc1cc(/C=C/C(=O)[OX2][#6])ccc1O", (176.047344, 194.057909), 1.6, True),
    ("malonyl_conjugate", "[OX2][CX3](=O)[CH2][CX3](=O)[OX2H1,OX1-]", (86.000394, 43.989829), 1.7, True),
    ("acylcarnitine", "[NX4+]([CH3])([CH3])([CH3])[CH2][CH]([OX2][CX3]=O)[CH2][CX3](=O)[OX2H1,OX1-]", (59.073499,), 1.8, False),
    ("hexose_C_glycoside", "[c][CX4]1[OX2][CX4]([CX4][OX2H1])[CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[OX2H1]", (120.042259, 90.031694, 150.052824), 1.9, True),
    ("catechol_B_ring_RDA", "c1cc([OX2H1])c([OX2H1])cc1[CX3,CX4]", (), 1.4, False),
    ("acyl_glycine", "[CX3](=O)[NX3H1][CH2][CX3](=O)[OX2H1,OX1-]", (75.032028,), 1.7, True),
    ("taurine_conjugate", "[NX3H1][CH2][CH2][SX4](=O)(=O)[OX2H1,OX1-]", (125.014665,), 1.8, True),
    ("ethyl_ester", "[CX3](=O)[OX2][CH2][CH3]", (28.031300, 46.041865), 1.3, False),
    ("n_oxide", "[#7+][OX1-]", (15.994915, 17.002740), 1.6, False),
    ("n_acetylhexosamine", "[OX2]([#6])[CX4]1[OX2][CX4]([CX4][OX2H1])[CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[NX3H1][CX3](=O)[CH3]", (203.079373, 221.089937), 2.0, True),
]

# Companion diagnostic low-m/z product ions (positively or negatively charged exact m/z):
_DIAGNOSTIC_FRAG_IONS: dict[str, tuple[float, ...]] = {
    "hexose_O_glycoside": (163.060101, 145.049536),
    "glucuronide": (113.024417, 175.024812, 85.029502),
    "rhamnoside_deoxyhexose": (147.065186, 129.054621),
    "pentoside": (133.049536, 115.038971),
    "sulfate_ester": (79.957363, 96.960103),
    "phosphate_ester": (78.959052, 96.969617),
    "benzoyl_ester": (105.033491, 77.038577),
    "benzyl_tropylium": (91.054227, 65.038577),
    "indole_core": (130.065125, 132.080775, 117.057300),
    "phosphocholine": (184.073322, 125.000370, 86.096425),
    "flavonoid_57_diOH_RDA": (153.018235, 151.003682),
    "galloyl_ester": (153.018235, 169.014247, 125.024417),
    "caffeoyl_ester": (163.038971, 179.034982, 135.045153),
    "coumaroyl_ester": (147.044056, 163.040068, 119.050239),
    "feruloyl_ester": (177.054621, 193.050633),
    "acylcarnitine": (85.028406, 144.101905),
    "catechol_B_ring_RDA": (137.023320, 135.008768),
    "acyl_glycine": (76.039305, 74.024753),
    "taurine_conjugate": (124.007388, 79.957363, 106.980840),
    "n_acetylhexosamine": (204.086650, 138.054955, 126.054955),
}



@lru_cache(maxsize=1)
def _compiled_contrastive_motifs():
    from rdkit import Chem

    compiled = []
    for name, sm, losses, w, is_conj in _CONTRASTIVE_MOTIFS:
        p = Chem.MolFromSmarts(sm)
        if p is not None:
            compiled.append((name, p, losses, float(w), bool(is_conj)))
    return compiled


def score_contrastive_isomers(
    cand_smiles: list[str],
    prec_mz: float,
    mzs: np.ndarray,
    its: np.ndarray,
    top_n: int = 8,
    tol_da: float = 0.008,
    timstof_ppm_corr: float = -1.5,
    mol_cache: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute zero-centered contrastive diagnostic-loss scores across same-formula Top-N isomers."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    n = len(cand_smiles)
    out = np.zeros(n, dtype=np.float64)
    if n < 2 or mzs is None or len(mzs) == 0:
        return out

    m_arr = np.asarray(mzs, dtype=np.float64)
    it_arr = np.asarray(its, dtype=np.float64)
    v = np.isfinite(m_arr) & np.isfinite(it_arr) & (m_arr > 0.0) & (it_arr > 0.0) & (np.abs(m_arr - prec_mz) > 0.8)
    m_arr, it_arr = m_arr[v], it_arr[v]
    if len(m_arr) == 0:
        return out

    corr = 1.0 + timstof_ppm_corr * 1e-6
    m_corr = m_arr * corr
    diffs = float(prec_mz) * corr - m_corr
    rel_it = it_arr / (float(np.max(it_arr)) + 1e-12)
    n_peaks = len(m_arr)

    motifs = _compiled_contrastive_motifs()
    n_motifs = len(motifs)

    # Pre-check each motif's max observed relative intensity (neutral loss OR diagnostic product ion)
    obs_rel = np.zeros(n_motifs, dtype=np.float64)
    for fi, (name, _, losses, _, _) in enumerate(motifs):
        best_r = 0.0
        for lm in losses:
            hit = np.abs(diffs - lm) <= tol_da
            if np.any(hit):
                r = float(np.max(rel_it[hit]))
                if r > best_r:
                    best_r = r
        for fm in _DIAGNOSTIC_FRAG_IONS.get(name, ()):
            hit_f = np.abs(m_corr - fm) <= tol_da
            if np.any(hit_f):
                r = float(np.max(rel_it[hit_f]))
                if r > best_r:
                    best_r = r
        obs_rel[fi] = best_r

    cache = mol_cache if mol_cache is not None else {}
    lim = min(n, int(top_n))
    by_formula: dict[str, list[tuple[int, Any]]] = {}
    for idx in range(lim):
        sm = cand_smiles[idx]
        mol = cache.get(sm) if sm in cache else Chem.MolFromSmiles(sm)
        if sm not in cache:
            cache[sm] = mol
        if mol is None:
            continue
        form = rdMolDescriptors.CalcMolFormula(mol)
        by_formula.setdefault(form, []).append((idx, mol))

    for form, grp in by_formula.items():
        g_size = len(grp)
        if g_size < 2:
            continue
        # Binary presence matrix M[g_idx, motif_idx]
        M = np.zeros((g_size, n_motifs), dtype=np.float64)
        for gi, (_, mol) in enumerate(grp):
            for fi, (_, patt, _, _, _) in enumerate(motifs):
                if mol.HasSubstructMatch(patt):
                    M[gi, fi] = 1.0

        # Score ONLY motifs that genuinely differentiate this same-formula isomer group!
        g_scores = np.zeros(g_size, dtype=np.float64)
        for fi, (_, _, _, weight, is_conj) in enumerate(motifs):
            mu = float(np.mean(M[:, fi]))
            if mu <= 1e-9 or mu >= 1.0 - 1e-9:
                continue  # Identical across all isomers in group -> zero contrastive information
            diff_vec = M[:, fi] - mu
            if obs_rel[fi] >= 0.05:
                strength = min(1.0, obs_rel[fi] / 0.30)
                g_scores += weight * strength * diff_vec
            elif is_conj and n_peaks >= 5:
                # High-reliability conjugate (e.g. glycoside/sulfate) expected to cleave cleanly,
                # yet completely absent from a rich spectrum -> gentle contrastive penalty
                g_scores -= 0.35 * weight * diff_vec

        for gi, (orig_idx, _) in enumerate(grp):
            out[orig_idx] = float(g_scores[gi])

    return out
