"""Subformula Mass-Feasibility & Candidate-Relative Peak Coverage (100% Offline).

Implements the core finding from "Auditing two-stage MS/MS molecular retrieval on MassSpecGym v1.5":
  - Checks whether every MS2 fragment peak matches a valid subformula F' <= F(C)
    with RDBE >= -0.5 and +/- 2H rearrangement tolerance within `tol_ppm` (default 12 ppm).
  - Computes candidate-relative peak coverage (normalized by heavy-atom/bond complexity),
    penalizes unexplained major peaks, and scores precursor adduct mass ppm feasibility.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

_ELEM_MASS = {
    "C": 12.0,
    "H": 1.007825032,
    "N": 14.003074005,
    "O": 15.994914620,
    "S": 31.972071174,
    "P": 30.973761998,
    "F": 18.998403163,
    "Cl": 34.968852682,
    "Br": 78.918337600,
    "I": 126.904471900,
    "Si": 27.976926535,
    "B": 11.009305360,
}
_H_MASS = 1.007825032
_E_MASS = 0.000548579909


@lru_cache(maxsize=8192)
def _parse_formula(formula: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for el, n_s in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if el:
            counts[el] = counts.get(el, 0) + (int(n_s) if n_s else 1)
    return counts


@lru_cache(maxsize=4096)
def _enumerate_subformula_masses(formula: str, max_h_shift: int = 2) -> np.ndarray:
    """Enumerate all valid subformula neutral masses F' <= F(C) with RDBE >= -0.5."""
    cnt = _parse_formula(formula)
    if not cnt or any(el not in _ELEM_MASS for el in cnt):
        return np.empty(0, dtype=np.float64)

    # Heavy elements (non-H)
    heavies = [(el, cnt[el], _ELEM_MASS[el]) for el in cnt if el != "H"]
    if len(heavies) > 6:
        # Cap combinatorial explosion on exotic multi-heteroatom formulas
        heavies = sorted(heavies, key=lambda x: -x[1])[:6]

    # Build heavy-atom combinations iteratively
    combos: list[tuple[float, int, int, int, int]] = [(0.0, 0, 0, 0, 0)]  # (mass, C, N, hal, P)
    for el, max_c, m_el in heavies:
        next_c: list[tuple[float, int, int, int, int]] = []
        step = max(1, (max_c + 1) // 16) if max_c > 24 else 1
        vals = list(range(0, max_c + 1, step))
        if max_c not in vals:
            vals.append(max_c)
        for base_m, c_n, n_n, hal_n, p_n in combos:
            for k in vals:
                next_c.append((
                    base_m + k * m_el,
                    c_n + (k if el == "C" else 0),
                    n_n + (k if el == "N" else 0),
                    hal_n + (k if el in ("F", "Cl", "Br", "I") else 0),
                    p_n + (k if el == "P" else 0),
                ))
        combos = next_c
        if len(combos) > 12000:
            combos = combos[:12000]

    h_max = cnt.get("H", 0) + max_h_shift
    masses: list[float] = []
    for bm, c_n, n_n, hal_n, p_n in combos:
        if bm <= 0.0:
            continue
        # RDBE = C - (H + X)/2 + (N + P)/2 + 1 >= -0.5  =>  H <= 2*C + N + P - X + 3
        h_rdbe_max = min(h_max, 2 * c_n + n_n + p_n - hal_n + 3)
        for h_k in range(0, max(0, h_rdbe_max) + 1):
            masses.append(bm + h_k * _H_MASS)
    if not masses:
        return np.empty(0, dtype=np.float64)
    arr = np.unique(np.asarray(masses, dtype=np.float64))
    arr.sort()
    return arr


def score_subformula_feasibility(
    mol_or_smiles: Any,
    precursor_mz: float,
    ms2_mzs: np.ndarray,
    ms2_intens: np.ndarray,
    ion_mode: int = 1,
    tol_ppm: float = 12.0,
) -> dict[str, float]:
    """Score MS2 subformula mass-feasibility & candidate-relative peak coverage."""
    mol = Chem.MolFromSmiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    if mol is None or len(ms2_mzs) == 0:
        return {
            "subform_cov": 0.0,
            "subform_rel_cov": 0.0,
            "unexplained_major": 1.0,
            "subform_score": -1.0,
        }

    formula = rdMolDescriptors.CalcMolFormula(mol)
    sub_masses = _enumerate_subformula_masses(formula, max_h_shift=2)
    if len(sub_masses) == 0:
        return {
            "subform_cov": 0.0,
            "subform_rel_cov": 0.0,
            "unexplained_major": 1.0,
            "subform_score": -1.0,
        }

    # Shift observed fragment m/z to neutral fragment mass (protonated/deprotonated)
    shift = -_H_MASS + _E_MASS if ion_mode >= 0 else _H_MASS - _E_MASS
    obs_neutral = np.asarray(ms2_mzs, dtype=np.float64) + shift
    its = np.asarray(ms2_intens, dtype=np.float64)
    tot_it = float(np.sum(its)) + 1e-12

    matched_it = 0.0
    unexp_major_it = 0.0
    top5_idx = set(np.argsort(-its)[:5].tolist())

    for idx_p, (om, it_v) in enumerate(zip(obs_neutral, its)):
        if om <= 0.0:
            continue
        tol = max(0.003, om * tol_ppm * 1e-6)
        pos = int(np.searchsorted(sub_masses, om - tol, side="left"))
        ok = (pos < len(sub_masses)) and (abs(sub_masses[pos] - om) <= tol)
        if not ok and pos > 0:
            ok = abs(sub_masses[pos - 1] - om) <= tol
        if ok:
            matched_it += float(it_v)
        elif idx_p in top5_idx:
            unexp_major_it += float(it_v)

    cov = matched_it / tot_it
    unexp_major = unexp_major_it / (float(np.sum(its[list(top5_idx)])) + 1e-12)
    n_heavy = max(1, mol.GetNumHeavyAtoms())
    rel_cov = cov / (1.0 + 0.04 * max(0, n_heavy - 12))
    score = 1.5 * cov + 0.5 * rel_cov - 1.2 * unexp_major
    return {
        "subform_cov": float(cov),
        "subform_rel_cov": float(rel_cov),
        "unexplained_major": float(unexp_major),
        "subform_score": float(score),
    }
