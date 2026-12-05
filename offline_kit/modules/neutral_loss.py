"""Offline MS2Analyzer Neutral-Loss Lookup (32-entry Atlas) + SMARTS Specificity."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

import numpy as np

from offline_kit import TABLES_DIR

_EL_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

# High-specificity structural motifs for diagnostic conjugate & functional-group losses
_DIAGNOSTIC_SMARTS: dict[str, tuple[float, str, float]] = {
    "hexose_O_glycoside": (162.052824, "[OX2]([#6])[CX4]1[OX2][CX4]([CX4][OX2H1])[CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[OX2H1]", 2.0),
    "glucuronide": (176.032088, "[CX4]1[OX2][CX4]([CX3](=O)[OX2H1])[CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[OX2]", 2.2),
    "sulfate": (79.956815, "[OX2][SX4](=O)(=O)[OX2H1,OX1-]", 2.0),
    "phosphate": (97.976896, "[OX2][PX4](=O)([OX2H1,OX1-])[OX2H1,OX1-]", 2.0),
    "hydroxyl_water": (18.010565, "[OX2H1]", 1.0),
    "carboxyl_co2": (43.989829, "[CX3](=O)[OX2H1,OX1-]", 1.3),
    "amine_nh3": (17.026549, "[NX3;H2,H1;!$(NC=O)]", 1.2),
    "ketene_acetyl": (42.010565, "[CX3](=O)[CH3]", 1.1),
}


def _parse_formula(formula: str) -> dict[str, int]:
    cnts: dict[str, int] = {}
    for m in _EL_RE.finditer(formula):
        el, c = m.group(1), m.group(2)
        cnts[el] = cnts.get(el, 0) + (int(c) if c else 1)
    return cnts


@lru_cache(maxsize=1)
def load_neutral_loss_atlas() -> list[dict[str, Any]]:
    raw = json.loads((TABLES_DIR / "neutral_losses_atlas.json").read_text(encoding="utf-8"))
    out = []
    for item in raw:
        out.append({
            "formula": str(item["formula"]),
            "name": str(item["name"]),
            "exact_mass": float(item["exact_mass"]),
            "atoms": _parse_formula(str(item["formula"])),
        })
    return out


@lru_cache(maxsize=1)
def _compiled_smarts() -> list[tuple[str, float, Any, float]]:
    from rdkit import Chem
    compiled = []
    for name, (mass, smarts, weight) in _DIAGNOSTIC_SMARTS.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None:
            compiled.append((name, mass, patt, weight))
    return compiled


def score_neutral_loss_specificity(
    mol_or_smiles: Any,
    prec_mz: float,
    mzs: np.ndarray,
    its: np.ndarray,
    tol_da: float = 0.008,
    timstof_ppm_corr: float = -1.5,
) -> dict[str, float]:
    """Compute formula-consistent MS2Analyzer neutral-loss score + SMARTS diagnostic match/mismatch."""
    from rdkit import Chem

    mol = mol_or_smiles if isinstance(mol_or_smiles, Chem.Mol) else Chem.MolFromSmiles(str(mol_or_smiles))
    if mol is None or mzs is None or len(mzs) == 0:
        return {"nl_atlas_score": 0.0, "nl_smarts_bonus": 0.0, "nl_smarts_penalty": 0.0, "nl_combined": 0.0}

    m = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(its, dtype=np.float64)
    v = np.isfinite(m) & np.isfinite(it) & (m > 0.0) & (it > 0.0) & (np.abs(m - prec_mz) > 0.8)
    m, it = m[v], it[v]
    if len(m) == 0:
        return {"nl_atlas_score": 0.0, "nl_smarts_bonus": 0.0, "nl_smarts_penalty": 0.0, "nl_combined": 0.0}

    m = m * (1.0 + timstof_ppm_corr * 1e-6)
    tot_it = float(np.sum(it)) + 1e-12
    mx_it = float(np.max(it)) + 1e-12
    rel_it = it / mx_it
    diffs = float(prec_mz) * (1.0 + timstof_ppm_corr * 1e-6) - m

    # Atom counts of candidate (including implicit H)
    mh = Chem.AddHs(mol)
    atom_counts: dict[str, int] = {}
    for a in mh.GetAtoms():
        s = a.GetSymbol()
        atom_counts[s] = atom_counts.get(s, 0) + 1

    # 1. Full 32-entry MS2Analyzer atlas match
    atlas_expl = 0.0
    for entry in load_neutral_loss_atlas():
        if not all(atom_counts.get(el, 0) >= cnt for el, cnt in entry["atoms"].items()):
            continue
        hit = np.abs(diffs - entry["exact_mass"]) <= tol_da
        if np.any(hit):
            atlas_expl += float(np.max(it[hit]))
    atlas_score = float(min(1.5, atlas_expl / tot_it))

    # 2. High-specificity SMARTS conjugate / functional-group checks
    bonus = 0.0
    penalty = 0.0
    for name, mass, patt, weight in _compiled_smarts():
        hit = np.abs(diffs - mass) <= tol_da
        if not np.any(hit):
            continue
        peak_rel = float(np.max(rel_it[hit]))
        has_group = mol.HasSubstructMatch(patt)
        if has_group:
            bonus += weight * peak_rel
        elif name in ("hexose_O_glycoside", "glucuronide", "sulfate", "phosphate") and peak_rel >= 0.15:
            # Strong conjugate loss observed, but candidate lacks the conjugate group -> asymmetric penalty
            penalty += 0.6 * weight * peak_rel

    combined = atlas_score + 0.35 * bonus - 0.35 * penalty
    return {
        "nl_atlas_score": float(atlas_score),
        "nl_smarts_bonus": float(bonus),
        "nl_smarts_penalty": float(penalty),
        "nl_combined": float(combined),
    }
