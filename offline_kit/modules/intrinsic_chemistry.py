"""Offline Intrinsic Natural-Product & ESI Ionization Chemistry (ZERO Popularity Leakage).

Ports RDKit Contrib `Ertl NP-Score`, `SA_Score`, and `cheminformatics_core` physiological
ionization SMARTS (pH 7.4) + RDBE/Nitrogen-rule constraints.
"""
from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from typing import Any

from rdkit import Chem, RDConfig, RDLogger

RDLogger.DisableLog("rdApp.*")

_EL_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

# Ported from cheminformatics_core/scripts/standardize_physiological_ionization.py
_ACIDIC_SMARTS = [
    ("[CX3](=O)[OX2H1]", 1.0),              # Carboxylic acid (strong ESI-)
    ("[SX4](=O)(=O)[OX2H1]", 1.2),          # Sulfonic / sulfate acid (very strong ESI-)
    ("[PX4](=O)([OX2H1])[OX2H1,OX2]", 1.1), # Phosphonic / phosphate (strong ESI-)
    ("[c,C]1[n,N][n,N][n,N][n,N;H1]1", 0.9),# Tetrazole
    ("c[OX2H1]", 0.6),                      # Phenol (moderate ESI-)
    ("[CX3](=O)[CH2][CX3](=O)", 0.5),       # Beta-diketone enolizable
    ("[SX4](=O)(=O)[NX3;H1,H2]", 0.6),      # Sulfonamide
]
_BASIC_SMARTS = [
    ("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([n])]", 1.0), # Aliphatic amine (strong ESI+)
    ("[NX3;H2,H1][CX3](=[NX2])[NX3]", 1.2),            # Guanidine / amidine (very strong ESI+)
    ("[nX2]", 0.8),                                    # Basic aromatic pyridine/imidazole N
    ("[NX4+]", 1.2),                                   # Quaternary ammonium (permanent ESI+)
    ("[CX3](=O)[NX3]", 0.4),                           # Amide (protonates in ESI+)
    ("[CX3](=O)[OX2][#6]", 0.25),                      # Ester / lactone ([M+H]+ / [M+Na]+)
]


@lru_cache(maxsize=1)
def _load_rdkit_contrib_scorers():
    contrib = RDConfig.RDContribDir
    for sub in ("NP_Score", "SA_Score"):
        p = os.path.join(contrib, sub)
        if os.path.isdir(p) and p not in sys.path:
            sys.path.append(p)
    import npscorer  # type: ignore
    import sascorer  # type: ignore

    fscore = npscorer.readNPModel()
    return npscorer, fscore, sascorer


@lru_cache(maxsize=1)
def _compiled_ion_smarts():
    acid = [(Chem.MolFromSmarts(s), w) for s, w in _ACIDIC_SMARTS]
    basic = [(Chem.MolFromSmarts(s), w) for s, w in _BASIC_SMARTS]
    return [(p, w) for p, w in acid if p is not None], [(p, w) for p, w in basic if p is not None]


def ertl_np_and_sa(mol_or_smiles: Any) -> tuple[float, float]:
    """Return (Ertl NP-Score [-5..+5], SA_Score [1..10]) strictly from molecular graph."""
    mol = mol_or_smiles if isinstance(mol_or_smiles, Chem.Mol) else Chem.MolFromSmiles(str(mol_or_smiles))
    if mol is None:
        return 0.0, 5.0
    npscorer, fscore, sascorer = _load_rdkit_contrib_scorers()
    np_sc = float(npscorer.scoreMol(mol, fscore))
    sa_sc = float(sascorer.calculateScore(mol))
    return np_sc, sa_sc


def ionizable_polarity_score(mol_or_smiles: Any, ion_mode: str) -> float:
    """Return [-1, +1] compatibility between ionizable functional groups and ESI ion_mode ('pos'/'neg')."""
    mol = mol_or_smiles if isinstance(mol_or_smiles, Chem.Mol) else Chem.MolFromSmiles(str(mol_or_smiles))
    if mol is None:
        return 0.0
    acid_sm, basic_sm = _compiled_ion_smarts()
    acid_strength = sum(w for p, w in acid_sm if mol.HasSubstructMatch(p))
    basic_strength = sum(w for p, w in basic_sm if mol.HasSubstructMatch(p))
    is_neg = str(ion_mode).lower().startswith("neg") or str(ion_mode).strip().endswith("-")
    if is_neg:
        # ESI- strongly favors acidic/phenolic/oxygenated groups; penalizes pure nonpolar or permanent cations
        if acid_strength > 0.0:
            return float(min(1.0, 0.4 + 0.35 * acid_strength))
        has_o = any(a.GetAtomicNum() == 8 for a in mol.GetAtoms())
        return 0.0 if has_o else -0.6
    # ESI+ favors basic N / amides / carbonyls
    if basic_strength > 0.0:
        return float(min(1.0, 0.35 + 0.35 * basic_strength))
    has_het = any(a.GetAtomicNum() in (7, 8) for a in mol.GetAtoms())
    return 0.0 if has_het else -0.5


def formula_rdbe_and_np_elem(formula: str) -> tuple[float, float, float]:
    """Pure intrinsic formula check: (rdbe_valid [0/1], rdbe, np_elem_plausibility [0..1])."""
    if not formula or not isinstance(formula, str):
        return 0.0, -1.0, 0.0
    cnts: dict[str, int] = {}
    pos = 0
    for m in _EL_RE.finditer(formula):
        if m.start() != pos:
            return 0.0, -1.0, 0.0
        pos = m.end()
        cnts[m.group(1)] = cnts.get(m.group(1), 0) + (int(m.group(2)) if m.group(2) else 1)
    if pos != len(formula) or not cnts:
        return 0.0, -1.0, 0.0
    c = cnts.get("C", 0)
    h = cnts.get("H", 0)
    n = cnts.get("N", 0)
    p = cnts.get("P", 0)
    s = cnts.get("S", 0)
    si = cnts.get("Si", 0)
    hal = cnts.get("F", 0) + cnts.get("Cl", 0) + cnts.get("Br", 0) + cnts.get("I", 0)
    rdbe_2 = 2 * (c + si) - h - hal + n + p + 2
    rdbe_valid = 1.0 if (rdbe_2 >= 0 and rdbe_2 % 2 == 0) else 0.0
    exotic = sum(v for k, v in cnts.items() if k not in {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"})
    np_elem = 1.0 - 0.5 * float(exotic > 0) - 0.15 * float(hal >= 3) - 0.15 * float(s >= 3) - 0.10 * float(c < 4)
    return rdbe_valid, float(0.5 * rdbe_2), max(0.0, float(np_elem))


def score_candidate_intrinsic(mol_or_smiles: Any, ion_mode: str = "positive") -> dict[str, float]:
    """Compute all zero-popularity intrinsic chemistry descriptors for a candidate structure."""
    from rdkit.Chem import rdMolDescriptors

    mol = mol_or_smiles if isinstance(mol_or_smiles, Chem.Mol) else Chem.MolFromSmiles(str(mol_or_smiles))
    if mol is None:
        return {"ertl_np": 0.0, "sa_score": 5.0, "ion_polarity": 0.0, "rdbe_valid": 0.0, "np_elem": 0.0}
    np_sc, sa_sc = ertl_np_and_sa(mol)
    pol_sc = ionizable_polarity_score(mol, ion_mode)
    form = rdMolDescriptors.CalcMolFormula(mol)
    rdbe_ok, _, np_el = formula_rdbe_and_np_elem(form)
    return {
        "ertl_np": float(np_sc),
        "sa_score": float(sa_sc),
        "ion_polarity": float(pol_sc),
        "rdbe_valid": float(rdbe_ok),
        "np_elem": float(np_el),
    }


@lru_cache(maxsize=1)
def load_coconut_lotus_lookup() -> tuple[frozenset[str], frozenset[str]]:
    """Load strictly binary (zero-popularity) COCONUT 2.0 & LOTUS InChIKey14 membership sets."""
    import pandas as pd
    from offline_kit import DATA_DIR

    p = DATA_DIR / "coconut_lotus_ik14.parquet"
    if not p.is_file():
        return frozenset(), frozenset()
    df = pd.read_parquet(p, columns=["inchikey14", "in_coconut", "in_lotus"])
    coco = frozenset(df.loc[df["in_coconut"].astype(bool), "inchikey14"].astype(str))
    lotus = frozenset(df.loc[df["in_lotus"].astype(bool), "inchikey14"].astype(str))
    return coco, lotus


def coconut_lotus_membership(inchikey14: str) -> tuple[float, float]:
    """Return binary `(in_coconut, in_lotus)` in `{0.0, 1.0}` (ZERO citation/popularity counts)."""
    if not inchikey14 or len(inchikey14) < 14:
        return 0.0, 0.0
    ik = str(inchikey14)[:14]
    coco, lotus = load_coconut_lotus_lookup()
    return (1.0 if ik in coco else 0.0), (1.0 if ik in lotus else 0.0)

