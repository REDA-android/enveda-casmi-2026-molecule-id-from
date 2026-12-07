"""Offline RDKit SMILES Sanitization, Canonicalization & Rank-1-Locked InChIKey14 Dedup."""
from __future__ import annotations

from functools import lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(64)


@lru_cache(maxsize=65536)
def _tautomer_metric_key_str(smiles_clean: str) -> str | None:
    if not smiles_clean:
        return None
    m = Chem.MolFromSmiles(smiles_clean)
    if m is None:
        return None
    try:
        m_flat = Chem.Mol(m)
        Chem.RemoveStereochemistry(m_flat)
        m_taut = _TAUT_ENUM.Canonicalize(m_flat)
        return Chem.MolToInchiKey(m_taut)[:14]
    except Exception:
        try:
            return Chem.MolToInchiKey(m)[:14]
        except Exception:
            return None


def tautomer_metric_key(smiles_or_mol: str | Chem.Mol) -> str | None:
    """Return stereo-stripped, tautomer-canonical InChIKey14 matching CASMI26 metric."""
    if isinstance(smiles_or_mol, str):
        return _tautomer_metric_key_str(smiles_or_mol.strip())
    m = smiles_or_mol
    if m is None:
        return None
    try:
        m_flat = Chem.Mol(m)
        Chem.RemoveStereochemistry(m_flat)
        m_taut = _TAUT_ENUM.Canonicalize(m_flat)
        return Chem.MolToInchiKey(m_taut)[:14]
    except Exception:
        try:
            return Chem.MolToInchiKey(m)[:14]
        except Exception:
            return None


def canonicalize_and_key(smiles: str) -> tuple[str | None, str | None]:
    """Return (canonical_smiles, tautomer_stereo_stripped_inchikey14) or (None, None) if invalid."""
    if not smiles or not isinstance(smiles, str):
        return None, None
    m = Chem.MolFromSmiles(smiles.strip())
    if m is None:
        return None, None
    return Chem.MolToSmiles(m), tautomer_metric_key(m)


def validate_and_dedup_top25(smiles_list: list[str], top_n: int = 25, lock_rank1: bool = True) -> list[str]:
    """Filter invalid SMILES and deduplicate by tautomer-canonical InChIKey14 while preserving Rank 1."""
    out: list[str] = []
    seen_ik14: set[str] = set()
    for raw_sm in smiles_list:
        sm = str(raw_sm).strip()
        if not sm:
            continue
        m = Chem.MolFromSmiles(sm)
        if m is None:
            continue
        ik14 = tautomer_metric_key(m) or Chem.MolToInchiKey(m)[:14]
        if not ik14:
            continue
        if (not out and lock_rank1) or ik14 not in seen_ik14:
            seen_ik14.add(ik14)
            out.append(sm)
        if len(out) >= top_n:
            break
    return out

