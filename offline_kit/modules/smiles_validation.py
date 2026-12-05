"""Offline RDKit SMILES Sanitization, Canonicalization & Rank-1-Locked InChIKey14 Dedup."""
from __future__ import annotations

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def canonicalize_and_key(smiles: str) -> tuple[str | None, str | None]:
    """Return (canonical_smiles, inchikey14) or (None, None) if invalid."""
    if not smiles or not isinstance(smiles, str):
        return None, None
    m = Chem.MolFromSmiles(smiles.strip())
    if m is None:
        return None, None
    return Chem.MolToSmiles(m), Chem.MolToInchiKey(m)[:14]


def validate_and_dedup_top25(smiles_list: list[str], top_n: int = 25, lock_rank1: bool = True) -> list[str]:
    """Filter invalid SMILES and deduplicate by InChIKey14 while preserving Rank 1 when lock_rank1=True."""
    out: list[str] = []
    seen_ik14: set[str] = set()
    for idx, raw_sm in enumerate(smiles_list):
        sm = str(raw_sm).strip()
        if not sm:
            continue
        m = Chem.MolFromSmiles(sm)
        if m is None:
            if idx == 0 and lock_rank1:
                out.append(sm)
            continue
        ik14 = Chem.MolToInchiKey(m)[:14]
        if (idx == 0 and lock_rank1) or ik14 not in seen_ik14:
            seen_ik14.add(ik14)
            out.append(sm)
        if len(out) >= top_n:
            break
    return out
