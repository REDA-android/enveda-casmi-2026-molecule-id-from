"""Offline ESI Adduct Mass & Formula Exact Mass Physics (49-adduct catalogue)."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from offline_kit import TABLES_DIR

_FORM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_EXTRA_ALIASES = {
    "[M+CH2O2-H]-": "[M+FA-H]-",
    "[2M+CH2O2-H]-": "[2M+FA-H]-",
    "[M+C2H4O2-H]-": "[M+Hac-H]-",
    "[M+H]1+": "[M+H]+",
    "[M-H]1-": "[M-H]-",
}


@lru_cache(maxsize=1)
def load_atomic_masses() -> dict[str, float]:
    data = json.loads((TABLES_DIR / "atomic_masses_iupac.json").read_text(encoding="utf-8"))
    return {k: float(v) for k, v in data["elements"].items()}


@lru_cache(maxsize=1)
def load_adduct_catalogue() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    data = json.loads((TABLES_DIR / "adducts_49.json").read_text(encoding="utf-8"))
    by_name = {entry["adduct"]: entry for entry in data["adducts"]}
    aliases = dict(data.get("aliases", {}))
    aliases.update(_EXTRA_ALIASES)
    return by_name, aliases


def normalize_adduct_name(adduct: str) -> str | None:
    if not adduct:
        return None
    s = str(adduct).strip().replace(" ", "").replace("−", "-")
    if s.endswith(("*", "•")):
        s = s[:-1]
    by_name, aliases = load_adduct_catalogue()
    if s in by_name:
        return s
    if s in aliases and aliases[s] in by_name:
        return aliases[s]
    return None


def neutral_mass_from_adduct(precursor_mz: float, adduct: str, timstof_ppm_corr: float = -1.5) -> float | None:
    canon = normalize_adduct_name(adduct)
    if canon is None:
        return None
    by_name, _ = load_adduct_catalogue()
    entry = by_name[canon]
    mz_corr = float(precursor_mz) * (1.0 + timstof_ppm_corr * 1e-6)
    z = abs(int(entry["precursor_charge"]))
    mult = int(entry["mult"])
    delta = float(entry["mass_delta"])
    nm = (mz_corr * z - delta) / mult
    return nm if nm > 0.0 else None


def precursor_mz_from_neutral(neutral_mass: float, adduct: str) -> float | None:
    canon = normalize_adduct_name(adduct)
    if canon is None or neutral_mass <= 0.0:
        return None
    by_name, _ = load_adduct_catalogue()
    entry = by_name[canon]
    z = abs(int(entry["precursor_charge"]))
    mult = int(entry["mult"])
    delta = float(entry["mass_delta"])
    mz = (mult * float(neutral_mass) + delta) / z
    return mz if mz > 0.0 else None


def formula_exact_mass(formula: str) -> float | None:
    if not formula or not isinstance(formula, str):
        return None
    masses = load_atomic_masses()
    total = 0.0
    pos = 0
    for m in _FORM_RE.finditer(formula):
        if m.start() != pos:
            return None
        pos = m.end()
        el, cnt_s = m.group(1), m.group(2)
        if el not in masses:
            return None
        total += masses[el] * (int(cnt_s) if cnt_s else 1)
    return total if pos == len(formula) and total > 0.0 else None


def adduct_ppm_error(
    cand_exact_mass: float,
    precursor_mz: float,
    adduct: str,
    timstof_ppm_corr: float = -1.5,
) -> float | None:
    nm = neutral_mass_from_adduct(precursor_mz, adduct, timstof_ppm_corr=timstof_ppm_corr)
    if nm is None or nm <= 0.0:
        return None
    return (float(cand_exact_mass) - nm) / nm * 1e6


_ADDUCT_CHEM_PATTS: dict[str, tuple[str, ...]] | None = None


def _get_adduct_chem_patts():
    global _ADDUCT_CHEM_PATTS
    if _ADDUCT_CHEM_PATTS is not None:
        return _ADDUCT_CHEM_PATTS
    from rdkit import Chem

    raw = {
        "aliph_oh": ("[CX4][OX2H1]", "[OX2H1]"),
        "acid": ("[CX3](=O)[OX2H1,OX1-]", "c[OX2H1]", "[SX4](=O)(=O)[OX2H1,OX1-]", "[PX4](=O)[OX2H1,OX1-]"),
        "base_n": ("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O)]", "[nX2]", "[NX4+]"),
        "o_coord": ("[CX3](=O)", "[OX2]([#6])[#6]", "[OX2H1]"),
    }
    compiled: dict[str, list[Any]] = {}
    for k, smarts_list in raw.items():
        compiled[k] = [p for p in (Chem.MolFromSmarts(s) for s in smarts_list) if p is not None]
    _ADDUCT_CHEM_PATTS = compiled  # type: ignore[assignment]
    return _ADDUCT_CHEM_PATTS


def score_adduct_chemical_prior(
    mol_or_smiles: Any,
    observed_adducts: list[str] | tuple[str, ...],
) -> float:
    """Zero-pop structural compatibility with observed adduct species (water-loss, Na/NH4/K, dual polarity)."""
    from rdkit import Chem

    mol = mol_or_smiles if isinstance(mol_or_smiles, Chem.Mol) else Chem.MolFromSmiles(str(mol_or_smiles))
    if mol is None or not observed_adducts:
        return 0.0
    patts = _get_adduct_chem_patts()
    has_oh = any(mol.HasSubstructMatch(p) for p in patts["aliph_oh"])
    has_acid = any(mol.HasSubstructMatch(p) for p in patts["acid"])
    has_base = any(mol.HasSubstructMatch(p) for p in patts["base_n"])
    has_o = any(mol.HasSubstructMatch(p) for p in patts["o_coord"]) or any(a.GetAtomicNum() == 8 for a in mol.GetAtoms())

    adds_norm = [normalize_adduct_name(str(a)) or str(a).strip() for a in observed_adducts if str(a).strip()]
    has_pos = any(a.endswith("+") for a in adds_norm)
    has_neg = any(a.endswith("-") for a in adds_norm)
    has_h2o_loss = any("H2O" in a for a in adds_norm)
    has_salt_nh4 = any(any(t in a for t in ("[M+Na]+", "[M+K]+", "[M+NH4]+")) for a in adds_norm)

    score = 0.0
    if has_h2o_loss:
        score += 0.35 if has_oh else -0.35
    if has_salt_nh4:
        score += 0.25 if has_o else -0.30
    if has_pos and has_neg:
        # Observed in BOTH ESI+ and ESI- -> amphoteric or dual O/N heteroatom structures strongly favored
        if (has_acid or has_o) and (has_base or any(a.GetAtomicNum() == 7 for a in mol.GetAtoms())):
            score += 0.35
        elif not has_o and not has_base:
            score -= 0.30
    return float(max(-0.5, min(1.0, score)))

