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
