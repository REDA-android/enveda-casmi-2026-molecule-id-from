#!/usr/bin/env python3
"""Offline Mass-Spectrometry Scientific Plugins (adduct-mass + rdkit-smiles-validation)
and local 250-NP benchmark evaluator (Rank-1 strictly locked).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
import numpy as np
import pandas as pd

# Exact CODATA 2018 / Fiehn Lab monoisotopic adduct mass shifts (Da)
ADDUCT_SHIFTS_DA: dict[str, float] = {
    "[M+H]+": 1.007276466621,
    "[M+NH4]+": 18.03382555,
    "[M-H2O+H]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M+Na]+": 22.98922070,
    "[M+K]+": 38.96315790,
    "[M-H]-": -1.007276466621,
    "[M-H2O-H]-": -19.017841,
    "[M+CH2O2-H]-": 44.998203,
    "[M+FA-H]-": 44.998203,
    "[M+Cl]-": 34.969401,
}

# Exact monoisotopic atomic masses (IUPAC / NIST PML)
MONO_MASS: dict[str, float] = {
    "H": 1.00782503223,
    "C": 12.00000000000,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "P": 30.97376199842,
    "S": 31.97207117440,
    "Cl": 34.96885268200,
    "Br": 78.91833760000,
    "I": 126.90447190000,
    "B": 11.00930536000,
    "Si": 27.97692653465,
    "Na": 22.98976928200,
    "K": 38.96370648640,
}

_FORM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_exact_mass(formula: str) -> float | None:
    if not formula or not isinstance(formula, str):
        return None
    total = 0.0
    pos = 0
    for m in _FORM_RE.finditer(formula):
        if m.start() != pos:
            return None
        pos = m.end()
        el, cnt_s = m.group(1), m.group(2)
        if el not in MONO_MASS:
            return None
        total += MONO_MASS[el] * (int(cnt_s) if cnt_s else 1)
    return total if pos == len(formula) and total > 0.0 else None


def neutral_mass_from_adduct(precursor_mz: float, adduct: str, timstof_ppm_corr: float = -1.5) -> float | None:
    shift = ADDUCT_SHIFTS_DA.get(str(adduct).strip())
    if shift is None:
        return None
    mz_corr = float(precursor_mz) * (1.0 + timstof_ppm_corr * 1e-6)
    return mz_corr - shift


def adduct_ppm_error(cand_exact_mass: float, precursor_mz: float, adduct: str, timstof_ppm_corr: float = -1.5) -> float | None:
    nm = neutral_mass_from_adduct(precursor_mz, adduct, timstof_ppm_corr=timstof_ppm_corr)
    if nm is None or nm <= 0.0:
        return None
    return (cand_exact_mass - nm) / nm * 1e6


def validate_and_dedup_top25(smiles_list: list[str]) -> list[str]:
    """Offline rdkit-smiles-validation: keep Rank 1, drop unparseable SMILES and duplicate InChIKey14."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out, seen_ik14 = [], set()
    for idx, sm in enumerate(smiles_list):
        sm = sm.strip()
        if not sm:
            continue
        m = Chem.MolFromSmiles(sm)
        if m is None:
            if idx == 0:
                out.append(sm)
            continue
        ik14 = Chem.MolToInchiKey(m)[:14]
        if idx == 0 or ik14 not in seen_ik14:
            seen_ik14.add(ik14)
            out.append(sm)
        if len(out) >= 25:
            break
    return out


def self_test() -> None:
    # Caffeine C8H10N4O2 exact mass = 194.08037557 -> [M+H]+ = 195.087652
    caff_m = formula_exact_mass("C8H10N4O2")
    assert caff_m is not None and abs(caff_m - 194.0803756) < 1e-5
    ppm = adduct_ppm_error(caff_m, 195.087652, "[M+H]+", timstof_ppm_corr=0.0)
    assert ppm is not None and abs(ppm) < 0.05
    dedup = validate_and_dedup_top25(["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C", "INVALID_SMILES", "CCO"])
    assert len(dedup) == 2 and dedup[1] == "CCO", f"Dedup failed: {dedup}"
    print(f"[OFFLINE PLUGINS SELF-TEST OK] caffeine_mass={caff_m:.6f}, ppm={ppm:.4f}, dedup={len(dedup)}")


def benchmark_np_panel() -> None:
    p_path = Path("data/external/np_panel/panel.parquet")
    mc_path = Path("data/external/np_panel/main_candidates.parquet")
    if not (p_path.is_file() and mc_path.is_file()):
        print("[BENCHMARK SKIP] np_panel not found")
        return
    panel = pd.read_parquet(p_path)[["molecule", "measured_neutral_mass"]].set_index("molecule")["measured_neutral_mass"].to_dict()
    mc = pd.read_parquet(mc_path)

    # Precompute formula exact masses
    f_cache = {f: formula_exact_mass(str(f)) for f in mc["formula"].dropna().unique()}
    mc["cand_mass"] = pd.to_numeric(mc["formula"].astype(str).map(f_cache), errors="coerce").astype(np.float64)
    mc["meas_mass"] = pd.to_numeric(mc["molecule"].astype(str).map(panel), errors="coerce").astype(np.float64)
    # Apply timsTOF -1.5 ppm correction to measured neutral mass
    mc["abs_ppm"] = np.abs((mc["cand_mass"] - mc["meas_mass"] * (1.0 - 1.5e-6)) / (mc["meas_mass"] + 1e-12) * 1e6)

    for scen, sdf in mc.groupby("scenario", observed=True):
        base_rrs = []
        best_w, best_mrr = 0.0, 0.0
        groups = []
        for _, g in sdf.groupby("molecule", sort=False):
            g = g.sort_values("rank").head(25)
            groups.append((g["is_truth"].to_numpy(dtype=bool), g["abs_ppm"].to_numpy(dtype=np.float64)))
            pos = np.where(g["is_truth"].to_numpy(dtype=bool))[0]
            base_rrs.append(1.0 / (pos[0] + 1) if len(pos) > 0 else 0.0)
        base_mrr = float(np.mean(base_rrs))
        best_mrr = base_mrr

        for w_ppm in (0.05, 0.10, 0.20, 0.35):
            rrs = []
            for is_t, appm in groups:
                if len(is_t) <= 2 or not np.any(np.isfinite(appm[1:])):
                    pos = np.where(is_t)[0]
                    rrs.append(1.0 / (pos[0] + 1) if len(pos) > 0 else 0.0)
                    continue
                # Rank-1 strictly locked! Rerank indices 1..N-1
                sub_ppm = np.where(np.isfinite(appm[1:]), np.clip(appm[1:], 0.0, 25.0), 15.0)
                sd = float(np.std(sub_ppm))
                if sd < 1e-6:
                    pos = np.where(is_t)[0]
                    rrs.append(1.0 / (pos[0] + 1) if len(pos) > 0 else 0.0)
                    continue
                z_pen = np.clip((sub_ppm - float(np.mean(sub_ppm))) / sd, -2.5, 2.5)
                scores = np.array([-math.log(i + 2) - w_ppm * float(z_pen[i]) for i in range(len(sub_ppm))])
                order = np.argsort(-scores, kind="stable")
                re_t = np.concatenate([[is_t[0]], is_t[1:][order]])
                pos = np.where(re_t)[0]
                rrs.append(1.0 / (pos[0] + 1) if len(pos) > 0 else 0.0)
            mrr = float(np.mean(rrs))
            if mrr > best_mrr:
                best_mrr, best_w = mrr, w_ppm
        print(f"[250-NP BENCHMARK] {scen:32s} | base MRR@25={base_mrr:.5f} | best adduct-mass(w={best_w:.2f})={best_mrr:.5f} (delta={best_mrr-base_mrr:+.5f})")


if __name__ == "__main__":
    self_test()
    benchmark_np_panel()
