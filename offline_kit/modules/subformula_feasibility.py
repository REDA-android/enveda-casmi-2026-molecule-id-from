"""Subformula Mass-Feasibility, FSA Fragment-Cascade MDRs & Formula Posterior (100% Offline).

Implements:
  - Exact subformula enumeration F' <= F(C) with RDBE >= -0.5 and +/- 2H rearrangement
    tolerance (NO odd-carbon step bug on C>=31 natural products, up to 8 heavy elements).
  - Adduct-aware fragment ion mass shifts (protonated/deprotonated, radical ions,
    sodiated [F+Na]+ for [M+Na]+, potassiated [F+K]+ for [M+K]+, [F+Cl]- for [M+Cl]-).
  - Candidate-relative peak coverage (MassSpecGym v1.5 audit, Nov 2026), tight 5 ppm
    precision, and FSA-style Molecular/Fragment-to-Daughter MDR cascade consistency
    (PMC12669256, Dec 2025).
  - Zero-popularity Precursor Exact-Mass Gaussian + Formula Feasibility Posterior.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .adduct_physics import adduct_ppm_error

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
_NA_MASS = 22.989769282
_K_MASS = 38.963706486
_CL_MASS = 34.968852682
_NH4_MASS = 18.034374133  # N + 4*H
_HCOO_MASS = 44.997654272  # C + H + 2*O
_HAC_MASS = 59.013304336   # C2 + H3 + 2*O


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

    # Heavy elements sorted ascending by max count so rare elements (halogens/P/S/N) are never dropped
    heavies = sorted(
        [(el, cnt[el], _ELEM_MASS[el]) for el in cnt if el != "H"],
        key=lambda x: x[1],
    )
    if len(heavies) > 8:
        heavies = heavies[:8]

    combos: list[tuple[float, int, int, int, int]] = [(0.0, 0, 0, 0, 0)]  # (mass, C, N, hal, P)
    for el, max_c, m_el in heavies:
        next_c: list[tuple[float, int, int, int, int]] = []
        c_inc = 1 if el == "C" else 0
        n_inc = 1 if el == "N" else 0
        hal_inc = 1 if el in ("F", "Cl", "Br", "I") else 0
        p_inc = 1 if el == "P" else 0
        for base_m, c_n, n_n, hal_n, p_n in combos:
            for k in range(0, max_c + 1):
                next_c.append((
                    base_m + k * m_el,
                    c_n + k * c_inc,
                    n_n + k * n_inc,
                    hal_n + k * hal_inc,
                    p_n + k * p_inc,
                ))
                if len(next_c) >= 65000:
                    break
            if len(next_c) >= 65000:
                break
        combos = next_c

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


def _candidate_ion_shifts(ion_mode: int, adduct: str | None) -> list[float]:
    """Return neutral-mass shifts (obs_mz + shift = neutral fragment mass) for adduct."""
    add_u = str(adduct or "").upper()
    if ion_mode >= 0:
        shifts = [-_H_MASS + _E_MASS, _E_MASS]  # [F+H]+ and radical [F]+.
        if "NH4" in add_u:
            shifts.append(-_NH4_MASS + _E_MASS)
        if "NA" in add_u:
            shifts.append(-_NA_MASS + _E_MASS)
        if "K" in add_u:
            shifts.append(-_K_MASS + _E_MASS)
        return shifts
    shifts = [_H_MASS - _E_MASS, -_E_MASS]  # [F-H]- and radical [F]-.
    if "CL" in add_u:
        shifts.append(-_CL_MASS - _E_MASS)
    if "FA" in add_u or "CH2O2" in add_u or "HCOO" in add_u:
        shifts.append(-_HCOO_MASS - _E_MASS)
    if "HAC" in add_u or "C2H4O2" in add_u or "OAC" in add_u:
        shifts.append(-_HAC_MASS - _E_MASS)
    return shifts


def _match_submass(sub_masses: np.ndarray, target_m: float, tol: float) -> tuple[bool, float]:
    if target_m <= 0.0 or len(sub_masses) == 0:
        return False, 1e9
    pos = int(np.searchsorted(sub_masses, target_m - tol, side="left"))
    best_err = 1e9
    if pos < len(sub_masses):
        best_err = min(best_err, abs(float(sub_masses[pos]) - target_m))
    if pos > 0:
        best_err = min(best_err, abs(float(sub_masses[pos - 1]) - target_m))
    return best_err <= tol, best_err


def score_subformula_feasibility(
    mol_or_smiles: Any,
    precursor_mz: float,
    ms2_mzs: np.ndarray,
    ms2_intens: np.ndarray,
    ion_mode: int = 1,
    tol_ppm: float = 12.0,
    adduct: str | None = None,
    repro_counts: np.ndarray | None = None,
) -> dict[str, float]:
    """Score MS2 subformula mass-feasibility, candidate-relative coverage, tight 5ppm, & MDR cascade."""
    mol = Chem.MolFromSmiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    if mol is None or ms2_mzs is None or len(ms2_mzs) == 0:
        return {
            "subform_cov": 0.0,
            "subform_rel_cov": 0.0,
            "subform_tight_5ppm": 0.0,
            "subform_mdr_score": 0.0,
            "multi_ce_repro_cov": 0.0,
            "unexplained_major": 1.0,
            "subform_score": -1.0,
        }

    formula = rdMolDescriptors.CalcMolFormula(mol)
    sub_masses = _enumerate_subformula_masses(formula, max_h_shift=2)
    if len(sub_masses) == 0:
        return {
            "subform_cov": 0.0,
            "subform_rel_cov": 0.0,
            "subform_tight_5ppm": 0.0,
            "subform_mdr_score": 0.0,
            "multi_ce_repro_cov": 0.0,
            "unexplained_major": 1.0,
            "subform_score": -1.0,
        }

    mzs_arr = np.asarray(ms2_mzs, dtype=np.float64)
    its_arr = np.asarray(ms2_intens, dtype=np.float64)
    valid = np.isfinite(mzs_arr) & np.isfinite(its_arr) & (mzs_arr > 0.0) & (its_arr > 0.0)
    if precursor_mz > 0.0:
        valid &= np.abs(mzs_arr - float(precursor_mz)) > 0.8
    mzs_arr = mzs_arr[valid]
    its_arr = its_arr[valid]
    rep_arr = np.asarray(repro_counts, dtype=np.float64)[valid] if (repro_counts is not None and len(repro_counts) == len(valid)) else None
    if len(mzs_arr) == 0:
        return {
            "subform_cov": 0.0,
            "subform_rel_cov": 0.0,
            "subform_tight_5ppm": 0.0,
            "subform_mdr_score": 0.0,
            "multi_ce_repro_cov": 0.0,
            "unexplained_major": 0.0,
            "subform_score": 0.0,
        }

    shifts = _candidate_ion_shifts(ion_mode=int(ion_mode), adduct=adduct)
    tot_it = float(np.sum(its_arr)) + 1e-12
    matched_it = 0.0
    tight_it = 0.0
    unexp_major_it = 0.0
    repro_tot = 0.0
    repro_matched = 0.0
    top5_idx = set(np.argsort(-its_arr)[:5].tolist())
    explained_neutrals: list[float] = []

    for idx_p, (mz_v, it_v) in enumerate(zip(mzs_arr, its_arr)):
        is_repro = bool(rep_arr is not None and rep_arr[idx_p] >= 2.0)
        if is_repro:
            repro_tot += float(it_v)
        tol12 = max(0.003, float(mz_v) * float(tol_ppm) * 1e-6)
        tol5 = max(0.0018, float(mz_v) * 5.0 * 1e-6)
        best_ok = False
        best_tight = False
        best_err = 1e9
        best_om = -1.0
        for sh in shifts:
            om = float(mz_v) + sh
            ok, err = _match_submass(sub_masses, om, tol12)
            if ok:
                best_ok = True
                if err <= tol5:
                    best_tight = True
                if err < best_err:
                    best_err = err
                    best_om = om
        if best_ok:
            matched_it += float(it_v)
            if best_tight:
                tight_it += float(it_v)
            if is_repro:
                repro_matched += float(it_v)
            if best_om > 12.0:
                explained_neutrals.append(best_om)
        elif idx_p in top5_idx:
            unexp_major_it += float(it_v)

    cov = matched_it / tot_it
    tight_5ppm = tight_it / tot_it
    repro_cov = (repro_matched / repro_tot) if repro_tot > 1e-12 else cov
    unexp_major = unexp_major_it / (float(np.sum(its_arr[list(top5_idx)])) + 1e-12)

    # FSA-inspired Fragment-to-Fragment MDR cascade check:
    # For pairs of explained fragment neutrals (hi > lo + 12 Da), check whether (hi - lo) is itself
    # a plausible subformula mass loss inside F(C)!
    mdr_score = 0.0
    if len(explained_neutrals) >= 2:
        en_sorted = sorted(set(round(x, 4) for x in explained_neutrals))[-12:]
        n_pairs = 0
        n_mdr_ok = 0
        for i in range(len(en_sorted)):
            for j in range(i + 1, len(en_sorted)):
                dm = en_sorted[j] - en_sorted[i]
                if dm <= 12.0:
                    continue
                n_pairs += 1
                ok_dm, _ = _match_submass(sub_masses, dm, max(0.004, dm * float(tol_ppm) * 1e-6))
                if ok_dm:
                    n_mdr_ok += 1
        if n_pairs > 0:
            mdr_score = float(n_mdr_ok / n_pairs)

    n_heavy = max(1, mol.GetNumHeavyAtoms())
    rel_cov = cov / (1.0 + 0.04 * max(0, n_heavy - 12))
    score = 1.35 * cov + 0.45 * rel_cov + 0.35 * tight_5ppm + 0.25 * mdr_score - 1.2 * unexp_major
    return {
        "subform_cov": float(cov),
        "subform_rel_cov": float(rel_cov),
        "subform_tight_5ppm": float(tight_5ppm),
        "subform_mdr_score": float(mdr_score),
        "multi_ce_repro_cov": float(repro_cov),
        "unexplained_major": float(unexp_major),
        "subform_score": float(score),
    }


def compute_formula_posterior(
    candidate_smiles: Sequence[str],
    precursor_mz: float,
    adduct: str,
    subform_scores: Sequence[float],
    expert_priors: Sequence[float] | None = None,
    timstof_ppm_corr: float = -1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute zero-pop (prec_ppm_gauss, form_subform_post) across candidate structures."""
    n = len(candidate_smiles)
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z.copy()

    ppm_gauss = np.full(n, 0.5, dtype=np.float64)
    formulas: list[str] = []
    for i, smi in enumerate(candidate_smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            formulas.append("")
            continue
        formulas.append(rdMolDescriptors.CalcMolFormula(mol))
        ex_m = float(rdMolDescriptors.CalcExactMolWt(mol))
        err_ppm = adduct_ppm_error(ex_m, float(precursor_mz), str(adduct), timstof_ppm_corr=float(timstof_ppm_corr))
        if err_ppm is not None and np.isfinite(err_ppm):
            ppm_gauss[i] = float(np.exp(-0.5 * (min(abs(float(err_ppm)), 30.0) / 3.5) ** 2))

    sf_arr = np.asarray(subform_scores, dtype=np.float64)
    ep_arr = np.asarray(expert_priors, dtype=np.float64) if expert_priors is not None else np.zeros(n, dtype=np.float64)
    logits = np.clip(1.5 * sf_arr + 0.8 * ppm_gauss + 0.4 * ep_arr, -10.0, 10.0)
    w = np.exp(logits - float(np.max(logits)))
    w_sum = float(np.sum(w)) + 1e-12

    fg: dict[str, list[int]] = {}
    for idx, fm in enumerate(formulas):
        if fm:
            fg.setdefault(fm, []).append(idx)

    form_post = np.zeros(n, dtype=np.float64)
    for locs in fg.values():
        lp = np.asarray(locs, dtype=np.int64)
        form_post[lp] = float(np.sum(w[lp]) / w_sum)
    return ppm_gauss, form_post


def score_multi_ce_consistency(
    mol_or_smiles: Any,
    precursor_mz: float,
    spectra: Sequence[tuple[np.ndarray, np.ndarray]],
    ion_mode: int = 1,
    tol_ppm: float = 12.0,
    adduct: str | None = None,
    timstof_ppm_corr: float = 0.0,
) -> float:
    """Measure per-CE subformula fit stability across individual collision-energy scans (0..1+).

    Returns `0.55 * mean_ce_cov + 0.45 * min_ce_cov` across up to 3 richest CE scans,
    penalizing decoys that only explain noise peaks merged from a single spurious scan.
    """
    if not spectra:
        return 0.0
    pmz_cal = float(precursor_mz) * (1.0 + float(timstof_ppm_corr) * 1e-6)
    covs: list[float] = []
    for rm, ri in list(spectra)[:4]:
        m_arr = np.asarray(rm, dtype=np.float64)
        i_arr = np.asarray(ri, dtype=np.float64)
        if len(m_arr) < 3 or len(m_arr) != len(i_arr):
            continue
        if float(timstof_ppm_corr) != 0.0:
            m_arr = m_arr * (1.0 + float(timstof_ppm_corr) * 1e-6)
        sf = score_subformula_feasibility(
            mol_or_smiles,
            precursor_mz=pmz_cal,
            ms2_mzs=m_arr,
            ms2_intens=i_arr,
            ion_mode=int(ion_mode),
            tol_ppm=float(tol_ppm),
            adduct=adduct,
        )
        covs.append(max(0.0, float(sf["subform_cov"]) - 0.5 * float(sf["unexplained_major"])))
        if len(covs) >= 3:
            break
    if not covs:
        return 0.0
    return float(0.55 * np.mean(covs) + 0.45 * np.min(covs))


def compute_multi_adduct_ppm_gauss(
    candidate_smiles: Sequence[str],
    adduct_mz_pairs: Sequence[tuple[float, str, float, float]],
) -> np.ndarray:
    """Joint exact-mass compatibility across all observed adduct species `(pmz, adduct, quality_w, drift_ppm)`."""
    n = len(candidate_smiles)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if not adduct_mz_pairs:
        return np.full(n, 0.5, dtype=np.float64)

    out = np.full(n, 0.5, dtype=np.float64)
    for i, smi in enumerate(candidate_smiles):
        mol = Chem.MolFromSmiles(str(smi)) if not isinstance(smi, Chem.Mol) else smi
        if mol is None:
            continue
        ex_m = float(rdMolDescriptors.CalcExactMolWt(mol))
        w_sum = 0.0
        g_sum = 0.0
        g_min = 1.0
        n_ok = 0
        for pmz, add_s, qw, drift_ppm in adduct_mz_pairs:
            err_ppm = adduct_ppm_error(ex_m, float(pmz), str(add_s), timstof_ppm_corr=float(drift_ppm))
            if err_ppm is None or not np.isfinite(err_ppm):
                continue
            g = float(np.exp(-0.5 * (min(abs(float(err_ppm)), 30.0) / 3.5) ** 2))
            w = max(0.1, float(qw))
            g_sum += w * g
            w_sum += w
            if g < g_min:
                g_min = g
            n_ok += 1
        if n_ok > 0 and w_sum > 0.0:
            w_mean = g_sum / w_sum
            out[i] = float(0.65 * w_mean + 0.35 * g_min) if n_ok >= 2 else float(w_mean)
    return np.nan_to_num(out, nan=0.5, posinf=1.0, neginf=0.0)

