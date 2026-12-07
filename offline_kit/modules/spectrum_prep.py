"""Offline MS2 Spectrum Preprocessing & Greedy Modified Cosine Similarity."""
from __future__ import annotations

import numpy as np


_C13_DELTA = 1.003354835
_M2_HAL_DELTA = 1.9970499  # 37Cl - 35Cl = 1.997050; 81Br - 79Br = 1.997953; 34S - 32S = 1.995796


def deisotope_ms2_peaks(
    mzs: np.ndarray,
    intensities: np.ndarray,
    iso_tol_da: float = 0.012,
    max_iso_ratio: float = 0.70,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove 13C M+1 (+1.00335 Da) and M+2 (+2.00671 Da) MS2 fragment isotope companions."""
    if len(mzs) <= 1:
        return mzs, intensities
    m = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(intensities, dtype=np.float64)
    ord_m = np.argsort(m)
    m, it = m[ord_m], it[ord_m]
    keep = np.ones(len(m), dtype=bool)
    # Process descending by intensity so strong monoisotopic peaks strip weaker M+1 / M+2 13C satellites
    for idx in np.argsort(-it, kind="mergesort"):
        if not keep[idx]:
            continue
        mz_i = float(m[idx])
        it_i = float(it[idx])
        if it_i <= 0.0:
            continue
        for step, max_r in ((1, max_iso_ratio), (2, 0.35)):
            target = mz_i + step * _C13_DELTA
            lo = int(np.searchsorted(m, target - iso_tol_da, side="left"))
            hi = int(np.searchsorted(m, target + iso_tol_da, side="right"))
            for j in range(lo, hi):
                if j != idx and keep[j] and float(it[j]) <= max_r * it_i:
                    keep[j] = False
    return m[keep], it[keep]


def detect_isotope_m2_signature(
    mzs: np.ndarray,
    intensities: np.ndarray,
    tol_da: float = 0.012,
) -> float:
    """Detect Cl/Br/S-like M+2 (+1.997 Da) fragment isotope companion strength in [0, 1]."""
    if mzs is None or intensities is None or len(mzs) < 2:
        return 0.0
    m = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(intensities, dtype=np.float64)
    v = np.isfinite(m) & np.isfinite(it) & (m > 30.0) & (it > 0.0)
    m, it = m[v], it[v]
    if len(m) < 2:
        return 0.0
    ord_m = np.argsort(m)
    m, it = m[ord_m], it[ord_m]
    mx = float(np.max(it)) + 1e-12
    best = 0.0
    for i in range(len(m)):
        if float(it[i]) < 0.15 * mx:
            continue
        target = float(m[i]) + _M2_HAL_DELTA
        lo = int(np.searchsorted(m, target - tol_da, side="left"))
        hi = int(np.searchsorted(m, target + tol_da, side="right"))
        for j in range(lo, hi):
            ratio = float(it[j]) / float(it[i])
            if 0.18 <= ratio <= 1.05:
                # 37Cl ~ 0.32, 81Br ~ 0.97 -> strong fragment M+2 evidence
                strength = min(1.0, (float(it[i]) / mx) * (0.65 + 0.35 * min(1.0, ratio)))
                if strength > best:
                    best = strength
    return float(best)


def preprocess_ms2_peaks(
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float,
    remove_precursor_da: float = 0.8,
    timstof_ppm_corr: float = -1.5,
    mz_from: float = 10.0,
    mz_to: float = 2000.0,
    min_rel_intensity: float = 0.005,
    merge_tol_da: float = 0.005,
    max_peaks: int = 64,
    deisotope: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean, drift-correct, merge duplicate m/z peaks, optionally deisotope 13C, filter, and normalize."""
    if mzs is None or intensities is None or len(mzs) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    m = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(intensities, dtype=np.float64)
    if len(m) != len(it):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    v = np.isfinite(m) & np.isfinite(it) & (m >= mz_from) & (m <= mz_to) & (it > 0.0)
    if remove_precursor_da > 0.0:
        v &= np.abs(m - float(precursor_mz)) > remove_precursor_da
    m, it = m[v], it[v]
    if len(m) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    if timstof_ppm_corr != 0.0:
        m = m * (1.0 + timstof_ppm_corr * 1e-6)

    # Sort ascending by m/z and merge near-duplicate peaks within merge_tol_da (sum intensity, intensity-weighted m/z)
    o = np.argsort(m)
    m, it = m[o], it[o]
    if merge_tol_da > 0.0 and len(m) > 1:
        merged_m, merged_it = [float(m[0])], [float(it[0])]
        for mv, iv in zip(m[1:], it[1:]):
            if mv - merged_m[-1] <= merge_tol_da:
                tot = merged_it[-1] + float(iv)
                merged_m[-1] = (merged_m[-1] * merged_it[-1] + float(mv) * float(iv)) / tot
                merged_it[-1] = tot
            else:
                merged_m.append(float(mv))
                merged_it.append(float(iv))
        m = np.asarray(merged_m, dtype=np.float64)
        it = np.asarray(merged_it, dtype=np.float64)

    if deisotope and len(m) > 1:
        m, it = deisotope_ms2_peaks(m, it)

    mx = float(it.max())
    if mx <= 1e-12:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    rel = it / mx
    keep = rel >= min_rel_intensity
    m, rel = m[keep], rel[keep]
    if len(m) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    if len(m) > max_peaks:
        tk = np.argpartition(-rel, max_peaks)[:max_peaks]
        m, rel = m[tk], rel[tk]
        o2 = np.argsort(m)
        m, rel = m[o2], rel[o2]
    return m, rel


def greedy_modified_cosine(
    qm: np.ndarray,
    qit: np.ndarray,
    rm: np.ndarray,
    rit: np.ndarray,
    mass_shift: float = 0.0,
    tol_da: float = 0.015,
) -> tuple[float, int]:
    """Exact 1-to-1 greedy modified cosine similarity (direct + neutral-loss-shifted peaks)."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qw = np.sqrt(np.clip(qit, 0.0, None)) * np.power(np.clip(qm, 1.0, None), 0.25)
    rw = np.sqrt(np.clip(rit, 0.0, None)) * np.power(np.clip(rm, 1.0, None), 0.25)
    nq = float(np.linalg.norm(qw))
    nr = float(np.linalg.norm(rw))
    if nq <= 1e-12 or nr <= 1e-12:
        return 0.0, 0
    qw /= nq
    rw /= nr

    pairs = []
    shifts = [0.0] if abs(mass_shift) < 1e-4 else [0.0, float(mass_shift)]
    for sh in shifts:
        for i in range(len(qm)):
            target = qm[i] - sh
            lo = int(np.searchsorted(rm, target - tol_da, side="left"))
            hi = int(np.searchsorted(rm, target + tol_da, side="right"))
            for j in range(lo, hi):
                pairs.append((float(qw[i] * rw[j]), i, j))
    if not pairs:
        return 0.0, 0
    pairs.sort(key=lambda x: -x[0])
    used_q, used_r = set(), set()
    score, n_match = 0.0, 0
    for prod, i, j in pairs:
        if i not in used_q and j not in used_r:
            used_q.add(i)
            used_r.add(j)
            score += prod
            n_match += 1
    return float(min(1.0, score)), n_match


def spectral_entropy(intensities: np.ndarray) -> float:
    """Compute Shannon spectral entropy (Li et al., Nat. Methods 2021)."""
    it = np.asarray(intensities, dtype=np.float64)
    it = it[it > 0.0]
    if len(it) <= 1:
        return 0.0
    p = it / float(np.sum(it))
    return float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))


def spectral_entropy_similarity(
    qm: np.ndarray,
    qit: np.ndarray,
    rm: np.ndarray,
    rit: np.ndarray,
    tol_da: float = 0.02,
    mass_shift: float = 0.0,
) -> float:
    """Unweighted/modified spectral entropy similarity in [0, 1]."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0
    sq = np.sum(qit)
    sr = np.sum(rit)
    if sq <= 1e-12 or sr <= 1e-12:
        return 0.0
    pq = np.asarray(qit, dtype=np.float64) / sq
    pr = np.asarray(rit, dtype=np.float64) / sr

    pairs = []
    shifts = [0.0] if abs(mass_shift) < 1e-4 else [0.0, float(mass_shift)]
    for sh in shifts:
        for i in range(len(qm)):
            target = qm[i] - sh
            lo = int(np.searchsorted(rm, target - tol_da, side="left"))
            hi = int(np.searchsorted(rm, target + tol_da, side="right"))
            for j in range(lo, hi):
                pairs.append((float(pq[i] + pr[j]), i, j))
    if not pairs:
        return 0.0
    pairs.sort(key=lambda x: -x[0])
    used_q, used_r = set(), set()
    s_mix = 0.0
    for _, i, j in pairs:
        if i not in used_q and j not in used_r:
            used_q.add(i)
            used_r.add(j)
            pm = 0.5 * (pq[i] + pr[j])
            s_mix -= pm * float(np.log(max(pm, 1e-12)))
    for i in range(len(pq)):
        if i not in used_q:
            pm = 0.5 * pq[i]
            s_mix -= pm * float(np.log(max(pm, 1e-12)))
    for j in range(len(pr)):
        if j not in used_r:
            pm = 0.5 * pr[j]
            s_mix -= pm * float(np.log(max(pm, 1e-12)))
    sq_ent = spectral_entropy(pq)
    sr_ent = spectral_entropy(pr)
    sim = 1.0 - (2.0 * s_mix - sq_ent - sr_ent) / float(np.log(4.0))
    return float(np.clip(sim, 0.0, 1.0))


def merge_multi_ce_with_repro(
    spectra: list[tuple[np.ndarray, np.ndarray]],
    precursor_mz: float,
    merge_tol_da: float = 0.015,
    max_peaks: int = 48,
    timstof_ppm_corr: float = -1.5,
    deisotope: bool = True,
    quality_weights: list[float] | tuple[float, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge up to 8 collision-energy spectra and return (mzs, rel_intensities, scan_counts)."""
    if not spectra:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    bins: list[list[float]] = []  # [mean_mz, sum_it, count]
    for s_idx, (mzs, its) in enumerate(spectra[:8]):
        qw = 1.0
        if quality_weights is not None and s_idx < len(quality_weights):
            qw = max(0.2, min(3.0, float(quality_weights[s_idx])))
        pm, pi = preprocess_ms2_peaks(
            mzs, its, precursor_mz, timstof_ppm_corr=timstof_ppm_corr, max_peaks=max_peaks, deisotope=deisotope
        )
        seen_bin_this_scan: set[int] = set()
        for m, it in zip(pm, pi):
            it_w = float(it) * qw
            placed = False
            for bi, b in enumerate(bins):
                if abs(b[0] - m) <= merge_tol_da:
                    if bi not in seen_bin_this_scan:
                        b[2] += 1.0
                        seen_bin_this_scan.add(bi)
                    b[0] = (b[0] * b[1] + float(m) * it_w) / max(b[1] + it_w, 1e-12)
                    b[1] += it_w
                    placed = True
                    break
            if not placed:
                bins.append([float(m), it_w, 1.0])
                seen_bin_this_scan.add(len(bins) - 1)
    if not bins:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    # Reproducibility boost for peaks observed across multiple collision energies
    m_arr = np.array([b[0] for b in bins], dtype=np.float64)
    i_arr = np.array([b[1] * (1.0 + 0.15 * (b[2] - 1.0)) for b in bins], dtype=np.float64)
    c_arr = np.array([b[2] for b in bins], dtype=np.float64)
    if len(m_arr) > max_peaks:
        keep = np.argsort(-i_arr)[:max_peaks]
        m_arr, i_arr, c_arr = m_arr[keep], i_arr[keep], c_arr[keep]
    ord_m = np.argsort(m_arr)
    m_arr, i_arr, c_arr = m_arr[ord_m], i_arr[ord_m], c_arr[ord_m]
    i_arr /= max(float(np.max(i_arr)), 1e-12)
    return m_arr, i_arr, c_arr


def merge_multi_ce_spectra(
    spectra: list[tuple[np.ndarray, np.ndarray]],
    precursor_mz: float,
    merge_tol_da: float = 0.015,
    max_peaks: int = 48,
    timstof_ppm_corr: float = -1.5,
    deisotope: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge up to 8 collision-energy spectra with cross-CE reproducibility boost."""
    m_arr, i_arr, _ = merge_multi_ce_with_repro(
        spectra,
        precursor_mz=precursor_mz,
        merge_tol_da=merge_tol_da,
        max_peaks=max_peaks,
        timstof_ppm_corr=timstof_ppm_corr,
        deisotope=deisotope,
    )
    return m_arr, i_arr


