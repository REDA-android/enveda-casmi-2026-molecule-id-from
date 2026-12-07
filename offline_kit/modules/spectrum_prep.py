"""Offline MS2 Spectrum Preprocessing & Greedy Modified Cosine Similarity."""
from __future__ import annotations

import numpy as np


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
) -> tuple[np.ndarray, np.ndarray]:
    """Clean, drift-correct, merge duplicate m/z peaks, filter, and normalize an MS2 spectrum."""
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge up to 8 collision-energy spectra and return (mzs, rel_intensities, scan_counts)."""
    if not spectra:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    bins: list[list[float]] = []  # [mean_mz, sum_it, count]
    for mzs, its in spectra[:8]:
        pm, pi = preprocess_ms2_peaks(
            mzs, its, precursor_mz, timstof_ppm_corr=timstof_ppm_corr, max_peaks=max_peaks
        )
        seen_bin_this_scan: set[int] = set()
        for m, it in zip(pm, pi):
            placed = False
            for bi, b in enumerate(bins):
                if abs(b[0] - m) <= merge_tol_da:
                    if bi not in seen_bin_this_scan:
                        b[2] += 1.0
                        seen_bin_this_scan.add(bi)
                    b[0] = (b[0] * b[1] + float(m) * float(it)) / max(b[1] + float(it), 1e-12)
                    b[1] += float(it)
                    placed = True
                    break
            if not placed:
                bins.append([float(m), float(it), 1.0])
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
) -> tuple[np.ndarray, np.ndarray]:
    """Merge up to 8 collision-energy spectra with cross-CE reproducibility boost."""
    m_arr, i_arr, _ = merge_multi_ce_with_repro(
        spectra,
        precursor_mz=precursor_mz,
        merge_tol_da=merge_tol_da,
        max_peaks=max_peaks,
        timstof_ppm_corr=timstof_ppm_corr,
    )
    return m_arr, i_arr

