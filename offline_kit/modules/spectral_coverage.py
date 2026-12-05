"""Offline Spectral Coverage & Asymmetric Unexplained-Major-Peak Penalty."""
from __future__ import annotations

import numpy as np


def compute_asymmetric_coverage(
    obs_mzs: np.ndarray,
    obs_rel_ints: np.ndarray,
    explained_mzs: np.ndarray,
    tol_ppm: float = 10.0,
    tol_da: float = 0.004,
    major_peak_thresh: float = 0.10,
    major_penalty_weight: float = 1.5,
) -> dict[str, float]:
    """Compute peak count coverage, intensity coverage, and asymmetric penalty for unexplained major peaks."""
    if len(obs_mzs) == 0:
        return {
            "coverage_count_ratio": 0.0,
            "coverage_intensity_ratio": 0.0,
            "unexplained_major_intensity": 0.0,
            "asymmetric_score": 0.0,
        }
    om = np.asarray(obs_mzs, dtype=np.float64)
    oi = np.asarray(obs_rel_ints, dtype=np.float64)
    em = np.sort(np.asarray(explained_mzs, dtype=np.float64)) if len(explained_mzs) > 0 else np.empty(0, dtype=np.float64)

    tot_it = float(np.sum(oi)) + 1e-12
    matched_cnt = 0
    matched_it = 0.0
    unexpl_major_it = 0.0
    for mz, it in zip(om, oi):
        tol = max(tol_da, mz * tol_ppm * 1e-6)
        matched = False
        if len(em) > 0:
            idx = int(np.searchsorted(em, mz))
            if idx < len(em) and abs(em[idx] - mz) <= tol:
                matched = True
            elif idx > 0 and abs(em[idx - 1] - mz) <= tol:
                matched = True
        if matched:
            matched_cnt += 1
            matched_it += float(it)
        elif float(it) >= major_peak_thresh:
            unexpl_major_it += float(it)

    cnt_ratio = float(matched_cnt / len(om))
    int_ratio = float(matched_it / tot_it)
    unexpl_major_frac = float(unexpl_major_it / tot_it)
    # Asymmetric score: rewards explained intensity, penalizes unexplained major query peaks harder
    asym = int_ratio - major_penalty_weight * unexpl_major_frac
    return {
        "coverage_count_ratio": cnt_ratio,
        "coverage_intensity_ratio": int_ratio,
        "unexplained_major_intensity": unexpl_major_frac,
        "asymmetric_score": float(asym),
    }
