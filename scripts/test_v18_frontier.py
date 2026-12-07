#!/usr/bin/env python3
"""Strict 100% Offline Verification Gate for TITAN v18 Frontier Modules (`socket.connect` blocked)."""
from __future__ import annotations

import socket
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    orig_conn = socket.socket.connect
    orig_create = socket.create_connection

    def _blk(*a, **kw):
        raise RuntimeError("OFFLINE VIOLATION: outbound network call attempted!")

    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        from offline_kit.modules import (
            compute_rank_stability_features,
            merge_multi_ce_spectra,
            score_subformula_feasibility,
            spectral_entropy,
            spectral_entropy_similarity,
            support_gated_rerank,
            tautomer_metric_key,
            validate_and_dedup_top25,
        )

        # 1. Tautomer-canonical + stereo-stripped InChIKey14 dedup
        k1 = tautomer_metric_key("OC1=CC(=O)CC1")   # enol
        k2 = tautomer_metric_key("O=C1CCC(=O)C1")  # keto
        assert k1 is not None and k1 == k2, f"Tautomer key mismatch: {k1} vs {k2}"
        dedup = validate_and_dedup_top25(["OC1=CC(=O)CC1", "O=C1CCC(=O)C1", "CCO"], top_n=25, lock_rank1=True)
        assert len(dedup) == 2, f"Expected 2 after tautomer dedup, got {dedup}"
        print(f"[1/6 TAUTOMER+STEREO DEDUP OK] enol==keto ({k1})")

        # 2. Spectral entropy similarity & multi-CE merging
        mzs1 = np.array([110.0714, 138.0664, 195.0877], dtype=np.float64)
        its1 = np.array([0.3, 1.0, 0.2], dtype=np.float64)
        mzs2 = np.array([110.0714, 138.0664, 151.0984], dtype=np.float64)
        its2 = np.array([0.5, 0.8, 0.4], dtype=np.float64)
        assert spectral_entropy(its1) > 0.5
        sim_self = spectral_entropy_similarity(mzs1, its1, mzs1, its1)
        sim_cross = spectral_entropy_similarity(mzs1, its1, mzs2, its2)
        assert abs(sim_self - 1.0) < 1e-6 and 0.3 < sim_cross < 1.0
        mm, mi = merge_multi_ce_spectra([(mzs1, its1), (mzs2, its2)], precursor_mz=195.088)
        assert len(mm) >= 3 and np.all(np.isfinite(mi))
        print(f"[2/6 ENTROPY + MULTI-CE OK] self={sim_self:.4f}, cross={sim_cross:.4f}, merged_peaks={len(mm)}")

        # 3. Subformula mass-feasibility (Caffeine vs wrong formula C10H14O2)
        caff = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
        sf_good = score_subformula_feasibility(caff, 195.088, np.array([110.0714, 138.0664]), np.array([0.4, 1.0]), ion_mode=1)
        sf_bad = score_subformula_feasibility("CCCCCCCCCC", 195.088, np.array([110.0714, 138.0664]), np.array([0.4, 1.0]), ion_mode=1)
        assert sf_good["subform_cov"] > 0.95 and sf_good["subform_score"] > sf_bad["subform_score"]
        print(f"[3/6 SUBFORMULA FEASIBILITY OK] good_cov={sf_good['subform_cov']:.3f} > bad_cov={sf_bad['subform_cov']:.3f}")

        # 4. Rank stability & support-gated Rank-1 lock/unlock
        smat = np.array([
            [0.2, 0.1, 0.1, 0.2],   # Rank 1 weak across scorers
            [0.9, 0.9, 0.9, 0.8],   # Rank 2 strong consensus challenger
            [0.4, 0.5, 0.3, 0.4],
            [0.1, 0.2, 0.2, 0.1],
        ], dtype=np.float64)
        stab = compute_rank_stability_features(smat)
        assert stab["stab_top3_votes"][1] == 4.0
        cands = ["R1_WEAK", "R2_STRONG", "R3", "R4"]
        deltas = np.array([-0.5, 1.8, 0.1, -0.3])
        # Regime 1 locked -> R1 stays
        out_r1 = support_gated_rerank(cands, deltas, lib_max=0.95, base_margin=0.2, r1_unexplained_major=0.8, top3_votes=stab["stab_top3_votes"])
        assert out_r1[0] == "R1_WEAK"
        # Weak + narrow margin + strong challenger -> R2_STRONG promoted to Rank 1
        out_unlk = support_gated_rerank(cands, deltas, lib_max=0.50, base_margin=0.4, r1_unexplained_major=0.2, top3_votes=stab["stab_top3_votes"])
        assert out_unlk[0] == "R2_STRONG"
        print(f"[4/4 RANK STABILITY + SUPPORT-GATED UNLOCK OK] R1_locked={out_r1[0]}, unlocked={out_unlk[0]}")
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


if __name__ == "__main__":
    main()
