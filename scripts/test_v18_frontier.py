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
            compute_formula_posterior,
            compute_rank_stability_features,
            merge_multi_ce_spectra,
            merge_multi_ce_with_repro,
            score_candidates_by_analogues_n12,
            score_contrastive_isomers,
            score_multi_ce_consistency,
            score_subformula_feasibility,
            spectral_entropy,
            spectral_entropy_similarity,
            support_gated_rerank,
            tautomer_metric_key,
            validate_and_dedup_top25,
        )

        # [1/8] Tautomer-canonical + stereo-stripped InChIKey14 dedup + invalid R1 drop guard
        k1 = tautomer_metric_key("OC1=CC(=O)CC1")   # enol
        k2 = tautomer_metric_key("O=C1CCC(=O)C1")  # keto
        assert k1 is not None and k1 == k2, f"Tautomer key mismatch: {k1} vs {k2}"
        dedup = validate_and_dedup_top25(["INVALID_R1", "OC1=CC(=O)CC1", "O=C1CCC(=O)C1", "CCO"], top_n=25, lock_rank1=True)
        assert len(dedup) == 2 and dedup[0] != "INVALID_R1", f"Invalid dedup behavior: {dedup}"
        print(f"[1/8 TAUTOMER+STEREO DEDUP OK] enol==keto ({k1}), bad_R1_filtered=True")

        # [2/8] Spectral entropy similarity & multi-CE reproducibility merging
        mzs1 = np.array([110.0714, 138.0664, 195.0877], dtype=np.float64)
        its1 = np.array([0.3, 1.0, 0.2], dtype=np.float64)
        mzs2 = np.array([110.0714, 138.0664, 151.0984], dtype=np.float64)
        its2 = np.array([0.5, 0.8, 0.4], dtype=np.float64)
        assert spectral_entropy(its1) > 0.5
        sim_self = spectral_entropy_similarity(mzs1, its1, mzs1, its1)
        sim_cross = spectral_entropy_similarity(mzs1, its1, mzs2, its2)
        assert abs(sim_self - 1.0) < 1e-6 and 0.3 < sim_cross < 1.0
        mm, mi = merge_multi_ce_spectra([(mzs1, its1), (mzs2, its2)], precursor_mz=195.088)
        mm_r, mi_r, mc_r = merge_multi_ce_with_repro([(mzs1, its1), (mzs2, its2)], precursor_mz=195.088)
        assert len(mm) >= 3 and np.all(np.isfinite(mi)) and float(np.max(mc_r)) >= 2.0
        print(f"[2/8 ENTROPY + MULTI-CE REPRO OK] self={sim_self:.4f}, cross={sim_cross:.4f}, max_repro={int(np.max(mc_r))}")

        # [3/8] Subformula mass-feasibility: Caffeine, C>=31 odd-C lipids/triterpenoids, sodiated [F+Na]+, MDR & formula posterior
        caff = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
        sf_good = score_subformula_feasibility(caff, 195.088, np.array([110.0714, 138.0664]), np.array([0.4, 1.0]), ion_mode=1)
        sf_bad = score_subformula_feasibility("CCCCCCCCCC", 195.088, np.array([110.0714, 138.0664]), np.array([0.4, 1.0]), ion_mode=1)
        assert sf_good["subform_cov"] > 0.95 and sf_good["subform_score"] > sf_bad["subform_score"]
        assert "subform_mdr_score" in sf_good and "subform_tight_5ppm" in sf_good and "subform_rel_cov" in sf_good

        c31_smi = "CCCCCCCCCCCCCCCCCCCCC1=CC=C(C2=CC=C(O)C(O)=C2)CC1"
        sf_c31 = score_subformula_feasibility(c31_smi, 457.404, np.array([203.1794, 191.10425]), np.array([0.8, 0.6]), ion_mode=1, adduct="[M+Na]+")
        assert sf_c31["subform_cov"] > 0.95, f"C31 / [F+Na]+ subformula matching regressed: {sf_c31}"
        ppm_g, post_f = compute_formula_posterior([caff, "CCCCCCCCCC"], 195.087652, "[M+H]+", [sf_good["subform_score"], sf_bad["subform_score"]], timstof_ppm_corr=0.0)
        assert float(post_f[0]) > float(post_f[1]) and float(ppm_g[0]) > float(ppm_g[1])
        mce_caff = score_multi_ce_consistency(caff, 195.088, [(mzs1, its1), (mzs2, its2)], ion_mode=1, tol_ppm=12.0, adduct="[M+H]+")
        mce_bad = score_multi_ce_consistency("CCCCCCCCCC", 195.088, [(mzs1, its1), (mzs2, its2)], ion_mode=1, tol_ppm=12.0, adduct="[M+H]+")
        assert mce_caff > mce_bad and np.isfinite(mce_caff)
        print(f"[3/8 SUBFORMULA (C31 + Na-frag + MDR + POSTERIOR + MCE) OK] good_cov={sf_good['subform_cov']:.3f}, c31_cov={sf_c31['subform_cov']:.3f}, mce={mce_caff:.3f}")

        # [4/8] Contrastive Isomer Judge diagnostic ions + Rank stability flat/tie-block immunity + LOEO unlock
        cis_scores = score_contrastive_isomers(
            ["Cc1ccc(OC(=O)C)cc1", "CCOC(=O)c1ccccc1"],
            prec_mz=151.0754,
            mzs=np.array([105.0335, 123.0441]),
            its=np.array([1.0, 0.3]),
            timstof_ppm_corr=0.0,
        )
        assert float(cis_scores[1]) > float(cis_scores[0]), f"Diagnostic m/z 105.0335 should favor benzoate ester: {cis_scores}"

        smat = np.array([
            [0.2, 0.2, 0.2, 0.2, 0.0],
            [0.9, 0.9, 0.9, 0.8, 0.0],
            [0.4, 0.5, 0.3, 0.4, 0.0],
            [0.1, 0.1, 0.1, 0.1, 0.0],
        ], dtype=np.float64)
        stab = compute_rank_stability_features(smat)
        stab_no_flat = compute_rank_stability_features(smat[:, :4])
        assert stab["stab_top3_votes"][1] == 4.0 and stab["stab_top3_votes"][3] == 0.0
        assert np.allclose(stab["stab_top3_votes"], stab_no_flat["stab_top3_votes"])
        assert np.allclose(stab["stab_loeo_min_mrr"], stab_no_flat["stab_loeo_min_mrr"])
        assert "stab_loeo_min_mrr" in stab and stab["stab_loeo_min_mrr"][1] > stab["stab_loeo_min_mrr"][3]

        # Tied block of >=4 identical scores (e.g. tied isomers or unscored tail zeros) must NOT get top3 votes
        smat_tied = np.array([
            [0.9, 0.8],
            [0.7, 0.9],
            [0.0, 0.1],
            [0.0, 0.1],
            [0.0, 0.1],
            [0.0, 0.1],
        ], dtype=np.float64)
        stab_tied = compute_rank_stability_features(smat_tied)
        assert np.all(stab_tied["stab_top3_votes"][2:] == 0.0), f"Tied >=4 candidates leaked into top3_votes: {stab_tied['stab_top3_votes']}"

        cands = ["R1_WEAK", "R2_STRONG", "R3", "R4"]
        deltas = np.array([-0.5, 1.8, 0.1, -0.3])
        out_r1 = support_gated_rerank(cands, deltas, lib_max=0.95, base_margin=0.2, r1_unexplained_major=0.8, top3_votes=stab["stab_top3_votes"], loeo_min_mrr=stab["stab_loeo_min_mrr"])
        assert out_r1[0] == "R1_WEAK"
        out_unlk = support_gated_rerank(cands, deltas, lib_max=0.50, base_margin=0.4, r1_unexplained_major=0.2, top3_votes=stab["stab_top3_votes"], loeo_min_mrr=stab["stab_loeo_min_mrr"])
        assert out_unlk[0] == "R2_STRONG"
        print(f"[4/8 CIS + RANK STABILITY (FLAT-COL SAFE + LOEO) OK] locked={out_r1[0]}, unlocked={out_unlk[0]}")

        # [5/8] LEVER A: Guarded DreaMS 725k Block-Cosine Pool Union (K=8, KC=5, W=0.6, lib_max<0.90) + Cell 40 mount check
        import json as _json
        import tempfile as _tf
        from pathlib import Path as _P
        import pandas as _pd
        import torch as _th
        import torch.nn as _nn
        from offline_kit.modules.ultrams_uhead import UltraMSUHeadScorer, load_v18_frontier_weights, score_v18_frontier_features
        from offline_kit.modules.denovo_class3 import (
            Class3DeNovoGenerator,
            filter_mass_feasible_smiles,
            inject_denovo_rank3_tail,
            should_trigger_denovo,
            synthesize_class3_mass_feasible_candidates,
        )

        _REPO = _P(__file__).resolve().parents[1]
        nb_path = _REPO / "kaggle" / "casmi-titan-v18-055-frontier" / "casmi_titan_v18_055_frontier.ipynb"
        meta_path = _REPO / "kaggle" / "casmi-titan-v18-055-frontier" / "kernel-metadata.json"
        assert nb_path.is_file() and meta_path.is_file(), "Run scripts/build_titan_v18_055_frontier.py first!"
        nb = _json.loads(nb_path.read_text(encoding="utf-8"))
        kmeta = _json.loads(meta_path.read_text(encoding="utf-8"))
        assert kmeta["enable_internet"] is False
        for req_ds in (
            "n10705013/casmi26-align-weights-1011",
            "n10705013/casmi26-align-train-inputs-1014",
            "develuse/casmi26-ultrams-head-20261206",
            "aideesis/casmi26-dn-model-v1",
            "ahmedberatozer/casmi26-fiora-os-v1",
        ):
            assert req_ds in kmeta["dataset_sources"], f"Missing dataset {req_ds}"

        cell_40_src = "".join(nb["cells"][-4]["source"])
        assert "_v18_mount_offline_kit()" in cell_40_src and "grp.head(4)" in cell_40_src and "_add_occ" in cell_40_src and "top_k_analogues=12" in cell_40_src and ")[:12]" in cell_40_src

        cell_a_src = "".join(nb["cells"][-3]["source"])
        assert "DREAMS_UNION_LIB_LOCK = 0.90" in cell_a_src and "c_idx - 2000" in cell_a_src
        ns_a = {}
        exec(compile(cell_a_src.split("def _apply_v18_lever_a_dreams_union")[0], "cell_a", "exec"), ns_a)
        assert ns_a["DREAMS_UNION_K"] == 8.0 and ns_a["DREAMS_UNION_KC"] == 5.0 and ns_a["DREAMS_UNION_W"] == 0.6

        _tmk, _vdt = tautomer_metric_key, validate_and_dedup_top25

        class _OKMShim:
            tautomer_metric_key = staticmethod(_tmk)
            validate_and_dedup_top25 = staticmethod(_vdt)

        res_a, cos_a = ns_a["_v18_rrf_union_dedup"](
            ["CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O"],
            [0.35, 0.72],
            ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(=O)Nc1ccc(O)cc1", "CC(O)=Nc1ccc(O)cc1"],
            _OKMShim(),
            top_n=25,
        )
        tk_a = [tautomer_metric_key(s) for s in res_a]
        assert len(tk_a) == len(set(tk_a)) and len(res_a) == 3 and all(np.isfinite(list(cos_a.values())))
        res_a_lock, _ = ns_a["_v18_rrf_union_dedup"](
            ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1"],
            [0.10, 0.90],
            ["Cn1cnc2c1c(=O)n(C)c(=O)n2C"],
            _OKMShim(),
            top_n=25,
            lock_rank1=True,
        )
        assert res_a_lock[0] == "CC(=O)Oc1ccccc1C(=O)O", f"Lever A lock_rank1=True failed: {res_a_lock}"
        a_max, a_cons = score_candidates_by_analogues_n12(
            ["CC(=O)Nc1ccc(O)cc1", "CCCCCC"],
            [(0.90, 5, "CC(=O)Nc1ccc(O)cc1", "A1"), (0.70, 4, "COc1ccc(NC(C)=O)cc1", "A2")],
            max_analogues=12,
        )
        assert a_max[0] > a_max[1] and a_cons[0] > a_cons[1] and np.all(np.isfinite(a_cons))
        print(f"[5/8 LEVER A DREAMS-725K UNION + CELL40 + N12 OK] K=8,KC=5,W=0.6 | tautomer_unique={len(res_a)}")

        # [6/8] LEVER B: UltraMS U-head CPU fp32 (BatchNorm + Morgan+MACCS + tims_w=3.0) + FIORA + p2p_nl + v18_frontier_weights (66f, 0-pop, ertl_np_z>=0, 0 NaNs)
        v18_cfg = load_v18_frontier_weights()
        assert len(v18_cfg["feature_names"]) == 66 and v18_cfg["zero_popularity_verified"] is True
        for req_f66 in (
            "family_rank_prod_z",
            "fiora_cos_z",
            "fiora_raw",
            "p2p_nl_z",
            "p2p_nl_raw",
            "frag_ev_spec_z",
            "core_tversky_z",
            "neural_cos_fp_z",
            "neg_neural_std_z",
            "same_formula_isomer_z",
        ):
            assert req_f66 in v18_cfg["feature_names"], f"Missing {req_f66}"
        for wk_chk in ("weights_global", "weights_regime_sparse", "weights_regime_rich_pos", "weights_regime_rich_neg"):
            assert len(v18_cfg[wk_chk]) == 66
        import json as _tjson
        import tempfile as _ttmp
        from pathlib import Path as _TPath
        import numpy as _tnp
        import pandas as _tpd
        import torch as _ttorch
        import torch.nn as _tnn
        from offline_kit.modules import (
            compute_family_rank_product as _t_fam_rp,
            compute_isotope_m2_match as _t_m2_match,
            compute_multi_adduct_ppm_gauss as _t_ma_gauss,
            compute_same_formula_isomer_consensus as _t_sf_iso,
            deisotope_ms2_peaks as _t_deiso,
            detect_isotope_m2_signature as _t_detect_m2,
            extract_p2p_nl_obs as _t_p2p_obs,
            score_adduct_chemical_prior as _t_add_prior,
            score_bond_cleavage_evidence as _t_evid,
            score_candidates_by_biochem_derivatives as _t_bio_deriv,
            score_candidates_core_tversky as _t_core_tv,
            score_contrastive_isomers as _t_cis,
            score_p2p_nl_diffs as _t_p2p_score,
            score_subformula_feasibility as _t_subf,
        )
        from offline_kit.modules.denovo_class3 import _compiled_class3_reactions as _t_rxns
        from offline_kit.modules.subformula_feasibility import _candidate_ion_shifts as _t_shifts
        from offline_kit.modules.ultrams_uhead import UltraMSUHeadScorer as _TUHead, score_multi_adduct_ultrams as _t_multi_u

        # Check Phase 2 peak_diff_nl (hexose 162.0528 + SO3 79.9568 + galloyl 152.0110)
        p2p_h = _t_p2p_obs(_tnp.array([449.108, 287.055, 207.098, 439.066]), _tnp.array([0.8, 1.0, 0.7, 0.6]))
        assert "hexose" in p2p_h and "SO3" in p2p_h and "galloyl" in p2p_h, f"Expected hexose + SO3 + galloyl p2p diffs: {p2p_h}"
        assert _t_p2p_score("O=c1c(O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)c(-c2ccc(OS(=O)(=O)O)cc2)oc2cc(O)cc(O)c12", p2p_h) > _t_p2p_score("O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", p2p_h)

        # Check Core Tversky containment + expanded biochem galloylation (38 transforms)
        ctv = _t_core_tv(
            ["O=c1c(O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "CCCCCCCCCC"],
            [(0.88, 6, "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "REFJWTPEDVJJIY")],
        )
        assert ctv[0] > ctv[1] and ctv[0] > 0.5
        bio_gal = _t_bio_deriv(
            ["O=C(Oc1ccccc1)c1cc(O)c(O)c(O)c1", "CCCCCCCCCC"],
            [(0.85, 5, "Oc1ccccc1", "ISWSIDIOOBJBQZ")],
            query_neutral_mass=246.05282,
        )
        assert bio_gal["biochem_hit"][0] == 1.0 and bio_gal["biochem_hit"][1] == 0.0

        # Check orthogonal family rank-product consensus & pure same-formula isomer consensus
        frp = _t_fam_rp([
            _tnp.array([0.1, 0.9, 0.5, 0.2]),
            _tnp.array([0.2, 0.8, 0.4, 0.1]),
            _tnp.array([0.3, 0.7, 0.6, 0.0]),
        ])
        assert frp.shape == (4,) and _tnp.all(_tnp.isfinite(frp)) and float(frp[1]) > float(frp[2]) > float(frp[0])
        sf_iso = _t_sf_iso(
            ["O=C(OCC)c1ccccc1", "CC(=O)Oc1ccc(C)cc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"],
            [(0.7, _tnp.array([1.5, -1.5, 0.2])), (0.3, _tnp.array([1.0, -1.0, 0.5]))],
        )
        assert sf_iso[0] > sf_iso[1] and abs(float(sf_iso[2])) < 1e-9

        # Check all >=56 Class-3 biochemical & NP transforms compile cleanly
        rxns_c3 = _t_rxns()
        assert len(rxns_c3) >= 56, f"Expected >=56 Class-3 reactions, got {len(rxns_c3)}"

        # Check [F+NH4]+ and [F+HCOO]- subformula shifts & multi-adduct ppm Gauss
        nh4_sh = _t_shifts(ion_mode=1, adduct="[M+NH4]+")
        hcoo_sh = _t_shifts(ion_mode=-1, adduct="[M+HCOO]-")
        assert len(nh4_sh) == 3 and min(nh4_sh) < -17.0
        assert len(hcoo_sh) == 3 and min(hcoo_sh) < -44.0
        # Ethyl benzoate [M+NH4]+ holding NH4+ on fragment (m/z 123.0441 + 17.02655 = 140.07065)
        sf_nh4 = _t_subf("O=C(OCC)c1ccccc1", precursor_mz=168.1019, ms2_mzs=_tnp.array([105.0335, 140.0706]), ms2_intens=_tnp.array([1.0, 0.5]), ion_mode=1, adduct="[M+NH4]+")
        assert sf_nh4["subform_cov"] >= 0.99
        ma_sc = _t_ma_gauss(["O=C(OCC)c1ccccc1", "Oc1ccccc1"], [(151.0754, "[M+H]+", 1.0, 0.0), (168.1019, "[M+NH4]+", 0.8, 0.0)])
        assert ma_sc[0] > 0.95 and ma_sc[1] < 0.05

        # EvidenceRank: separate structural isomers (ethyl benzoate vs p-tolyl acetate), complementary/secondary-loss comp_cov, flavonoid 5,7-diOH RDA, & C-glycoside
        fe_eb = _t_evid("O=C(OCC)c1ccccc1", 151.0754, _tnp.array([105.0335, 123.0441, 77.0386]), _tnp.array([1.0, 0.45, 0.35]), ion_mode=1, adduct="[M+H]+")
        fe_pt = _t_evid("CC(=O)Oc1ccc(C)cc1", 151.0754, _tnp.array([105.0335, 123.0441, 77.0386]), _tnp.array([1.0, 0.45, 0.35]), ion_mode=1, adduct="[M+H]+")
        assert fe_eb["frag_ev_asym"] > fe_pt["frag_ev_asym"] + 0.1
        assert fe_eb["frag_ev_comp_cov"] > fe_pt["frag_ev_comp_cov"]
        assert fe_eb["frag_ev_spec"] > fe_pt["frag_ev_spec"]
        # Secondary neutral loss (-H2O from OH-containing 1-bond fragment 123.0441 -> 105.0335, and -CO2 check)
        fe_sal = _t_evid("O=C(O)c1ccccc1O", 139.0390, _tnp.array([121.0284, 93.0335]), _tnp.array([1.0, 0.6]), ion_mode=1, adduct="[M+H]+")
        assert fe_sal["frag_ev_cov"] >= 0.5 and fe_sal["frag_ev_comp_cov"] > 0.0
        # Naringenin (5,7-diOH flavanone, M=272.0685) -> RDA [1,3A]+ m/z 153.0182 and [1,3B]+ m/z 119.0491 + complementary pair!
        fe_nar = _t_evid("O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c12", 273.0757, _tnp.array([153.0182, 119.0491]), _tnp.array([1.0, 0.7]), ion_mode=1, adduct="[M+H]+")
        assert fe_nar["frag_ev_top5_hit"] == 1.0 and fe_nar["frag_ev_unexp_major"] == 0.0 and fe_nar["frag_ev_cov"] >= 0.59 and fe_nar["frag_ev_comp_pair"] > 0.0
        # C-glycoside (isovitexin) vs O-glycoside (cosmosiin) cross-ring cleavages (-120.0423 / -90.0317) + N-oxide (-15.9949)
        cis_cg = _t_cis(
            [
                "O=c1cc(-c2ccc(O)cc2)oc2cc(O)c(C3OC(CO)C(O)C(O)C3O)c(O)c12",
                "O=c1cc(-c2ccc(O)cc2)oc2cc(OC3OC(CO)C(O)C(O)C3O)cc(O)c12",
            ],
            433.1129,
            _tnp.array([313.0706, 343.0812]),
            _tnp.array([1.0, 0.6]),
            timstof_ppm_corr=0.0,
        )
        assert cis_cg[0] > cis_cg[1]
        cis_nox = _t_cis(["Cc1cccc[n+]1[O-]", "Cc1ccc(O)nc1"], 110.0600, _tnp.array([94.0651]), _tnp.array([1.0]), timstof_ppm_corr=0.0)
        assert cis_nox[0] > cis_nox[1]

        # Deisotoping + Cl/Br M+2 isotope signature + adduct chemical prior
        dmz, dmi = _t_deiso(_tnp.array([105.0335, 106.0368, 123.0441]), _tnp.array([1.0, 0.08, 0.5]))
        assert len(dmz) == 2 and _tnp.allclose(dmz, [105.0335, 123.0441], atol=1e-4)
        m2_s = _t_detect_m2(_tnp.array([138.9945, 140.9916]), _tnp.array([1.0, 0.32]))
        assert m2_s > 0.50
        m2_scores = _t_m2_match(["O=C(O)c1ccc(Cl)cc1", "O=C(O)c1ccccc1"], m2_s)
        assert m2_scores[0] > m2_scores[1]
        assert _t_add_prior("OC1=CC=CC=C1", ["[M-H2O+H]+"]) >= _t_add_prior("c1ccccc1", ["[M-H2O+H]+"])
        assert _t_add_prior("O=C(OCC)c1ccccc1", ["[M+NH4]+"]) > 0.0

        # End-to-end mock Kaggle run executing notebook Lever B + Lever C functions on offline_kit + ICE/GL/Analog/Evidence/ExtlibExact/VT
        class _TMockU(_tnn.Module):
            def __init__(self):
                super().__init__()
                self.spec_proj = _tnn.Linear(128, 32)
                self.mol_proj = _tnn.Linear(128, 32)

        with _ttmp.TemporaryDirectory() as _td:
            _tp = _TPath(_td)
            _in = _tp / "input"
            _wk = _tp / "work"
            (_in / "casmi26-ultrams-head-20261206").mkdir(parents=True)
            (_in / "casmi26-dn-model-v1").mkdir(parents=True)
            (_wk / "ice_work").mkdir(parents=True)
            (_wk / "gl_work").mkdir(parents=True)
            _ttorch.manual_seed(4)
            _ttorch.save({"state_dict": _TMockU().state_dict(), "config": {"spec_dim": 128, "mol_dim": 128, "temperature": 2.0}}, _in / "casmi26-ultrams-head-20261206" / "uhead.pt")
            _ttorch.save({"state_dict": {"dec.weight": _ttorch.zeros((4, 4))}, "config": {"spec_dim": 128}}, _in / "casmi26-dn-model-v1" / "dnv1_best.pt")

            _u_tmp = _TUHead(_in / "casmi26-ultrams-head-20261206" / "uhead.pt", tims_w=3.0)
            _, _zu, _mu = _t_multi_u(
                _u_tmp,
                ["O=C(OCC)c1ccccc1", "CC(=O)Oc1ccc(C)cc1"],
                [(151.0754, _tnp.array([105.0335, 123.0441]), _tnp.array([1.0, 0.45]), 1, True, 1.0),
                 (168.1019, _tnp.array([105.0335, 140.0706]), _tnp.array([1.0, 0.5]), 1, True, 0.6)],
                timstof_ppm_corr=0.0,
            )
            assert _tnp.all(_tnp.isfinite(_zu)) and _tnp.all(_tnp.isfinite(_mu))

            _c_eb = "O=C(OCC)c1ccccc1"
            _c_pt = "CC(=O)Oc1ccc(C)cc1"
            _c_i3 = "CC(=O)c1ccc(OC)cc1"
            _c_i4 = "COc1ccccc1C(=O)C"
            _c_caf = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
            _c_xyl = "Cc1ccc(C)cc1"
            _te_df = _tpd.DataFrame([
                {"molecule_id": "M_EXT", "precursor_mz": 195.0879, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "timsTOF", "base_peak_intensity": 50000.0,
                 "ms2_mzs": [110.071, 138.066, 195.088], "ms2_normalized_intensities": [0.5, 1.0, 0.2]},
                {"molecule_id": "M_ISO", "precursor_mz": 151.0756, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "timsTOF", "base_peak_intensity": 20000.0,
                 "ms2_mzs": [51.023, 77.0386, 95.012, 105.0335, 121.028, 123.0441], "ms2_normalized_intensities": [0.1, 0.3, 0.08, 1.0, 0.05, 0.6]},
                {"molecule_id": "M_ISO", "precursor_mz": 168.1021, "adduct": "[M+NH4]+", "ionization_mode": "positive", "instrument_type": "timsTOF", "base_peak_intensity": 10000.0,
                 "ms2_mzs": [105.0335, 140.0706], "ms2_normalized_intensities": [1.0, 0.4]},
                {"molecule_id": "M_DN", "precursor_mz": 109.06495, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "timsTOF", "base_peak_intensity": 15000.0,
                 "ms2_mzs": [79.054, 94.041], "ms2_normalized_intensities": [0.3, 1.0]},
            ])
            _te_df.to_parquet(_in / "test.parquet", index=False)
            _tpd.DataFrame([
                {"molecule_id": "M_EXT", "smiles": f"{_c_caf};{_c_eb}"},
                {"molecule_id": "M_ISO", "smiles": f"{_c_pt};{_c_eb};{_c_i3};{_c_i4}"},
                {"molecule_id": "M_DN", "smiles": f"{_c_xyl};{_c_pt}"},
            ]).to_csv(_wk / "submission.csv", index=False)
            (_wk / "base_regime_meta.json").write_text(_tjson.dumps({"M_EXT": 0.40, "M_ISO": 0.50, "M_DN": 0.40}))
            # Simulate Cell 40 exact extlib promotion lock on M_EXT (>= 0.90)
            (_wk / "extlib_exact_meta.json").write_text(_tjson.dumps({"M_EXT": 0.96}))
            (_wk / "v18_dreams_scores.json").write_text(_tjson.dumps({
                "M_ISO": {
                    tautomer_metric_key(_c_eb): 0.88,
                    tautomer_metric_key(_c_pt): 0.30,
                    tautomer_metric_key(_c_i3): 0.28,
                    tautomer_metric_key(_c_i4): 0.25,
                }
            }))
            (_wk / "ice_work" / "ice_out.json").write_text(_tjson.dumps({"M_ISO": {_c_eb: 0.91, _c_pt: 0.25, _c_i3: 0.22, _c_i4: 0.20}}))
            (_wk / "gl_work" / "gl_out.json").write_text(_tjson.dumps({"M_ISO": {_c_eb: 0.88, _c_pt: 0.30, _c_i3: 0.25, _c_i4: 0.24}}))
            (_wk / "analog_cands.json").write_text(_tjson.dumps({
                "M_ISO": {
                    "direct": 0.5,
                    "cands": {
                        tautomer_metric_key(_c_eb): 0.90,
                        tautomer_metric_key(_c_pt): 0.20,
                        tautomer_metric_key(_c_i3): 0.18,
                        tautomer_metric_key(_c_i4): 0.15,
                    },
                }
            }))
            (_wk / "vt_lists.json").write_text(_tjson.dumps({
                "M_DN": {"smiles": ["COc1ccccc1"]},
                "M_ISO": {
                    "keys": [tautomer_metric_key(_c_eb), tautomer_metric_key(_c_pt), tautomer_metric_key(_c_i3), tautomer_metric_key(_c_i4)],
                    "s": [[0.92, 0.88], [0.22, 0.25], [0.18, 0.20], [0.15, 0.14]],
                    "tower_keys": [tautomer_metric_key(_c_eb), tautomer_metric_key(_c_pt)],
                    "tower_fz": [1.5, None],
                },
            }))
            (_wk / "v18_dreams_test_nbrs.json").write_text(_tjson.dumps({
                "M_ISO": [["M_EXT", 0.85, 1]],
                "M_EXT": [["M_ISO", 0.85, 1]],
            }))
            _tpd.DataFrame([
                {"molecule_id": "M_ISO", "metric_key": tautomer_metric_key(_c_eb), "neural_score": 0.90, "neural_cos": 0.85, "neural_fp": 0.88, "neural_std": 0.04},
                {"molecule_id": "M_ISO", "metric_key": tautomer_metric_key(_c_pt), "neural_score": 0.25, "neural_cos": 0.20, "neural_fp": 0.22, "neural_std": 0.18},
                {"molecule_id": "M_ISO", "metric_key": tautomer_metric_key(_c_i3), "neural_score": 0.20, "neural_cos": 0.18, "neural_fp": 0.19, "neural_std": 0.21},
            ]).to_parquet(_wk / "neural_candidate_features.parquet", index=False)
            _tpd.DataFrame([
                {"molecule_id": "M_ISO", "metric_key": tautomer_metric_key(_c_i4), "neural_score": 0.15, "neural_cos": 0.12, "neural_fp": 0.14, "neural_std": 0.25},
            ]).to_parquet(_wk / "outsider_neural_features.parquet", index=False)
            (_wk / "extlib_1m_analogues.json").write_text(_tjson.dumps({"M_DN": [[0.85, 4, "Oc1ccccc1", 14.01565]]}))
            _tpd.DataFrame([
                {"molecule_id": "M_EXT", "metric_key": tautomer_metric_key(_c_caf), "main_rank": 1, "prefusion_rank": 1, "engine2_rank": 1, "pubchem_rank": 1},
                {"molecule_id": "M_ISO", "metric_key": tautomer_metric_key(_c_pt), "main_rank": 1, "prefusion_rank": 2, "engine2_rank": 2, "pubchem_rank": 2},
                {"molecule_id": "M_ISO", "metric_key": tautomer_metric_key(_c_eb), "main_rank": 2, "prefusion_rank": 1, "engine2_rank": 1, "pubchem_rank": 1},
            ]).to_parquet(_wk / "frozen_candidate_evidence.parquet", index=False)
            _tpd.DataFrame([{"molecule_id": "M_ISO", "new_promote": True}]).to_csv(_wk / "pubchem_promotion_audit.csv", index=False)

            _nb_path = _TPath(__file__).resolve().parents[1] / "kaggle" / "casmi-titan-v18-055-frontier" / "casmi_titan_v18_055_frontier.ipynb"
            _nb_obj = _tjson.loads(_nb_path.read_text(encoding="utf-8"))
            _b_src = "".join(_nb_obj["cells"][-2].get("source", [])).replace("_apply_v18_lever_b_ultrams_and_frontier_fusion()\n", "")
            _c_src = "".join(_nb_obj["cells"][-1].get("source", [])).replace("_apply_v18_lever_c_denovo_and_finalize()\n", "")
            _ns_b = {"__builtins__": __builtins__}
            exec(compile(_b_src, "nb_lever_b", "exec"), _ns_b)
            _ns_b["_apply_v18_lever_b_ultrams_and_frontier_fusion"](input_root=str(_in), root_dir=str(_wk))
            _ns_c = {"__builtins__": __builtins__}
            exec(compile(_c_src, "nb_lever_c", "exec"), _ns_c)
            _ns_c["_apply_v18_lever_c_denovo_and_finalize"](input_root=str(_in), root_dir=str(_wk))

            _sub_final = _tpd.read_csv(_wk / "submission.csv")
            _by_id = dict(zip(_sub_final["molecule_id"], _sub_final["smiles"]))
            assert _by_id["M_EXT"].split(";")[0] == _c_caf, "extlib_exact_meta lock must protect M_EXT!"
            assert _by_id["M_ISO"].split(";")[0] == _c_eb, f"Expected ethyl benzoate unlocked to Rank-1, got {_by_id['M_ISO']}"
            assert "COc1ccccc1" in _by_id["M_DN"].split(";")[2:], f"Expected anisole injected at rank3+, got {_by_id['M_DN']}"

        assert v18_cfg["preserve_base_slots"] == [2, 4, 6, 8, 10] and v18_cfg["preserve_base_top_k"] == 25
        np_i = v18_cfg["feature_names"].index("ertl_np_z")
        for wk in ("weights_global", "weights_regime_sparse", "weights_regime_rich_pos", "weights_regime_rich_neg"):
            assert float(v18_cfg[wk][np_i]) >= 0.0

        class _DualTowerUHead(_nn.Module):
            def __init__(self):
                super().__init__()
                self.spec_proj = _nn.Linear(256, 32)
                self.mol_proj = _nn.Linear(256, 32)

        class _JointBNUHead(_nn.Module):
            def __init__(self):
                super().__init__()
                self.uhead_head = _nn.Sequential(_nn.Linear(256 + 4263, 64), _nn.BatchNorm1d(64), _nn.Linear(64, 1))

        class _NestedBNUHead(_nn.Module):
            def __init__(self):
                super().__init__()
                self.net = _nn.Sequential(_nn.Linear(256 + 679, 32), _nn.BatchNorm1d(32), _nn.Linear(32, 1))

        with _tf.TemporaryDirectory() as td:
            td_p = _P(td)
            u_dual_p = td_p / "uhead_dual.pt"
            _th.save({"state_dict": _DualTowerUHead().state_dict(), "config": {"spec_dim": 256, "mol_dim": 256, "temperature": 3.0}}, u_dual_p)
            sc_dual = UltraMSUHeadScorer(u_dual_p, tims_w=3.0)
            assert sc_dual.is_ready and sc_dual.mode == "dual_tower_cpu_fp32"

            m_j = _JointBNUHead()
            m_j.eval()
            u_joint_p = td_p / "uhead_joint.pt"
            _th.save({"state_dict": m_j.state_dict(), "config": {"spec_dim": 256, "mol_dim": 4263, "activation": "silu"}}, u_joint_p)
            sc_joint = UltraMSUHeadScorer(u_joint_p, tims_w=3.0)
            assert sc_joint.is_ready and sc_joint.mode == "joint_mlp_cpu_fp32" and sc_joint.mol_dim == 4263

            m_n = _NestedBNUHead()
            m_n.eval()
            u_nest_p = td_p / "uhead_nest.pt"
            _th.save({"ema_state_dict": m_n.state_dict(), "config": {"spec_dim": 256, "mol_dim": 679}}, u_nest_p)
            sc_nest = UltraMSUHeadScorer(u_nest_p, tims_w=3.0)
            assert sc_nest.is_ready and sc_nest.mode == "joint_mlp_cpu_fp32" and sc_nest.mol_dim == 679

            sample_cands = ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O"]
            mzs_b = np.array([110.071, 138.066, 195.088], dtype=np.float64)
            its_b = np.array([0.4, 0.9, 1.0], dtype=np.float64)
            raw_d, z_d = sc_dual.score_candidates(sample_cands, 195.088, mzs_b, its_b, ion_mode=1, is_timstof=True)
            raw_nt, _ = sc_dual.score_candidates(sample_cands, 195.088, mzs_b, its_b, ion_mode=1, is_timstof=False)
            assert np.max(np.abs(raw_d)) > np.max(np.abs(raw_nt)), "tims_w=3.0 must differentiate timsTOF vs non-timsTOF raw score scale!"
            raw_mt, _, _ = _t_multi_u(sc_dual, sample_cands, [(195.088, mzs_b, its_b, 1, True, 1.0)], timstof_ppm_corr=0.0)
            raw_mnt, _, _ = _t_multi_u(sc_dual, sample_cands, [(195.088, mzs_b, its_b, 1, False, 1.0)], timstof_ppm_corr=0.0)
            assert np.max(np.abs(raw_mt)) > np.max(np.abs(raw_mnt)), "score_multi_adduct_ultrams must pass tims_w=3.0 weight!"
            raw_j, z_j = sc_joint.score_candidates(sample_cands, 195.088, mzs_b, its_b, ion_mode=1, is_timstof=True)
            raw_n, z_n = sc_nest.score_candidates(sample_cands, 195.088, mzs_b, its_b, ion_mode=1, is_timstof=True)
            assert np.all(np.isfinite(raw_d)) and np.all(np.isfinite(z_d)) and np.all(np.isfinite(raw_j)) and np.all(np.isfinite(z_j)) and np.all(np.isfinite(raw_n)) and np.all(np.isfinite(z_n))
            deltas_b = score_v18_frontier_features({"ultrams_uhead_z": z_d, "ultrams_uhead_raw": raw_d}, regime="sparse", weights_cfg=v18_cfg)
            assert np.all(np.isfinite(deltas_b))
            print(f"[6/8 LEVER B ULTRAMS CPU FP32 (57f + NestedBN + 4263 + tims_w) OK] dual={sc_dual.mode}, joint={sc_joint.mode}, nest={sc_nest.mode}, 0 NaNs")

        # [7/8] LEVER C: Trigger gate + <=12 ppm mass filter + biochemical/regioisomer synthesis + rank3+/tail injection
        assert should_trigger_denovo(0.69, 0.51) is True
        assert should_trigger_denovo(0.70, 0.80) is False
        assert should_trigger_denovo(0.50, 0.50) is False
        feas_c = filter_mass_feasible_smiles(
            ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "c1ccccc1", "BAD_SMILES"],
            precursor_mz=195.087652,
            adduct="[M+H]+",
            ms2_mzs=np.array([110.071, 138.066]),
            ms2_intens=np.array([0.5, 1.0]),
            ion_mode=1,
            ppm_tol=12.0,
            timstof_ppm_corr=0.0,
        )
        assert len(feas_c) == 1 and feas_c[0]["ppm_error"] <= 12.0
        feas_nh4 = filter_mass_feasible_smiles(
            ["O=C(OCC)c1ccccc1"],
            precursor_mz=168.1019,
            adduct="[M+NH4]+",
            ms2_mzs=np.array([105.0335, 140.0706]),
            ms2_intens=np.array([1.0, 0.5]),
            ion_mode=1,
            ppm_tol=12.0,
            timstof_ppm_corr=0.0,
        )
        assert len(feas_nh4) == 1 and feas_nh4[0]["subform_score"] > 0.7, f"[M+NH4]+ adduct dropped in filter_mass_feasible_smiles: {feas_nh4}"
        synth_c = synthesize_class3_mass_feasible_candidates(
            precursor_mz=109.06479,
            adduct="[M+H]+",
            ms2_mzs=np.array([79.054, 94.041]),
            ms2_intens=np.array([0.5, 1.0]),
            analogue_smiles=["Oc1ccccc1"],
            r1_unexplained_major=0.80,
            ppm_tol=12.0,
            timstof_ppm_corr=0.0,
        )
        assert any(tautomer_metric_key(r["smiles"]) == tautomer_metric_key("COc1ccccc1") for r in synth_c)
        synth_2step = synthesize_class3_mass_feasible_candidates(
            precursor_mz=188.986318,
            adduct="[M-H]-",
            ms2_mzs=np.array([109.0295, 79.9574]),
            ms2_intens=np.array([1.0, 0.8]),
            ion_mode=-1,
            analogue_smiles=["Oc1ccccc1"],
            r1_unexplained_major=0.80,
            ppm_tol=12.0,
            timstof_ppm_corr=0.0,
        )
        assert any(tautomer_metric_key(r["smiles"]) == tautomer_metric_key("Oc1ccc(OS(=O)(=O)O)cc1") for r in synth_2step), f"Missing 2-step hydroxyl+sulfation conjugate: {synth_2step}"
        synth_aliph = synthesize_class3_mass_feasible_candidates(
            precursor_mz=75.080441,
            adduct="[M+H]+",
            ms2_mzs=np.array([57.0699]),
            ms2_intens=np.array([1.0]),
            ion_mode=1,
            seed_smiles=["CCCCO"],
            r1_unexplained_major=0.80,
            ppm_tol=12.0,
            timstof_ppm_corr=0.0,
        )
        assert any(tautomer_metric_key(r["smiles"]) == tautomer_metric_key("CCC(C)O") for r in synth_aliph), f"Missing aliphatic -OH regioisomer: {synth_aliph}"
        base_c = ["CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"]
        inj_c = inject_denovo_rank3_tail(base_c, [feas_c[0]["smiles"]], lib_max=0.60, r1_unexplained_major=0.75)
        assert inj_c[:2] == base_c[:2] and feas_c[0]["smiles"] in inj_c[2:]
        no_inj = inject_denovo_rank3_tail(base_c, [feas_c[0]["smiles"]], lib_max=0.75, r1_unexplained_major=0.75)
        assert len(no_inj) == 3 and feas_c[0]["smiles"] not in no_inj
        print(f"[7/8 LEVER C DENOVO GATE+SYNTH+12PPM+TAIL OK] triggered_pos={inj_c.index(feas_c[0]['smiles'])}, r12_intact=True")

        # [8/8] END-TO-END MOCK KAGGLE EXECUTION OF EMITTED NOTEBOOK CELLS 42 & 43 (0 NaNs + FIORA [M-H]- + Multi-Adduct + Top-25 tautomer unique)
        with _tf.TemporaryDirectory() as td:
            td_p = _P(td)
            in_dir = td_p / "input"
            work_dir = td_p / "working"
            (in_dir / "develuse" / "casmi26-ultrams-head-20261206").mkdir(parents=True)
            (in_dir / "aideesis" / "casmi26-dn-model-v1").mkdir(parents=True)
            (in_dir / "ahmedberatozer" / "casmi26-fiora-os-v1" / "scorer").mkdir(parents=True)
            (in_dir / "comp").mkdir(parents=True)
            work_dir.mkdir(parents=True)

            _th.save(
                {"state_dict": _DualTowerUHead().state_dict(), "config": {"spec_dim": 256, "mol_dim": 256, "temperature": 2.0}},
                in_dir / "develuse" / "casmi26-ultrams-head-20261206" / "uhead.pt",
            )
            _th.save(
                {"state_dict": {"dec.weight": _th.zeros((4, 4))}, "config": {"spec_dim": 256}},
                in_dir / "aideesis" / "casmi26-dn-model-v1" / "dnv1_best.pt",
            )
            _json.dump({"M3": ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "c1ccccc1"]}, open(in_dir / "aideesis" / "casmi26-dn-model-v1" / "decoded.json", "w"))
            (in_dir / "ahmedberatozer" / "casmi26-fiora-os-v1" / "scorer" / "fiora_score.py").write_text(
                "import json\n"
                "def setup(device='cpu'):\n"
                "    return None\n"
                "def score_candidates(te, cands_map, max_cands=25, log_every=25, deadline=None, checkpoint_path=None):\n"
                "    out = {}\n"
                "    for mid, cands in cands_map.items():\n"
                "        if mid == 'M4':\n"
                "            out[mid] = {c: (0.94 if 'O=C(O)' in c else 0.12) for c in cands}\n"
                "        elif mid == 'M5':\n"
                "            has_mh_proxy = ((te['molecule_id'] == 'M5') & (te['adduct'] == '[M+H]+')).any()\n"
                "            out[mid] = {c: (0.91 if (has_mh_proxy and 'OCC' in c) else 0.15) for c in cands}\n"
                "        else:\n"
                "            out[mid] = {c: 0.50 for c in cands}\n"
                "    if checkpoint_path:\n"
                "        open(checkpoint_path, 'w').write(json.dumps(out))\n"
                "    return out\n",
                encoding="utf-8",
            )
            sys.modules.pop("fiora_score", None)

            te_df = _pd.DataFrame(
                [
                    {"molecule_id": "M1", "precursor_mz": 152.0706, "adduct": "[M+H]+", "ms2_mzs": [110.060, 152.071], "ms2_normalized_intensities": [1.0, 0.5]},
                    {"molecule_id": "M2", "precursor_mz": 152.0706, "adduct": "[M+H]+", "ms2_mzs": [110.060, 134.060], "ms2_normalized_intensities": [1.0, 0.3]},
                    {"molecule_id": "M2", "precursor_mz": 152.0706, "adduct": "[M+H]+", "ms2_mzs": [110.060, 118.040], "ms2_normalized_intensities": [1.0, 0.4]},
                    {"molecule_id": "M2", "precursor_mz": 150.0560, "adduct": "[M-H]-", "ms2_mzs": [107.037], "ms2_normalized_intensities": [1.0]},
                    {"molecule_id": "M3", "precursor_mz": 195.08736, "adduct": "[M+H]+", "ms2_mzs": [110.071, 138.066, 195.087], "ms2_normalized_intensities": [0.8, 1.0, 0.7]},
                    {"molecule_id": "M4", "precursor_mz": 137.0244, "adduct": "[M-H]-", "ms2_mzs": [45.0000, 53.0397, 63.0240, 65.0397, 75.0240, 93.0346, 137.0244], "ms2_normalized_intensities": [0.08, 0.10, 0.12, 0.35, 0.15, 1.0, 0.40]},
                    {"molecule_id": "M5", "precursor_mz": 168.1019, "adduct": "[M+NH4]+", "ms2_mzs": [105.0335, 140.0706], "ms2_normalized_intensities": [1.0, 0.5]},
                ]
            )
            te_df.to_parquet(in_dir / "comp" / "test.parquet", index=False)

            sub_init = _pd.DataFrame(
                [
                    {"molecule_id": "M1", "smiles": "CC(=O)Nc1ccc(O)cc1;CC(=O)Oc1ccccc1C(=O)O"},
                    {"molecule_id": "M2", "smiles": "CC(=O)Nc1ccc(O)cc1;CC(O)=Nc1ccc(O)cc1;CC(=O)Oc1ccccc1C(=O)O"},
                    {"molecule_id": "M3", "smiles": "CC#N;CCC;CCCC"},
                    {"molecule_id": "M4", "smiles": "O=COc1ccc(O)cc1;O=C(O)c1ccccc1O;Oc1ccc(C=O)cc1O;Oc1ccccc1"},
                    {"molecule_id": "M5", "smiles": "CC(=O)Oc1ccc(C)cc1;O=C(OCC)c1ccccc1"},
                ]
            )
            sub_init.to_csv(work_dir / "submission.csv", index=False)
            _json.dump({"M1": 0.96, "M2": 0.74, "M3": 0.45, "M4": 0.42, "M5": 0.55}, open(work_dir / "base_regime_meta.json", "w"))
            _json.dump(
                {
                    "M2": {tautomer_metric_key("CC(=O)Nc1ccc(O)cc1"): 0.85},
                    "M4": {
                        tautomer_metric_key("O=C(O)c1ccccc1O"): 0.89,
                        tautomer_metric_key("O=COc1ccc(O)cc1"): 0.22,
                        tautomer_metric_key("Oc1ccc(C=O)cc1O"): 0.20,
                    },
                },
                open(work_dir / "v18_dreams_scores.json", "w"),
            )
            _json.dump({"M2": [(0.81, 5, "CC(=O)Nc1ccc(O)cc1", "GNPS")]}, open(work_dir / "extlib_1m_analogues.json", "w"))
            _json.dump({"M2": [("M1", 0.78, 5)]}, open(work_dir / "test_molnet_edges.json", "w"))
            _json.dump({"M5": [("M1", 0.76)]}, open(work_dir / "n1c_edges.json", "w"))
            _json.dump(
                {
                    "M5": {
                        "keys": [tautomer_metric_key("O=C(OCC)c1ccccc1")],
                        "smiles": ["O=C(OCC)c1ccccc1"],
                        "s": [1.8],
                        "nb": [0.9],
                        "tower_keys": [tautomer_metric_key("CC(=O)Oc1ccc(C)cc1"), tautomer_metric_key("O=C(OCC)c1ccccc1")],
                        "tower_fz": [-1.2, 2.4],
                        "fz_mean": 0.5,
                        "fz_sd": 1.0,
                    }
                },
                open(work_dir / "vt_lists.json", "w"),
            )

            ns_b = {}
            cell_b_src = "".join(nb["cells"][-2]["source"])
            exec(compile(cell_b_src.rsplit("_apply_v18_lever_b_ultrams_and_frontier_fusion()", 1)[0], "cell_b", "exec"), ns_b)
            ns_b["_apply_v18_lever_b_ultrams_and_frontier_fusion"](input_root=str(in_dir), root_dir=str(work_dir))

            ns_c = {}
            cell_c_src = "".join(nb["cells"][-1]["source"])
            exec(compile(cell_c_src.rsplit("_apply_v18_lever_c_denovo_and_finalize()", 1)[0], "cell_c", "exec"), ns_c)
            ns_c["_apply_v18_lever_c_denovo_and_finalize"](input_root=str(in_dir), root_dir=str(work_dir))

            final_sub = _pd.read_csv(work_dir / "submission.csv", dtype=str)
            assert len(final_sub) == 5 and (work_dir / "submission.parquet").is_file()
            assert (work_dir / "v18_fiora_scores.json").is_file()
            fiora_saved = _json.loads((work_dir / "v18_fiora_scores.json").read_text(encoding="utf-8"))
            assert "M5" in fiora_saved and fiora_saved["M5"].get("O=C(OCC)c1ccccc1", 0.0) > 0.85, f"M5 [M+NH4]+ FIORA proxy failed: {fiora_saved}"
            m1_cands = final_sub.loc[final_sub.molecule_id == "M1", "smiles"].iloc[0].split(";")
            m2_cands = final_sub.loc[final_sub.molecule_id == "M2", "smiles"].iloc[0].split(";")
            m3_cands = final_sub.loc[final_sub.molecule_id == "M3", "smiles"].iloc[0].split(";")
            m4_cands = final_sub.loc[final_sub.molecule_id == "M4", "smiles"].iloc[0].split(";")
            assert m1_cands[0] == "CC(=O)Nc1ccc(O)cc1", "M1 Regime-1 Rank-1 lock violated!"
            assert len(m2_cands) == 2, f"M2 enol-keto tautomer duplicate survived: {m2_cands}"
            assert m3_cands[:2] == ["CC#N", "CCC"] and tautomer_metric_key("Cn1cnc2c1c(=O)n(C)c(=O)n2C") in [tautomer_metric_key(x) for x in m3_cands[2:]], (
                f"M3 Class-3 De Novo tail injection failed: {m3_cands}"
            )
            assert m4_cands[0] == "O=C(O)c1ccccc1O", f"M4 FIORA [M-H]- ICE-blind Rank-1 unlock failed: {m4_cands}"
            print(f"[8/8 E2E NOTEBOOK CELLS 42+43 OK] M1_locked=True | M2_taut_dedup={len(m2_cands)} | M3_cands={m3_cands} | M4_fiora_r1={m4_cands[0]} | M5_proxy_fiora={fiora_saved['M5'].get('O=C(OCC)c1ccccc1')}")
    finally:
        sys.modules.pop("fiora_score", None)
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


if __name__ == "__main__":
    main()
