#!/usr/bin/env python3
"""100% Offline Verification Gate for `offline_kit/`.

Blocks `socket.socket.connect` and `socket.create_connection`, imports every module and raw table
in `offline_kit/`, runs a real smoke test on 10 MS2 spectra from `data/raw/test.parquet`,
verifies non-NaN/non-constant outputs, SHA-256 manifest integrity, 0 network calls, and
Kaggle dataset readiness.
"""
from __future__ import annotations

import hashlib
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_strict_offline_tests() -> None:
    t0 = time.time()
    orig_connect = socket.socket.connect
    orig_create = socket.create_connection

    def _blocked_net(*args, **kwargs):
        raise RuntimeError("OFFLINE VIOLATION: attempted outbound network connection!")

    socket.socket.connect = _blocked_net
    socket.create_connection = _blocked_net
    try:
        from rdkit import Chem
        from offline_kit import DATA_DIR, KIT_ROOT, TABLES_DIR
        from offline_kit.modules import (
            adduct_ppm_error,
            build_test_molecular_network,
            calibrate_intra_query,
            canonicalize_and_key,
            coconut_lotus_membership,
            compute_asymmetric_coverage,
            compute_intra_query_features,
            ertl_np_and_sa,
            formula_exact_mass,
            formula_rdbe_and_np_elem,
            greedy_modified_cosine,
            init_magma_engine,
            ionizable_polarity_score,
            load_adduct_catalogue,
            load_coconut_lotus_lookup,
            load_neutral_loss_atlas,
            neutral_mass_from_adduct,
            normalize_adduct_name,
            precursor_mz_from_neutral,
            preprocess_ms2_peaks,
            propagate_network_consensus,
            scan_extlib_exact_and_analogues,
            score_candidate_intrinsic,
            score_candidates_by_analogues,
            score_candidates_by_biochem_derivatives,
            score_contrastive_isomers,
            score_mol_magma_asymmetric,
            score_neutral_loss_specificity,
            tanimoto_consensus_rerank,
            validate_and_dedup_top25,
        )

        # 1. Verify manifest & Kaggle dataset metadata (0 missing files, exact SHA-256 match when local data/ is present)
        assert (KIT_ROOT / "dataset-metadata.json").is_file(), "Missing Kaggle dataset-metadata.json"
        if (DATA_DIR / "manifest.json").is_file():
            manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
            for rel, info in manifest["files"].items():
                fp = KIT_ROOT / rel
                assert fp.is_file(), f"Missing manifest file: {fp}"
                assert _sha256(fp) == info["sha256"], f"SHA-256 mismatch on {rel}"
            print(f"[1/5 MANIFEST OK] {len(manifest['files'])} files verified (0 missing, exact SHA-256)")
        else:
            manifest = None
            print("[1/5 SKIP-EXT] offline_kit/data/manifest.json absent (gitignored data/); dataset-metadata.json verified")

        # 2. Verify raw tables: 49 adducts + 32 MS2Analyzer neutral losses + formula & mcule parquets + COCONUT/LOTUS binary + v15/v16/v18 weights
        by_name, aliases = load_adduct_catalogue()
        atlas = load_neutral_loss_atlas()
        assert len(by_name) == 49, f"Expected 49 adducts, got {len(by_name)}"
        assert len(atlas) == 32, f"Expected 32 neutral losses, got {len(atlas)}"
        assert normalize_adduct_name("[M+CH2O2-H]-") == "[M+FA-H]-"
        caff_m = formula_exact_mass("C8H10N4O2")
        assert caff_m is not None and abs(caff_m - 194.0803756) < 1e-5
        assert abs(adduct_ppm_error(caff_m, 195.087652, "[M+H]+", timstof_ppm_corr=0.0)) < 0.05
        assert abs(precursor_mz_from_neutral(caff_m, "[M+H]+") - 195.087652) < 1e-4

        fp_p = DATA_DIR / "formula_physics_lookup.parquet"
        mc_p = DATA_DIR / "mcule_intrinsic_priors.parquet"
        mc_tbl = None
        mc_masses = None
        data_msg = "parquets_skipped_gitignored"
        if fp_p.is_file() and mc_p.is_file():
            fp_tbl = pd.read_parquet(fp_p)
            mc_tbl = pd.read_parquet(mc_p)
            mc_masses = mc_tbl["exact_mass"].to_numpy(dtype=np.float64)
            assert np.all(np.diff(mc_masses) >= 0), "mcule_intrinsic_priors not sorted by exact_mass!"
            data_msg = f"{len(fp_tbl):,} formulas, {len(mc_tbl):,} pre-scored structures"
        cl_p = DATA_DIR / "coconut_lotus_ik14.parquet"
        cl_msg = ""
        if cl_p.is_file():
            cl_df = pd.read_parquet(cl_p)
            assert list(cl_df.columns) == ["inchikey14", "in_coconut", "in_lotus"], "Unexpected COCONUT/LOTUS columns!"
            coco_s, lotus_s = load_coconut_lotus_lookup()
            assert len(coco_s) > 300_000 and len(lotus_s) > 100_000
            assert coconut_lotus_membership("REFJWTPEDVJJIY") == (1.0, 1.0)  # Quercetin
            cl_msg = f", COCONUT/LOTUS({len(cl_df):,} bin)"
        v15_w = json.loads((TABLES_DIR / "v15_regime_weights.json").read_text(encoding="utf-8"))
        assert v15_w["zero_popularity_verified"] is True
        assert v15_w["oof_cv_real_msms"]["delta_vs_v14"] >= 0.0020
        for wk in ("weights_global", "weights_regime_sparse", "weights_regime_rich_pos", "weights_regime_rich_neg"):
            warr = np.asarray(v15_w[wk], dtype=np.float64)
            assert len(warr) == len(v15_w["feature_names"]) and np.all(np.isfinite(warr))
        v16_msg = ""
        v16_wp = TABLES_DIR / "v16_regime_weights.json"
        if v16_wp.is_file():
            v16_w = json.loads(v16_wp.read_text(encoding="utf-8"))
            assert v16_w["zero_popularity_verified"] is True
            assert v16_w["oof_cv_summary"]["delta_v16_vs_v15"] >= 0.0020
            assert 0.50 <= float(v16_w.get("molnet_min_mod_cos", 0.60)) <= 0.90
            for wk in ("weights_global", "weights_regime_sparse", "weights_regime_rich_pos", "weights_regime_rich_neg"):
                warr = np.asarray(v16_w[wk], dtype=np.float64)
                assert len(warr) == len(v16_w["feature_names"]) and np.all(np.isfinite(warr))
            v16_msg = f", v16_regime_weights ({len(v16_w['feature_names'])}f, Δ_vs_v15={v16_w['oof_cv_summary']['delta_v16_vs_v15']:+.5f})"
        v18_msg = ""
        v18_wp = TABLES_DIR / "v18_frontier_weights.json"
        if v18_wp.is_file():
            v18_w = json.loads(v18_wp.read_text(encoding="utf-8"))
            assert v18_w["zero_popularity_verified"] is True
            assert v18_w["preserve_base_slots"] == [2, 4, 6, 8, 10] and v18_w["preserve_base_top_k"] == 25
            for wk in ("weights_global", "weights_regime_sparse", "weights_regime_rich_pos", "weights_regime_rich_neg"):
                warr = np.asarray(v18_w[wk], dtype=np.float64)
                assert len(warr) == len(v18_w["feature_names"]) and np.all(np.isfinite(warr))
            v18_msg = f", v18_frontier_weights ({len(v18_w['feature_names'])}f, 0-pop)"
        print(
            f"[2/5 TABLES OK] 49 adducts, 32 MS2Analyzer losses, {data_msg}{cl_msg}, "
            f"v15_regime_weights (Δ_CV={v15_w['oof_cv_real_msms']['delta_vs_v14']:+.5f}){v16_msg}{v18_msg}"
        )

        # 3. Verify intrinsic chemistry (non-constant, non-NaN) & SMARTS neutral-loss specificity
        np_caff, sa_caff = ertl_np_and_sa("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
        np_flav, sa_flav = ertl_np_and_sa("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")  # Quercetin
        assert np.isfinite(np_caff) and np.isfinite(np_flav) and np_flav > np_caff
        assert ionizable_polarity_score("CC(=O)O", "negative") > ionizable_polarity_score("CCN", "negative")
        assert ionizable_polarity_score("CCN", "positive") > ionizable_polarity_score("CCCC", "positive")
        rdbe_ok, rdbe_v, np_el = formula_rdbe_and_np_elem("C15H10O7")
        assert rdbe_ok == 1.0 and rdbe_v == 11.0 and np_el == 1.0

        # Asymmetric sulfate loss test: sulfate molecule gets positive bonus, non-sulfate gets penalized
        s_has = score_neutral_loss_specificity("c1ccccc1OS(=O)(=O)O", 173.0, np.array([93.043]), np.array([1.0]), timstof_ppm_corr=0.0)
        s_no = score_neutral_loss_specificity("c1ccccc1OCC(=O)O", 173.0, np.array([93.043]), np.array([1.0]), timstof_ppm_corr=0.0)
        assert s_has["nl_combined"] > s_no["nl_combined"] and s_no["nl_smarts_penalty"] > 0.0
        print(f"[3/5 PHYSICS OK] Ertl NP quercetin={np_flav:.3f} > caffeine={np_caff:.3f}, NL sulfate={s_has['nl_combined']:.3f} > non-S={s_no['nl_combined']:.3f}")

        # 4. Verify MAGMa 1.3 asymmetric scorer (when mounted) + coverage + SMILES dedup + v16 modules
        frag_mod = init_magma_engine()
        mg_good = mg_bad = None
        if frag_mod is not None:
            mb_caff = Chem.MolToMolBlock(Chem.MolFromSmiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C"))
            mg_cache = {}
            mg_good = score_mol_magma_asymmetric(frag_mod, mb_caff, 1, np.array([110.0714, 138.0664]), np.array([0.2, 1.0]), 195.088, frag_cache=mg_cache, cache_key="RYYVLZVUVIJVGH")
            mg_good_cached = score_mol_magma_asymmetric(frag_mod, mb_caff, 1, np.array([110.0714, 138.0664]), np.array([0.2, 1.0]), 195.088, frag_cache=mg_cache, cache_key="RYYVLZVUVIJVGH")
            mg_bad = score_mol_magma_asymmetric(frag_mod, mb_caff, 1, np.array([110.0714, 138.0664, 177.9999]), np.array([0.1, 0.2, 1.0]), 195.088, frag_cache=mg_cache, cache_key="RYYVLZVUVIJVGH")
            assert mg_good is not None and mg_good_cached is not None and abs(mg_good["asymmetric_score"] - mg_good_cached["asymmetric_score"]) < 1e-12
            assert len(mg_cache) == 1 and mg_bad is not None and mg_good["asymmetric_score"] > mg_bad["asymmetric_score"]
            assert mg_bad["top5_unexplained_frac"] > mg_good["top5_unexplained_frac"]
            mb_boron = Chem.MolToMolBlock(Chem.MolFromSmiles("OB(O)c1ccccc1"))
            assert score_mol_magma_asymmetric(frag_mod, mb_boron, 1, np.array([110.07]), np.array([1.0]), 123.06, frag_cache=mg_cache, cache_key="BORONTEST00001") is None
        else:
            print("[4/5 SKIP-EXT] MAGMa 1.3 binary absent (/tmp/casmi_tools or /kaggle/input); running all Python offline modules")
        cov = compute_asymmetric_coverage(np.array([110.0714, 138.0664, 177.9999]), np.array([0.1, 0.2, 1.0]), np.array([110.0714, 138.0664]))
        assert cov["unexplained_major_intensity"] > 0.7 and cov["asymmetric_score"] < 0.0
        dedup = validate_and_dedup_top25(["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C", "BAD_SMI", "CCO"])
        assert len(dedup) == 2 and canonicalize_and_key("CCO")[1] is not None

        # Verify Pillar 3 soft analogue transfer, Pillar 2 biochem derivative (+CH2 caffeine vs theophylline),
        # Pillar 3B transductive molecular network, and Pillar 4A contrastive isomer judge!
        caff_smi = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
        theo_smi = "Cn1c2nc[nH]c2c(=O)n(C)c1=O"  # Theophylline = Caffeine - CH2
        ana_sc = score_candidates_by_analogues(
            [caff_smi, theo_smi, "CCCCCCCCCC"],
            [(0.80, 6, caff_smi, "RYYVLZVUVIJVGH")],
        )
        assert np.all(np.isfinite(ana_sc)) and abs(ana_sc[0] - 0.80) < 1e-6 and ana_sc[0] > ana_sc[1] > ana_sc[2]

        bio_res = score_candidates_by_biochem_derivatives(
            [caff_smi, "CCCCCCCCCC"],
            [(0.85, 6, theo_smi, "ZFXYFBGIUFBOJW")],
            query_neutral_mass=caff_m,
            min_analogue_cos=0.50,
            min_analogue_peaks=4,
        )
        assert bio_res["biochem_hit"][0] == 1.0 and bio_res["biochem_mcs_score"][0] > 0.5 and bio_res["biochem_hit"][1] == 0.0
        bio_low = score_candidates_by_biochem_derivatives(
            [caff_smi], [(0.40, 3, theo_smi, "ZFXYFBGIUFBOJW")],
            query_neutral_mass=caff_m, min_analogue_cos=0.50, min_analogue_peaks=4,
        )
        assert bio_low["biochem_hit"][0] == 0.0 and bio_low["biochem_mcs_score"][0] == 0.0

        # Transductive MolNet unit test: two spectra shifted by +CH2 (14.01565 Da) with 4 shared fragment/NL peaks
        m1 = np.array([83.0604, 110.0714, 124.0505, 138.0664, 151.0984], dtype=np.float64)
        it1 = np.array([0.2, 0.5, 0.4, 1.0, 0.3], dtype=np.float64)
        m2 = np.array([83.0604, 110.0714, 124.0505 + 14.01565, 138.0664 + 14.01565, 151.0984 + 14.01565], dtype=np.float64)
        q_net = [
            ("qA", "pos", "[M+H]+", 181.0720, m1, it1, m1[np.argsort(-it1)]),
            ("qB", "pos", "[M+H]+", 195.0877, m2, it1, m2[np.argsort(-it1)]),
        ]
        nbrs = build_test_molecular_network(q_net, min_mod_cos=0.70, min_matched_peaks=4)
        assert "qB" in nbrs and nbrs["qB"][0][0] == "qA" and nbrs["qB"][0][1] > 0.90
        mn_prop = propagate_network_consensus("qB", [caff_smi, "CCCCCCCCCC"], nbrs, {"qA": [theo_smi]})
        assert mn_prop[0] > mn_prop[1] and mn_prop[0] > 0.20

        # Bucket-A Contrastive Isomer Judge: two exact C6H6O4S isomers (phenyl sulfate vs 4-hydroxybenzenesulfonic acid?
        # Use same-formula C6H6O4S: phenyl hydrogen sulfate vs 2-hydroxybenzenesulfonic acid -> sulfate ester vs sulfonic!)
        cis_sc = score_contrastive_isomers(
            ["c1ccccc1OS(=O)(=O)O", "Oc1ccccc1S(=O)(=O)O"],
            172.991, np.array([93.0342, 65.0391]), np.array([1.0, 0.3]),
            top_n=5, timstof_ppm_corr=0.0,
        )
        assert np.all(np.isfinite(cis_sc)) and cis_sc[0] > cis_sc[1]

        iqf = compute_intra_query_features(np.array([3.0, 1.5, 0.5, -1.0]))
        for k_iq in ("z", "prob", "margin_top1", "margin_top2", "rank_pct"):
            assert k_iq in iqf and np.all(np.isfinite(iqf[k_iq]))
        assert abs(float(np.sum(iqf["prob"])) - 1.0) < 1e-6 and abs(float(iqf["margin_top1"][0])) < 1e-9
        assert abs(float(iqf["rank_pct"][0]) - 1.0) < 1e-9 and abs(float(iqf["rank_pct"][-1])) < 1e-9
        mg_msg = (
            f"MAGMa good={mg_good['asymmetric_score']:.3f} > bad={mg_bad['asymmetric_score']:.3f}"
            if (mg_good is not None and mg_bad is not None)
            else "MAGMa=skipped_not_mounted"
        )
        print(
            f"[4/5 MAGMA+CACHE+v16 MODULES OK] {mg_msg} | "
            f"biochem_MCS={bio_res['biochem_mcs_score'][0]:.3f} | MolNet={mn_prop[0]:.3f}>{mn_prop[1]:.3f} | "
            f"ContrastiveIsomer={cis_sc[0]:+.2f}>{cis_sc[1]:+.2f}"
        )

        # 5. Real 10-spectrum end-to-end smoke test on `data/raw/test.parquet` when present; otherwise synthetic multi-molecule offline check
        raw_test_p = REPO_ROOT / "data/raw/test.parquet"
        if raw_test_p.is_file() and mc_tbl is not None and mc_masses is not None:
            te = pd.read_parquet(raw_test_p)
            n_tested = 0
            all_intr_vals, all_magma_vals, all_nl_vals = [], [], []
            q_table_test = []
            for _, row in te.groupby("molecule_id", sort=False).head(1).head(10).iterrows():
                pmz = float(row["precursor_mz"])
                add = str(row["adduct"])
                nm = neutral_mass_from_adduct(pmz, add)
                assert nm is not None and np.isfinite(nm), f"Failed neutral mass for {add} {pmz}"
                qm, qit = preprocess_ms2_peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], pmz)
                assert len(qm) > 0 and np.all(np.isfinite(qm)) and np.all(np.isfinite(qit))
                c_self, n_m = greedy_modified_cosine(qm, qit, qm, qit)
                assert abs(c_self - 1.0) < 1e-6 and n_m == len(qm)
                pol = "neg" if add.endswith("-") else "pos"
                top8 = qm[np.argsort(-qit)[:8]]
                q_table_test.append((str(row["molecule_id"]), pol, normalize_adduct_name(add) or add, pmz, qm, qit, top8))

                # Lookup nearby candidates in offline mcule index (+/- 0.5 Da to guarantee >=5 test cands)
                lo = int(np.searchsorted(mc_masses, nm - 0.5, side="left"))
                hi = int(np.searchsorted(mc_masses, nm + 0.5, side="right"))
                c_smis = mc_tbl["normalized_smiles"].iloc[lo:hi].head(8).tolist()
                if len(c_smis) < 4:
                    c_smis = mc_tbl["normalized_smiles"].head(6).tolist()
                ion_m = -1 if pol == "neg" else 1

                base_sc = np.linspace(1.0, 0.2, len(c_smis))
                order, z_tan = tanimoto_consensus_rerank(c_smis, base_sc, top_k=25, lock_rank1=True)
                assert order[0] == 0 and np.all(np.isfinite(z_tan))
                for sm in c_smis[:3]:
                    m_obj = Chem.MolFromSmiles(sm)
                    intr = score_candidate_intrinsic(m_obj, ion_mode=pol)
                    nl = score_neutral_loss_specificity(m_obj, pmz, qm, qit)
                    all_intr_vals.append(intr["ertl_np"])
                    all_nl_vals.append(nl["nl_combined"])
                    if frag_mod is not None:
                        mg = score_mol_magma_asymmetric(frag_mod, Chem.MolToMolBlock(m_obj), ion_m, qm[:24], qit[:24], pmz)
                        if mg is not None:
                            all_magma_vals.append(mg["asymmetric_score"])
                n_tested += 1

            assert n_tested == 10, f"Expected 10 spectra tested, got {n_tested}"
            assert np.std(all_intr_vals) > 1e-4, "Ertl NP-Score was constant!"
            if frag_mod is not None:
                assert np.std(all_magma_vals) > 1e-4, "MAGMa asymmetric score was constant!"
            assert all(np.isfinite(v) for v in all_intr_vals + all_nl_vals + all_magma_vals)
            z_cal, p_cal = calibrate_intra_query(np.array(all_intr_vals[:6]))
            assert abs(float(np.sum(p_cal)) - 1.0) < 1e-6 and np.all(np.isfinite(z_cal))

            mb_pq = Path("/tmp/sprint_libs/spectra.parquet")
            ana_msg = "mb26_not_present"
            if mb_pq.is_file():
                q_pmz_arr = np.array([q[3] for q in q_table_test], dtype=np.float64)
                q_ord = np.argsort(q_pmz_arr)
                ex_h, soft_a, st_a = scan_extlib_exact_and_analogues(
                    mb_pq, q_table_test, q_pmz_arr[q_ord], q_ord, is_massbank=True, max_analog_cands_per_query=150
                )
                assert len(soft_a) >= 1, "Expected >=1 real soft analogue hit on MassBank-2026!"
                ana_msg = f"mb26_exact={len(ex_h)}, soft_analogues={len(soft_a)}/10 (scored={st_a['n_analog_scored']})"

            mg_std = f"{np.std(all_magma_vals):.3f}" if all_magma_vals else "skipped"
            print(
                f"[5/5 10-SPECTRUM REAL SMOKE TEST OK] 10/10 spectra passed | "
                f"std(ErtlNP)={np.std(all_intr_vals):.3f}, std(MAGMa_asym)={mg_std}, "
                f"{ana_msg}, 0 NaN, 0 network calls in {time.time()-t0:.1f}s"
            )
        else:
            ref_cands = [
                "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
                "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
                "CC(=O)Oc1ccccc1C(=O)O",
                "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
                "CC(=O)Nc1ccc(O)cc1",
            ]
            pmz_s = 195.087652
            qm_s, qit_s = preprocess_ms2_peaks(np.array([110.0714, 138.0664, 195.088]), np.array([0.3, 1.0, 0.4]), pmz_s)
            c_self_s, _ = greedy_modified_cosine(qm_s, qit_s, qm_s, qit_s)
            assert abs(c_self_s - 1.0) < 1e-6
            intr_vals = [score_candidate_intrinsic(Chem.MolFromSmiles(s), ion_mode="pos")["ertl_np"] for s in ref_cands]
            nl_vals = [score_neutral_loss_specificity(Chem.MolFromSmiles(s), pmz_s, qm_s, qit_s)["nl_combined"] for s in ref_cands]
            order, z_tan = tanimoto_consensus_rerank(ref_cands, np.linspace(1.0, 0.2, len(ref_cands)), top_k=25, lock_rank1=True)
            assert order[0] == 0 and np.all(np.isfinite(z_tan))
            assert np.std(intr_vals) > 1e-4 and all(np.isfinite(v) for v in intr_vals + nl_vals)
            z_cal, p_cal = calibrate_intra_query(np.array(intr_vals))
            assert abs(float(np.sum(p_cal)) - 1.0) < 1e-6 and np.all(np.isfinite(z_cal))
            print(
                f"[5/5 SKIP-EXT + SYNTHETIC OFFLINE SMOKE OK] gitignored data/raw/test.parquet absent | "
                f"std(ErtlNP)={np.std(intr_vals):.3f}, 0 NaN, 0 network calls in {time.time()-t0:.1f}s"
            )
    finally:
        socket.socket.connect = orig_connect
        socket.create_connection = orig_create


if __name__ == "__main__":
    run_strict_offline_tests()
