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

        # [5/8] LEVER A: Guarded DreaMS 725k Block-Cosine Pool Union (K=8, KC=5, W=0.6, lib_max<0.90)
        import json as _json
        import tempfile as _tf
        from pathlib import Path as _P
        import pandas as _pd
        import torch as _th
        import torch.nn as _nn
        from offline_kit.modules.smiles_validation import tautomer_metric_key, validate_and_dedup_top25
        from offline_kit.modules.ultrams_uhead import UltraMSUHeadScorer, load_v18_frontier_weights, score_v18_frontier_features
        from offline_kit.modules.denovo_class3 import (
            Class3DeNovoGenerator,
            filter_mass_feasible_smiles,
            inject_denovo_rank3_tail,
            should_trigger_denovo,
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
        ):
            assert req_ds in kmeta["dataset_sources"], f"Missing dataset {req_ds}"

        cell_a_src = "".join(nb["cells"][-3]["source"])
        assert "DREAMS_UNION_LIB_LOCK = 0.90" in cell_a_src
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
        print(f"[5/8 LEVER A DREAMS-725K UNION OK] K=8,KC=5,W=0.6 | tautomer_unique={len(res_a)}")

        # [6/8] LEVER B: UltraMS U-head CPU fp32 (tims_w=3.0) + v18_frontier_weights (27f, 0-pop, 0 NaNs)
        v18_cfg = load_v18_frontier_weights()
        assert len(v18_cfg["feature_names"]) == 27 and v18_cfg["zero_popularity_verified"] is True
        assert v18_cfg["preserve_base_slots"] == [2, 4, 6, 8, 10] and v18_cfg["preserve_base_top_k"] == 25

        class _DualTowerUHead(_nn.Module):
            def __init__(self):
                super().__init__()
                self.spec_proj = _nn.Linear(256, 32)
                self.mol_proj = _nn.Linear(256, 32)

        class _JointUHead(_nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = _nn.Sequential(_nn.Linear(512, 64), _nn.GELU(), _nn.Linear(64, 1))

        with _tf.TemporaryDirectory() as td:
            td_p = _P(td)
            u_dual_p = td_p / "uhead_dual.pt"
            _th.save({"state_dict": _DualTowerUHead().state_dict(), "config": {"spec_dim": 256, "mol_dim": 256, "temperature": 3.0}}, u_dual_p)
            sc_dual = UltraMSUHeadScorer(u_dual_p, tims_w=3.0)
            assert sc_dual.is_ready and sc_dual.mode == "dual_tower_cpu_fp32"

            u_joint_p = td_p / "uhead_joint.pt"
            _th.save({"state_dict": _JointUHead().state_dict(), "config": {"spec_dim": 256, "mol_dim": 256}}, u_joint_p)
            sc_joint = UltraMSUHeadScorer(u_joint_p, tims_w=3.0)
            assert sc_joint.is_ready and sc_joint.mode == "joint_mlp_cpu_fp32"

            sample_cands = ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O"]
            mzs_b = np.array([110.071, 138.066, 195.088], dtype=np.float64)
            its_b = np.array([0.4, 0.9, 1.0], dtype=np.float64)
            raw_d, z_d = sc_dual.score_candidates(sample_cands, 195.088, mzs_b, its_b, ion_mode=1, is_timstof=True)
            raw_j, z_j = sc_joint.score_candidates(sample_cands, 195.088, mzs_b, its_b, ion_mode=1, is_timstof=True)
            assert np.all(np.isfinite(raw_d)) and np.all(np.isfinite(z_d))
            assert np.all(np.isfinite(raw_j)) and np.all(np.isfinite(z_j))
            deltas_b = score_v18_frontier_features({"ultrams_uhead_z": z_d, "ultrams_uhead_raw": raw_d}, regime="sparse", weights_cfg=v18_cfg)
            assert np.all(np.isfinite(deltas_b))
            print(f"[6/8 LEVER B ULTRAMS CPU FP32 OK] dual={sc_dual.mode}, joint={sc_joint.mode}, 0 NaNs")

        # [7/8] LEVER C: Trigger gate + <=12 ppm mass filter + rank3+/tail injection
        assert should_trigger_denovo(0.69, 0.51) is True
        assert should_trigger_denovo(0.70, 0.80) is False
        assert should_trigger_denovo(0.50, 0.50) is False
        # Caffeine [M+H]+ = 195.087652 exact; Benzene [M+H]+ = 79.054 > 12 ppm invalid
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
        base_c = ["CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"]
        inj_c = inject_denovo_rank3_tail(base_c, [feas_c[0]["smiles"]], lib_max=0.60, r1_unexplained_major=0.75)
        assert inj_c[:2] == base_c[:2] and feas_c[0]["smiles"] in inj_c[2:]
        no_inj = inject_denovo_rank3_tail(base_c, [feas_c[0]["smiles"]], lib_max=0.75, r1_unexplained_major=0.75)
        assert len(no_inj) == 3 and feas_c[0]["smiles"] not in no_inj
        print(f"[7/8 LEVER C DENOVO GATE+12PPM+TAIL OK] triggered_pos={inj_c.index(feas_c[0]['smiles'])}, r12_intact=True")

        # [8/8] END-TO-END MOCK KAGGLE EXECUTION OF EMITTED NOTEBOOK CELLS 42 & 43 (0 NaNs + Top-25 tautomer unique)
        with _tf.TemporaryDirectory() as td:
            td_p = _P(td)
            in_dir = td_p / "input"
            work_dir = td_p / "working"
            (in_dir / "develuse" / "casmi26-ultrams-head-20261206").mkdir(parents=True)
            (in_dir / "aideesis" / "casmi26-dn-model-v1").mkdir(parents=True)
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
            # Mock decoded caffeine JSON alongside dnv1_best.pt for query M3 (`timsTOF` shifted 195.08736 / exact 195.087652)
            _json.dump({"M3": ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "c1ccccc1"]}, open(in_dir / "aideesis" / "casmi26-dn-model-v1" / "decoded.json", "w"))

            te_df = _pd.DataFrame(
                [
                    {"molecule_id": "M1", "precursor_mz": 152.0706, "adduct": "[M+H]+", "ms2_mzs": [110.060, 152.071], "ms2_normalized_intensities": [1.0, 0.5]},
                    {"molecule_id": "M2", "precursor_mz": 152.0706, "adduct": "[M+H]+", "ms2_mzs": [110.060, 134.060], "ms2_normalized_intensities": [1.0, 0.3]},
                    {"molecule_id": "M2", "precursor_mz": 152.0706, "adduct": "[M+H]+", "ms2_mzs": [110.060, 118.040], "ms2_normalized_intensities": [1.0, 0.4]},
                    {"molecule_id": "M3", "precursor_mz": 195.08736, "adduct": "[M+H]+", "ms2_mzs": [110.071, 138.066, 195.087], "ms2_normalized_intensities": [0.8, 1.0, 0.7]},
                ]
            )
            te_df.to_parquet(in_dir / "comp" / "test.parquet", index=False)

            sub_init = _pd.DataFrame(
                [
                    {"molecule_id": "M1", "smiles": "CC(=O)Nc1ccc(O)cc1;CC(=O)Oc1ccccc1C(=O)O"},
                    {"molecule_id": "M2", "smiles": "CC(=O)Nc1ccc(O)cc1;CC(O)=Nc1ccc(O)cc1;CC(=O)Oc1ccccc1C(=O)O"},
                    {"molecule_id": "M3", "smiles": "CC#N;CCC;CCCC"},
                ]
            )
            sub_init.to_csv(work_dir / "submission.csv", index=False)
            _json.dump({"M1": 0.96, "M2": 0.74, "M3": 0.45}, open(work_dir / "base_regime_meta.json", "w"))
            _json.dump({"M2": {tautomer_metric_key("CC(=O)Nc1ccc(O)cc1"): 0.85}}, open(work_dir / "v18_dreams_scores.json", "w"))
            _json.dump({"M2": [(0.81, 5, "CC(=O)Nc1ccc(O)cc1", "GNPS")]}, open(work_dir / "extlib_1m_analogues.json", "w"))
            _json.dump({"M2": [("M1", 0.78, 5)]}, open(work_dir / "test_molnet_edges.json", "w"))

            ns_b = {}
            cell_b_src = "".join(nb["cells"][-2]["source"])
            exec(compile(cell_b_src.rsplit("_apply_v18_lever_b_ultrams_and_frontier_fusion()", 1)[0], "cell_b", "exec"), ns_b)
            ns_b["_apply_v18_lever_b_ultrams_and_frontier_fusion"](input_root=str(in_dir), root_dir=str(work_dir))

            ns_c = {}
            cell_c_src = "".join(nb["cells"][-1]["source"])
            exec(compile(cell_c_src.rsplit("_apply_v18_lever_c_denovo_and_finalize()", 1)[0], "cell_c", "exec"), ns_c)
            ns_c["_apply_v18_lever_c_denovo_and_finalize"](input_root=str(in_dir), root_dir=str(work_dir))

            final_sub = _pd.read_csv(work_dir / "submission.csv", dtype=str)
            assert len(final_sub) == 3 and (work_dir / "submission.parquet").is_file()
            m1_cands = final_sub.loc[final_sub.molecule_id == "M1", "smiles"].iloc[0].split(";")
            m2_cands = final_sub.loc[final_sub.molecule_id == "M2", "smiles"].iloc[0].split(";")
            m3_cands = final_sub.loc[final_sub.molecule_id == "M3", "smiles"].iloc[0].split(";")
            assert m1_cands[0] == "CC(=O)Nc1ccc(O)cc1", "M1 Regime-1 Rank-1 lock violated!"
            assert len(m2_cands) == 2, f"M2 enol-keto tautomer duplicate survived: {m2_cands}"
            assert m3_cands[:2] == ["CC#N", "CCC"] and tautomer_metric_key("Cn1cnc2c1c(=O)n(C)c(=O)n2C") in [tautomer_metric_key(x) for x in m3_cands[2:]], (
                f"M3 Class-3 De Novo tail injection failed: {m3_cands}"
            )
            print(f"[8/8 E2E NOTEBOOK CELLS 42+43 OK] M1_locked=True | M2_taut_dedup={len(m2_cands)} | M3_cands={m3_cands}")
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


if __name__ == "__main__":
    main()
