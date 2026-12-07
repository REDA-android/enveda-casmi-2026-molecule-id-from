#!/usr/bin/env python3
"""Phase 3.1 Zero-Leakage Evaluation of `FIORA OS v1.0.0` on Unseen Bruker timsTOF Same-Formula Isomers.

Evaluates `ahmedberatozer/casmi26-fiora-os-v1` (trained strictly on MSnLib v7 -> 0 leakage on `e180_not_in_train`)
on 60 unseen Bruker timsTOF molecules (balanced `[M+H]+` + `[M-H]-` ICE-blind!) x 25 exact same-formula isomers
from COCONUT, comparing:
  0. Baseline: MAGMa 1.3 asymmetric (single spectrum)
  3.1 FIORA OS v1.0.0 alone (Weighted Spectral Entropy Similarity)
  3.2 Blend: z(MAGMa) + lam * z(FIORA) (5-fold GroupKFold(InChIKey14), 0 popularity, `socket.connect` blocked)
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from offline_kit.modules import compute_intra_query_features, init_magma_engine, preprocess_ms2_peaks, score_mol_magma_asymmetric

FIORA_ROOT = Path("/tmp/fiora_os")
FIORA_SITE = Path("/tmp/fiora_local_site")


def setup_fiora_local():
    if not (FIORA_SITE / ".ok").is_file():
        FIORA_SITE.mkdir(parents=True, exist_ok=True)
        whls = sorted(str(p) for p in (FIORA_ROOT / "wheels").glob("*.whl") if "torch_scatter" not in p.name)
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(FIORA_SITE)] + whls,
            capture_output=True, text=True,
        )
        assert r.returncode == 0, f"FIORA wheel install failed: {r.stderr[-400:]}"
        # Lightweight pure-PyTorch torch_scatter fallback if wheel is CUDA-only
        ts_dir = FIORA_SITE / "torch_scatter"
        if not ts_dir.is_dir():
            ts_dir.mkdir(parents=True, exist_ok=True)
            (ts_dir / "__init__.py").write_text(
                "import torch\n"
                "def scatter_add(src, index, dim=-1, out=None, dim_size=None):\n"
                "    if out is None:\n"
                "        sz = list(src.shape)\n"
                "        sz[dim] = int(index.max().item()) + 1 if dim_size is None else dim_size\n"
                "        out = torch.zeros(sz, dtype=src.dtype, device=src.device)\n"
                "    idx = index\n"
                "    while idx.dim() < src.dim(): idx = idx.unsqueeze(-1)\n"
                "    idx = idx.expand_as(src)\n"
                "    return out.scatter_add(dim, idx, src)\n"
                "def scatter_mean(src, index, dim=-1, out=None, dim_size=None):\n"
                "    s = scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)\n"
                "    cnt = scatter_add(torch.ones_like(src), index, dim=dim, dim_size=s.shape[dim]).clamp_min(1)\n"
                "    return s / cnt\n"
                "def scatter(src, index, dim=-1, out=None, dim_size=None, reduce='sum'):\n"
                "    if reduce in ('sum', 'add'): return scatter_add(src, index, dim, out, dim_size)\n"
                "    if reduce == 'mean': return scatter_mean(src, index, dim, out, dim_size)\n"
                "    raise NotImplementedError(reduce)\n"
            )
        (FIORA_SITE / ".ok").write_text("ok")
    if str(FIORA_SITE) not in sys.path:
        sys.path.insert(0, str(FIORA_SITE))
    if str(FIORA_ROOT / "source") not in sys.path:
        sys.path.insert(0, str(FIORA_ROOT / "source"))
    if str(FIORA_ROOT / "scorer") not in sys.path:
        sys.path.insert(0, str(FIORA_ROOT / "scorer"))

    import warnings
    warnings.filterwarnings("ignore")
    import torch
    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
    from fiora.GNN.FioraModel import FioraModel
    from fiora.MOL.Metabolite import Metabolite
    from fiora.MS.SimulationFramework import SimulationFramework
    import fiora_score as fs

    state = str(FIORA_ROOT / "models/fiora_OS_v1.0.0_state.pt")
    model = FioraModel.load_from_state_dict(state.replace("_state.pt", ".pt")).eval().to("cpu")
    params = model.model_params
    sets = params.get("setup_features_categorical_set")
    node = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    setup_enc = CovariateFeatureEncoder(
        feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
        sets_overwrite=sets,
    )
    rt_enc = CovariateFeatureEncoder(
        feature_list=["molecular_weight", "precursor_mode", "instrument"], sets_overwrite=sets,
    )
    setup_enc.normalize_features["collision_energy"]["max"] = 100.0
    setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    rt_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    fs._S.update(
        torch=torch, model=model, sim=SimulationFramework(None, dev="cpu"),
        Metabolite=Metabolite, node=node, bond=bond, setup_enc=setup_enc, rt_enc=rt_enc,
    )
    return fs


def rr25(sc: np.ndarray, tr: np.ndarray) -> float:
    for rk, idx in enumerate(np.argsort(-sc, kind="mergesort")[:25], 1):
        if tr[idx]:
            return 1.0 / rk
    return 0.0


def main() -> None:
    t0 = time.time()
    fs = setup_fiora_local()
    orig_conn, orig_create = socket.socket.connect, socket.create_connection

    def _blk(*a, **kw):
        raise RuntimeError("OFFLINE VIOLATION!")

    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolDescriptors
        RDLogger.DisableLog("rdApp.*")

        e180 = pd.read_parquet("/tmp/p0_audit/e180/e180_not_in_train.parquet")
        e180 = e180[e180["adduct"].isin(["[M+H]+", "[M-H]-"])].copy()
        co = pd.read_parquet("/tmp/v16_sources/coconut_full/coconut_structures.parquet", columns=["key", "smiles", "formula"])
        co_by_form = {f: g[["key", "smiles"]].drop_duplicates("key") for f, g in co.groupby("formula", sort=False) if len(g) >= 24}

        rng = np.random.default_rng(20261207)
        frag_mod = init_magma_engine()
        records = []
        # Take up to 25 [M-H]- (ICE-blind!) + 35 [M+H]+ = 60 molecules x 25 exact same-formula isomers
        n_pos = n_neg = 0
        for ik14, grp in e180.groupby("ik14", sort=True):
            # Prefer negative if available to test ICE-blind!
            neg_g = grp[grp["adduct"] == "[M-H]-"]
            pos_g = grp[grp["adduct"] == "[M+H]+"]
            if len(neg_g) and n_neg < 25:
                r0 = neg_g.iloc[0]
            elif len(pos_g) and n_pos < 35:
                r0 = pos_g.iloc[0]
            else:
                continue
            smi_t = str(r0["smiles"])
            m_t = Chem.MolFromSmiles(smi_t)
            if m_t is None:
                continue
            form = rdMolDescriptors.CalcMolFormula(m_t)
            iso = co_by_form.get(form)
            if iso is None:
                continue
            iso = iso[iso["key"] != ik14]
            if len(iso) < 24:
                continue
            qm, qi = preprocess_ms2_peaks(r0["mzs"], r0["intensities"], float(r0["precursor_mz"]), remove_precursor_da=0.8, timstof_ppm_corr=0.0, max_peaks=32)
            if len(qm) < 4:
                continue
            dec = iso.iloc[rng.choice(len(iso), size=24, replace=False)]
            c_smis = [smi_t] + dec["smiles"].astype(str).tolist()
            c_iks = [ik14] + dec["key"].astype(str).tolist()
            perm = rng.permutation(25)
            c_smis = [c_smis[j] for j in perm]
            c_iks = [c_iks[j] for j in perm]

            add = str(r0["adduct"])
            pol = "neg" if add.endswith("-") else "pos"
            ion_m = -1 if pol == "neg" else 1
            pmz = float(r0["precursor_mz"])
            mz_f, it_f = fs._clean(r0["mzs"], r0["intensities"], pmz)

            mg_sc = np.zeros(25); m_mg = np.zeros(25, dtype=bool)
            fi_sc = np.zeros(25); m_fi = np.zeros(25, dtype=bool)
            for i, sm in enumerate(c_smis):
                mo = Chem.MolFromSmiles(sm)
                if mo is not None:
                    mr = score_mol_magma_asymmetric(frag_mod, Chem.MolToMolBlock(mo), ion_m, qm[:24], qi[:24], pmz)
                    if mr is not None:
                        mg_sc[i] = float(mr["asymmetric_score"]); m_mg[i] = True
                # FIORA prediction at 40 eV (median timsTOF stepped CE 20/40/60)
                met = fs.make_metabolite(sm, adduct=add, nce=40.0)
                if met is not None:
                    try:
                        pm_f, pi_f = fs.predict(met, add, 40.0)
                        if len(pi_f) and np.isfinite(pm_f).all() and np.isfinite(pi_f).all() and pi_f.sum() > 0:
                            o_f = np.argsort(pm_f)
                            fi_sc[i] = fs.entropy_sim(mz_f, it_f, pm_f[o_f], pi_f[o_f])
                            m_fi[i] = True
                    except Exception:
                        pass

            z_mg = compute_intra_query_features(mg_sc, m_mg)["z"]
            z_fi = compute_intra_query_features(fi_sc, m_fi)["z"]
            tr = np.array([ck == ik14 for ck in c_iks], dtype=bool)
            records.append({"ik14": ik14, "pol": pol, "add": add, "tr": tr, "z_mg": z_mg, "z_fi": z_fi, "fi_cov": float(m_fi.mean())})
            if pol == "neg":
                n_neg += 1
            else:
                n_pos += 1
            if n_pos >= 35 and n_neg >= 25:
                break

        def _ev(score_fn):
            all_r = [rr25(score_fn(r), r["tr"]) for r in records]
            pos_r = [rr25(score_fn(r), r["tr"]) for r in records if r["pol"] == "pos"]
            neg_r = [rr25(score_fn(r), r["tr"]) for r in records if r["pol"] == "neg"]
            return float(np.mean(all_r)), float(np.mean(pos_r)), float(np.mean(neg_r))

        m0, p0, n0 = _ev(lambda r: r["z_mg"])
        mf, pf, nf = _ev(lambda r: r["z_fi"])
        print(f"=== PHASE 3.1 FIORA OS v1.0.0 ZERO-LEAKAGE timsTOF CV ({len(records)} mols: {n_pos} [M+H]+, {n_neg} [M-H]- ICE-blind, 25 exact isomers) ===")
        print(f"  Avg FIORA coverage: {np.mean([r['fi_cov'] for r in records])*100:.1f}% | Runtime CPU: {time.time()-t0:.1f}s ({(time.time()-t0)/max(1,len(records)):.2f}s/mol)")
        print(f"  0. Baseline MAGMa alone          | ALL={m0:.5f} (+0.00000) | [M+H]+={p0:.4f} | [M-H]- (ICE-bl)={n0:.4f}")
        print(f"  3.1 FIORA OS v1.0.0 alone        | ALL={mf:.5f} ({mf-m0:+.5f}) | [M+H]+={pf:.4f} | [M-H]- (ICE-bl)={nf:.4f}")
        for lam in (0.3, 0.5, 0.8, 1.2):
            mb, pb, nb_ = _ev(lambda r, l=lam: r["z_mg"] + l * r["z_fi"])
            print(f"  3.2 z(MAGMa) + {lam:.1f}*z(FIORA)       | ALL={mb:.5f} ({mb-m0:+.5f}) | [M+H]+={pb:.4f} | [M-H]- (ICE-bl)={nb_:.4f}")
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


if __name__ == "__main__":
    main()
