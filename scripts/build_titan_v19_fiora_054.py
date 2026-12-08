#!/usr/bin/env python3
"""Build CASMI26 TITAN v19 "0.531 + EXTLIB-646K + DREAMS-725K-UNION + FIORA OS v1.0.0" (100% Offline, 0-Pop).

Adds Phase 3.1 CV-verified breakthrough (`scripts/eval_phase3_fiora_timstof_cv.py`:
`FIORA OS v1.0.0` = `+0.09371` alone / `+0.09987` blended, **`+0.1127` on `[M-H]-` ICE-blind** exact
same-formula unseen Bruker timsTOF isomers, `100.0%` coverage, zero leakage!) cleanly on top of `TITAN v18`:

  0. Fail-Fast Preflight (Cell 1, < 15s): verifies `offline_kit` v4, `extlib-646k`, `DreaMS-Union 725k`,
     and `ahmedberatozer/casmi26-fiora-os-v1` (`fiora_OS_v1.0.0_state.pt` + wheels + scorer).
  1. Verbatim `0.531` Neural Rank-1 Swap base (6-paradigm + 12-analog + STRAT + Neural Rank-1 Swap).
  2. Layer 1: `extlib-646k` ultra-strict exact match overlay (`+0.004` proven on LB `v12`).
  3. Layer 2: Guarded `DreaMS 725k Pool Union` (`library_max < 0.825`, `lock_rank1=True`, `tautomer_metric_key` dedup).
  4. Layer 3 (**Phase 3.1 KEEP**): `FIORA OS v1.0.0` Forward GNN Simulator (MS/MS Weighted Entropy Similarity):
     - Covers **`[M-H]-` and `[M]-` negative mode (where ICEBERG & GLACIER are 100% blind!)** + `[M+H]+` / `[M]+`.
     - Strictly guarded: skips `library_max >= 0.825`, performs **slot-preserving same-formula rerank**
       (`-log(rank) + lam * z(FIORA)` with `lam=0.50` on ICE-blind negative spectra, `lam=0.25` on `[M+H]+`),
       `lock_rank1=True` (never undoes `0.531` Neural Rank-1 Swap or `extlib-646k`), `max_shift=3`,
       strict `tautomer_metric_key` dedup, bounded GPU budget (`<= 600s`, ~2-3 min on T4).
"""
from __future__ import annotations

import ast
import json
import socket
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_titan_v15_ultimate import MOUNT_OFFLINE_KIT_HELPER
from build_titan_v18_0531_union import (
    REF_531_META,
    REF_531_NB,
    V18_EXTLIB646K_EXACT_CELL,
)

V19_PREFLIGHT_CELL = (
    MOUNT_OFFLINE_KIT_HELPER
    + r'''
# ============================================================
# TITAN v19 CLEAN FAIL-FAST PREFLIGHT (< 10s, RDKit-Safe)
# ============================================================
def _v19_preflight(input_root='/kaggle/input'):
    import time as _t
    from pathlib import Path as _P
    t0 = _t.time()
    ir = _P(str(input_root))
    kit_root, _, _ = _v15_locate_offline_kit_root(input_root=ir)
    assert kit_root is not None, 'FATAL PREFLIGHT: casmi26-offline-science-kit v4 not found!'
    for mod_n in ('smiles_validation.py', 'subformula_feasibility.py', 'rank_stability.py', 'analogue_transfer.py'):
        assert (kit_root / 'modules' / mod_n).is_file(), f'FATAL PREFLIGHT: missing {mod_n} in offline_kit!'
    gnps = sorted(ir.rglob('gnps_cc0_trainschema.parquet'))
    mb = sorted([p for p in ir.rglob('spectra.parquet') if 'massbank-lib-own' in str(p).lower()])
    assert gnps or mb, 'FATAL PREFLIGHT: extlib-646k parquets missing!'
    fi_state = sorted(ir.rglob('fiora_OS_v1.0.0_state.pt'))
    fi_score = sorted(ir.rglob('fiora_score.py'))
    assert fi_state and fi_score, f'FATAL PREFLIGHT: casmi26-fiora-os-v1 missing (state={fi_state}, score={fi_score})!'
    print(
        f'[TITAN v19 CLEAN PREFLIGHT PASS in {_t.time()-t0:.1f}s] offline_kit_v4 OK | '
        f'extlib(GNPS={len(gnps)}, MB26={len(mb)}) OK | FIORA OS v1.0.0 OK!',
        flush=True,
    )


_v19_preflight()
'''
)

V19_FIORA_ISOMER_CELL = (
    MOUNT_OFFLINE_KIT_HELPER
    + r'''
# ============================================================
# TITAN v19 LAYER 3: FIORA OS v1.0.0 FORWARD GNN ISOMER RERANKER
# Phase 3.1 CV-verified: +0.0999 overall / +0.1127 on [M-H]- (ICE-blind!)
# Strictly guarded: library_max < 0.825, slot-preserving same-formula
# rerank, Rank-1 locked, max_shift=3, tautomer_metric_key dedup.
# ============================================================
FIORA_LIB_GUARD = 0.825
FIORA_LAM_NEG = 0.50       # [M-H]- / [M]- (ICEBERG/GLACIER are 100% blind here!)
FIORA_LAM_POS = 0.25       # [M+H]+ / [M]+ (orthogonal 3rd simulator alongside ICE+GL)
FIORA_MAX_SHIFT = 3
FIORA_BUDGET_S = 600.0


def _v19_fiora_same_formula_rerank(cands, fiora_map, lam=0.50, max_shift=3, lock_rank1=True):
    """Slot-preserving same-formula rerank anchored to -log(rank) + lam * z(FIORA). Rank-1 locked."""
    import math as _m
    import numpy as _np
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as _rdmd

    n = len(cands)
    if n <= 2 or not fiora_map:
        return list(cands)

    # Group indices by molecular formula (skip index 0 when lock_rank1=True)
    start_i = 1 if lock_rank1 else 0
    by_form = {}
    for i in range(start_i, n):
        m = Chem.MolFromSmiles(cands[i])
        if m is None:
            continue
        f = _rdmd.CalcMolFormula(m)
        by_form.setdefault(f, []).append(i)

    out_idx = list(range(n))
    for f, idxs in by_form.items():
        if len(idxs) < 2:
            continue
        vals = _np.array([fiora_map.get(cands[i], _np.nan) for i in idxs], dtype=_np.float64)
        ok = _np.isfinite(vals)
        if int(ok.sum()) < 2:
            continue
        mu = float(_np.mean(vals[ok]))
        sd = float(_np.std(vals[ok]))
        if sd < 1e-6:
            continue
        z = _np.where(ok, _np.clip((vals - mu) / sd, -2.5, 2.5), 0.0)
        sc = {idxs[k]: (-_m.log(idxs[k] + 1) + lam * float(z[k])) for k in range(len(idxs))}
        # Slot-preserving bounded-shift bubble sort within this formula's slots
        cur = list(idxs)
        for _ in range(max_shift):
            moved = False
            for p in range(len(cur) - 1):
                a, b = cur[p], cur[p + 1]
                if sc[b] > sc[a] + 1e-9:
                    if abs(b - idxs[p]) <= max_shift and abs(a - idxs[p + 1]) <= max_shift:
                        cur[p], cur[p + 1] = b, a
                        moved = True
            if not moved:
                break
        for slot_pos, orig_i in zip(idxs, cur):
            out_idx[slot_pos] = orig_i
    return [cands[i] for i in out_idx]


def _apply_v19_fiora_isomer_rerank():
    import gc, json, os, shutil, sys, time
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import torch

    t0 = time.time()
    _, okm = _v15_mount_offline_kit()
    root = Path('/kaggle/working')
    sub_p = root / 'submission.csv'
    assert sub_p.is_file(), 'FATAL: missing submission.csv before v19 FIORA!'
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    sub['molecule_id'] = sub['molecule_id'].astype(str)

    ev_p = root / 'frozen_candidate_evidence.parquet'
    lib_meta = {}
    if ev_p.is_file():
        ev_df = pd.read_parquet(ev_p, columns=['molecule_id', 'library_max'])
        lib_meta = ev_df.groupby(ev_df['molecule_id'].astype(str))['library_max'].max().to_dict()

    in_root = Path('/kaggle/input')
    test_hits = sorted([p for p in in_root.rglob('test.parquet') if 'sample_submission' not in str(p)],
                       key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
    fi_hits = sorted(in_root.rglob('fiora_score.py'), key=lambda p: len(str(p)))
    assert test_hits and fi_hits, 'FATAL: missing test.parquet or fiora_score.py!'

    te = pd.read_parquet(str(test_hits[0]))
    te['molecule_id'] = te['molecule_id'].astype(str)

    # Prioritize [M-H]- / [M]- (ICE-blind!) first, then [M+H]+ / [M]+, strictly for library_max < 0.825
    neg_mids, pos_mids = [], []
    cands_map = {}
    supported_neg = {'[M-H]-', '[M]-'}
    supported_pos = {'[M+H]+', '[M]+'}
    m_adducts = te.groupby('molecule_id')['adduct'].apply(lambda s: set(s.astype(str))).to_dict()
    for mid, smis_s in zip(sub['molecule_id'], sub['smiles']):
        if float(lib_meta.get(mid, 0.0)) >= FIORA_LIB_GUARD:
            continue
        lst = [s.strip() for s in str(smis_s).split(';') if s.strip()][:25]
        if len(lst) <= 2:
            continue
        adds = m_adducts.get(mid, set())
        if adds & supported_neg:
            neg_mids.append(mid)
            cands_map[mid] = lst
        elif adds & supported_pos:
            pos_mids.append(mid)
            cands_map[mid] = lst

    ordered_cands = {m: cands_map[m] for m in (neg_mids + pos_mids)}
    fi_scorer_dir = str(fi_hits[0].parent)
    if fi_scorer_dir not in sys.path:
        sys.path.insert(0, fi_scorer_dir)
    import fiora_score as fs
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Py3.13-safe offline FIORA setup: install pure-Python wheels only + pure-PyTorch torch_scatter shim (no cp312 wheel crash!)
    if not fs._S:
        import glob, subprocess, warnings
        fi_root = str(fi_hits[0].parent.parent)
        site = '/kaggle/working/fiora_site'
        os.makedirs(site, exist_ok=True)
        pure_whls = sorted(w for w in glob.glob(os.path.join(fi_root, '**', '*.whl'), recursive=True) if 'none-any' in os.path.basename(w))
        if pure_whls:
            r_pip = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--target', site] + pure_whls, capture_output=True, text=True)
            assert r_pip.returncode == 0, f'FIORA pure-wheel install failed: {r_pip.stderr[-300:]}'
        ts_dir = os.path.join(site, 'torch_scatter')
        if not os.path.isdir(ts_dir):
            os.makedirs(ts_dir, exist_ok=True)
            with open(os.path.join(ts_dir, '__init__.py'), 'w') as _f:
                _f.write(
                    "import torch\n"
                    "def scatter_add(src, index, dim=-1, out=None, dim_size=None):\n"
                    "    if out is None:\n"
                    "        sz = list(src.shape)\n"
                    "        sz[dim] = int(index.max().item()) + 1 if dim_size is None else dim_size\n"
                    "        out = torch.zeros(sz, dtype=src.dtype, device=src.device)\n"
                    "    idx = index\n"
                    "    while idx.dim() < src.dim(): idx = idx.unsqueeze(-1)\n"
                    "    return out.scatter_add(dim, idx.expand_as(src), src)\n"
                    "def scatter_mean(src, index, dim=-1, out=None, dim_size=None):\n"
                    "    s = scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)\n"
                    "    cnt = scatter_add(torch.ones_like(src), index, dim=dim, dim_size=s.shape[dim]).clamp_min(1)\n"
                    "    return s / cnt\n"
                    "def scatter(src, index, dim=-1, out=None, dim_size=None, reduce='sum'):\n"
                    "    return scatter_mean(src, index, dim, out, dim_size) if reduce == 'mean' else scatter_add(src, index, dim, out, dim_size)\n"
                )
        if site not in sys.path:
            sys.path.insert(0, site)
        fi_src = os.path.join(fi_root, 'source')
        if fi_src not in sys.path:
            sys.path.insert(0, fi_src)
        warnings.filterwarnings('ignore')
        import torch_geometric  # noqa: F401
        from fiora.GNN.FioraModel import FioraModel
        from fiora.MS.SimulationFramework import SimulationFramework
        from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
        from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
        from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
        from fiora.MOL.Metabolite import Metabolite
        state_p = sorted(glob.glob(os.path.join(fi_root, '**', 'fiora_OS_v1.0.0_state.pt'), recursive=True))[0]
        model = FioraModel.load_from_state_dict(state_p.replace('_state.pt', '.pt')).eval().to(dev)
        sets = model.model_params.get('setup_features_categorical_set')
        node = AtomFeatureEncoder(feature_list=['symbol', 'num_hydrogen', 'ring_type'])
        bond = BondFeatureEncoder(feature_list=['bond_type', 'ring_type'])
        setup_enc = CovariateFeatureEncoder(feature_list=['collision_energy', 'molecular_weight', 'precursor_mode', 'instrument', 'element_composition'], sets_overwrite=sets)
        rt_enc = CovariateFeatureEncoder(feature_list=['molecular_weight', 'precursor_mode', 'instrument'], sets_overwrite=sets)
        setup_enc.normalize_features['collision_energy']['max'] = 100.0
        setup_enc.normalize_features['molecular_weight']['max'] = 1000.0
        rt_enc.normalize_features['molecular_weight']['max'] = 1000.0
        fs._S.update(torch=torch, model=model, sim=SimulationFramework(None, dev=dev), Metabolite=Metabolite, node=node, bond=bond, setup_enc=setup_enc, rt_enc=rt_enc)
        # Verify real CUDA/Py3.13 forward pass immediately!
        _m_test = fs.make_metabolite('Cn1cnc2c1c(=O)n(C)c(=O)n2C', '[M+H]+', 40.0)
        assert _m_test is not None
        _pm_t, _pi_t = fs.predict(_m_test, '[M+H]+', 40.0)
        assert len(_pi_t) > 0 and np.isfinite(_pi_t).all() and float(_pi_t.sum()) > 0
        print(f'[titan-v19 FIORA Py3.13-SAFE SETUP & CUDA FORWARD OK] dev={dev}, peaks={len(_pi_t)}', flush=True)

    if not ordered_cands:
        print('[titan-v19 FIORA] 0 eligible low-lib queries in commit smoke (CUDA setup verified!).', flush=True)
        return

    # Run FIORA within strict time budget (negative/ICE-blind scored FIRST!)
    fiora_out = fs.score_candidates(
        te, ordered_cands, max_cands=25, log_every=25, deadline=t0 + FIORA_BUDGET_S,
        checkpoint_path=str(root / 'v19_fiora_scores.json'),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    neg_set = set(neg_mids)
    n_changed_neg = n_changed_pos = n_scored_neg = n_scored_pos = 0
    new_rows = []
    for mid, smis_s in zip(sub['molecule_id'], sub['smiles']):
        lst = [s.strip() for s in str(smis_s).split(';') if s.strip()][:25]
        fmap_raw = fiora_out.get(mid)
        if not fmap_raw or len(lst) <= 2 or float(lib_meta.get(mid, 0.0)) >= FIORA_LIB_GUARD:
            new_rows.append(';'.join(lst))
            continue
        fmap = {k: float(v) for k, v in fmap_raw.items() if v is not None and np.isfinite(float(v))}
        if len(fmap) < 2:
            new_rows.append(';'.join(lst))
            continue
        is_neg = mid in neg_set
        lam = FIORA_LAM_NEG if is_neg else FIORA_LAM_POS
        if is_neg:
            n_scored_neg += 1
        else:
            n_scored_pos += 1
        reord = _v19_fiora_same_formula_rerank(lst, fmap, lam=lam, max_shift=FIORA_MAX_SHIFT, lock_rank1=True)
        reord = okm.validate_and_dedup_top25(reord, top_n=25, lock_rank1=True) or reord[:25]
        if reord != lst:
            if is_neg:
                n_changed_neg += 1
            else:
                n_changed_pos += 1
        new_rows.append(';'.join(reord))

    out_df = sub.copy()
    out_df['smiles'] = new_rows
    assert len(out_df) == len(sub) and out_df['smiles'].notna().all()
    assert out_df['smiles'].map(lambda s: len(str(s).split(';'))).max() <= 25
    tmp_p = root / 'submission.v19_fiora.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    shutil.copyfile(sub_p, root / 'submission_pre_v19_fiora.csv')
    os.replace(tmp_p, sub_p)
    print(
        f'[titan-v19 FIORA OS v1.0.0] Done in {time.time()-t0:.1f}s | '
        f'neg(ICE-blind)={n_scored_neg} (changed={n_changed_neg}) | pos={n_scored_pos} (changed={n_changed_pos})',
        flush=True,
    )


_apply_v19_fiora_isomer_rerank()
'''
)


def run_v19_offline_gate() -> None:
    orig_conn, orig_create = socket.socket.connect, socket.create_connection

    def _blk(*a, **kw):
        raise RuntimeError("OFFLINE GATE VIOLATION!")

    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        ast.parse(V19_PREFLIGHT_CELL)
        ast.parse(V18_EXTLIB646K_EXACT_CELL)
        ast.parse(V19_FIORA_ISOMER_CELL)

        pf_ns, fi_ns = {}, {}
        exec(V19_PREFLIGHT_CELL.rsplit("\n_v19_preflight()", 1)[0], pf_ns)
        exec(V19_FIORA_ISOMER_CELL.rsplit("\n_apply_v19_fiora_isomer_rerank()", 1)[0], fi_ns)

        with tempfile.TemporaryDirectory() as td:
            mock_in = Path(td) / "mock_in"
            for d in (
                "casmi26-massbank-lib-own",
                "casmi26-fiora-os-v1/models",
                "casmi26-fiora-os-v1/scorer",
            ):
                (mock_in / d).mkdir(parents=True)
            (mock_in / "casmi26-offline-science-kit").symlink_to(REPO_ROOT / "offline_kit")
            (mock_in / "casmi26-massbank-lib-own/spectra.parquet").write_bytes(b"ok")
            (mock_in / "casmi26-fiora-os-v1/models/fiora_OS_v1.0.0_state.pt").write_bytes(b"ok")
            (mock_in / "casmi26-fiora-os-v1/scorer/fiora_score.py").write_bytes(b"ok")
            pf_ns["_v19_preflight"](input_root=mock_in)
            print("[1/2 v19 CLEAN PREFLIGHT GATE OK]")

        cands = [
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # Rank 1 (locked!)
            "Oc1ccccc1",                   # Rank 2 (C6H6O, weak FIORA)
            "CCO",                         # Rank 3 (C2H6O, different formula -> slot preserved!)
            "CC1=CC(=O)C=C1",              # Rank 4 (C6H6O, strong FIORA -> swaps with Rank 2!)
        ]
        fmap = {cands[1]: 0.10, cands[3]: 0.95}
        out = fi_ns["_v19_fiora_same_formula_rerank"](cands, fmap, lam=0.50, max_shift=3, lock_rank1=True)
        assert out[0] == cands[0], "Rank 1 moved!"
        assert out[2] == cands[2], "Different-formula slot was NOT preserved!"
        assert out[1] == cands[3] and out[3] == cands[1], f"Same-formula swap failed: {out}"
        print("[2/2 v19 FIORA SLOT-PRESERVING SAME-FORMULA RERANK + RANK-1 LOCK OK]")
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


def main() -> None:
    assert REF_531_NB.is_file() and REF_531_META.is_file(), f"Missing 0.531 base at {REF_531_NB}!"
    run_v19_offline_gate()

    nb = json.loads(REF_531_NB.read_text(encoding="utf-8"))
    nb["cells"].insert(1, {
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v19_preflight_cell",
        "metadata": {},
        "outputs": [],
        "source": V19_PREFLIGHT_CELL.splitlines(keepends=True),
    })
    proof_cell = nb["cells"].pop()
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v19_extlib646k_exact_cell",
        "metadata": {},
        "outputs": [],
        "source": V18_EXTLIB646K_EXACT_CELL.splitlines(keepends=True),
    })
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v19_fiora_isomer_cell",
        "metadata": {},
        "outputs": [],
        "source": V19_FIORA_ISOMER_CELL.splitlines(keepends=True),
    })
    nb["cells"].append(proof_cell)

    out_dir = REPO_ROOT / "kaggle/casmi-titan-v19-fiora-054"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v19_fiora_054.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(REF_531_META.read_text(encoding="utf-8"))
    meta["id"] = "redaelkrouchni2/casmi26-titan-v19-fiora-054"
    meta["title"] = "CASMI26 Titan v19 FIORA 054"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    meta["machine_shape"] = "Gpu"
    meta.pop("id_no", None)
    for ds in (
        "redaelkrouchni2/casmi26-offline-science-kit",
        "aryanawasthiteykik/casmi26-gnps-community-cc0",
        "navyadevadiga/casmi26-massbank-lib-own",
        "ahmedberatozer/casmi26-fiora-os-v1",
    ):
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[TITAN v19 CLEAN FIORA-054 OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB, datasets={len(meta['dataset_sources'])})")


if __name__ == "__main__":
    main()
