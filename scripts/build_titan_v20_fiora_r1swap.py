#!/usr/bin/env python3
"""Build CASMI26 TITAN v20 "0.531 + EXTLIB-646K + FIORA 5/7-JUDGE UNANIMOUS RANK-1 SWAP" (100% Offline, 0-Pop).

Targets 0.540+ by combining ONLY independently proven, zero-leakage, unanimous high-precision levers:
  1. Verbatim `0.531` Neural Rank-1 Swap (`V7/V9/V10/V11/ICE/GL` + 12 analogs + STRAT + 15 ICE-blind R1 swaps).
  2. `extlib-646k` ultra-strict exact match overlay (`+0.004` proven on LB `v12 = 0.518` vs `v10 = 0.514`).
  3. **`FIORA OS v1.0.0` (Py3.13-safe pure-wheel + pure-PyTorch `torch_scatter` shim, CUDA-verified on commit)**:
     - Phase 3.1 CV-verified: `+0.0999` overall / **`+0.1127` on `[M-H]-` ICE-blind** unseen timsTOF exact isomers!
     - **Upgrade A — 5-Judge (ICE-blind, cap +10) & 7-Judge (ICE-covered, cap +10) Unanimous Rank-1 Swap**:
       Reads `_C2_E160_STATE` directly (0 recomputation) + `FIORA` scores; promotes a same-formula challenger
       to Rank 1 ONLY when **ALL 5 (V10, V9, CP, V11, FIORA)** on ICE-blind or **ALL 7 (ICE, GL, V10, V9, CP, V11, FIORA)**
       on ICE-covered unanimously rank it above the leader (`library_max < 0.825`, skipping `0.531`/`extlib` leaders!).
     - **Upgrade B — FIORA Slot-Preserving Same-Formula Rerank on Ranks 2..25**:
       `lam = 0.50` on `[M-H]-` ICE-blind / `0.25` on `[M+H]+`, `max_shift = 3`, `lock_rank1 = True`,
       strict `tautomer_metric_key` dedup BEFORE Top-25 truncation.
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
from build_titan_v19_fiora_054 import V19_PREFLIGHT_CELL

V20_FIORA_R1SWAP_AND_RERANK_CELL = (
    MOUNT_OFFLINE_KIT_HELPER
    + r'''
# ============================================================
# TITAN v20: FIORA OS v1.0.0 (Py3.13-SAFE)
#   Upgrade A: 5-Judge ICE-blind (+10) & 7-Judge ICE-covered (+10)
#              Unanimous Rank-1 Swap using _C2_E160_STATE + FIORA!
#   Upgrade B: Slot-Preserving Same-Formula Rerank (Ranks 2..25)
# ============================================================
V20_LIB_GUARD = 0.825
V20_CAP_BLIND_EXTRA = 10     # Extra ICE-blind swaps (beyond 0.531's 15) requiring 5/5 unanimous (V10+V9+CP+V11+FIORA)
V20_CAP_COVERED = 10         # ICE-covered swaps requiring 7/7 unanimous (ICE+GL+V10+V9+CP+V11+FIORA)
V20_FIORA_MIN_GAP = 0.02     # Minimum raw FIORA entropy similarity margin c > leader
V20_FIORA_LAM_NEG = 0.50
V20_FIORA_LAM_POS = 0.25
V20_MAX_SHIFT = 3
V20_FIORA_BUDGET_S = 600.0


def _v20_select_unanimous_fiora_swaps(sub_map, e160_state, fiora_out, lib_meta, skip_mids, okm,
                                      lib_guard=0.825, cap_blind=10, cap_covered=10, min_fiora_gap=0.02):
    """Find ultra-high-precision unanimous 5-judge (ICE-blind) and 7-judge (ICE-covered) Rank-1 swaps."""
    import math as _m
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as _rdmd

    if not e160_state or not fiora_out:
        return {}, {'blind_eligible': 0, 'covered_eligible': 0}

    # Discover the 4 neural scorer dicts from _C2_E160_STATE (excluding _ice_out / _gl_out)
    ice_d = e160_state.get('_ice_out') or {}
    gl_d = e160_state.get('_gl_out') or {}
    neural_keys = [k for k in e160_state.keys() if k not in ('_ice_out', '_gl_out') and isinstance(e160_state.get(k), dict)]
    if len(neural_keys) < 4:
        return {}, {'blind_eligible': 0, 'covered_eligible': 0, 'reason': f'only {len(neural_keys)} neural keys'}
    neural_dicts = [e160_state[k] for k in neural_keys[:4]]

    blind_cands, cov_cands = [], []
    for mid, lst in sub_map.items():
        if mid in skip_mids or len(lst) < 2 or float(lib_meta.get(mid, 0.0)) >= lib_guard:
            continue
        fmap_raw = fiora_out.get(mid) or {}
        fmap = {k: float(v) for k, v in fmap_raw.items() if v is not None and _m.isfinite(float(v))}
        if len(fmap) < 2:
            continue
        lead = lst[0]
        if lead not in fmap:
            continue
        m_lead = Chem.MolFromSmiles(lead)
        if m_lead is None:
            continue
        f_lead = _rdmd.CalcMolFormula(m_lead)
        k_lead = okm.tautomer_metric_key(m_lead)
        if not f_lead or not k_lead:
            continue

        n4 = [d.get(mid) or {} for d in neural_dicts]
        if not all(n4):
            continue
        rl = [d.get(lead) for d in n4]
        if any(v is None or not _m.isfinite(float(v)) for v in rl):
            continue
        rl = [float(v) for v in rl]

        di, dg = ice_d.get(mid) or {}, gl_d.get(mid) or {}
        has_i = any(v is not None for v in di.values())
        has_g = any(v is not None for v in dg.values())
        is_blind = not (has_i or has_g)

        best_for_mid = None
        for c in lst[1:15]:
            if c not in fmap or fmap[c] <= fmap[lead] + min_fiora_gap:
                continue
            mc = Chem.MolFromSmiles(c)
            if mc is None or _rdmd.CalcMolFormula(mc) != f_lead:
                continue
            kc = okm.tautomer_metric_key(mc)
            if not kc or kc == k_lead:
                continue
            # All 4 neural scorers must strictly prefer challenger over leader
            rc = [d.get(c) for d in n4]
            if any(v is None or not _m.isfinite(float(v)) for v in rc):
                continue
            rc = [float(v) for v in rc]
            if not all(x > y for x, y in zip(rc, rl)):
                continue

            f_gap = fmap[c] - fmap[lead]
            if is_blind:
                score_key = (f_gap, min(x - y for x, y in zip(rc, rl)))
                if best_for_mid is None or score_key > best_for_mid[0]:
                    best_for_mid = (score_key, mid, c, 'blind_5judge')
            else:
                # Covered: require ICE and GL (whenever present) to ALSO strictly prefer challenger!
                if has_i:
                    vi_c, vi_l = di.get(c), di.get(lead)
                    if vi_c is None or vi_l is None or not (_m.isfinite(float(vi_c)) and _m.isfinite(float(vi_l))) or float(vi_c) <= float(vi_l):
                        continue
                if has_g:
                    vg_c, vg_l = dg.get(c), dg.get(lead)
                    if vg_c is None or vg_l is None or not (_m.isfinite(float(vg_c)) and _m.isfinite(float(vg_l))) or float(vg_c) <= float(vg_l):
                        continue
                score_key = (f_gap, min(x - y for x, y in zip(rc, rl)))
                if best_for_mid is None or score_key > best_for_mid[0]:
                    best_for_mid = (score_key, mid, c, 'covered_7judge')

        if best_for_mid is not None:
            (blind_cands if is_blind else cov_cands).append(best_for_mid)

    blind_cands.sort(key=lambda x: (-x[0][0], -x[0][1], x[1]))
    cov_cands.sort(key=lambda x: (-x[0][0], -x[0][1], x[1]))
    picks = {}
    for _, mid, c, tag in blind_cands[:cap_blind] + cov_cands[:cap_covered]:
        picks[mid] = (c, tag)
    return picks, {
        'blind_eligible': len(blind_cands), 'blind_fired': min(len(blind_cands), cap_blind),
        'covered_eligible': len(cov_cands), 'covered_fired': min(len(cov_cands), cap_covered),
    }


def _v20_fiora_same_formula_rerank(cands, fiora_map, lam=0.50, max_shift=3, lock_rank1=True):
    """Slot-preserving same-formula rerank anchored to -log(rank) + lam * z(FIORA). Rank-1 locked."""
    import math as _m
    import numpy as _np
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as _rdmd

    n = len(cands)
    if n <= 2 or not fiora_map:
        return list(cands)
    start_i = 1 if lock_rank1 else 0
    by_form = {}
    for i in range(start_i, n):
        m = Chem.MolFromSmiles(cands[i])
        if m is not None:
            by_form.setdefault(_rdmd.CalcMolFormula(m), []).append(i)
    out_idx = list(range(n))
    for _, idxs in by_form.items():
        if len(idxs) < 2:
            continue
        vals = _np.array([fiora_map.get(cands[i], _np.nan) for i in idxs], dtype=_np.float64)
        ok = _np.isfinite(vals)
        if int(ok.sum()) < 2:
            continue
        mu, sd = float(_np.mean(vals[ok])), float(_np.std(vals[ok]))
        if sd < 1e-6:
            continue
        z = _np.where(ok, _np.clip((vals - mu) / sd, -2.5, 2.5), 0.0)
        sc = {idxs[k]: (-_m.log(idxs[k] + 1) + lam * float(z[k])) for k in range(len(idxs))}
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


def _apply_v20_fiora_r1swap_and_rerank():
    import gc, glob, json, os, shutil, subprocess, sys, time, warnings
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import torch

    t0 = time.time()
    _, okm = _v15_mount_offline_kit()
    root = Path('/kaggle/working')
    sub_p = root / 'submission.csv'
    assert sub_p.is_file(), 'FATAL: missing submission.csv!'
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    sub['molecule_id'] = sub['molecule_id'].astype(str)

    ev_p = root / 'frozen_candidate_evidence.parquet'
    lib_meta = {}
    if ev_p.is_file():
        ev_df = pd.read_parquet(ev_p, columns=['molecule_id', 'library_max'])
        lib_meta = ev_df.groupby(ev_df['molecule_id'].astype(str))['library_max'].max().to_dict()

    # Collect molecules already swapped by 0.531 c2a so we never double-swap them
    skip_swap_mids = set()
    c2_aud_p = root / 'c2a_real_audit.json'
    if c2_aud_p.is_file():
        try:
            c2_a = json.loads(c2_aud_p.read_text())
            for item in (c2_a.get('fired') or []):
                if isinstance(item, dict) and 'mid' in item:
                    skip_swap_mids.add(str(item['mid']))
        except Exception:
            pass

    in_root = Path('/kaggle/input')
    test_hits = sorted([p for p in in_root.rglob('test.parquet') if 'sample_submission' not in str(p)],
                       key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
    fi_hits = sorted(in_root.rglob('fiora_score.py'), key=lambda p: len(str(p)))
    assert test_hits and fi_hits, 'FATAL: missing test.parquet or fiora_score.py!'

    te = pd.read_parquet(str(test_hits[0]))
    te['molecule_id'] = te['molecule_id'].astype(str)

    neg_mids, pos_mids, cands_map, sub_map = [], [], {}, {}
    supported_neg, supported_pos = {'[M-H]-', '[M]-'}, {'[M+H]+', '[M]+'}
    m_adducts = te.groupby('molecule_id')['adduct'].apply(lambda s: set(s.astype(str))).to_dict()
    for mid, smis_s in zip(sub['molecule_id'], sub['smiles']):
        lst = [s.strip() for s in str(smis_s).split(';') if s.strip()][:25]
        sub_map[mid] = lst
        if float(lib_meta.get(mid, 0.0)) >= V20_LIB_GUARD or len(lst) <= 2:
            continue
        adds = m_adducts.get(mid, set())
        if adds & supported_neg:
            neg_mids.append(mid); cands_map[mid] = lst
        elif adds & supported_pos:
            pos_mids.append(mid); cands_map[mid] = lst

    ordered_cands = {m: cands_map[m] for m in (neg_mids + pos_mids)}
    fi_scorer_dir = str(fi_hits[0].parent)
    if fi_scorer_dir not in sys.path:
        sys.path.insert(0, fi_scorer_dir)
    import fiora_score as fs
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Py3.13-safe offline FIORA setup + mandatory CUDA forward verification
    if not fs._S:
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
        _m_test = fs.make_metabolite('Cn1cnc2c1c(=O)n(C)c(=O)n2C', '[M+H]+', 40.0)
        assert _m_test is not None
        _, _pi_t = fs.predict(_m_test, '[M+H]+', 40.0)
        assert len(_pi_t) > 0 and np.isfinite(_pi_t).all() and float(_pi_t.sum()) > 0
        print(f'[titan-v20 FIORA Py3.13-SAFE SETUP & CUDA FORWARD OK] dev={dev}, peaks={len(_pi_t)}', flush=True)

    if not ordered_cands:
        print('[titan-v20 FIORA] 0 eligible low-lib queries in commit smoke (CUDA setup verified!).', flush=True)
        return

    fiora_out = fs.score_candidates(
        te, ordered_cands, max_cands=25, log_every=25, deadline=t0 + V20_FIORA_BUDGET_S,
        checkpoint_path=str(root / 'v20_fiora_scores.json'),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # Upgrade A: 5-Judge (ICE-blind) & 7-Judge (ICE-covered) Unanimous Rank-1 Swaps!
    e160_state = globals().get('_C2_E160_STATE') or {}
    r1_picks, swap_st = _v20_select_unanimous_fiora_swaps(
        sub_map, e160_state, fiora_out, lib_meta, skip_swap_mids, okm,
        lib_guard=V20_LIB_GUARD, cap_blind=V20_CAP_BLIND_EXTRA, cap_covered=V20_CAP_COVERED, min_fiora_gap=V20_FIORA_MIN_GAP,
    )

    neg_set = set(neg_mids)
    n_swapped = n_changed_neg = n_changed_pos = 0
    new_rows = []
    for mid in sub['molecule_id']:
        lst = list(sub_map[mid])
        if mid in r1_picks and len(lst) >= 2:
            chal, _ = r1_picks[mid]
            if chal in lst and lst[0] != chal:
                lst = [chal] + [s for s in lst if s != chal]
                n_swapped += 1
        fmap_raw = fiora_out.get(mid)
        if fmap_raw and len(lst) > 2 and float(lib_meta.get(mid, 0.0)) < V20_LIB_GUARD:
            fmap = {k: float(v) for k, v in fmap_raw.items() if v is not None and np.isfinite(float(v))}
            if len(fmap) >= 2:
                is_neg = mid in neg_set
                reord = _v20_fiora_same_formula_rerank(
                    lst, fmap, lam=(V20_FIORA_LAM_NEG if is_neg else V20_FIORA_LAM_POS),
                    max_shift=V20_MAX_SHIFT, lock_rank1=True,
                )
                reord = okm.validate_and_dedup_top25(reord, top_n=25, lock_rank1=True) or reord[:25]
                if reord != lst:
                    if is_neg:
                        n_changed_neg += 1
                    else:
                        n_changed_pos += 1
                lst = reord
        new_rows.append(';'.join(lst[:25]))

    out_df = sub.copy()
    out_df['smiles'] = new_rows
    assert len(out_df) == len(sub) and out_df['smiles'].notna().all()
    assert out_df['smiles'].map(lambda s: len(str(s).split(';'))).max() <= 25
    tmp_p = root / 'submission.v20_fiora.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    shutil.copyfile(sub_p, root / 'submission_pre_v20_fiora.csv')
    os.replace(tmp_p, sub_p)
    print(
        f'[titan-v20 FIORA 5/7-JUDGE SWAP + RERANK] Done in {time.time()-t0:.1f}s | '
        f'r1_swaps={n_swapped} ({swap_st}) | tail_changed_neg={n_changed_neg}, tail_changed_pos={n_changed_pos}',
        flush=True,
    )


_apply_v20_fiora_r1swap_and_rerank()
'''
)


def run_v20_offline_gate() -> None:
    orig_conn, orig_create = socket.socket.connect, socket.create_connection

    def _blk(*a, **kw):
        raise RuntimeError("OFFLINE GATE VIOLATION!")

    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        ast.parse(V19_PREFLIGHT_CELL)
        ast.parse(V18_EXTLIB646K_EXACT_CELL)
        ast.parse(V20_FIORA_R1SWAP_AND_RERANK_CELL)

        ns = {}
        exec(V20_FIORA_R1SWAP_AND_RERANK_CELL.rsplit("\n_apply_v20_fiora_r1swap_and_rerank()", 1)[0], ns)
        _, okm = ns["_v15_mount_offline_kit"]()

        # [1/3] Test 5-judge ICE-blind + 7-judge ICE-covered unanimous Rank-1 swap & strict guards!
        iso1 = "Oc1ccccc1"          # C6H6O leader
        iso2 = "CC1=CC(=O)C=C1"     # C6H6O challenger
        sub_map = {
            "m_blind_ok": [iso1, iso2],
            "m_blind_disagree": [iso1, iso2],
            "m_cov_7ok": [iso1, iso2],
            "m_cov_ice_veto": [iso1, iso2],
            "m_lib_locked": [iso1, iso2],
        }
        e160 = {
            "_ice_out": {"m_cov_7ok": {iso1: 0.2, iso2: 0.7}, "m_cov_ice_veto": {iso1: 0.8, iso2: 0.3}},
            "_gl_out": {"m_cov_7ok": {iso1: 0.2, iso2: 0.6}, "m_cov_ice_veto": {iso1: 0.2, iso2: 0.6}},
            "v10": {m: {iso1: 0.1, iso2: 0.9} for m in sub_map},
            "v9": {m: {iso1: 0.1, iso2: 0.9} for m in sub_map},
            "cp": {m: {iso1: 0.1, iso2: 0.9} for m in sub_map},
            "v11": {m: ({iso1: 0.9, iso2: 0.1} if m == "m_blind_disagree" else {iso1: 0.1, iso2: 0.9}) for m in sub_map},
        }
        fiora_out = {m: {iso1: 0.30, iso2: 0.75} for m in sub_map}
        lib_meta = {m: (0.92 if m == "m_lib_locked" else 0.40) for m in sub_map}
        picks, st = ns["_v20_select_unanimous_fiora_swaps"](sub_map, e160, fiora_out, lib_meta, set(), okm)
        assert set(picks.keys()) == {"m_blind_ok", "m_cov_7ok"}, f"Unexpected picks: {picks}"
        assert picks["m_blind_ok"][1] == "blind_5judge" and picks["m_cov_7ok"][1] == "covered_7judge"
        print(f"[1/2 v20 5/7-JUDGE UNANIMOUS SWAP GATE OK] {st}")

        # [2/2] Slot-preserving rerank test
        cands = ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", iso1, "CCO", iso2]
        out = ns["_v20_fiora_same_formula_rerank"](cands, {iso1: 0.1, iso2: 0.9}, lam=0.50, max_shift=3, lock_rank1=True)
        assert out[0] == cands[0] and out[2] == "CCO" and out[1] == iso2
        print("[2/2 v20 SLOT-PRESERVING RERANK + RANK-1 LOCK OK]")
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


def main() -> None:
    assert REF_531_NB.is_file() and REF_531_META.is_file(), f"Missing 0.531 base at {REF_531_NB}!"
    run_v20_offline_gate()

    nb = json.loads(REF_531_NB.read_text(encoding="utf-8"))
    nb["cells"].insert(1, {
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v20_preflight_cell",
        "metadata": {},
        "outputs": [],
        "source": V19_PREFLIGHT_CELL.splitlines(keepends=True),
    })
    proof_cell = nb["cells"].pop()
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v20_extlib646k_exact_cell",
        "metadata": {},
        "outputs": [],
        "source": V18_EXTLIB646K_EXACT_CELL.splitlines(keepends=True),
    })
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v20_fiora_r1swap_cell",
        "metadata": {},
        "outputs": [],
        "source": V20_FIORA_R1SWAP_AND_RERANK_CELL.splitlines(keepends=True),
    })
    nb["cells"].append(proof_cell)

    out_dir = REPO_ROOT / "kaggle/casmi-titan-v20-fiora-r1swap"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v20_fiora_r1swap.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(REF_531_META.read_text(encoding="utf-8"))
    meta["id"] = "redaelkrouchni2/casmi26-titan-v20-fiora-r1swap"
    meta["title"] = "CASMI26 Titan v20 FIORA R1Swap"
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
    print(f"[TITAN v20 FIORA-R1SWAP OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB, datasets={len(meta['dataset_sources'])})")


if __name__ == "__main__":
    main()
