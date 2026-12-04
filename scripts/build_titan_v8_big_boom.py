#!/usr/bin/env python3
"""Build CASMI26 TITAN v8 BIG BOOM:
1. Exact 0.521 SOTA Base (`kozy520` Cell 34 + `AS355` + `[0.65, 0.65]` + `NLC_ON=False` + `SDR`)
2. Engine-2 `kyuoma45` Multi-Source `LGBMRanker` (`fcell_32`, +0.01091 Class-2 CV)
3. Upstream `fcell_34` Parent-Process GPU Fusion (ZERO fork deadlock):
   - 5-fold `ListwiseSetTransformer` (44 features incl. Formula Posterior 97.95%)
   - `DreaMS v7-E2E` (201M, 3 unfrozen blocks) `CSI:FingerID + CLIP` on Top-150 PubChem candidates
   - Original `fcell_43` (`S > 6.0 and pop >= 5.0`) KEPT 100% UNTOUCHED!
4. Post-Merge Rank-1-Locked Orthogonal Experts (Ranks 2-25 ONLY):
   - `DreaMS v7-E2E` `CSI + CLIP` (`MAX_SHIFT=3`)
   - `ISDB v5.0` (`298,084` CFM-ID 4 LOTUS spectra) weighted cosine (`MAX_SHIFT=2`)
   - `MAGMa 1.3` (`Apache-2.0`) bond-cleavage + `spectral_coverage` + `timsTOF -1.5 ppm` (`MAX_SHIFT=3`)
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_titan_v3_apex_arbiter import patch_v17_patch as patch_fcell34_v17
from build_titan_v4_dreams_csi import DREAMS_V7_RERANK_CELL
from build_titan_v5_e2_lgbranker import patch_casmi_engine
from build_titan_v6_ab import make_0521_base, unpack_cell6, repack_cell6
from build_titan_v7_magma_plugins import MAGMA_RERANK_CELL, self_test_magma


DREAMS_V7_ARCH_CODE = DREAMS_V7_RERANK_CELL.split("def _apply_dreams_v7_csi_rerank")[0]

UPSTREAM_V8_DREAMS_SCORER = DREAMS_V7_ARCH_CODE + r'''
def _score_payloads_with_dreams_v7(payloads, W_D7=0.35):
    """Score non-pool Top-150 PubChem candidates per query on GPU using DreaMS v7-E2E (CSI + CLIP)."""
    try:
        return _score_payloads_with_dreams_v7_inner(payloads, W_D7=W_D7)
    except Exception as _d7_exc:
        import traceback as _d7_tb
        _d7_tb.print_exc()
        print('[v8-upstream-d7] failed safely; using STF only:', repr(_d7_exc), flush=True)
        return {}


def _score_payloads_with_dreams_v7_inner(payloads, W_D7=0.35):
    from rdkit import Chem as _d7Chem, RDLogger as _d7RDL
    from rdkit.Chem import MACCSkeys as _d7MACCS, rdFingerprintGenerator as _d7FG
    _d7RDL.DisableLog('rdApp.*')

    ckpt_hits = sorted(_d7_glob.glob('/kaggle/input/**/embedding_model.ckpt', recursive=True))
    v7_hits = sorted(_d7_glob.glob('/kaggle/input/**/dreams_v7_e2e.pt', recursive=True))
    test_hits = sorted([p for p in _d7_glob.glob('/kaggle/input/**/test.parquet', recursive=True) if 'sample_submission' not in p],
                       key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    if not (ckpt_hits and v7_hits and test_hits):
        print('[v8-upstream-d7] DreaMS v7-E2E weights or test.parquet not found; using STF only.', flush=True)
        return {}

    t0 = _d7_time.time()
    dev = _d7_th.device('cuda' if _d7_th.cuda.is_available() else 'cpu')
    raw_ck = _d7_th.load(ckpt_hits[0], map_location='cpu', weights_only=False)
    sd = raw_ck['state_dict'] if isinstance(raw_ck, dict) and 'state_dict' in raw_ck else raw_ck
    sd = {k.replace('model.', ''): v for k, v in sd.items()}
    backbone = _D7Backbone(sd)
    v7 = _d7_th.load(v7_hits[0], map_location='cpu', weights_only=False)
    backbone.load_state_dict(v7['backbone_unfrozen_sd'], strict=False)
    backbone = backbone.to(dev).eval()
    head = _D7DualEncoder().to(dev)
    head.load_state_dict(v7['head_sd'], strict=True)
    head.eval()
    pi = _d7_np.clip(v7['fp_bit_prior'].numpy().astype(_d7_np.float64), 1e-4, 1.0 - 1e-4)
    log_pi = _d7_np.log(pi); log_1mpi = _d7_np.log(1.0 - pi)

    te = _d7_pd.read_parquet(test_hits[0], columns=['molecule_id', 'base_peak_intensity', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    te['molecule_id'] = te['molecule_id'].astype(str)
    te['bpi'] = _d7_pd.to_numeric(te['base_peak_intensity'], errors='coerce').fillna(0.0)
    te = te[te['molecule_id'].isin(set(payloads.keys()))].sort_values(['molecule_id', 'bpi'], ascending=[True, False], kind='mergesort')

    spec_arrs, spec_mids = [], []
    for mid_s, grp in te.groupby('molecule_id', sort=False):
        for _, row in grp.head(2).iterrows():
            spec_arrs.append(_d7_preprocess_spec(row['precursor_mz'], row['ms2_mzs'], row['ms2_normalized_intensities']))
            spec_mids.append(mid_s)

    q_fp_logits, q_clip = {}, {}
    if spec_arrs:
        sp_np = _d7_np.stack(spec_arrs, axis=0)
        all_fp, all_cl = [], []
        with _d7_th.no_grad():
            for i in range(0, len(sp_np), 64):
                bt = _d7_th.from_numpy(sp_np[i:i+64]).to(dev)
                emb = backbone(bt)
                fp_l, cl_e = head.encode_spec(emb)
                all_fp.append(fp_l.cpu().numpy())
                all_cl.append(cl_e.cpu().numpy())
        fp_cat = _d7_np.concatenate(all_fp, axis=0); cl_cat = _d7_np.concatenate(all_cl, axis=0)
        from collections import defaultdict as _d7dd
        acc_fp = _d7dd(lambda: _d7_np.zeros(4096, _d7_np.float64))
        acc_cl = _d7dd(lambda: _d7_np.zeros(512, _d7_np.float64))
        cnt = _d7dd(int)
        for mid_s, fp_v, cl_v in zip(spec_mids, fp_cat, cl_cat):
            acc_fp[mid_s] += fp_v; acc_cl[mid_s] += cl_v; cnt[mid_s] += 1
        for mid_s in cnt:
            q_fp_logits[mid_s] = acc_fp[mid_s] / cnt[mid_s]
            v_cl = acc_cl[mid_s] / cnt[mid_s]
            q_clip[mid_s] = v_cl / (_d7_np.linalg.norm(v_cl) + 1e-12)

    uniq_smis = set()
    for mid_s, pl in payloads.items():
        if pl and mid_s in q_fp_logits:
            for j, sm in enumerate(pl['smis']):
                if not pl['in_pool'][j]:
                    uniq_smis.add(sm)
    uniq_smis = sorted(uniq_smis)
    mgen = _d7FG.GetMorganGenerator(radius=2, fpSize=4096)
    smi_fp4096, smi_clip = {}, {}
    if uniq_smis:
        feats = _d7_np.zeros((len(uniq_smis), 4263), dtype=_d7_np.float32)
        valid_idx = []
        for idx_s, sm in enumerate(uniq_smis):
            mol = _d7Chem.MolFromSmiles(sm)
            if mol is None: continue
            feats[idx_s, :4096] = mgen.GetFingerprintAsNumPy(mol).astype(_d7_np.float32)
            feats[idx_s, 4096:] = _d7_np.asarray(_d7MACCS.GenMACCSKeys(mol), dtype=_d7_np.float32)
            valid_idx.append(idx_s)
        if valid_idx:
            v_arr = _d7_np.asarray(valid_idx, dtype=_d7_np.int64)
            v_feats = feats[v_arr]
            embs = []
            with _d7_th.no_grad():
                for i in range(0, len(v_feats), 512):
                    embs.append(head.encode_mol(_d7_th.from_numpy(v_feats[i:i+512]).to(dev)).cpu().numpy())
            emb_cat = _d7_np.concatenate(embs, axis=0)
            for pos_k, idx_s in enumerate(valid_idx):
                sm = uniq_smis[idx_s]
                smi_fp4096[sm] = v_feats[pos_k, :4096].astype(_d7_np.float64)
                smi_clip[sm] = emb_cat[pos_k].astype(_d7_np.float64)

    d7_scores_by_mid = {}
    for mid_s, pl in payloads.items():
        if not pl or mid_s not in q_fp_logits:
            continue
        p_q = 1.0 / (1.0 + _d7_np.exp(-_d7_np.clip(q_fp_logits[mid_s], -20.0, 20.0)))
        p_q = _d7_np.clip(p_q, 1e-4, 1.0 - 1e-4)
        log_pq = _d7_np.log(p_q); log_1mpq = _d7_np.log(1.0 - p_q)
        w1 = log_pq - log_pi; w0 = log_1mpq - log_1mpi
        cl_q = q_clip[mid_s]
        n_c = len(pl['smis'])
        csi_arr = _d7_np.zeros(n_c, dtype=_d7_np.float64)
        clip_arr = _d7_np.zeros(n_c, dtype=_d7_np.float64)
        valid_mask = _d7_np.zeros(n_c, dtype=bool)
        for j, sm in enumerate(pl['smis']):
            if sm in smi_fp4096:
                fp = smi_fp4096[sm]
                csi_arr[j] = float(_d7_np.dot(fp, w1) + _d7_np.dot(1.0 - fp, w0))
                clip_arr[j] = float(_d7_np.dot(smi_clip[sm], cl_q))
                valid_mask[j] = True
        if int(valid_mask.sum()) >= 3:
            def _zs(a):
                sub = a[valid_mask]
                sd_v = float(_d7_np.std(sub))
                if sd_v < 1e-9: return _d7_np.zeros_like(a)
                out = (a - float(_d7_np.mean(sub))) / sd_v
                out[~valid_mask] = 0.0
                return _d7_np.clip(out, -3.5, 3.5)
            d7_scores_by_mid[mid_s] = W_D7 * (0.70 * _zs(csi_arr) + 0.30 * _zs(clip_arr))
    print(f'[v8-upstream-d7] Scored {len(d7_scores_by_mid)} queries ({len(uniq_smis)} unique SMILES) on GPU in {_d7_time.time()-t0:.1f}s', flush=True)
    return d7_scores_by_mid
'''


ISDB_V5_RERANK_CELL = r'''
# ============================================================
# TITAN v8: ISDB v5.0 (298,084 CFM-ID 4 LOTUS Spectra) Reranker
# STRICTLY RANK-1 LOCKED / RANKS 2-25 ONLY / MAX_SHIFT = 2
# ============================================================
import math as _is_math
import os as _is_os
import time as _is_time
from pathlib import Path as _is_Path
import numpy as _is_np
import pandas as _is_pd


def _isdb_weighted_cosine(q_mz, q_it, r_mz, r_it, prec_mz, tol_da=0.015):
    if len(q_mz) == 0 or len(r_mz) == 0:
        return 0.0
    qm = _is_np.asarray(q_mz, dtype=_is_np.float64)
    qi = _is_np.asarray(q_it, dtype=_is_np.float64)
    rm = _is_np.asarray(r_mz, dtype=_is_np.float64)
    ri = _is_np.asarray(r_it, dtype=_is_np.float64)
    qv = (qm > 0) & (qi > 0) & (_is_np.abs(qm - prec_mz) > 0.8)
    rv = (rm > 0) & (ri > 0) & (_is_np.abs(rm - prec_mz) > 0.8)
    qm, qi = qm[qv], _is_np.sqrt(qi[qv]) * _is_np.power(qm[qv], 0.5)
    rm, ri = rm[rv], _is_np.sqrt(ri[rv]) * _is_np.power(rm[rv], 0.5)
    if len(qm) == 0 or len(rm) == 0:
        return 0.0
    nq = float(_is_np.linalg.norm(qi)); nr = float(_is_np.linalg.norm(ri))
    if nq <= 1e-12 or nr <= 1e-12:
        return 0.0
    qi /= nq; ri /= nr
    o = _is_np.argsort(rm)
    rm, ri = rm[o], ri[o]
    dot = 0.0
    for mz_val, it_val in zip(qm, qi):
        lo = int(_is_np.searchsorted(rm, mz_val - tol_da, side='left'))
        hi = int(_is_np.searchsorted(rm, mz_val + tol_da, side='right'))
        if hi > lo:
            best_j = lo + int(_is_np.argmax(ri[lo:hi]))
            dot += float(it_val) * float(ri[best_j])
    return float(min(1.0, max(0.0, dot)))


def _apply_isdb_v5_rerank():
    t0 = _is_time.time()
    isdb_hits = sorted(_is_Path('/kaggle/input').rglob('isdb_spectra.parquet'))
    if not isdb_hits:
        print('[isdb-v5] isdb_spectra.parquet not found; keeping submission.csv unchanged.', flush=True)
        return
    root = _is_Path(str(globals().get('ROOT', '/kaggle/working')))
    sub_path = root / 'submission.csv'
    test_hits = sorted([p for p in _is_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                       key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
    if not (sub_path.is_file() and test_hits):
        print('[isdb-v5] missing inputs; skipped.', flush=True)
        return

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    sub = _is_pd.read_csv(sub_path)
    sub['molecule_id'] = sub['molecule_id'].astype(str)

    # Compute InChIKey14 for all candidate SMILES in Ranks 2-25
    smi_to_ik14 = {}
    for smis_str in sub['smiles'].fillna(''):
        for sm in str(smis_str).split(';')[1:25]:
            sm = sm.strip()
            if sm and sm not in smi_to_ik14:
                m = Chem.MolFromSmiles(sm)
                smi_to_ik14[sm] = Chem.MolToInchiKey(m)[:14] if m is not None else ''
    ik_set = {v for v in smi_to_ik14.values() if v}
    if not ik_set:
        return

    import pyarrow.parquet as _pq
    tbl = _pq.read_table(str(isdb_hits[0]), columns=['inchikey14', 'inchikey_file', 'polarity', 'mz', 'intensity']).to_pandas()
    mask = tbl['inchikey14'].isin(ik_set) | tbl['inchikey_file'].isin(ik_set)
    tbl = tbl[mask]
    spec_lut = {}
    for _, r in tbl.iterrows():
        pol = str(r['polarity'])
        for k in (str(r['inchikey14']), str(r['inchikey_file'])):
            if k in ik_set and (k, pol) not in spec_lut:
                spec_lut[(k, pol)] = (r['mz'], r['intensity'])
    del tbl
    print(f'[isdb-v5] Loaded {len(spec_lut)} matching LOTUS CFM-ID 4 spectra in {_is_time.time()-t0:.1f}s', flush=True)
    if not spec_lut:
        return

    te = _is_pd.read_parquet(test_hits[0], columns=['molecule_id', 'base_peak_intensity', 'precursor_mz', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities'])
    te['molecule_id'] = te['molecule_id'].astype(str)
    te['bpi'] = _is_pd.to_numeric(te['base_peak_intensity'], errors='coerce').fillna(0.0)
    te = te.sort_values(['molecule_id', 'bpi'], ascending=[True, False], kind='mergesort')
    q_specs = {}
    for mid, grp in te.groupby('molecule_id', sort=False):
        specs = []
        for _, row in grp.head(2).iterrows():
            add = str(row['adduct']) if row['adduct'] is not None else ''
            pol = 'neg' if add.endswith('-') else 'pos'
            specs.append((pol, float(row['precursor_mz']), row['ms2_mzs'], row['ms2_normalized_intensities']))
        q_specs[mid] = specs

    W_ISDB = 0.25
    MAX_SHIFT = 2
    n_changed = 0
    new_rows = []
    for mid, smis_str in zip(sub['molecule_id'], sub['smiles']):
        lst = [s.strip() for s in str(smis_str).split(';') if s.strip()]
        if len(lst) <= 2 or mid not in q_specs:
            new_rows.append(smis_str)
            continue
        top25 = lst[:25]
        raw_sc, valid_pos = [], []
        for idx_s in range(1, len(top25)):
            ik14 = smi_to_ik14.get(top25[idx_s], '')
            if not ik14:
                continue
            best_cos = None
            for pol, prec_mz, qm, qi in q_specs[mid]:
                ref = spec_lut.get((ik14, pol))
                if ref is not None:
                    c = _isdb_weighted_cosine(qm, qi, ref[0], ref[1], prec_mz)
                    best_cos = c if best_cos is None else max(best_cos, c)
            if best_cos is not None:
                raw_sc.append(best_cos)
                valid_pos.append(idx_s)
        if len(valid_pos) < 2:
            new_rows.append(smis_str)
            continue
        arr = _is_np.asarray(raw_sc, dtype=_is_np.float64)
        sd_a = float(_is_np.std(arr))
        if sd_a < 1e-6:
            new_rows.append(smis_str)
            continue
        z = _is_np.clip((arr - float(_is_np.mean(arr))) / sd_a, -2.5, 2.5)
        sc_map = {top25[pos_i]: (-_is_math.log(pos_i + 1) + W_ISDB * float(zv)) for pos_i, zv in zip(valid_pos, z)}
        scored = sorted([top25[i] for i in valid_pos], key=lambda s: -sc_map[s])
        reordered = list(top25)
        for slot, sm in zip(valid_pos, scored):
            reordered[slot] = sm
        orig_idx = {s: i for i, s in enumerate(top25)}
        if any(abs(orig_idx[s] - i) > MAX_SHIFT for i, s in enumerate(reordered)):
            new_rows.append(smis_str)
            continue
        if reordered != top25:
            n_changed += 1
        new_rows.append(';'.join(reordered + lst[25:]))

    out_df = sub.copy()
    out_df['smiles'] = new_rows
    assert len(out_df) == len(sub) and out_df['molecule_id'].tolist() == sub['molecule_id'].tolist()
    tmp_p = root / 'submission.isdb.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    _is_os.replace(tmp_p, sub_path)
    print(f'[isdb-v5] Rank-1 locked ISDB v5.0 complete: changed={n_changed}/{len(sub)} in {_is_time.time()-t0:.1f}s', flush=True)


try:
    _apply_isdb_v5_rerank()
except Exception as _is_exc:
    import traceback
    traceback.print_exc()
    print('[isdb-v5] failed safely; submission.csv preserved:', repr(_is_exc), flush=True)
'''


def patch_v8_runner(runner: str) -> str:
    """Injects Set-Transformer + Upstream DreaMS v7-E2E parent-process GPU scoring."""
    from build_titan_v3_apex_arbiter import PARENT_STF_SCORER
    # Enhance _rerank_res_with_apex_v3_stf to blend upstream DreaMS v7-E2E scores before sorting
    anchor_order = "                order = np.argsort(-stf_S, kind='stable')"
    assert anchor_order in PARENT_STF_SCORER
    enhanced_scorer = PARENT_STF_SCORER.replace(
        "def _rerank_res_with_apex_v3_stf(res, payloads, K=25):",
        "def _rerank_res_with_apex_v3_stf(res, payloads, K=25):\n"
        "    _d7_upstream = _score_payloads_with_dreams_v7(payloads, W_D7=0.35)",
        1,
    ).replace(
        anchor_order,
        "                if mid in _d7_upstream and len(_d7_upstream[mid]) == len(stf_z):\n"
        "                    comb_z = stf_z + _d7_upstream[mid]\n"
        "                    stf_S = mu_s + comb_z * sd_s\n"
        + anchor_order,
        1,
    )
    anchor_res = "    res = {}"
    assert anchor_res in runner
    runner = runner.replace(anchor_res, "    res, _apex_pls = {}, {}", 1)
    anchor_loop = "            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get('fz_top'), S=d.get('S'), top_pop=d.get('top_pop', 0.0), promotion_evidence=d.get('promotion_evidence', {}), **extra[mid])"
    assert anchor_loop in runner
    runner = runner.replace(
        anchor_loop,
        anchor_loop + "\n            if d.get('_apex_pl') is not None:\n                _apex_pls[mid] = d['_apex_pl']",
        1,
    )
    anchor_dump = "    json.dump(res, open(OUT, 'w'))"
    assert anchor_dump in runner
    runner = runner.replace(
        anchor_dump,
        "    _rerank_res_with_apex_v3_stf(res, _apex_pls, K=25)\n    json.dump(res, open(OUT, 'w'))",
        1,
    )
    runner = UPSTREAM_V8_DREAMS_SCORER + "\n" + enhanced_scorer + "\n" + runner
    ast.parse(runner)
    return runner


def self_test_isdb_cosine() -> None:
    import numpy as np
    ns = {}
    code = ISDB_V5_RERANK_CELL.split("def _apply_isdb_v5_rerank")[0]
    exec(code, ns)
    qm = np.array([110.071, 138.066, 195.088])
    qi = np.array([0.1, 1.0, 0.2])
    c_self = ns["_isdb_weighted_cosine"](qm, qi, qm, qi, 195.088)
    c_miss = ns["_isdb_weighted_cosine"](qm, qi, np.array([250.0]), np.array([1.0]), 195.088)
    assert 0.999 <= c_self <= 1.0001 and c_miss == 0.0, f"ISDB cosine failed: {c_self}, {c_miss}"
    print(f"[ISDB v5.0 SELF-TEST OK] self_cos={c_self:.4f}, miss_cos={c_miss:.4f}")


def self_test_dreams_v7_weights() -> None:
    import torch
    v7_path = Path("/tmp/out_dreams_v7/dreams_v7_e2e/dreams_v7_e2e.pt")
    if not v7_path.is_file():
        print("[DreaMS v7-E2E SELF-TEST SKIP] local weights not in /tmp/out_dreams_v7")
        return
    ns = {}
    exec(DREAMS_V7_ARCH_CODE, ns)
    ck = torch.load(v7_path, map_location="cpu", weights_only=False)
    assert "head_sd" in ck and "backbone_unfrozen_sd" in ck and "fp_bit_prior" in ck
    head = ns["_D7DualEncoder"]()
    head.load_state_dict(ck["head_sd"], strict=True)
    head.eval()
    fp_l, cl_e = head.encode_spec(torch.randn(2, 1024))
    m_e = head.encode_mol(torch.randn(2, 4263))
    assert fp_l.shape == (2, 4096) and cl_e.shape == (2, 512) and m_e.shape == (2, 512)
    print(f"[DreaMS v7-E2E SELF-TEST OK] strict=True + forward pass OK ({len(ck['head_sd'])} head tensors, {len(ck['backbone_unfrozen_sd'])} backbone tensors)")


def main() -> None:
    ast.parse(UPSTREAM_V8_DREAMS_SCORER)
    ast.parse(DREAMS_V7_RERANK_CELL)
    ast.parse(ISDB_V5_RERANK_CELL)
    ast.parse(MAGMA_RERANK_CELL)
    self_test_isdb_cosine()
    self_test_magma()
    self_test_dreams_v7_weights()

    nb, meta = make_0521_base()
    c6_src, b85_str, c6_body, old_b64, old_sha, frozen_nb = unpack_cell6(nb)

    # 1. Upgrade Engine-2 (kyuoma45 + LGBMRanker) in fcell_32
    f32_src = "".join(frozen_nb["cells"][32]["source"])
    tree32 = ast.parse(f32_src)
    eng_files = None
    for node in tree32.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "ENG_FILES":
                    eng_files = ast.literal_eval(node.value)
    eng_files["casmi_engine.py"] = patch_casmi_engine(eng_files["casmi_engine.py"])
    f32_lines = f32_src.splitlines(keepends=True)
    for idx_l, line in enumerate(f32_lines):
        if line.startswith("ENG_FILES = "):
            f32_lines[idx_l] = f"ENG_FILES = {repr(eng_files)}\n"
            break
    frozen_nb["cells"][32]["source"] = "".join(f32_lines).splitlines(keepends=True)

    # 2. Upgrade fcell_34 with Set-Transformer + Upstream DreaMS v7-E2E (fork-safe!)
    #    Keep fcell_43 (S > 6.0 and pop >= 5.0) 100% UNTOUCHED!
    f34_src = "".join(frozen_nb["cells"][34]["source"])
    tree34 = ast.parse(f34_src)
    v17_orig = core_orig = runner_orig = None
    for node in tree34.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "V17_PATCH":
                    v17_orig = ast.literal_eval(node.value)
                elif isinstance(t, ast.Name) and t.id == "CORE":
                    core_orig = ast.literal_eval(node.value)
                elif isinstance(t, ast.Name) and t.id == "RUNNER":
                    runner_orig = ast.literal_eval(node.value)
    v17_new = patch_fcell34_v17(v17_orig)
    runner_new = patch_v8_runner(runner_orig)
    ast.parse(core_orig + v17_new)
    f34_lines = f34_src.splitlines(keepends=True)
    for idx_l, line in enumerate(f34_lines):
        if line.startswith("V17_PATCH = "):
            f34_lines[idx_l] = f"V17_PATCH = {repr(v17_new)}\n"
        elif line.startswith("RUNNER = "):
            f34_lines[idx_l] = f"RUNNER = {repr(runner_new)}\n"
    f34_new = "".join(f34_lines)
    ast.parse(f34_new)
    frozen_nb["cells"][34]["source"] = f34_new.splitlines(keepends=True)

    sha = repack_cell6(nb, c6_src, b85_str, c6_body, old_b64, old_sha, frozen_nb)

    # 3. Append Post-Merge Rank-1-Locked Orthogonal Experts
    for cid, src_code in [
        ("titan_v8_dreams_v7_csi", DREAMS_V7_RERANK_CELL),
        ("titan_v8_isdb_v5", ISDB_V5_RERANK_CELL),
        ("titan_v8_magma_13", MAGMA_RERANK_CELL),
    ]:
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "id": cid,
            "metadata": {},
            "outputs": [],
            "source": src_code.splitlines(keepends=True),
        })

    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v8 BIG BOOM\n",
        "0.521 AS355 + Engine-2 kyuoma45 LGBMRanker + Set-Transformer + Upstream DreaMS v7-E2E (fcell_34) + ISDB v5.0 + MAGMa 1.3 (All Rank-1 Locked, fcell_43 pop>=5.0 intact).\n",
    ]

    out_dir = Path("kaggle/casmi-titan-v8-big-boom")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v8_big_boom.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta["id"] = "redaelkrouchni2/casmi26-titan-v8-big-boom"
    meta["title"] = "CASMI26 Titan v8 Big Boom"
    meta["code_file"] = out_nb.name
    for ds in [
        "kyuoma45/casmi26-o-e2rows",
        "redaelkrouchni2/casmi26-apex-v3-settransformer-arbiter",
        "redaelkrouchni2/casmi26-dreams-pretrained",
        "redaelkrouchni2/casmi26-dreams-v7-e2e-weights",
        "hemantkumarbk/isdb-np-insilico-msms-library",
        "redaelkrouchni2/casmi26-magma-13-offline",
    ]:
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[TITAN v8 BIG BOOM OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB, FROZEN_SHA256={sha[:12]})")


if __name__ == "__main__":
    main()
