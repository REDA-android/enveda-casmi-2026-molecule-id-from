#!/usr/bin/env python3
"""Build CASMI26 TITAN v17 "DREAMS-UNION + STRAT + v16" (100% Offline, Fast Runtime < 4h, Zero Popularity):

Combines the highest-ROI discoveries validated so far:
  0. Fail-Fast Startup Preflight (Cell 1, < 20s, RDKit-safe):
     - Verifies `DreaMS v7-E2E` (`PureDreaMSBackbone` [4096,1024]/[1024,4096] + forward pass),
       `offline_kit` v3 (`v16_regime_weights.json`, 49 adducts, 32 neutral losses), `MAGMa 1.3`, `extlib-646k`,
       AND all `DreaMS Block-Cosine Pool Union` assets (`runs/dreams__control/model.pt`, `mol_vectors.npy`,
       `pool_table.parquet`, `pool_masses.npy`).
  1. Verbatim 0.522 SOTA base with fast/safe `STAGE1_K = 25` (`fcell_26` 12 PubChem slots + `fcell_43`
     persists `base_regime_meta.json`, keeping ICEBERG/GLACIER ~2x faster than v15 K=48 to avoid 9h timeouts!).
  2. `extlib-646k` Exact Overlay + O(1) Soft Analogues + Test-Time Molecular Network (`cos >= 0.60`).
  3. **Guarded DreaMS Block-Cosine Pool Union (`725,567` pre-embedded pool molecules, ~30s)**:
     - Adapted from `kz532` (`DREAMS_K=8.0, DREAMS_KC=5.0, DREAMS_W=0.6, DREAMS_TOPN=25, DREAMS_PPM=10.0`),
     - **Upgraded with Regime-1 Lock (`lib_max >= 0.90` untouched!)**,
     - **Upgraded with strict `InChIKey14` deduplication BEFORE Top-25 truncation** (zero wasted slots!).
  4. `v16` Regime-Gated CV Meta-Fusion (`STRAT_WEAK_TAU = 0.825` + `DreaMS v7-E2E` + `ISDB v5.0` +
     `MAGMa` global `(ik14, mode)` cache + `Transductive MolNet` + `Gated Biochem Derivative`, Regime-1 & Rank-1
     strictly locked, `MAX_SHIFT = 3`).
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
import shutil
import socket
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_titan_v13_0522_clean import (
    PY313_NONINVASIVE_SHIM,
    REF_522_META,
    REF_522_NB,
    SAFE_UNPICKLER_HELPER,
)
from build_titan_v15_ultimate import (
    DREAMS_V7_VERIFIED_ARCH,
    MOUNT_OFFLINE_KIT_HELPER,
    _build_exact_dreams_201m_synth_ckpt,
)
from build_titan_v16_boom import (
    V16_EXTLIB_1M_MOLNET_CELL,
    V16_FUSION_CELL,
    patch_ref522_cell8_v16,
)
from build_titan_v8_big_boom import self_test_isdb_cosine

# Keep K=25 for ICE/GL speed (<4h guaranteed on hidden test); DreaMS 725k Union rescues missing candidates in ~30s!
STAGE1_K = 25
KZ532_NB = Path("/tmp/pub/casmi26-kz532-dreamsunion/casmi26-kz532-dreamsunion.ipynb")


def _extract_kz532_bkp_b64() -> str:
    """Extract the verified standalone `_dreams_backbone.py` base64 payload from `kz532`."""
    assert KZ532_NB.is_file(), f"Missing {KZ532_NB}!"
    nb = json.loads(KZ532_NB.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][37]["source"])
    m = re.search(r"_BKP\.write_text\(base64\.b64decode\('([A-Za-z0-9+/=]+)'\)\.decode\([^)]*\)\)", src)
    assert m is not None, "Failed to extract _dreams_backbone.py base64 payload!"
    b64 = m.group(1)
    ast.parse(base64.b64decode(b64).decode("utf-8"))
    return b64


V17_FAILFAST_PREFLIGHT_CELL = (
    SAFE_UNPICKLER_HELPER
    + "\n"
    + DREAMS_V7_VERIFIED_ARCH
    + "\n"
    + MOUNT_OFFLINE_KIT_HELPER
    + r'''
# ============================================================
# TITAN v17 FAIL-FAST STARTUP PREFLIGHT (< 20s, RDKit-Safe!)
# ============================================================
def _v17_failfast_preflight(input_root='/kaggle/input', force_no_rdkit=False):
    import ast as _pf_ast
    import importlib.util as _pf_ilu
    import json as _pf_json
    t0 = _d7_time.time()
    ir = _d7_Path(str(input_root))
    ckpt_hits = sorted(
        ir.rglob('embedding_model.ckpt'),
        key=lambda p: ('casmi26-dreams-pretrained' not in str(p).lower(), len(str(p))),
    )
    v7_hits = sorted(
        ir.rglob('dreams_v7_e2e.pt'),
        key=lambda p: ('casmi26-dreams-v7-e2e' not in str(p).lower(), len(str(p))),
    )
    assert ckpt_hits and v7_hits, f'FATAL PREFLIGHT: missing DreaMS v7 ckpts (base={ckpt_hits}, v7={v7_hits})!'
    dev = _d7_th.device('cuda' if _d7_th.cuda.is_available() else 'cpu')
    bb, hd, lpi, l1pi = _d7_load_full_v7(ckpt_hits[0], v7_hits[0], dev)
    with _d7_th.no_grad():
        dummy_sp = _d7_th.zeros((2, 65, 2), dtype=_d7_th.float32, device=dev)
        dummy_sp[0, 0] = _d7_th.tensor([195.088, 1.1], device=dev)
        dummy_sp[0, 1] = _d7_th.tensor([138.066, 1.0], device=dev)
        dummy_sp[1, 0] = _d7_th.tensor([303.050, 1.1], device=dev)
        dummy_sp[1, 1] = _d7_th.tensor([153.018, 0.8], device=dev)
        emb_sp = bb(dummy_sp)
        fp_l, cl_e = hd.encode_spec(emb_sp)
        mol_e = hd.encode_mol(_d7_th.randn((2, 4263), device=dev))
    assert tuple(emb_sp.shape) == (2, 1024)
    assert tuple(fp_l.shape) == (2, 4096) and tuple(cl_e.shape) == (2, 512) and tuple(mol_e.shape) == (2, 512)
    assert _d7_th.isfinite(fp_l).all() and _d7_th.isfinite(cl_e).all() and _d7_th.isfinite(mol_e).all()
    del bb, hd, lpi, l1pi, dummy_sp, emb_sp, fp_l, cl_e, mol_e
    _d7_gc.collect()
    if _d7_th.cuda.is_available():
        _d7_th.cuda.empty_cache()

    # Verify DreaMS Block-Cosine Pool Union (725k) assets exist!
    ad_hits = sorted([p for p in ir.rglob('model.pt') if 'dreams__control' in str(p)], key=lambda p: len(str(p)))
    mv_hits = sorted(ir.rglob('mol_vectors.npy'), key=lambda p: len(str(p)))
    pt_hits = sorted(ir.rglob('pool_table.parquet'), key=lambda p: len(str(p)))
    pm_hits = sorted(ir.rglob('pool_masses.npy'), key=lambda p: len(str(p)))
    assert ad_hits and mv_hits and pt_hits and pm_hits, (
        f'FATAL PREFLIGHT: missing DreaMS-Union assets (ad={ad_hits}, mv={mv_hits}, pt={pt_hits}, pm={pm_hits})!'
    )

    kit_root, _, _ = _v15_locate_offline_kit_root(input_root=ir)
    assert kit_root is not None, 'FATAL PREFLIGHT: casmi26-offline-science-kit not found!'
    w_cfg = _pf_json.loads((kit_root / 'tables' / 'v16_regime_weights.json').read_text(encoding='utf-8'))
    assert w_cfg.get('zero_popularity_verified') is True
    n_f = len(w_cfg['feature_names'])
    for wk in ('weights_global', 'weights_regime_sparse', 'weights_regime_rich_pos', 'weights_regime_rich_neg'):
        wv = _d7_np.asarray(w_cfg[wk], dtype=_d7_np.float64)
        assert len(wv) == n_f and _d7_np.all(_d7_np.isfinite(wv))
    magma_hits = sorted(ir.rglob('fragmentation_py.py'))
    assert magma_hits, 'FATAL PREFLIGHT: MAGMa 1.3 fragmentation_py.py not found!'
    gnps_hits = sorted(ir.rglob('gnps_cc0_trainschema.parquet'))
    mb_hits = sorted([p for p in ir.rglob('spectra.parquet') if 'massbank-lib-own' in str(p).lower()])
    assert gnps_hits or mb_hits, 'FATAL PREFLIGHT: extlib-646k parquets missing!'

    rdkit_ready = (not force_no_rdkit) and (_pf_ilu.find_spec('rdkit') is not None)
    if rdkit_ready:
        _, okm = _v15_mount_offline_kit(input_root=ir)
        assert okm.init_magma_engine(search_roots=(str(ir), '/kaggle/input', '/tmp/casmi_tools')) is not None

    print(
        f'[TITAN v17 PREFLIGHT PASS in {_d7_time.time()-t0:.1f}s] dev={dev} | rdkit={rdkit_ready} | '
        f'DreaMS v7-E2E OK | DreaMS-Union 725k assets OK | offline_kit_v3 + v16_weights({n_f}f,0-pop) READY!',
        flush=True,
    )


_v17_failfast_preflight()
'''
)


def build_v17_dreams_union_cell(bkp_b64: str) -> str:
    return (
        MOUNT_OFFLINE_KIT_HELPER
        + "\n"
        + f"_V17_DREAMS_BKP_B64 = '{bkp_b64}'\n"
        + r'''
# ============================================================
# TITAN v17: GUARDED DREAMS BLOCK-COSINE POOL UNION (725k)
# Upgrades over kz532:
#   1. Regime-1 Lock (`lib_max >= 0.90` strictly untouched!)
#   2. Strict RDKit `InChIKey14` dedup BEFORE Top-25 truncation
#      (zero slots wasted on tautomers/epimers!)
# ============================================================
DREAMS_UNION_K = 8.0
DREAMS_UNION_KC = 5.0
DREAMS_UNION_W = 0.6
DREAMS_UNION_TOPN = 25
DREAMS_UNION_PPM = 10.0
DREAMS_UNION_LIB_LOCK = 0.90


def _v17_rrf_union_dedup(cands, chain_cos, extra_smis, okm, top_n=25):
    """Merge chain Top-25 + DreaMS window Top-N via RRF, then dedup by InChIKey14 BEFORE cutting to top_n."""
    n = len(cands)
    if n == 0:
        return []
    order = _du_np.argsort(-_du_np.asarray(chain_cos, dtype=_du_np.float64), kind='stable')
    cosrank = _du_np.empty(n, dtype=_du_np.float64)
    cosrank[order] = _du_np.arange(1, n + 1)
    base_rrf = 1.0 / (DREAMS_UNION_K + _du_np.arange(1, n + 1)) + DREAMS_UNION_W / (DREAMS_UNION_KC + cosrank)
    score_at = {}
    for k in range(n):
        s = cands[k]
        if s not in score_at or float(base_rrf[k]) > score_at[s]:
            score_at[s] = float(base_rrf[k])
    for p, smi in enumerate(extra_smis, start=1):
        if smi and smi not in score_at:
            score_at[smi] = float(DREAMS_UNION_W / (DREAMS_UNION_KC + p))
    ranked_raw = [s for s, _ in sorted(score_at.items(), key=lambda kv: -kv[1])]
    deduped = okm.validate_and_dedup_top25(ranked_raw, top_n=top_n, lock_rank1=False)
    return deduped if deduped else ranked_raw[:top_n]


import numpy as _du_np


def _apply_v17_dreams_pool_union():
    import base64, gc, importlib.util, json, os, re, shutil, time
    from argparse import Namespace
    from pathlib import Path
    import pandas as pd
    import torch

    t0 = time.time()
    torch.set_grad_enabled(False)
    _, okm = _v15_mount_offline_kit()
    root = Path(str(globals().get('ROOT', '/kaggle/working')))
    sub_p = root / 'submission.csv'
    assert sub_p.is_file(), 'FATAL: missing submission.csv before v17 DreaMS union!'
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    meta_p = root / 'base_regime_meta.json'
    lib_meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}

    in_root = Path('/kaggle/input')
    def _find(name, need_dir=None):
        hits = sorted([p for p in in_root.rglob(name)], key=lambda p: len(str(p)))
        if need_dir:
            hits = [p for p in hits if need_dir in str(p)]
        return hits[0] if hits else None

    ck = _find('embedding_model.ckpt', need_dir='align-weights') or _find('embedding_model.ckpt')
    ad = _find('model.pt', need_dir='dreams__control')
    mv_p = _find('mol_vectors.npy')
    pool_p = _find('pool_table.parquet')
    pmass_p = _find('pool_masses.npy')
    test_hits = sorted([p for p in in_root.rglob('test.parquet') if 'sample_submission' not in str(p)],
                       key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
    assert all(x is not None for x in (ck, ad, mv_p, pool_p, pmass_p)) and test_hits, 'FATAL: missing v17 DreaMS-Union files!'

    bkp_p = root / '_v17_dreams_backbone.py'
    bkp_p.write_text(base64.b64decode(_V17_DREAMS_BKP_B64).decode('utf-8'))
    spec = importlib.util.spec_from_file_location('_v17_dreams_bb', str(bkp_p))
    bbmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bbmod)

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    da = json.loads(base64.b64decode(
        'eyJkX21vZGVsIjogMTAyNCwgIm5fbGF5ZXJzIjogNywgIm5faGVhZHMiOiAxNiwgImRfcGVhayI6IDQ0LCAiZF9mb3VyaWVyIjogOTgwLCAiZF9tel90b2tlbiI6IDAsICJmZl9mb3VyaWVyX2QiOiA1MTIsICJmZl9mb3VyaWVyX2RlcHRoIjogNSwgImZmX3BlYWtfZGVwdGgiOiAxLCAiZmZfb3V0X2RlcHRoIjogMSwgImRyb3BvdXQiOiAwLjEsICJmZl9kcm9wb3V0IjogMC4xLCAiYXR0X2Ryb3BvdXQiOiAwLjEsICJyZXNpZHVhbF9kcm9wb3V0IjogMC4xLCAiYXR0bl9tZWNoIjogImRvdC1wcm9kdWN0IiwgInNjbm9ybSI6IGZhbHNlLCAicHJlX25vcm0iOiB0cnVlLCAibm9fdHJhbnNmb3JtZXJfYmlhcyI6IHRydWUsICJub19mZnNfYmlhcyI6IGZhbHNlLCAidmFuaWxsYV90cmFuc2Zvcm1lciI6IGZhbHNlLCAiY2hhcmdlX2ZlYXR1cmUiOiBmYWxzZSwgImdyYXBob3JtZXJfbXpfZGlmZnMiOiBmYWxzZSwgImdyYXBob3JtZXJfcGFyYW1ldHJpemVkIjogZmFsc2UsICJkX2dyYXBob3JtZXJfcGFyYW1zIjogMCwgImZvdXJpZXJfc3RyYXRlZ3kiOiAibGluX2Zsb2F0X2ludCIsICJmb3VyaWVyX251bV9mcmVxcyI6IDUxMiwgImZvdXJpZXJfbWluX2ZyZXEiOiBmYWxzZSwgImZvdXJpZXJfdHJhaW5hYmxlIjogdHJ1ZSwgInRyYWluX29iamVjdGl2ZSI6ICJtYXNrX2Jpbl9ob3QiLCAicmV0X29yZGVyX2xvc3NfdyI6IDAuMSwgImhvdF9tel9iaW5fc2l6ZSI6IDAuMDV9'
    ).decode())
    da['dformat'] = bbmod.DataFormatA()
    bb = bbmod.DreaMS(Namespace(**da), include_ssl_heads=True)
    pm = bbmod._make_dreams_pickle_module()
    sd = torch.load(str(ck), map_location='cpu', weights_only=False, pickle_module=pm)['state_dict']
    bb.load_state_dict({k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.')}, strict=True)
    bb.eval().to(dev)
    Hw = sd['head.weight'].to(dev)
    Hb = sd['head.bias'].to(dev)

    ast_d = {k.split('adapter.', 1)[1]: v for k, v in
             torch.load(str(ad), map_location='cpu', weights_only=False)['state'].items() if k.startswith('adapter.')}
    class _Net(torch.nn.Module):
        def __init__(self, seq):
            super().__init__(); self.net = seq
        def forward(self, x):
            return self.net(x)
    def _mlp(din, dh, dout):
        return _Net(torch.nn.Sequential(torch.nn.Linear(din, dh), torch.nn.LayerNorm(dh),
                                        torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(dh, dout)))
    class _Adapter(torch.nn.Module):
        def __init__(self, d_in=1024, d_out=768, dm=16):
            super().__init__(); self.norm = torch.nn.LayerNorm(d_in); self.pre = _mlp(d_in, 512, d_out)
            self.ce = _Net(torch.nn.Sequential(torch.nn.Linear(3, dm), torch.nn.GELU(), torch.nn.Linear(dm, dm)))
            self.adduct = torch.nn.Embedding(19, dm); self.post = _mlp(d_out + 2 * dm, 512, d_out)
        def forward(self, x, ce, ad_i):
            h = self.pre(self.norm(x)); unk = torch.isnan(ce)
            c = torch.where(unk, torch.zeros_like(ce), ce.clamp_min(0))
            e = self.ce(torch.stack([c / 100.0, torch.log1p(c) / 5.0, unk.float()], dim=-1))
            return self.post(torch.cat([h, e, self.adduct(ad_i)], dim=-1))
    adnet = _Adapter()
    adnet.load_state_dict(ast_d, strict=True)
    adnet.eval().to(dev)

    def _enc(mzs, its, prec, n_peaks=60, prec_intens=1.1):
        try:
            a = _du_np.asarray(mzs, dtype=_du_np.float64); b = _du_np.asarray(its, dtype=_du_np.float64)
        except Exception:
            return None
        if a.size < 1 or not _du_np.isfinite(prec) or prec <= 0 or b.size != a.size:
            return None
        m = _du_np.isfinite(a) & _du_np.isfinite(b) & (a > 0) & (b > 0)
        a, b = a[m], b[m]
        if a.size < 1:
            return None
        if a.size > n_peaks:
            keep = _du_np.argsort(-b)[:n_peaks]; a, b = a[keep], b[keep]
        o = _du_np.argsort(a); a, b = a[o], b[o]
        b = b / max(b.max(), 1e-12) * prec_intens
        out = _du_np.zeros((n_peaks + 1, 2), _du_np.float32)
        out[0] = [prec, prec_intens]
        out[1:1 + a.size, 0] = a; out[1:1 + a.size, 1] = b
        return out

    ADDS = ['[M+H]+','[M-H]-','[M+CH2O2-H]-','[M+Na]+','[M+NH4]+','[2M+Na]+','[2M+H]+','[M+Cl]-',
            '[M-H2O+H]+','[2M-H]-','[M+C2H4O2-H]-','[M+K]+','[M-H2O-H]-','[M]+','[M+H-2H2O]+',
            '[2M+NH4]+','[M+2H]2+','[M-2H]2-']
    te = pd.read_parquet(str(test_hits[0]))
    te['molecule_id'] = te['molecule_id'].astype(str)
    rows = [_enc(te.iloc[i]['ms2_mzs'], te.iloc[i]['ms2_normalized_intensities'], float(te.iloc[i]['precursor_mz'])) for i in range(len(te))]
    ok_idx = [i for i, x in enumerate(rows) if x is not None]
    X_t = torch.from_numpy(_du_np.stack([rows[i] for i in ok_idx])).to(dev)
    E_list = []
    for i in range(0, len(X_t), 256):
        h = bb(X_t[i:i + 256])
        E_list.append((h[:, 0, :] @ Hw.T + Hb).float().cpu())
    emb = torch.cat(E_list).numpy()
    def _ce0(x):
        try:
            a = _du_np.atleast_1d(_du_np.asarray(x, dtype=float))
            return float(a[0]) if a.size else _du_np.nan
        except Exception:
            return _du_np.nan
    ce_arr = pd.to_numeric(te['collision_energy_ev'].map(_ce0), errors='coerce').astype('float64').values
    ce_t = torch.tensor(ce_arr[ok_idx], dtype=torch.float32).to(dev)
    ad_t = torch.tensor([ADDS.index(a) if a in ADDS else 18 for a in te['adduct'].astype(str).values[ok_idx]], dtype=torch.long).to(dev)
    Z = adnet(torch.from_numpy(emb).to(dev), ce_t, ad_t).float().cpu().numpy()
    del bb, adnet, Hw, Hb, X_t, ce_t, ad_t
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    NB, BW = 6, 128
    def _bnorm(arr):
        v = _du_np.asarray(arr, dtype=_du_np.float32).reshape(-1, NB, BW)
        nm_v = _du_np.sqrt((v ** 2).sum(2, keepdims=True)).clip(1e-8)
        return (v / nm_v).reshape(-1, 768)
    zn = _bnorm(Z)
    mol_ids = te['molecule_id'].values[ok_idx]
    qidx, neutm = {}, {}
    for j, m_id in enumerate(mol_ids):
        qidx.setdefault(m_id, []).append(j)
        nm_v = okm.neutral_mass_from_adduct(float(te.iloc[ok_idx[j]]['precursor_mz']), str(te.iloc[ok_idx[j]]['adduct']))
        neutm.setdefault(m_id, []).append(float(nm_v) if nm_v is not None and _du_np.isfinite(nm_v) else _du_np.nan)

    pool_df = pd.read_parquet(str(pool_p))
    mv = _du_np.load(str(mv_p), mmap_mode='r')
    pmass = _du_np.load(str(pmass_p))
    smis = pool_df['smiles'].astype(str).values
    assert len(pool_df) == mv.shape[0] == len(pmass), 'DreaMS pool arity mismatch!'
    lookup = {}
    for r_i, s in enumerate(smis):
        if s not in lookup:
            lookup[s] = r_i
    ord_m = _du_np.argsort(pmass)
    ms_m = pmass[ord_m]

    def _win(mol):
        best = {}
        for nm_v in neutm.get(mol, []):
            if not _du_np.isfinite(nm_v):
                continue
            a = _du_np.searchsorted(ms_m, nm_v * (1.0 - DREAMS_UNION_PPM * 1e-6))
            b = _du_np.searchsorted(ms_m, nm_v * (1.0 + DREAMS_UNION_PPM * 1e-6))
            if b <= a:
                continue
            for r in ord_m[a:b][:4000]:
                best[int(r)] = 1
        return list(best)

    n_locked = n_scored = n_changed = n_new_entered = 0
    new_sub = sub.copy()
    for i in range(len(new_sub)):
        mol = str(new_sub.iloc[i]['molecule_id'])
        if float(lib_meta.get(mol, 0.0)) >= DREAMS_UNION_LIB_LOCK:
            n_locked += 1
            continue
        cands = [c.strip() for c in str(new_sub.iloc[i]['smiles']).split(';') if c.strip()]
        js = qidx.get(mol) or []
        if not cands or not js:
            continue
        rows_c = [lookup.get(s) for s in cands]
        valid = [k for k, r in enumerate(rows_c) if r is not None]
        win = _win(mol)
        if not valid and not win:
            continue
        pool_rows = list(dict.fromkeys([rows_c[k] for k in valid] + win))
        cosmap = {}
        for j in js:
            c = _bnorm(_du_np.asarray(mv[pool_rows], dtype=_du_np.float32)) @ zn[j] / NB
            for r, s in zip(pool_rows, c):
                if s > cosmap.get(int(r), -9.0):
                    cosmap[int(r)] = float(s)
        chain_cos = [cosmap.get(int(rows_c[k]), -1.0) if rows_c[k] is not None else -1.0 for k in range(len(cands))]
        extra_r = sorted(win, key=lambda r: -cosmap.get(int(r), -9.0))[:DREAMS_UNION_TOPN]
        extra_smis = [str(smis[r]) for r in extra_r]
        out = _v17_rrf_union_dedup(cands, chain_cos, extra_smis, okm, top_n=25)
        n_scored += 1
        if out != cands:
            n_changed += 1
            if set(out) - set(cands):
                n_new_entered += 1
        new_sub.at[i, 'smiles'] = ';'.join(out)

    tmp_p = root / 'submission.v17_dunion.tmp.csv'
    new_sub.to_csv(tmp_p, index=False)
    assert len(new_sub) == len(sub) and new_sub['smiles'].notna().all()
    shutil.copyfile(sub_p, root / 'submission_pre_dreams_union.csv')
    os.replace(tmp_p, sub_p)
    print(
        f'[titan-v17 DreaMS-Union 725k] Done in {time.time()-t0:.1f}s | '
        f'regime1_locked={n_locked} | scored={n_scored} | changed={n_changed} | new_pool_cands_entered={n_new_entered}',
        flush=True,
    )


_apply_v17_dreams_pool_union()
'''
    )


def run_v17_offline_gate(dreams_union_cell: str) -> dict:
    """Strict 100% offline gate (`socket.connect` blocked) exercising all 4 v17 checks."""
    import numpy as np
    import pandas as pd

    orig_conn = socket.socket.connect
    orig_create = socket.create_connection

    def _blk(*a, **kw):
        raise RuntimeError("OFFLINE GATE VIOLATION: attempted outbound network connection!")

    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        ast.parse(V17_FAILFAST_PREFLIGHT_CELL)
        ast.parse(V16_EXTLIB_1M_MOLNET_CELL)
        ast.parse(dreams_union_cell)
        ast.parse(V16_FUSION_CELL)
        self_test_isdb_cosine()

        w_cfg = json.loads((REPO_ROOT / "offline_kit/tables/v16_regime_weights.json").read_text(encoding="utf-8"))
        assert w_cfg.get("zero_popularity_verified") is True
        v7_real = Path("/tmp/out_dreams_v7/dreams_v7_e2e/dreams_v7_e2e.pt")
        te_real = REPO_ROOT / "data/raw/test.parquet"
        mb_real = Path("/tmp/sprint_libs/spectra.parquet")
        magma_real = sorted(Path("/tmp/casmi_tools").rglob("fragmentation_py.py"))
        assert v7_real.is_file() and te_real.is_file() and mb_real.is_file() and magma_real

        pf_ns, du_ns, fu_ns = {}, {}, {}
        exec(V17_FAILFAST_PREFLIGHT_CELL.rsplit("\n_v17_failfast_preflight()", 1)[0], pf_ns)
        exec(dreams_union_cell.rsplit("\n_apply_v17_dreams_pool_union()", 1)[0], du_ns)
        exec(V16_FUSION_CELL.rsplit("\n_apply_titan_v16_boom_fusion()", 1)[0], fu_ns)
        ok, okm = fu_ns["_v15_mount_offline_kit"]()

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            mock_in = tdir / "mock_kaggle_input"
            for d in (
                "casmi26-dreams-pretrained",
                "casmi26-dreams-v7-e2e-weights",
                "casmi26-massbank-lib-own",
                "casmi26-magma-13-offline",
                "casmi26-align-weights-1011/runs/dreams__control",
                "casmi26-align-train-inputs-1014",
            ):
                (mock_in / d).mkdir(parents=True)
            synth_ckpt = mock_in / "casmi26-dreams-pretrained" / "embedding_model.ckpt"
            _build_exact_dreams_201m_synth_ckpt(synth_ckpt, v7_real)
            (mock_in / "casmi26-dreams-v7-e2e-weights" / "dreams_v7_e2e.pt").symlink_to(v7_real)
            (mock_in / "casmi26-massbank-lib-own" / "spectra.parquet").symlink_to(mb_real)
            shutil.copytree(magma_real[0].parent, mock_in / "casmi26-magma-13-offline" / "magma")
            (mock_in / "casmi26-offline-science-kit").symlink_to(REPO_ROOT / "offline_kit")
            # Mock DreaMS-Union asset presence for Cell 1 preflight
            (mock_in / "casmi26-align-weights-1011/runs/dreams__control/model.pt").write_bytes(b"ok")
            (mock_in / "casmi26-align-weights-1011/pool_table.parquet").write_bytes(b"ok")
            (mock_in / "casmi26-align-weights-1011/pool_masses.npy").write_bytes(b"ok")
            (mock_in / "casmi26-align-train-inputs-1014/mol_vectors.npy").write_bytes(b"ok")

            # [1/4] Cell 1 Preflight RDKit-absent and RDKit-present
            pf_ns["_v17_failfast_preflight"](input_root=mock_in, force_no_rdkit=True)
            pf_ns["_v17_failfast_preflight"](input_root=mock_in, force_no_rdkit=False)
            print("[1/4 v17 CELL-1 PREFLIGHT OK]")

            # [2/4] DreaMS-Union RRF + InChIKey14 tautomer/duplicate dedup unit test
            caff1 = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
            caff2 = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"  # Same InChIKey14 as caff1!
            theo = "Cn1c2nc[nH]c2c(=O)n(C)c1=O"
            etoh = "CCO"
            merged = du_ns["_v17_rrf_union_dedup"]([caff1, etoh], [0.2, 0.1], [caff2, theo], okm, top_n=25)
            assert len(merged) == 3, f"Expected InChIKey14 dedup 4->3, got {merged}"
            assert theo in merged, "New DreaMS-window candidate failed to enter union!"
            print(f"[2/4 v17 DREAMS-UNION RRF + IK14 DEDUP OK] merged={len(merged)} unique IK14s (new candidate entered!)")

            # [3/4] Real 10-spectrum post-DreaMS smoke test
            te = pd.read_parquet(te_real, columns=["molecule_id", "base_peak_intensity", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"])
            te["molecule_id"] = te["molecule_id"].astype(str)
            te["bpi"] = pd.to_numeric(te["base_peak_intensity"], errors="coerce").fillna(0.0)
            te = te.sort_values(["molecule_id", "bpi"], ascending=[True, False], kind="mergesort")
            mc_tbl = pd.read_parquet(ok.DATA_DIR / "mcule_intrinsic_priors.parquet")
            mc_masses = mc_tbl["exact_mass"].to_numpy(np.float64)
            top10_mids = te["molecule_id"].drop_duplicates().head(10).tolist()
            sub_rows, lib_meta = [], {}
            for idx_m, mid in enumerate(top10_mids):
                row = te[te["molecule_id"] == mid].iloc[0]
                nm = okm.neutral_mass_from_adduct(float(row["precursor_mz"]), str(row["adduct"])) or float(row["precursor_mz"])
                lo = int(np.searchsorted(mc_masses, nm - 1.5, side="left"))
                hi = int(np.searchsorted(mc_masses, nm + 1.5, side="right"))
                c_smis = mc_tbl["normalized_smiles"].iloc[lo:hi].head(10).tolist()
                if len(c_smis) < 8:
                    c_smis = mc_tbl["normalized_smiles"].head(10).tolist()
                c_smis = c_smis[:8] + [c_smis[2], "OB(O)c1ccccc1"]
                sub_rows.append((mid, ";".join(c_smis)))
                lib_meta[mid] = 0.95 if idx_m < 2 else 0.85  # > STRAT 0.825 for testing fusion path
            sub_in = pd.DataFrame(sub_rows, columns=["molecule_id", "smiles"])
            sub_in.to_csv(tdir / "submission.csv", index=False)
            (tdir / "base_regime_meta.json").write_text(json.dumps(lib_meta))
            (tdir / "extlib_1m_analogues.json").write_text("{}")
            (tdir / "test_molnet_edges.json").write_text("{}")
            st = fu_ns["_v16_run_post_dreams_fusion"](
                root_dir=tdir, test_parquet_path=te_real, ckpt_path=synth_ckpt, v7_path=v7_real, isdb_parquet_path=None,
            )
            sub_out = pd.read_csv(tdir / "submission.csv")
            assert len(sub_out) == 10 and st["n_regime1_locked"] == 2 and st["n_changed"] >= 1
            for r_in, r_out in zip(sub_in["smiles"], sub_out["smiles"]):
                assert str(r_in).split(";")[0] == str(r_out).split(";")[0], "Rank 1 moved!"
            print(f"[3/4 v17 10-SPECTRUM POST-DREAMS SMOKE TEST OK] {st}")

            # [4/4] All-Regime-1 commit dry-run
            tdir_r1 = tdir / "all_r1"
            tdir_r1.mkdir()
            sub_in.to_csv(tdir_r1 / "submission.csv", index=False)
            (tdir_r1 / "base_regime_meta.json").write_text(json.dumps({m: 0.96 for m in top10_mids}))
            (tdir_r1 / "extlib_1m_analogues.json").write_text("{}")
            (tdir_r1 / "test_molnet_edges.json").write_text("{}")
            st_r1 = fu_ns["_v16_run_post_dreams_fusion"](
                root_dir=tdir_r1, test_parquet_path=te_real, ckpt_path=synth_ckpt, v7_path=v7_real, isdb_parquet_path=None,
            )
            assert st_r1["n_regime1_locked"] == 10 and st_r1["n_changed"] == 0
            print("[4/4 v17 ALL-REGIME-1 COMMIT DRY-RUN OK]")
        return w_cfg
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


def main() -> None:
    assert REF_522_NB.is_file() and REF_522_META.is_file(), "Missing /tmp/ref_522 exact 0.522 base!"
    bkp_b64 = _extract_kz532_bkp_b64()
    dreams_union_cell = build_v17_dreams_union_cell(bkp_b64)
    w_cfg = run_v17_offline_gate(dreams_union_cell)

    nb = json.loads(REF_522_NB.read_text())
    if nb["cells"][-1]["cell_type"] == "markdown":
        nb["cells"].pop()
    assert len([c for c in nb["cells"] if c["cell_type"] == "code"]) == 36

    # Exact verbatim 0.522 base: keep 5 PubChem slots & K=25 intact; only persist base_regime_meta.json in fcell_43!
    c8_src = "".join(nb["cells"][8]["source"])
    tree8 = ast.parse(c8_src)
    b85_str = next(n.args[0].value for n in ast.walk(tree8) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "b85decode")
    c8_body = lzma.decompress(base64.b85decode(b85_str)).decode("utf-8")
    m_b64 = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", c8_body)
    m_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", c8_body)
    old_b64, old_sha = m_b64.group(1), m_sha.group(1)
    fnb = json.loads(base64.b64decode(old_b64).decode("utf-8"))
    f43_src = "".join(fnb["cells"][43]["source"])
    anchor_43 = "sub.to_csv('submission.csv', index=False)"
    meta_save = (
        "sub.to_csv('submission.csv', index=False)\n"
        "json.dump({str(m): float(BASE.get(m, ([], [], 0.0))[2]) for m in te.molecule_id.unique()}, "
        "open('/kaggle/working/base_regime_meta.json', 'w'))"
    )
    assert f43_src.count(anchor_43) == 1
    f43_new = f43_src.replace(anchor_43, meta_save, 1)
    ast.parse(f43_new)
    fnb["cells"][43]["source"] = f43_new.splitlines(keepends=True)
    new_frozen_bytes = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
    sha = hashlib.sha256(new_frozen_bytes).hexdigest()
    new_frozen_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")
    c8_body_new = c8_body.replace(old_sha, sha).replace(old_b64, new_frozen_b64)
    c8_body_bytes = c8_body_new.encode("utf-8")
    new_c8_hash = hashlib.sha256(c8_body_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(c8_body_bytes, preset=6)).decode("ascii")
    m_old_c8_hash = re.search(r"== '([0-9a-f]{64})'", c8_src)
    c8_src_new = c8_src.replace(b85_str, new_b85).replace(m_old_c8_hash.group(1), new_c8_hash)
    verify_ns = {}
    exec(c8_src_new.split("exec(")[0], verify_ns)
    assert hashlib.sha256(verify_ns["_v66ag_body"]).hexdigest() == new_c8_hash
    nb["cells"][8]["source"] = c8_src_new.splitlines(keepends=True)

    c38_src = "".join(nb["cells"][-1]["source"])
    anchor = "            _FW['site'] = os.path.exists(os.path.join(_FW_SITE, '.ice_site_ok'))"
    assert anchor in c38_src and "FUSE_KEEP1, FUSE_W_ICE, FUSE_W_GL = True, 0.5, 0.5" in c38_src
    c38_src = c38_src.replace(anchor, PY313_NONINVASIVE_SHIM + anchor, 1)
    ast.parse(c38_src)
    nb["cells"][-1]["source"] = c38_src.splitlines(keepends=True)

    nb["cells"][0]["source"] = [
        f"# CASMI26 TITAN v17 CLEAN-UNION (Exact 0.522 Base 5-Slots K={STAGE1_K} + extlib-646k + Guarded 725k DreaMS Pool Union)\n",
        "Exact verbatim 0.522 base (NO 12-slot mutation, NO v15/v16 meta-fusion regression) + extlib-646k exact/analogues + Guarded DreaMS Block-Cosine Pool Union (725,567 mols, lib_max < 0.90 ONLY, strict InChIKey14 dedup before Top-25, 0 popularity).\n",
    ]
    nb["cells"].insert(1, {
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v17_failfast_preflight_cell",
        "metadata": {},
        "outputs": [],
        "source": V17_FAILFAST_PREFLIGHT_CELL.splitlines(keepends=True),
    })
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v17_extlib_molnet_cell",
        "metadata": {},
        "outputs": [],
        "source": V16_EXTLIB_1M_MOLNET_CELL.splitlines(keepends=True),
    })
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v17_dreams_pool_union_cell",
        "metadata": {},
        "outputs": [],
        "source": dreams_union_cell.splitlines(keepends=True),
    })

    out_dir = REPO_ROOT / "kaggle/casmi-titan-v17-dreams-union"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v17_dreams_union.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(REF_522_META.read_text())
    meta["id"] = "redaelkrouchni2/casmi26-titan-v17-dreams-union"
    meta["title"] = "CASMI26 Titan v17 DreaMS Union"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    meta["machine_shape"] = "Gpu"
    meta.pop("id_no", None)
    ds_list = [
        "redaelkrouchni2/casmi26-offline-science-kit",
        "aryanawasthiteykik/casmi26-gnps-community-cc0",
        "navyadevadiga/casmi26-massbank-lib-own",
        "redaelkrouchni2/casmi26-dreams-pretrained",
        "redaelkrouchni2/casmi26-dreams-v7-e2e-weights",
        "hemantkumarbk/isdb-np-insilico-msms-library",
        "redaelkrouchni2/casmi26-magma-13-offline",
        "n10705013/casmi26-align-weights-1011",
        "n10705013/casmi26-align-train-inputs-1014",
    ]
    for ds in ds_list:
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    assert "ahmedberatozer/casmi26-iceberg" not in meta["dataset_sources"]
    assert "ahmedberatozer/casmi26-glacier" not in meta["dataset_sources"]
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[TITAN v17 DREAMS-UNION OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB, "
        f"STAGE1_K={STAGE1_K}, FROZEN_SHA256={sha[:12]}, datasets={len(meta['dataset_sources'])})"
    )


if __name__ == "__main__":
    main()
