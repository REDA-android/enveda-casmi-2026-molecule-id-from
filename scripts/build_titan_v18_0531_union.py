#!/usr/bin/env python3
"""Build CASMI26 TITAN v18 "0.531 NEURAL-SWAP + EXTLIB-646K + DREAMS-725K-UNION" (100% Offline, 0-Pop):

Starts from the verbatim LB-proven `0.531` notebook (`sanpier/casmi26-lb-0-531-neural-rank-1-swap`:
6-paradigm V7/V9/V10/V11/ICEBERG/GLACIER + 12-neighbor analog + STRAT weak-group + Neural Rank-1 Swap)
and appends ONLY 2 strictly-proven, orthogonal, zero-regression layers (keeping 0.531 intact!):

  1. `extlib-646k` Ultra-Strict Exact Match Overlay (`GNPS-CC0` 506k + `MassBank-2026` 139k):
     - Proven `+0.004` real LB lift (`v10 = 0.514 -> v12 = 0.518`), takes ~22s.
     - Uses `tautomer_metric_key` (`RemoveStereochemistry` + `TautomerEnumerator`) for dedup.
  2. Guarded `DreaMS Block-Cosine Pool Union 725k` (`n10705013/casmi26-align-weights-1011` + `1014`):
     - Rescues out-of-pool candidates missing from Top-25 across 725,567 pre-embedded pool molecules.
     - Strictly guarded: skips `library_max >= 0.825` (respecting `0.531` STRAT/library threshold) AND
       locks Rank 1 on any list where `Neural Rank-1 Swap` fired!
     - Deduplicates by `tautomer_metric_key` BEFORE slicing Top-25 (zero slots wasted on tautomers/epimers).
  3. Fail-Fast Startup Preflight (Cell 1, < 20s):
     - Verifies `offline_kit` v4 (`tautomer_metric_key`, `subformula_feasibility`, `rank_stability`),
       `extlib-646k`, and all `DreaMS-Union 725k` assets exist before spending GPU time.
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
from build_titan_v17_dreams_union import _extract_kz532_bkp_b64

REF_531_NB = Path("/tmp/pub531/r1swap/casmi26-lb-0-531-neural-rank-1-swap.ipynb")
REF_531_META = Path("/tmp/pub531/r1swap/kernel-metadata.json")

V18_PREFLIGHT_CELL = (
    MOUNT_OFFLINE_KIT_HELPER
    + r'''
# ============================================================
# TITAN v18 FAIL-FAST PREFLIGHT (< 10s, RDKit-Safe)
# ============================================================
def _v18_preflight(input_root='/kaggle/input'):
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
    ck = sorted(ir.rglob('embedding_model.ckpt'))
    ad = sorted([p for p in ir.rglob('model.pt') if 'dreams__control' in str(p)])
    mv = sorted(ir.rglob('mol_vectors.npy'))
    pt = sorted(ir.rglob('pool_table.parquet'))
    pm = sorted(ir.rglob('pool_masses.npy'))
    assert ck and ad and mv and pt and pm, f'FATAL PREFLIGHT: missing DreaMS-Union 725k assets!'
    print(
        f'[TITAN v18 PREFLIGHT PASS in {_t.time()-t0:.1f}s] offline_kit_v4 OK | '
        f'extlib(GNPS={len(gnps)}, MB26={len(mb)}) OK | DreaMS-Union 725k assets OK!',
        flush=True,
    )


_v18_preflight()
'''
)

V18_EXTLIB646K_EXACT_CELL = (
    MOUNT_OFFLINE_KIT_HELPER
    + r'''
# ============================================================
# TITAN v18 LAYER 1: `extlib-646k` Ultra-Strict Exact Overlay
# Proven +0.004 real LB lift (v10=0.514 -> v12=0.518) +
# Tautomer-Canonical `InChIKey14` Dedup (Zero Wasted Slots)
# ============================================================
def _apply_v18_extlib646k_exact():
    import os, time
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    t0 = time.time()
    _, okm = _v15_mount_offline_kit()
    root = Path('/kaggle/working')
    sub_p = root / 'submission.csv'
    in_root = Path('/kaggle/input')
    test_hits = sorted(
        [p for p in in_root.rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    gnps_hits = sorted(in_root.rglob('gnps_cc0_trainschema.parquet'))
    mb_hits = sorted([p for p in in_root.rglob('spectra.parquet') if 'massbank-lib-own' in str(p).lower()])
    assert sub_p.is_file() and test_hits and (gnps_hits or mb_hits), 'FATAL: missing submission/test/extlib!'

    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    sub['molecule_id'] = sub['molecule_id'].astype(str)
    te = pd.read_parquet(
        test_hits[0],
        columns=['molecule_id', 'base_peak_intensity', 'precursor_mz', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities'],
    )
    te['molecule_id'] = te['molecule_id'].astype(str)
    te['bpi'] = pd.to_numeric(te['base_peak_intensity'], errors='coerce').fillna(0.0)
    te = te.sort_values(['molecule_id', 'bpi'], ascending=[True, False], kind='mergesort')

    q_table = []
    for mid, grp in te.groupby('molecule_id', sort=False):
        for _, row in grp.head(2).iterrows():
            q_add = okm.normalize_adduct_name(str(row['adduct'] or '')) or str(row['adduct'] or '').strip()
            q_pol = 'neg' if q_add.endswith('-') else 'pos'
            q_pmz_raw = float(row['precursor_mz'])
            q_pmz_c = q_pmz_raw * (1.0 - 1.5e-6)
            qm, qit = okm.preprocess_ms2_peaks(
                row['ms2_mzs'], row['ms2_normalized_intensities'], q_pmz_raw,
                remove_precursor_da=0.8, timstof_ppm_corr=-1.5, max_peaks=48,
            )
            if len(qm) >= 3:
                top8 = qm[np.argsort(-qit)[:8]]
                q_table.append((mid, q_pol, q_add, q_pmz_c, qm, qit, top8))

    q_pmz_arr = np.asarray([x[3] for x in q_table], dtype=np.float64)
    q_order = np.argsort(q_pmz_arr)
    q_pmz_sorted = q_pmz_arr[q_order]

    merged_exact = {}
    tot_ex = 0
    for pq_p, is_mb in ([(gnps_hits[0], False)] if gnps_hits else []) + ([(mb_hits[0], True)] if mb_hits else []):
        eh, _, st = okm.scan_extlib_exact_and_analogues(
            pq_p, q_table, q_pmz_sorted, q_order,
            is_massbank=is_mb,
            exact_tol_da=0.015,
            analog_only_mids=set(),  # exact overlay only (fast ~20s!)
        )
        tot_ex += st['n_exact_scored']
        for k, v in eh.items():
            if k not in merged_exact or v[0] > merged_exact[k][0]:
                merged_exact[k] = v

    n_r1_promo = n_r2_ins = n_already_r1 = 0
    new_rows = []
    for mid, smis_str in zip(sub['molecule_id'], sub['smiles']):
        lst = [s.strip() for s in str(smis_str).split(';') if s.strip()]
        hit = merged_exact.get(mid)
        if not lst or hit is None:
            new_rows.append(';'.join(lst[:25]))
            continue
        rank_key, cos_v, n_m, ppm_err, exact_add, r_smi, r_ik14, src_tag = hit
        is_r1_tier = (rank_key[0] == 1)
        is_r2_tier = (not is_r1_tier) and (cos_v >= 0.80 and n_m >= 5 and ppm_err <= 8.0)
        if not (is_r1_tier or is_r2_tier):
            new_rows.append(';'.join(lst[:25]))
            continue
        m_ref = Chem.MolFromSmiles(r_smi)
        if m_ref is None:
            new_rows.append(';'.join(lst[:25]))
            continue
        r_smi_canon = Chem.MolToSmiles(m_ref)
        r_key = okm.tautomer_metric_key(m_ref) or Chem.MolToInchiKey(m_ref)[:14]
        existing_keys = [okm.tautomer_metric_key(s) or '' for s in lst[:25]]
        if existing_keys and existing_keys[0] == r_key:
            n_already_r1 += 1
            new_rows.append(';'.join(lst[:25]))
            continue
        filtered = [s for s, k in zip(lst[:25], existing_keys) if k != r_key]
        if is_r1_tier:
            reordered = ([r_smi_canon] + filtered)[:25]
            n_r1_promo += 1
        else:
            reordered = ([filtered[0], r_smi_canon] + filtered[1:])[:25] if filtered else [r_smi_canon]
            n_r2_ins += 1
        new_rows.append(';'.join(reordered))

    out_df = sub.copy()
    out_df['smiles'] = new_rows
    assert len(out_df) == len(sub) and out_df['smiles'].notna().all()
    tmp_p = root / 'submission.v18_extlib.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    os.replace(tmp_p, sub_p)
    print(
        f'[titan-v18 extlib-646k exact] Done in {time.time()-t0:.1f}s | exact_sc={tot_ex} | '
        f'R1_promo={n_r1_promo}, R2_ins={n_r2_ins}, already_R1={n_already_r1}',
        flush=True,
    )


_apply_v18_extlib646k_exact()
'''
)


def build_v18_dreams_union_cell(bkp_b64: str) -> str:
    return (
        MOUNT_OFFLINE_KIT_HELPER
        + "\n"
        + f"_V18_DREAMS_BKP_B64 = '{bkp_b64}'\n"
        + r'''
# ============================================================
# TITAN v18 LAYER 2: GUARDED DREAMS 725K POOL UNION
# Strictly respects 0.531:
#   - Skips library-matched lists (`library_max >= 0.825`)
#   - Preserves Rank 1 via `lock_rank1=True` (never undoes 0.531
#     Neural Rank-1 Swap or extlib-646k exact Rank-1!)
#   - Rescues missing out-of-pool candidates into Ranks 2..25
#     with strict `tautomer_metric_key` dedup BEFORE Top-25 cut!
# ============================================================
import numpy as _du_np

V18_DREAMS_K = 8.0
V18_DREAMS_KC = 5.0
V18_DREAMS_W = 0.6
V18_DREAMS_TOPN = 25
V18_DREAMS_PPM = 10.0
V18_LIB_GUARD = 0.825


def _v18_rrf_union_rank1_safe(cands, chain_cos, extra_smis, okm, top_n=25, lock_rank1=True):
    """Merge chain Top-25 + DreaMS-725k window Top-25 via RRF, dedup by tautomer_metric_key BEFORE cut."""
    n = len(cands)
    if n == 0:
        return []
    order = _du_np.argsort(-_du_np.asarray(chain_cos, dtype=_du_np.float64), kind='stable')
    cosrank = _du_np.empty(n, dtype=_du_np.float64)
    cosrank[order] = _du_np.arange(1, n + 1)
    base_rrf = 1.0 / (V18_DREAMS_K + _du_np.arange(1, n + 1)) + V18_DREAMS_W / (V18_DREAMS_KC + cosrank)
    score_at = {}
    for k in range(n):
        s = cands[k]
        if s not in score_at or float(base_rrf[k]) > score_at[s]:
            score_at[s] = float(base_rrf[k])
    for p, smi in enumerate(extra_smis, start=1):
        if smi and smi not in score_at:
            score_at[smi] = float(V18_DREAMS_W / (V18_DREAMS_KC + p))
    ranked_raw = [s for s, _ in sorted(score_at.items(), key=lambda kv: -kv[1])]
    if lock_rank1 and cands[0] in ranked_raw:
        ranked_raw = [cands[0]] + [s for s in ranked_raw if s != cands[0]]
    elif lock_rank1:
        ranked_raw = [cands[0]] + ranked_raw
    deduped = okm.validate_and_dedup_top25(ranked_raw, top_n=top_n, lock_rank1=lock_rank1)
    return deduped if deduped else ranked_raw[:top_n]


def _apply_v18_dreams_pool_union():
    import base64, gc, importlib.util, json, os, shutil, time
    from argparse import Namespace
    from pathlib import Path
    import pandas as pd
    import torch

    t0 = time.time()
    torch.set_grad_enabled(False)
    _, okm = _v15_mount_offline_kit()
    root = Path('/kaggle/working')
    sub_p = root / 'submission.csv'
    assert sub_p.is_file(), 'FATAL: missing submission.csv!'
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    sub['molecule_id'] = sub['molecule_id'].astype(str)

    # Read exact library_max from 0.531 frozen_candidate_evidence.parquet
    ev_p = root / 'frozen_candidate_evidence.parquet'
    lib_meta = {}
    if ev_p.is_file():
        ev_df = pd.read_parquet(ev_p, columns=['molecule_id', 'library_max'])
        lib_meta = ev_df.groupby(ev_df['molecule_id'].astype(str))['library_max'].max().to_dict()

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
    assert all(x is not None for x in (ck, ad, mv_p, pool_p, pmass_p)) and test_hits, 'FATAL: missing DreaMS-Union assets!'

    bkp_p = root / '_v18_dreams_backbone.py'
    bkp_p.write_text(base64.b64decode(_V18_DREAMS_BKP_B64).decode('utf-8'))
    spec = importlib.util.spec_from_file_location('_v18_dreams_bb', str(bkp_p))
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
            a = _du_np.searchsorted(ms_m, nm_v * (1.0 - V18_DREAMS_PPM * 1e-6))
            b = _du_np.searchsorted(ms_m, nm_v * (1.0 + V18_DREAMS_PPM * 1e-6))
            if b <= a:
                continue
            for r in ord_m[a:b][:4000]:
                best[int(r)] = 1
        return list(best)

    n_locked = n_scored = n_changed = n_new_entered = 0
    new_sub = sub.copy()
    for i in range(len(new_sub)):
        mol = str(new_sub.iloc[i]['molecule_id'])
        cands = [c.strip() for c in str(new_sub.iloc[i]['smiles']).split(';') if c.strip()]
        if not cands:
            continue
        if float(lib_meta.get(mol, 0.0)) >= V18_LIB_GUARD:
            n_locked += 1
            ded = okm.validate_and_dedup_top25(cands, top_n=25, lock_rank1=True)
            new_sub.at[i, 'smiles'] = ';'.join(ded if ded else cands[:25])
            continue
        js = qidx.get(mol) or []
        if not js:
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
        extra_r = sorted(win, key=lambda r: -cosmap.get(int(r), -9.0))[:V18_DREAMS_TOPN]
        extra_smis = [str(smis[r]) for r in extra_r]
        # Rank-1 locked so we NEVER undo 0.531 Neural Rank-1 Swap or extlib-646k Rank-1!
        out = _v18_rrf_union_rank1_safe(cands, chain_cos, extra_smis, okm, top_n=25, lock_rank1=True)
        n_scored += 1
        if out != cands:
            n_changed += 1
            if set(out) - set(cands):
                n_new_entered += 1
        new_sub.at[i, 'smiles'] = ';'.join(out)

    tmp_p = root / 'submission.v18_dunion.tmp.csv'
    new_sub.to_csv(tmp_p, index=False)
    assert len(new_sub) == len(sub) and new_sub['smiles'].notna().all()
    shutil.copyfile(sub_p, root / 'submission_pre_v18_dunion.csv')
    os.replace(tmp_p, sub_p)
    print(
        f'[titan-v18 DreaMS-Union 725k (Rank-1 Safe)] Done in {time.time()-t0:.1f}s | '
        f'lib_locked={n_locked} | scored={n_scored} | changed={n_changed} | new_pool_cands_entered={n_new_entered}',
        flush=True,
    )


_apply_v18_dreams_pool_union()
'''
    )


def run_v18_offline_gate(dreams_cell: str) -> None:
    orig_conn = socket.socket.connect
    orig_create = socket.create_connection

    def _blk(*a, **kw):
        raise RuntimeError("OFFLINE GATE VIOLATION!")

    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        ast.parse(V18_PREFLIGHT_CELL)
        ast.parse(V18_EXTLIB646K_EXACT_CELL)
        ast.parse(dreams_cell)

        pf_ns, du_ns = {}, {}
        exec(V18_PREFLIGHT_CELL.rsplit("\n_v18_preflight()", 1)[0], pf_ns)
        exec(dreams_cell.rsplit("\n_apply_v18_dreams_pool_union()", 1)[0], du_ns)
        _, okm = du_ns["_v15_mount_offline_kit"]()

        with tempfile.TemporaryDirectory() as td:
            mock_in = Path(td) / "mock_in"
            for d in ("casmi26-massbank-lib-own", "casmi26-align-weights-1011/runs/dreams__control", "casmi26-align-train-inputs-1014"):
                (mock_in / d).mkdir(parents=True)
            (mock_in / "casmi26-offline-science-kit").symlink_to(REPO_ROOT / "offline_kit")
            (mock_in / "casmi26-massbank-lib-own/spectra.parquet").write_bytes(b"ok")
            (mock_in / "casmi26-align-weights-1011/embedding_model.ckpt").write_bytes(b"ok")
            (mock_in / "casmi26-align-weights-1011/runs/dreams__control/model.pt").write_bytes(b"ok")
            (mock_in / "casmi26-align-weights-1011/pool_table.parquet").write_bytes(b"ok")
            (mock_in / "casmi26-align-weights-1011/pool_masses.npy").write_bytes(b"ok")
            (mock_in / "casmi26-align-train-inputs-1014/mol_vectors.npy").write_bytes(b"ok")
            pf_ns["_v18_preflight"](input_root=mock_in)
            print("[1/2 v18 PREFLIGHT GATE OK]")

        # Verify Rank-1 lock + tautomer-canonical InChIKey14 dedup + new candidate entry
        enol = "OC1=CC(=O)CC1"
        keto = "O=C1CCC(=O)C1"
        caff = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
        theo = "Cn1c2nc[nH]c2c(=O)n(C)c1=O"
        out = du_ns["_v18_rrf_union_rank1_safe"]([enol, caff], [0.1, 0.9], [keto, theo], okm, top_n=25, lock_rank1=True)
        assert out[0] == enol, f"Rank 1 moved: {out}"
        assert len(out) == 3 and theo in out, f"Expected tautomer dedup 4->3 + theo entered, got {out}"
        print(f"[2/2 v18 RANK-1 SAFE + TAUTOMER DEDUP + DREAMS UNION OK] out={len(out)} unique keys, Rank 1 locked!")
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


def main() -> None:
    assert REF_531_NB.is_file() and REF_531_META.is_file(), f"Missing 0.531 base at {REF_531_NB}!"
    bkp_b64 = _extract_kz532_bkp_b64()
    dreams_cell = build_v18_dreams_union_cell(bkp_b64)
    run_v18_offline_gate(dreams_cell)

    nb = json.loads(REF_531_NB.read_text(encoding="utf-8"))
    nb["cells"].insert(1, {
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v18_preflight_cell",
        "metadata": {},
        "outputs": [],
        "source": V18_PREFLIGHT_CELL.splitlines(keepends=True),
    })
    # Insert Layer 1 (extlib-646k exact) + Layer 2 (Guarded DreaMS 725k Union) right BEFORE the final proof cell!
    proof_cell = nb["cells"].pop()
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v18_extlib646k_exact_cell",
        "metadata": {},
        "outputs": [],
        "source": V18_EXTLIB646K_EXACT_CELL.splitlines(keepends=True),
    })
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v18_dreams_union_cell",
        "metadata": {},
        "outputs": [],
        "source": dreams_cell.splitlines(keepends=True),
    })
    nb["cells"].append(proof_cell)

    out_dir = REPO_ROOT / "kaggle/casmi-titan-v18-0531-union"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v18_0531_union.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(REF_531_META.read_text(encoding="utf-8"))
    meta["id"] = "redaelkrouchni2/casmi26-titan-v18-0531-union"
    meta["title"] = "CASMI26 Titan v18 0531 Union"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    meta["machine_shape"] = "Gpu"
    meta.pop("id_no", None)
    for ds in (
        "redaelkrouchni2/casmi26-offline-science-kit",
        "aryanawasthiteykik/casmi26-gnps-community-cc0",
        "navyadevadiga/casmi26-massbank-lib-own",
        "n10705013/casmi26-align-weights-1011",
        "n10705013/casmi26-align-train-inputs-1014",
    ):
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[TITAN v18 0531-UNION OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB, datasets={len(meta['dataset_sources'])})")


if __name__ == "__main__":
    main()
