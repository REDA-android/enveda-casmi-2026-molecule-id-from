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


UPSTREAM_V8_DREAMS_SCORER = r'''
def _score_payloads_with_dreams_v7(payloads, W_D7=0.35):
    """Score non-pool Top-150 PubChem candidates per query on GPU using DreaMS v7-E2E (CSI + CLIP)."""
    import glob as _d7g, math as _d7m, torch as _d7th, torch.nn as _d7nn, torch.nn.functional as _d7F
    import pandas as _d7pd
    from rdkit import Chem as _d7Chem, RDLogger as _d7RDL
    from rdkit.Chem import MACCSkeys as _d7MACCS, rdFingerprintGenerator as _d7FG
    _d7RDL.DisableLog('rdApp.*')

    ckpt_hits = sorted(_d7g.glob('/kaggle/input/**/embedding_model.ckpt', recursive=True))
    v7_hits = sorted(_d7g.glob('/kaggle/input/**/dreams_v7_e2e.pt', recursive=True))
    test_hits = sorted([p for p in _d7g.glob('/kaggle/input/**/test.parquet', recursive=True) if 'sample_submission' not in p],
                       key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    if not (ckpt_hits and v7_hits and test_hits):
        print('[v8-upstream-d7] DreaMS v7-E2E weights or test.parquet not found; using STF only.', flush=True)
        return {}

    t0 = time.time()
    # Reuse D7 architectures cleanly
    class _V8D7Att(_d7nn.Module):
        def __init__(self, d=1024, h=8, ff_d=5, drop=0.1):
            super().__init__()
            self.d, self.h, self.dh = d, h, d // h
            self.to_q = _d7nn.Linear(d, d, bias=False)
            self.to_k = _d7nn.Linear(d, d, bias=False)
            self.to_v = _d7nn.Linear(d, d, bias=False)
            self.to_out = _d7nn.Linear(d, d)
            self.drop = _d7nn.Dropout(drop)
            self.ff = _d7nn.Sequential(_d7nn.Linear(ff_d, h), _d7nn.ReLU(), _d7nn.Linear(h, h))
        def forward(self, x, pad_mask=None, g_dists=None):
            b, s, _ = x.shape
            q = self.to_q(x).view(b, s, self.h, self.dh).transpose(1, 2)
            k = self.to_k(x).view(b, s, self.h, self.dh).transpose(1, 2)
            v = self.to_v(x).view(b, s, self.h, self.dh).transpose(1, 2)
            sc = _d7th.matmul(q, k.transpose(-1, -2)) * (self.dh ** -0.5)
            if g_dists is not None:
                sc = sc + self.ff(g_dists).permute(0, 3, 1, 2)
            if pad_mask is not None:
                sc = sc.masked_fill(pad_mask.view(b, 1, 1, s), -1e4)
            att = self.drop(_d7F.softmax(sc, dim=-1))
            out = _d7th.matmul(att, v).transpose(1, 2).contiguous().view(b, s, self.d)
            return self.to_out(out)

    class _V8D7FF(_d7nn.Module):
        def __init__(self, d=1024, mult=4, drop=0.1):
            super().__init__()
            self.net = _d7nn.Sequential(_d7nn.Linear(d, d*mult), _d7nn.GELU(), _d7nn.Dropout(drop), _d7nn.Linear(d*mult, d))
        def forward(self, x): return self.net(x)

    class _V8D7Backbone(_d7nn.Module):
        def __init__(self, sd):
            super().__init__()
            self.d_spec, self.d_prec, self.d = 512, 512, 1024
            self.n_layers = sum(1 for k in sd if k.startswith('transformer_encoder.atts.') and k.endswith('.to_q.weight'))
            self.pre_norm = any(k.endswith('scales.0.weight') and 'transformer_encoder' in k for k in sd)
            self.spec_lin = _d7nn.Linear(1, self.d_spec)
            self.prec_lin = _d7nn.Linear(1, self.d_prec)
            self.fourier_freqs = _d7nn.Parameter(_d7th.zeros(256))
            self.fourier_bias = _d7nn.Parameter(_d7th.zeros(256))
            self.prec_freqs = _d7nn.Parameter(_d7th.zeros(256))
            self.prec_bias = _d7nn.Parameter(_d7th.zeros(256))
            self.atts = _d7nn.ModuleList([_V8D7Att(self.d, 8, 5) for _ in range(self.n_layers)])
            self.ffs = _d7nn.ModuleList([_V8D7FF(self.d, 4) for _ in range(self.n_layers)])
            n_sc = 2 * self.n_layers + (1 if self.pre_norm else 0)
            self.scales = _d7nn.ModuleList([_d7nn.LayerNorm(self.d) for _ in range(n_sc)])
            msd = {}
            for k, v in sd.items():
                if k.startswith('transformer_encoder.'): msd[k[len('transformer_encoder.'):]] = v
                elif k.startswith('spec_embedder.'):
                    if 'fourier' in k: msd['fourier_' + ('freqs' if 'freqs' in k else 'bias')] = v
                    elif 'lin.' in k: msd['spec_lin.' + k.split('.')[-1]] = v
                elif k.startswith('prec_embedder.'):
                    if 'fourier' in k: msd['prec_' + ('freqs' if 'freqs' in k else 'bias')] = v
                    elif 'lin.' in k: msd['prec_lin.' + k.split('.')[-1]] = v
            self.load_state_dict(msd, strict=False)
        def _fenc(self, x, freqs, bias):
            ang = 2 * _d7m.pi * x.unsqueeze(-1) * freqs + bias
            return _d7th.cat([_d7th.cos(ang), _d7th.sin(ang)], dim=-1)
        def forward(self, spec):
            mzs, ints = spec[:, :, 0], spec[:, :, 1]
            pad_mask = (mzs == 0)
            f_feats = _d7th.zeros((spec.shape[0], spec.shape[1], 5), device=spec.device, dtype=spec.dtype)
            s_mz = self._fenc(mzs[:, 1:], self.fourier_freqs, self.fourier_bias)
            s_in = self.spec_lin(ints[:, 1:].unsqueeze(-1))
            s_emb = _d7th.cat([s_mz, s_in], dim=-1)
            p_mz = self._fenc(mzs[:, :1], self.prec_freqs, self.prec_bias)
            p_in = self.prec_lin(ints[:, :1].unsqueeze(-1))
            p_emb = _d7th.cat([p_mz, p_in], dim=-1)
            x = _d7th.cat([p_emb, s_emb], dim=1)
            g_dists = (f_feats.unsqueeze(2) - f_feats.unsqueeze(1))
            for i in range(self.n_layers):
                res = x
                xin = self.scales[2*i](x) if self.pre_norm else x
                x = res + self.atts[i](xin, pad_mask, g_dists)
                if not self.pre_norm: x = self.scales[2*i](x)
                res = x
                xin = self.scales[2*i+1](x) if self.pre_norm else x
                x = res + self.ffs[i](xin)
                if not self.pre_norm: x = self.scales[2*i+1](x)
            if self.pre_norm: x = self.scales[-1](x)
            return _d7F.normalize(x[:, 0, :], dim=-1)

    class _V8D7Dual(_d7nn.Module):
        def __init__(self, in_dim=1024, mol_dim=4263, hidden_dim=1536, embed_dim=512):
            super().__init__()
            self.spec_in = _d7nn.Sequential(_d7nn.Linear(in_dim, hidden_dim), _d7nn.LayerNorm(hidden_dim), _d7nn.GELU(), _d7nn.Dropout(0.15))
            self.spec_res = _d7nn.Sequential(
                _d7nn.Linear(hidden_dim, hidden_dim), _d7nn.LayerNorm(hidden_dim), _d7nn.GELU(), _d7nn.Dropout(0.15),
                _d7nn.Linear(hidden_dim, hidden_dim), _d7nn.LayerNorm(hidden_dim),
            )
            self.fp_head = _d7nn.Linear(hidden_dim, 4096)
            self.spec_clip = _d7nn.Linear(hidden_dim, embed_dim)
            self.mol_enc = _d7nn.Sequential(
                _d7nn.Linear(mol_dim, 1024), _d7nn.LayerNorm(1024), _d7nn.GELU(), _d7nn.Dropout(0.15),
                _d7nn.Linear(1024, 512), _d7nn.LayerNorm(512), _d7nn.GELU(), _d7nn.Linear(512, embed_dim),
            )
            self.logit_scale = _d7nn.Parameter(_d7th.tensor(_d7m.log(1.0 / 0.07)))
        def encode_spec(self, x):
            h = self.spec_in(x); h = h + self.spec_res(h)
            return self.fp_head(h), _d7F.normalize(self.spec_clip(h), dim=-1)
        def encode_mol(self, m):
            return _d7F.normalize(self.mol_enc(m), dim=-1)

    dev = _d7th.device('cuda' if _d7th.cuda.is_available() else 'cpu')
    raw_ck = _d7th.load(ckpt_hits[0], map_location='cpu', weights_only=False)
    sd = raw_ck['state_dict'] if isinstance(raw_ck, dict) and 'state_dict' in raw_ck else raw_ck
    sd = {k.replace('model.', ''): v for k, v in sd.items()}
    backbone = _V8D7Backbone(sd)
    v7 = _d7th.load(v7_hits[0], map_location='cpu', weights_only=False)
    backbone.load_state_dict(v7['backbone_unfrozen_sd'], strict=False)
    backbone = backbone.to(dev).eval()
    head = _V8D7Dual().to(dev)
    head.load_state_dict(v7['head_sd'], strict=True)
    head.eval()
    pi = np.clip(v7['fp_bit_prior'].numpy().astype(np.float64), 1e-4, 1.0 - 1e-4)
    log_pi = np.log(pi); log_1mpi = np.log(1.0 - pi)

    te = _d7pd.read_parquet(test_hits[0], columns=['molecule_id', 'base_peak_intensity', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    te['molecule_id'] = te['molecule_id'].astype(str)
    te['bpi'] = _d7pd.to_numeric(te['base_peak_intensity'], errors='coerce').fillna(0.0)
    te = te[te['molecule_id'].isin(set(payloads.keys()))].sort_values(['molecule_id', 'bpi'], ascending=[True, False], kind='mergesort')

    def _pp_spec(prec_mz, mzs, ints, max_peaks=64):
        arr = np.zeros((max_peaks + 1, 2), dtype=np.float32)
        arr[0, 0] = min(float(prec_mz), 1000.0); arr[0, 1] = 1.1
        if mzs is None or len(mzs) == 0: return arr
        m = np.asarray(mzs, dtype=np.float32); it = np.asarray(ints, dtype=np.float32)
        v = (m > 0) & (m <= 1000.0) & (it > 0)
        m, it = m[v], it[v]
        if len(m) == 0: return arr
        if len(m) > max_peaks:
            top = np.argpartition(-it, max_peaks)[:max_peaks]
            m, it = m[top], it[top]
        o = np.argsort(m); m, it = m[o], it[o]
        mx = it.max()
        if mx > 0: it = it / mx
        arr[1:1+len(m), 0] = m; arr[1:1+len(m), 1] = it
        return arr

    spec_arrs, spec_mids = [], []
    for mid_s, grp in te.groupby('molecule_id', sort=False):
        for _, row in grp.head(2).iterrows():
            spec_arrs.append(_pp_spec(row['precursor_mz'], row['ms2_mzs'], row['ms2_normalized_intensities']))
            spec_mids.append(mid_s)

    q_fp_logits, q_clip = {}, {}
    if spec_arrs:
        sp_np = np.stack(spec_arrs, axis=0)
        all_fp, all_cl = [], []
        with _d7th.no_grad():
            for i in range(0, len(sp_np), 64):
                bt = _d7th.from_numpy(sp_np[i:i+64]).to(dev)
                emb = backbone(bt)
                fp_l, cl_e = head.encode_spec(emb)
                all_fp.append(fp_l.cpu().numpy())
                all_cl.append(cl_e.cpu().numpy())
        fp_cat = np.concatenate(all_fp, axis=0); cl_cat = np.concatenate(all_cl, axis=0)
        from collections import defaultdict as _d7dd
        acc_fp, acc_cl, cnt = _d7dd(lambda: np.zeros(4096, np.float64)), _d7dd(lambda: np.zeros(512, np.float64)), _d7dd(int)
        for mid_s, fp_v, cl_v in zip(spec_mids, fp_cat, cl_cat):
            acc_fp[mid_s] += fp_v; acc_cl[mid_s] += cl_v; cnt[mid_s] += 1
        for mid_s in cnt:
            q_fp_logits[mid_s] = acc_fp[mid_s] / cnt[mid_s]
            v_cl = acc_cl[mid_s] / cnt[mid_s]
            q_clip[mid_s] = v_cl / (np.linalg.norm(v_cl) + 1e-12)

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
        feats = np.zeros((len(uniq_smis), 4263), dtype=np.float32)
        valid_idx = []
        for idx_s, sm in enumerate(uniq_smis):
            mol = _d7Chem.MolFromSmiles(sm)
            if mol is None: continue
            feats[idx_s, :4096] = mgen.GetFingerprintAsNumPy(mol).astype(np.float32)
            feats[idx_s, 4096:] = np.asarray(_d7MACCS.GenMACCSKeys(mol), dtype=np.float32)
            valid_idx.append(idx_s)
        if valid_idx:
            v_arr = np.asarray(valid_idx, dtype=np.int64)
            v_feats = feats[v_arr]
            embs = []
            with _d7th.no_grad():
                for i in range(0, len(v_feats), 512):
                    embs.append(head.encode_mol(_d7th.from_numpy(v_feats[i:i+512]).to(dev)).cpu().numpy())
            emb_cat = np.concatenate(embs, axis=0)
            for pos_k, idx_s in enumerate(valid_idx):
                sm = uniq_smis[idx_s]
                smi_fp4096[sm] = v_feats[pos_k, :4096].astype(np.float64)
                smi_clip[sm] = emb_cat[pos_k].astype(np.float64)

    d7_scores_by_mid = {}
    for mid_s, pl in payloads.items():
        if not pl or mid_s not in q_fp_logits:
            continue
        p_q = 1.0 / (1.0 + np.exp(-np.clip(q_fp_logits[mid_s], -20.0, 20.0)))
        p_q = np.clip(p_q, 1e-4, 1.0 - 1e-4)
        log_pq = np.log(p_q); log_1mpq = np.log(1.0 - p_q)
        w1 = log_pq - log_pi; w0 = log_1mpq - log_1mpi
        cl_q = q_clip[mid_s]
        n_c = len(pl['smis'])
        csi_arr = np.zeros(n_c, dtype=np.float64)
        clip_arr = np.zeros(n_c, dtype=np.float64)
        valid_mask = np.zeros(n_c, dtype=bool)
        for j, sm in enumerate(pl['smis']):
            if sm in smi_fp4096:
                fp = smi_fp4096[sm]
                csi_arr[j] = float(np.dot(fp, w1) + np.dot(1.0 - fp, w0))
                clip_arr[j] = float(np.dot(smi_clip[sm], cl_q))
                valid_mask[j] = True
        if int(valid_mask.sum()) >= 3:
            def _zs(a):
                sub = a[valid_mask]
                sd = float(np.std(sub))
                if sd < 1e-9: return np.zeros_like(a)
                out = (a - float(np.mean(sub))) / sd
                out[~valid_mask] = 0.0
                return np.clip(out, -3.5, 3.5)
            d7_scores_by_mid[mid_s] = W_D7 * (0.70 * _zs(csi_arr) + 0.30 * _zs(clip_arr))
    print(f'[v8-upstream-d7] Scored {len(d7_scores_by_mid)} queries ({len(uniq_smis)} unique SMILES) on GPU in {time.time()-t0:.1f}s', flush=True)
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
    ck = torch.load(v7_path, map_location="cpu", weights_only=False)
    assert "head_sd" in ck and "backbone_unfrozen_sd" in ck and "fp_bit_prior" in ck
    print(f"[DreaMS v7-E2E SELF-TEST OK] verified keys ({len(ck['head_sd'])} head tensors, {len(ck['backbone_unfrozen_sd'])} backbone tensors)")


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
