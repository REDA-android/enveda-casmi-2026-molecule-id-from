#!/usr/bin/env python3
"""Build kaggle/casmi-apex-4family/ — True 4-Family Ensemble + Bayesian CSI:FingerID + GNPS Multiplex + B4+ Recall.

100% legal & prize-compliant (no NIST, offline GPU, CC0-1.0 / MIT / Apache-2.0):
  - Family 1 (TITAN 0.517+): V66AG + Analog + vtpid + NLC + Quad-Neural VT (+ours_v120) + Formula-Consensus
                             + Working Py3.13 ICEBERG + GLACIER H1N1 [0.5, 0.5]
  - Class-1 Recall:          GNPS Multiplex Clean (+190,603 CC0-1.0 reference spectra, cosine >= 0.85 exact match)
  - Family 3 (DreaMS 201M):  Quality-weighted (base_peak_intensity) multi-spectrum DreaMS 201M + Bayesian CSI:FingerID
                             Present+Absent Log-Odds (+ CLIP 512d auto-enabled when DreaMS v6 is attached!)
  - Family 2 (Cyril E112):   Independent 335 MB 4096-bit Decoy-Finetuned Neural Net + MassLL + Depth-1 Frag + 3-Way Analogue
                             + 1,067,313-structure Class-2 Recall Rescue (COCONUT 471k + ChEBI/LMSD 151k + PubChemLite 445k)
  - Family 4 (WSP Conv1D):   84-hour QuadScaleResidualConv1D (k=3,7,15,31) Dual-Encoder (Ranks 2-25 diversity boost, R1 locked)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/antigravity/REDA-android/enveda-casmi-2026-molecule-id-from")
TITAN_DIR = ROOT / "kaggle/casmi-titan-v66ag-dreams-icegl"
OUT_DIR = ROOT / "kaggle/casmi-apex-4family"

# ---------------------------------------------------------------------------
# Cell 38: Class-1 Recall Expansion — GNPS Multiplex Clean (190,603 CC0 spectra)
# ---------------------------------------------------------------------------
GNPS_MULTIPLEX_CELL = r"""# ===== Class-1 Recall Expansion: GNPS Multiplex Clean (+190,603 CC0-1.0 Spectra) =====
import os as _gm_os, time as _gm_time
from pathlib import Path as _GMP
import numpy as _gnp, pandas as _gpd

_t0_gm = _gm_time.time()
GNPS_MPLEX_PROMOTED = set()
try:
    _gm_sub_p = (_GMP(ROOT) / 'submission.csv') if 'ROOT' in globals() else _GMP('/kaggle/working/submission.csv')
    _gm_meta_hits = sorted([p for p in _GMP('/kaggle/input').rglob('ext_meta.parquet') if 'multiplex' in str(p).lower()])
    _gm_test_hits = sorted([p for p in _GMP('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)], key=lambda p: len(str(p)))

    if _gm_sub_p.exists() and _gm_meta_hits and _gm_test_hits:
        _gm_dir = _gm_meta_hits[0].parent
        _gm_meta = _gpd.read_parquet(_gm_dir / 'ext_meta.parquet', columns=['inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'exact_mass'])
        _gm_mz = _gnp.load(_gm_dir / 'ext_mz.npy', mmap_mode='r')
        _gm_in = _gnp.load(_gm_dir / 'ext_in.npy', mmap_mode='r')

        # Sort index by exact_mass for O(log N) +/-15 ppm lookup
        _gm_ord = _gnp.argsort(_gm_meta['exact_mass'].to_numpy(dtype=_gnp.float64), kind='mergesort')
        _gm_masses = _gm_meta['exact_mass'].to_numpy(dtype=_gnp.float64)[_gm_ord]
        _gm_smiles = _gm_meta['normalized_smiles'].astype(str).to_numpy()[_gm_ord]
        _gm_iks = _gm_meta['inchikey14'].astype(str).to_numpy()[_gm_ord]
        _gm_modes = _gm_meta['ionization_mode'].astype(str).str.lower().to_numpy()[_gm_ord]

        _gm_lib_max = {}
        _gm_ev_p = (_GMP(ROOT) / 'frozen_candidate_evidence.parquet') if 'ROOT' in globals() else _GMP('/kaggle/working/frozen_candidate_evidence.parquet')
        if _gm_ev_p.exists():
            _gm_lib_max = _gpd.read_parquet(_gm_ev_p, columns=['molecule_id', 'library_max']).groupby('molecule_id')['library_max'].max().to_dict()

        _ADDUCT_DELTA = {
            '[M+H]+': 1.007276, '[M+NH4]+': 18.034374, '[M-H2O+H]+': -17.003288,
            '[M-2H2O+H]+': -35.013853, '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
            '[M-H]-': -1.007276, '[M-H2O-H]-': -19.017841, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402,
        }

        def _gm_spec_cos(_qmz, _qin, _rmz, _rin, _tol=0.02):
            _v = _rmz > 0
            if not _v.any() or len(_qmz) == 0:
                return 0.0, 0
            _rm, _ri = _rmz[_v], _rin[_v]
            _i = _j = _m = 0
            _dot = 0.0
            _nq, _nr = len(_qmz), len(_rm)
            while _i < _nq and _j < _nr:
                _d = _qmz[_i] - _rm[_j]
                if abs(_d) <= _tol:
                    _dot += float(_qin[_i]) * float(_ri[_j])
                    _m += 1
                    _i += 1; _j += 1
                elif _d < 0:
                    _i += 1
                else:
                    _j += 1
            return _dot, _m

        _gm_tdf = _gpd.read_parquet(_gm_test_hits[0], columns=['molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'ms2_mzs', 'ms2_normalized_intensities'])
        _gm_by_mid = {}
        for _r in _gm_tdf.itertuples(index=False):
            _mid = str(_r.molecule_id)
            _ad = str(_r.adduct or '')
            _dm = _ADDUCT_DELTA.get(_ad)
            if _dm is None:
                continue
            _nm = float(_r.precursor_mz) - _dm
            if not _gnp.isfinite(_nm) or _nm <= 50.0:
                continue
            _mz = _gnp.asarray(_r.ms2_mzs, dtype=_gnp.float32)
            _it = _gnp.asarray(_r.ms2_normalized_intensities, dtype=_gnp.float32)
            _ok = (_mz > 0) & (_it > 0) & (_mz < float(_r.precursor_mz) + 1.5)
            _mz, _it = _mz[_ok], _it[_ok]
            if len(_mz) < 4:
                continue
            _sord = _gnp.argsort(_mz)
            _mz, _it = _mz[_sord], _gnp.sqrt(_it[_sord])
            _nrm = float(_gnp.linalg.norm(_it))
            if _nrm <= 1e-8:
                continue
            _gm_by_mid.setdefault(_mid, []).append((_nm, str(_r.ionization_mode or '').lower(), _mz, _it / _nrm))

        _gm_sdf = _gpd.read_csv(_gm_sub_p, dtype=str, keep_default_na=False)
        _gm_col = 'smiles' if 'smiles' in _gm_sdf.columns else 'predicted_smiles'
        _gm_new, _gm_r1, _gm_ins = [], 0, 0
        for _mid, _raw in zip(_gm_sdf['molecule_id'].astype(str), _gm_sdf[_gm_col].astype(str)):
            _sep = ';' if ';' in _raw else ' '
            _cands = [s for s in _raw.split(_sep) if s]
            _specs = _gm_by_mid.get(_mid)
            if not _specs or float(_gm_lib_max.get(_mid, 0.0)) >= 0.85:
                _gm_new.append(_raw); continue

            _best_cos, _best_m, _best_smi = 0.0, 0, ''
            for _nm, _mode, _qmz, _qin in _specs:
                _tol = _nm * 15.0 * 1e-6
                _lo = int(_gnp.searchsorted(_gm_masses, _nm - _tol, side='left'))
                _hi = int(_gnp.searchsorted(_gm_masses, _nm + _tol, side='right'))
                for _pos in range(_lo, min(_hi, _lo + 200)):
                    if _gm_modes[_pos] != _mode:
                        continue
                    _orig = int(_gm_ord[_pos])
                    _rmz = _gnp.asarray(_gm_mz[_orig], dtype=_gnp.float32)
                    _rin = _gnp.asarray(_gm_in[_orig], dtype=_gnp.float32)
                    _rnrm = float(_gnp.linalg.norm(_rin[_rmz > 0]))
                    if _rnrm <= 1e-8:
                        continue
                    _c, _mp = _gm_spec_cos(_qmz, _qin, _rmz, _rin / _rnrm)
                    if _c > _best_cos and _mp >= 4:
                        _best_cos, _best_m, _best_smi = _c, _mp, _gm_smiles[_pos]

            if _best_smi and _best_cos >= 0.85 and _best_m >= 5:
                _merged = [_best_smi] + [s for s in _cands if s != _best_smi]
                _gm_new.append(_sep.join(_merged[:25]))
                GNPS_MPLEX_PROMOTED.add(_mid)
                _gm_r1 += 1
            elif _best_smi and _best_cos >= 0.78 and _best_m >= 5 and _best_smi not in _cands[:5]:
                _merged = _cands[:1] + [_best_smi] + [s for s in _cands[1:] if s != _best_smi]
                _gm_new.append(_sep.join(_merged[:25]))
                _gm_ins += 1
            else:
                _gm_new.append(_raw)

        if _gm_r1 > 0 or _gm_ins > 0:
            _gm_sdf[_gm_col] = _gm_new
            _gm_tmp = _gm_sub_p.with_name('submission.gmplex.tmp.csv')
            _gm_sdf.to_csv(_gm_tmp, index=False)
            assert _gpd.read_csv(_gm_tmp, dtype=str, keep_default_na=False).equals(_gm_sdf), 'GNPS Multiplex CSV roundtrip failed'
            _gm_os.replace(_gm_tmp, _gm_sub_p)
        print(f'[GNPS-Multiplex] 190k CC0 scan done in {_gm_time.time()-_t0_gm:.1f}s: R1_promoted={_gm_r1}, R2_inserted={_gm_ins}', flush=True)
    else:
        print(f'[GNPS-Multiplex] dataset not attached, skipped.', flush=True)
except Exception as _gme:
    print(f'[GNPS-Multiplex] non-fatal fallback: {_gme}', flush=True)
"""

# ---------------------------------------------------------------------------
# Cell 39: Family 3 — DreaMS 201M + Bayesian CSI:FingerID (+ CLIP v6 auto!)
# ---------------------------------------------------------------------------
DREAMS_CSI_CLIP_CELL = r"""# ===== Family 3: DreaMS 201M Foundation Model + Bayesian CSI:FingerID Present+Absent (+ CLIP 512d v6 auto!) =====
import math as _dm, os as _dos, pickle as _dpk, time as _dt, types as _dty
from pathlib import Path as _DP
import numpy as _dnp, pandas as _dpd, torch as _dth, torch.nn as _dnn, torch.nn.functional as _dF
from rdkit import Chem as _DChem, RDLogger as _DRDL
from rdkit.Chem import AllChem as _DAllChem, MACCSkeys as _DMACCS
_DRDL.DisableLog('rdApp.*')

_t0_dr = _dt.time()
try:
    _sub_p = (_DP(ROOT) / 'submission.csv') if 'ROOT' in globals() else _DP('/kaggle/working/submission.csv')
    _ckpt_hits = sorted(_DP('/kaggle/input').rglob('embedding_model.ckpt'))
    _v6_hits = sorted(_DP('/kaggle/input').rglob('dreams_dual_encoder_v6.pt'))
    _v5_hits = sorted(_DP('/kaggle/input').rglob('dreams_fp_head.pt'))
    _test_hits = sorted([p for p in _DP('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)], key=lambda p: len(str(p)))

    if _sub_p.exists() and _ckpt_hits and (_v6_hits or _v5_hits) and _test_hits:
        _dev = _dth.device('cuda' if _dth.cuda.is_available() else 'cpu')
        class _DObj:
            def __init__(self, *a, **kw): pass
            def __setstate__(self, s):
                if isinstance(s, dict): self.__dict__.update(s)
        class _DUnp(_dpk.Unpickler):
            def find_class(self, mod, name):
                if mod.startswith(('msml', 'dreams', 'pytorch_lightning', 'lightning')): return _DObj
                return super().find_class(mod, name)
        _pm = _dty.ModuleType('safe_dpk')
        _pm.Unpickler = _DUnp
        _pm.load = lambda f, **kw: _DUnp(f).load()
        _pm.loads = _dpk.loads
        _pm.UnpicklingError = _dpk.UnpicklingError
        _raw_ck = _dth.load(str(_ckpt_hits[0]), map_location='cpu', weights_only=False, pickle_module=_pm)
        _rsd = _raw_ck.get('state_dict', _raw_ck) if isinstance(_raw_ck, dict) else _raw_ck
        _dsd = {(k[9:] if k.startswith('backbone.') else k): v for k, v in _rsd.items()}

        class _DFourier(_dnn.Module):
            def __init__(self, shape): super().__init__(); self.b = _dnn.Parameter(_dth.zeros(shape), requires_grad=False)
            def forward(self, x):
                z = 2.0 * _dm.pi * (x @ self.b)
                return _dth.cat((_dth.cos(z), _dth.sin(z)), dim=-1)
        class _DMLP(_dnn.Module):
            def __init__(self, sd, pref):
                super().__init__()
                idxs = sorted({int(k.split('.')[2]) for k in sd if k.startswith(f'{pref}.ff.') and k.endswith('.weight')})
                mx = max(idxs)
                sl = [_dnn.Identity() for _ in range(mx + 2)]
                for i in idxs:
                    w = sd[f'{pref}.ff.{i}.weight']
                    sl[i] = _dnn.Linear(w.shape[1], w.shape[0], bias=(f'{pref}.ff.{i}.bias' in sd))
                    if i + 1 < len(sl): sl[i + 1] = _dnn.ReLU()
                self.ff = _dnn.Sequential(*sl)
            def forward(self, x): return self.ff(x)
        class _DMHA(_dnn.Module):
            def __init__(self, d, h, hb, dg):
                super().__init__()
                self.d, self.h, self.hd = d, h, d // h
                self.weights = _dnn.Parameter(_dth.empty(4*d, d))
                self.biases = _dnn.Parameter(_dth.empty(4*d)) if hb else None
                self.lin_graphormer = _dnn.Linear(dg, h, bias=False) if dg > 0 else None
            def forward(self, x, pm, gd):
                B, N, D = x.shape
                qkv = _dF.linear(x, self.weights[:3*D], self.biases[:3*D] if self.biases is not None else None)
                q, k, v = [t.view(B, N, self.h, self.hd).transpose(1, 2) for t in qkv.chunk(3, dim=-1)]
                sc = _dth.matmul(q, k.transpose(-2, -1)) / _dm.sqrt(self.hd)
                if self.lin_graphormer is not None and gd is not None:
                    sc = sc + self.lin_graphormer(gd).permute(0, 3, 1, 2)
                sc = sc.masked_fill(pm[:, None, None, :], -1e9)
                out = _dth.matmul(_dth.softmax(sc, dim=-1), v).transpose(1, 2).reshape(B, N, D)
                return _dF.linear(out, self.weights[3*D:], self.biases[3*D:] if self.biases is not None else None)
        class _DFF(_dnn.Module):
            def __init__(self, d, fd, hb):
                super().__init__(); self.in_proj = _dnn.Linear(d, fd, bias=hb); self.out_proj = _dnn.Linear(fd, d, bias=hb)
            def forward(self, x): return self.out_proj(_dF.relu(self.in_proj(x)))
        class _DSc(_dnn.Module):
            def __init__(self): super().__init__(); self.scale = _dnn.Parameter(_dth.tensor(1.0))
            def forward(self, x): return x * (self.scale / _dth.norm(x, dim=-1, keepdim=True).clamp(min=1e-5))
        class _DBackbone(_dnn.Module):
            def __init__(self, sd):
                super().__init__()
                self.fourier_enc = _DFourier(sd['fourier_enc.b'].shape)
                self.ff_fourier = _DMLP(sd, 'ff_fourier'); self.ff_peak = _DMLP(sd, 'ff_peak')
                ai = sorted({int(k.split('.')[2]) for k in sd if k.startswith('transformer_encoder.atts.') and k.endswith('.weights')})
                self.nl = len(ai); dm = sd['transformer_encoder.atts.0.weights'].shape[1]
                hab = 'transformer_encoder.atts.0.biases' in sd
                fd = sd['transformer_encoder.ffs.0.in_proj.weight'].shape[0]
                hfb = 'transformer_encoder.ffs.0.in_proj.bias' in sd
                gk = 'transformer_encoder.atts.0.lin_graphormer.weight'
                nh = sd[gk].shape[0] if gk in sd else 8; dg = sd[gk].shape[1] if gk in sd else 0
                sk = sorted({int(k.split('.')[2]) for k in sd if k.startswith('transformer_encoder.scales.')})
                self.pn = len(sk) == 2*self.nl + 1
                us = 'transformer_encoder.scales.0.scale' in sd
                self.atts = _dnn.ModuleList([_DMHA(dm, nh, hab, dg) for _ in range(self.nl)])
                self.ffs = _dnn.ModuleList([_DFF(dm, fd, hfb) for _ in range(self.nl)])
                self.scales = _dnn.ModuleList([_DSc() if us else _dnn.LayerNorm(dm) for _ in range(len(sk))])
                self.use_g = dg > 0
                self.load_state_dict({k.replace('transformer_encoder.', ''): v for k, v in sd.items() if k != 'fourier_enc.Fourier frequencies'}, strict=False)
            @_dth.no_grad()
            def forward(self, spec):
                pm = spec[:, :, 0] == 0
                ns = spec / _dth.tensor([1000.0, 1.0], device=spec.device, dtype=spec.dtype)
                pe = self.ff_peak(ns); ff = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
                x = _dth.cat([pe, ff], dim=-1)
                gd = (ff.unsqueeze(2) - ff.unsqueeze(1)) if self.use_g else None
                for i in range(self.nl):
                    x = x + self.atts[i](self.scales[2*i](x) if self.pn else x, pm, gd)
                    if not self.pn: x = self.scales[2*i](x)
                    x = x + self.ffs[i](self.scales[2*i+1](x) if self.pn else x)
                    if not self.pn: x = self.scales[2*i+1](x)
                return (self.scales[-1](x) if self.pn else x)[:, 0, :]

        _dbb = _DBackbone(_dsd).to(_dev).eval()

        # Load either DreaMS v6 DualEncoder (CLIP 512d + CSI bit prior) or DreaMS v5 FP Head (CSI Present+Absent!)
        _use_v6 = bool(_v6_hits)
        _fp_prior = None
        if _use_v6:
            _ck = _dth.load(_v6_hits[0], map_location='cpu', weights_only=False)
            class _DDual(_dnn.Module):
                def __init__(self, in_d, mol_d, hid_d, emb_d):
                    super().__init__()
                    self.spec_in = _dnn.Sequential(_dnn.Linear(in_d, hid_d), _dnn.LayerNorm(hid_d), _dnn.GELU(), _dnn.Dropout(0.15))
                    self.spec_res = _dnn.Sequential(_dnn.Linear(hid_d, hid_d), _dnn.LayerNorm(hid_d), _dnn.GELU(), _dnn.Dropout(0.15), _dnn.Linear(hid_d, hid_d), _dnn.LayerNorm(hid_d))
                    self.fp_head = _dnn.Linear(hid_d, 2048)
                    self.spec_clip = _dnn.Linear(hid_d, emb_d)
                    self.mol_enc = _dnn.Sequential(_dnn.Linear(mol_d, 1024), _dnn.LayerNorm(1024), _dnn.GELU(), _dnn.Dropout(0.15), _dnn.Linear(1024, 512), _dnn.LayerNorm(512), _dnn.GELU(), _dnn.Linear(512, emb_d))
                    self.logit_scale = _dnn.Parameter(_dth.tensor(_dm.log(1.0 / 0.07)))
                def encode_spec(self, x):
                    h = self.spec_in(x); h = h + self.spec_res(h)
                    return self.fp_head(h), _dF.normalize(self.spec_clip(h), dim=-1)
                def encode_mol(self, m):
                    return _dF.normalize(self.mol_enc(m), dim=-1)
            _dhead = _DDual(_ck['in_dim'], _ck['mol_dim'], _ck['hidden_dim'], _ck['embed_dim']).to(_dev).eval()
            _dhead.load_state_dict(_ck['state_dict'], strict=True)
            _fp_prior = _dnp.clip(_dnp.asarray(_ck['fp_bit_prior'], dtype=_dnp.float64), 1e-4, 1.0 - 1e-4)
            _dver = 'v6-CLIP+CSI'
        else:
            _ck = _dth.load(_v5_hits[0], map_location='cpu', weights_only=False)
            class _DFPH(_dnn.Module):
                def __init__(self, in_d, hid_d, out_d):
                    super().__init__()
                    self.in_proj = _dnn.Sequential(_dnn.Linear(in_d, hid_d), _dnn.LayerNorm(hid_d), _dnn.GELU(), _dnn.Dropout(0.2))
                    self.res_block = _dnn.Sequential(_dnn.Linear(hid_d, hid_d), _dnn.LayerNorm(hid_d), _dnn.GELU(), _dnn.Dropout(0.2), _dnn.Linear(hid_d, hid_d), _dnn.LayerNorm(hid_d))
                    self.out_proj = _dnn.Linear(hid_d, out_d)
                def forward(self, x):
                    h = self.in_proj(x); return self.out_proj(h + self.res_block(h))
            _dhead = _DFPH(_ck['in_dim'], _ck['hidden_dim'], _ck['out_dim']).to(_dev).eval()
            _dhead.load_state_dict(_ck['head_state_dict'], strict=True)
            _dver = 'v5-CSI'

        # Quality-weighted multi-spectrum pooling using base_peak_intensity (timsTOF SNR)
        _tcols = ['molecule_id', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
        _tdf_all = _dpd.read_parquet(_test_hits[0])
        _has_bpi = 'base_peak_intensity' in _tdf_all.columns
        _spec_arrs, _spec_mids, _spec_ws = [], [], []
        for _r in _tdf_all.itertuples(index=False):
            _arr = _dnp.zeros((65, 2), dtype=_dnp.float32)
            _arr[0, 0] = min(float(_r.precursor_mz), 1000.0); _arr[0, 1] = 1.1
            _m = _dnp.asarray(_r.ms2_mzs, dtype=_dnp.float32)
            _it = _dnp.asarray(_r.ms2_normalized_intensities, dtype=_dnp.float32)
            _ok = (_m > 0) & (_m <= 1000.0) & (_it > 0)
            _m, _it = _m[_ok], _it[_ok]
            if len(_m) > 64:
                _ti = _dnp.argpartition(-_it, 64)[:64]; _m, _it = _m[_ti], _it[_ti]
            if len(_m) > 0:
                _ord = _dnp.argsort(_m); _m, _it = _m[_ord], _it[_ord]
                _mx = _it.max()
                if _mx > 0: _it = _it / _mx
                _arr[1:1+len(_m), 0] = _m; _arr[1:1+len(_m), 1] = _it
            _w = 1.0
            if _has_bpi:
                try:
                    _bv = float(getattr(_r, 'base_peak_intensity', 0.0) or 0.0)
                    if _dnp.isfinite(_bv) and _bv > 0:
                        _w = float(_dnp.clip(_dnp.log1p(_bv) / 10.0, 0.5, 1.5))
                except Exception:
                    _w = 1.0
            _spec_arrs.append(_arr); _spec_mids.append(str(_r.molecule_id)); _spec_ws.append(_w)

        _emb_sum = {}
        with _dth.no_grad():
            for _s in range(0, len(_spec_arrs), 256):
                _t = _dth.from_numpy(_dnp.stack(_spec_arrs[_s:_s+256])).to(_dev)
                _e = _dF.normalize(_dbb(_t).float(), dim=-1).cpu().numpy()
                for _mid, _ev, _wv in zip(_spec_mids[_s:_s+256], _e, _spec_ws[_s:_s+256]):
                    if _mid not in _emb_sum:
                        _emb_sum[_mid] = _ev * _wv
                    else:
                        _emb_sum[_mid] = _emb_sum[_mid] + _ev * _wv

        _mids_u = sorted(_emb_sum.keys())
        _X_u = _dnp.stack([_emb_sum[m] / max(float(_dnp.linalg.norm(_emb_sum[m])), 1e-8) for m in _mids_u]).astype(_dnp.float32)
        _prob_by_mid, _clip_by_mid = {}, {}
        with _dth.no_grad():
            _tx = _dth.from_numpy(_X_u).to(_dev)
            if _use_v6:
                _fl, _zs = _dhead.encode_spec(_tx)
                _pr = _dth.sigmoid(_fl).clamp(1e-4, 1.0 - 1e-4).cpu().numpy().astype(_dnp.float64)
                _zsn = _zs.cpu().numpy().astype(_dnp.float32)
                for _m, _p, _z in zip(_mids_u, _pr, _zsn):
                    _prob_by_mid[_m] = _p; _clip_by_mid[_m] = _z
            else:
                _pr = _dth.sigmoid(_dhead(_tx)).clamp(1e-4, 1.0 - 1e-4).cpu().numpy().astype(_dnp.float64)
                for _m, _p in zip(_mids_u, _pr):
                    _prob_by_mid[_m] = _p

        _lib_max = {}
        _ev_p = (_DP(ROOT) / 'frozen_candidate_evidence.parquet') if 'ROOT' in globals() else _DP('/kaggle/working/frozen_candidate_evidence.parquet')
        if _ev_p.exists():
            _lib_max = _dpd.read_parquet(_ev_p, columns=['molecule_id', 'library_max']).groupby('molecule_id')['library_max'].max().to_dict()

        _sdf = _dpd.read_csv(_sub_p, dtype=str, keep_default_na=False)
        _col = 'smiles' if 'smiles' in _sdf.columns else 'predicted_smiles'
        _new_col, _n_mod, _n_r1 = [], 0, 0
        _g_prom = globals().get('GNPS_MPLEX_PROMOTED', set())

        for _mid, _raw in zip(_sdf['molecule_id'].astype(str), _sdf[_col].astype(str)):
            _sep = ';' if ';' in _raw else ' '
            _cands = [s for s in _raw.split(_sep) if s]
            _qp = _prob_by_mid.get(_mid)
            if _qp is None or len(_cands) < 3 or float(_lib_max.get(_mid, 0.0)) >= 0.90 or _mid in _g_prom:
                _new_col.append(_raw); continue
            _top25 = _cands[:25]

            # Build candidate Morgan-2048 (+ MACCS-167 if v6) matrix
            _fps = _dnp.zeros((len(_top25), 2048), dtype=_dnp.float64)
            _mvecs = _dnp.zeros((len(_top25), 2215), dtype=_dnp.float32) if _use_v6 else None
            for _ci, _s in enumerate(_top25):
                _mol = _DChem.MolFromSmiles(_s)
                if _mol is None:
                    continue
                _bv = _DAllChem.GetMorganFingerprintAsBitVect(_mol, 2, nBits=2048)
                for _b in _bv.GetOnBits():
                    _fps[_ci, _b] = 1.0
                    if _use_v6:
                        _mvecs[_ci, _b] = 1.0
                if _use_v6:
                    _mc = _DMACCS.GenMACCSKeys(_mol)
                    for _b in _mc.GetOnBits():
                        if _b < 167:
                            _mvecs[_ci, 2048 + _b] = 1.0

            # CSI:FingerID Bayesian Present + Absent Log-Likelihood / Log-Odds!
            if _fp_prior is not None:
                _lp1 = _dnp.log(_qp / _fp_prior)
                _lp0 = _dnp.log((1.0 - _qp) / (1.0 - _fp_prior))
            else:
                _lp1 = _dnp.log(_qp)
                _lp0 = _dnp.log(1.0 - _qp)
            _csi = _fps @ _lp1 + (1.0 - _fps) @ _lp0
            _std_c = float(_csi.std())
            if _std_c < 1e-6:
                _new_col.append(_raw); continue
            _dz = (_csi - float(_csi.mean())) / _std_c

            # Fuse CLIP 512d similarity when DreaMS v6 DualEncoder is active
            if _use_v6 and _mid in _clip_by_mid:
                with _dth.no_grad():
                    _zm = _dhead.encode_mol(_dth.from_numpy(_mvecs).to(_dev)).cpu().numpy()
                _csim = (_zm @ _clip_by_mid[_mid]).astype(_dnp.float64)
                _std_s = float(_csim.std())
                if _std_s > 1e-6:
                    _dz = 0.65 * _dz + 0.35 * ((_csim - float(_csim.mean())) / _std_s)

            # Guarded rerank: R2-25 blend (0.055*z); R1 only swaps if R2/R3 challenger leads by >= 1.25 std on Class-2
            _best_r1 = 0
            if float(_lib_max.get(_mid, 0.0)) < 0.85:
                for _j in range(1, min(3, len(_top25))):
                    if float(_dz[_j]) - float(_dz[0]) >= 1.25 and float(_dz[_j]) > float(_dz[_best_r1]):
                        _best_r1 = _j
            _tail_idxs = [i for i in range(len(_top25)) if i != _best_r1]
            _tail_sc = [(1.0 / (4.0 + i + 1) + 0.055 * float(_dz[i]), i, _top25[i]) for i in _tail_idxs]
            _tail_sc.sort(key=lambda x: (-x[0], x[1]))
            _re = [_top25[_best_r1]] + [x[2] for x in _tail_sc]
            if _re != _top25:
                _n_mod += 1
                if _re[0] != _top25[0]: _n_r1 += 1
            _new_col.append(_sep.join(_re + _cands[25:]))

        _sdf[_col] = _new_col
        _tmp_dr = _sub_p.with_name('submission.dreams_csi.tmp.csv')
        _sdf.to_csv(_tmp_dr, index=False)
        assert _dpd.read_csv(_tmp_dr, dtype=str, keep_default_na=False).equals(_sdf), 'DreaMS CSI CSV roundtrip failed'
        _dos.replace(_tmp_dr, _sub_p)
        print(f'[DreaMS 201M {_dver}] Bayesian CSI rerank complete in {_dt.time()-_t0_dr:.1f}s: modified={_n_mod}/{len(_sdf)}, R1_swaps={_n_r1}', flush=True)
    else:
        print('[DreaMS 201M] assets not found, keeping base submission.', flush=True)
except Exception as _dre:
    import traceback as _dtb; _dtb.print_exc()
    print(f'[DreaMS 201M] non-fatal fallback: {_dre}', flush=True)
"""

# ---------------------------------------------------------------------------
# Cell 40: Family 2 — Cyril E112 (335MB 4096-bit Decoy) + 1.07M Recall Rescue (COCONUT + B4+ ChEBI/LMSD/PubChemLite)
# ---------------------------------------------------------------------------
E112_B4PLUS_CELL = r"""# ===== Family 2: Cyril E112 (335MB 4096-bit Decoy) + 1.07M Recall Rescue (COCONUT 471k + B4+ ChEBI/LMSD/PubChemLite 596k) =====
import os as _e_os, pickle as _e_pkl, sys as _e_sys, time as _e_time
from pathlib import Path as _EP
import numpy as _enp, pandas as _epd, torch as _eth
from rdkit import Chem as _EChem, RDLogger as _ERDL
from rdkit.Chem.MolStandardize import rdMolStandardize as _EMStd
_ERDL.DisableLog('rdApp.*')

_t0_e112 = _e_time.time()
try:
    _e_sub_p = (_EP(ROOT) / 'submission.csv') if 'ROOT' in globals() else _EP('/kaggle/working/submission.csv')
    _e_mod_hits = sorted(_EP('/kaggle/input').rglob('ar_selection.json'))
    _e_src_hits = sorted(_EP('/kaggle/input').rglob('featurize.py'))
    _e_test_hits = sorted([p for p in _EP('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)], key=lambda p: len(str(p)))

    if _e_sub_p.exists() and _e_mod_hits and _e_src_hits and _e_test_hits:
        _e_model_dir = _e_mod_hits[0].parent
        _e_src_root = None
        for _hit in _e_src_hits:
            if _hit.parent.name == 'features' and _hit.parent.parent.name == 'src':
                _e_src_root = _hit.parent.parent.parent
                break
        if _e_src_root is None:
            raise FileNotFoundError('casmi_src/src/features/featurize.py not found')
        if str(_e_src_root) not in _e_sys.path:
            _e_sys.path.insert(0, str(_e_src_root))

        import importlib.util as _eilu
        _ks_spec = _eilu.spec_from_file_location('_e112_ks', str(_e_model_dir / 'kaggle_scorer.py'))
        _ks_mod = _eilu.module_from_spec(_ks_spec)
        _ks_spec.loader.exec_module(_ks_mod)
        _ks_mod.install(_e_model_dir, _EP('/kaggle/working/ar_code'))

        from autoresearch.evaluate import load_module as _e_load_mod
        from src.data.spectra import neutral_mass as _e_neutral_mass
        from src.models.library_search import prepare_queries as _e_prepare_queries

        _e_dev = 'cuda' if _eth.cuda.is_available() else 'cpu'
        _e_scorer = _e_load_mod(_e_model_dir / 'experiment_fp.py').build_scorer(_e_model_dir, device=_e_dev)
        print(f'[E112+B4+] Loaded 335MB fp-e114-decoys on {_e_dev} in {_e_time.time()-_t0_e112:.1f}s', flush=True)

        # Build unified mass-sorted Class-2 recall banks: COCONUT (471k) + B4+ Bio (ChEBI/LMSD 151k) + B4+ PubChemLite (445k)
        _banks = []
        _e_db = _epd.read_parquet(_e_model_dir / 'structures.parquet')
        _banks.append(('COCONUT', _e_db['mass'].to_numpy(dtype=_enp.float64), _e_db['smiles'].astype(str).to_numpy(), _e_db['inchikey14'].astype(str).to_numpy()))

        _b4_hits = sorted(_EP('/kaggle/input').rglob('B4PLUS_MANIFEST.json'))
        if _b4_hits:
            _b4_dir = _b4_hits[0].parent
            for _bname, _mp, _fp in [('Bio-ChEBI/LMSD', 'bio_mass.npy', 'bio_meta.pkl'), ('PubChemLite', 'pubchemlite_mass.npy', 'pubchemlite_meta.pkl')]:
                _mpath, _ppath = _b4_dir / _mp, _b4_dir / _fp
                if _mpath.exists() and _ppath.exists():
                    _bm = _enp.load(_mpath).astype(_enp.float64)
                    with open(_ppath, 'rb') as _fh:
                        _bmeta = _e_pkl.load(_fh)
                    _bs = _enp.asarray(_bmeta['smiles'], dtype=object)
                    _bk = _enp.asarray(_bmeta['keys'], dtype=object)
                    _ord = _enp.argsort(_bm, kind='mergesort')
                    _banks.append((_bname, _bm[_ord], _bs[_ord], _bk[_ord]))
        print('[E112+B4+] Recall banks loaded:', [(n, len(m)) for n, m, _, _ in _banks], flush=True)

        _e_queries = _e_prepare_queries(_epd.read_parquet(_e_test_hits[0]))
        _e_lib_max = {}
        _e_ev_p = (_EP(ROOT) / 'frozen_candidate_evidence.parquet') if 'ROOT' in globals() else _EP('/kaggle/working/frozen_candidate_evidence.parquet')
        if _e_ev_p.exists():
            _e_lib_max = _epd.read_parquet(_e_ev_p, columns=['molecule_id', 'library_max']).groupby('molecule_id')['library_max'].max().to_dict()

        _e_taut = _EMStd.TautomerEnumerator()
        _e_ik_cache = {}
        def _e_tkey(_smi):
            _k = _e_ik_cache.get(_smi)
            if _k is not None: return _k
            _m = _EChem.MolFromSmiles(str(_smi))
            if _m is None:
                _e_ik_cache[_smi] = ''; return ''
            try:
                _EChem.RemoveStereochemistry(_m)
                _m = _e_taut.Canonicalize(_m)
                _k = _EChem.MolToInchiKey(_m)[:14]
            except Exception:
                _k = _EChem.MolToInchiKey(_m)[:14]
            _e_ik_cache[_smi] = _k
            return _k

        _e_sdf = _epd.read_csv(_e_sub_p, dtype=str, keep_default_na=False)
        _e_col = 'smiles' if 'smiles' in _e_sdf.columns else 'predicted_smiles'
        _g_prom = globals().get('GNPS_MPLEX_PROMOTED', set())
        _e_new_col, _e_mod_cnt, _e_r1_cnt, _e_resc_cnt = [], 0, 0, 0

        for _mid, _raw in zip(_e_sdf['molecule_id'].astype(str), _e_sdf[_e_col].astype(str)):
            _sep = ';' if ';' in _raw else ' '
            _cands = [s for s in _raw.split(_sep) if s]
            _specs = _e_queries.get(_mid)
            _lmax = float(_e_lib_max.get(_mid, 0.0))
            if not _specs or len(_cands) < 2 or _lmax >= 0.90 or _mid in _g_prom:
                _e_new_col.append(_raw); continue

            _top25 = _cands[:25]
            _seen_iks = {_e_tkey(s) for s in _top25} - {''}

            # Query COCONUT + B4+ Bio + PubChemLite within +/-15 ppm
            _extra_smis = []
            if _lmax < 0.85:
                _qms = [_e_neutral_mass(sp['precursor_mz'], sp['adduct']) for sp in _specs]
                _qms = [m for m in _qms if _enp.isfinite(m) and m > 0]
                if _qms:
                    _qm = float(_enp.median(_qms))
                    _tol = _qm * 15.0 * 1e-6
                    _pool = []
                    for _bname, _bm, _bs, _bk in _banks:
                        _lo = int(_enp.searchsorted(_bm, _qm - _tol, side='left'))
                        _hi = int(_enp.searchsorted(_bm, _qm + _tol, side='right'))
                        if _hi > _lo:
                            _idxs = _enp.arange(_lo, _hi)
                            if len(_idxs) > 200:
                                _ord = _enp.argsort(_enp.abs(_bm[_idxs] - _qm))[:200]
                                _idxs = _idxs[_ord]
                            for _ix in _idxs:
                                _pool.append((abs(float(_bm[_ix]) - _qm), str(_bk[_ix]), str(_bs[_ix])))
                    _pool.sort(key=lambda x: x[0])
                    for _, _cik, _csmi in _pool:
                        if _cik and _cik not in _seen_iks:
                            _seen_iks.add(_cik)
                            _extra_smis.append(_csmi)
                            if len(_extra_smis) >= 420:
                                break

            _all_smis = _top25 + _extra_smis
            _scores = _enp.asarray(_e_scorer.score(_specs, _epd.DataFrame({'smiles': _all_smis})), dtype=_enp.float64)
            if len(_scores) != len(_all_smis) or not _enp.isfinite(_scores).any():
                _e_new_col.append(_raw); continue
            _scores = _enp.nan_to_num(_scores, nan=-5.0, posinf=5.0, neginf=-5.0)

            _nt = len(_top25)
            _ts = _scores[:_nt]
            _std_t = float(_ts.std())
            _tz = (_ts - float(_ts.mean())) / _std_t if _std_t > 1e-6 else _enp.zeros(_nt, dtype=_enp.float64)

            _rescued = []
            if _extra_smis and _lmax < 0.85:
                _es = _scores[_nt:]
                _max_t = float(_ts.max())
                for _ci in _enp.argsort(-_es)[:2]:
                    if float(_es[_ci]) >= _max_t + 0.50 and float(_es[_ci]) >= 1.60:
                        _rescued.append((_extra_smis[int(_ci)], float(_es[_ci])))

            _best_r1 = 0
            if _lmax < 0.85:
                for _j in range(1, min(4, _nt)):
                    if float(_tz[_j]) - float(_tz[0]) >= 1.15 and float(_tz[_j]) > float(_tz[_best_r1]):
                        _best_r1 = _j

            _tail = [(1.0 / (4.0 + _i + 1) + 0.065 * float(_tz[_i]), _i, _top25[_i]) for _i in range(_nt) if _i != _best_r1]
            for _rk, (_csmi, _cs) in enumerate(_rescued):
                _tail.append((1.0 / (4.0 + 10 + _rk) + 0.065 * min(3.0, _cs), 100 + _rk, _csmi))
                _e_resc_cnt += 1
            _tail.sort(key=lambda x: (-x[0], x[1]))

            _final_25, _f_seen = [], set()
            for _s in ([_top25[_best_r1]] + [x[2] for x in _tail]):
                _tk = _e_tkey(_s) or _s
                if _tk in _f_seen: continue
                _f_seen.add(_tk)
                _final_25.append(_s)
                if len(_final_25) >= 25: break

            if _final_25 != _top25:
                _e_mod_cnt += 1
                if _final_25[0] != _top25[0]: _e_r1_cnt += 1
            _e_new_col.append(_sep.join(_final_25))

        _e_sdf[_e_col] = _e_new_col
        _e_tmp = _e_sub_p.with_name('submission.e112_b4p.tmp.csv')
        _e_sdf.to_csv(_e_tmp, index=False)
        assert _epd.read_csv(_e_tmp, dtype=str, keep_default_na=False).equals(_e_sdf), 'E112+B4+ CSV roundtrip failed'
        _e_os.replace(_e_tmp, _e_sub_p)
        print(f'[E112+B4+] complete in {_e_time.time()-_t0_e112:.1f}s: modified={_e_mod_cnt}/{len(_e_sdf)}, R1_swaps={_e_r1_cnt}, rescued_from_1.07M={_e_resc_cnt}', flush=True)
    else:
        print(f'[E112+B4+] assets missing, keeping previous submission.', flush=True)
except Exception as _e112_err:
    import traceback as _etb; _etb.print_exc()
    print(f'[E112+B4+] non-fatal fallback: {_e112_err}', flush=True)
"""

# ---------------------------------------------------------------------------
# Cell 41: Family 4 — WSP 84-Hour QuadScaleResidualConv1D Dual-Encoder (R2-25 diversity boost, R1 locked)
# ---------------------------------------------------------------------------
WSP_CONV1D_CELL = r"""# ===== Family 4: WSP 84h QuadScaleResidualConv1D Dual-Encoder (R2-25 Orthogonal Conv1D Boost, R1 Locked) =====
import os as _w_os, time as _w_time
from pathlib import Path as _WP
import numpy as _wnp, pandas as _wpd, torch as _wth, torch.nn as _wnn, torch.nn.functional as _wF
from rdkit import Chem as _WChem, RDLogger as _WRDL
from rdkit.Chem import AllChem as _WAllChem
_WRDL.DisableLog('rdApp.*')

_t0_wsp = _w_time.time()
try:
    _w_sub_p = (_WP(ROOT) / 'submission.csv') if 'ROOT' in globals() else _WP('/kaggle/working/submission.csv')
    _w_ckpt_hits = sorted(_WP('/kaggle/input').rglob('casmi26_cycle7_model.pt'))
    _w_test_hits = sorted([p for p in _WP('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)], key=lambda p: len(str(p)))

    if _w_sub_p.exists() and _w_ckpt_hits and _w_test_hits:
        _wdev = _wth.device('cuda' if _wth.cuda.is_available() else 'cpu')
        class _WBot(_wnn.Module):
            def __init__(self, d=256, h=512):
                super().__init__()
                self.fc1 = _wnn.Linear(d, h); self.ln = _wnn.LayerNorm(h); self.fc2 = _wnn.Linear(h, d)
            def forward(self, x):
                return x + self.fc2(_wF.gelu(self.ln(self.fc1(x))))
        class _WSpecEnc(_wnn.Module):
            def __init__(self):
                super().__init__()
                self.conv_k3 = _wnn.Conv1d(1, 16, 3, padding=1)
                self.conv_k7 = _wnn.Conv1d(1, 16, 7, padding=3)
                self.conv_k15 = _wnn.Conv1d(1, 16, 15, padding=7)
                self.conv_k31 = _wnn.Conv1d(1, 16, 31, padding=15)
                self.bn_branches = _wnn.BatchNorm1d(64)
                self.conv_fuse = _wnn.Conv1d(64, 64, 5, padding=2)
                self.bn_fuse = _wnn.BatchNorm1d(64)
                self.pool = _wnn.AdaptiveAvgPool1d(64)
                self.fc1 = _wnn.Linear(4096, 512); self.ln1 = _wnn.LayerNorm(512)
                self.fc2 = _wnn.Linear(512, 256); self.bottleneck = _WBot(256, 512)
                self.fp_head = _wnn.Linear(256, 2048)
            def forward(self, x):
                b = _wth.cat([self.conv_k3(x), self.conv_k7(x), self.conv_k15(x), self.conv_k31(x)], dim=1)
                b = _wF.gelu(self.bn_branches(b))
                b = _wF.gelu(self.bn_fuse(self.conv_fuse(b)))
                h = self.pool(b).flatten(1)
                h = _wF.gelu(self.ln1(self.fc1(h)))
                e = self.bottleneck(self.fc2(h))
                return _wF.normalize(e, dim=-1), self.fp_head(e)
        class _WMolEnc(_wnn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = _wnn.Linear(2048, 1024); self.bn1 = _wnn.BatchNorm1d(1024)
                self.fc2 = _wnn.Linear(1024, 512); self.ln1 = _wnn.LayerNorm(512)
                self.fc3 = _wnn.Linear(512, 256); self.bottleneck = _WBot(256, 512)
            def forward(self, x):
                h = _wF.gelu(self.bn1(self.fc1(x)))
                h = _wF.gelu(self.ln1(self.fc2(h)))
                return _wF.normalize(self.bottleneck(self.fc3(h)), dim=-1)
        class _WModel(_wnn.Module):
            def __init__(self):
                super().__init__()
                self.spectrum_encoder = _WSpecEnc()
                self.molecule_encoder = _WMolEnc()
                self.logit_scale = _wnn.Parameter(_wth.tensor(1.0))

        _wck = _wth.load(_w_ckpt_hits[0], map_location='cpu', weights_only=False)
        _wsd = _wck.get('model_state_dict', _wck.get('state_dict', _wck)) if isinstance(_wck, dict) else _wck
        _wm = _WModel().to(_wdev).eval()
        _miss, _unexp = _wm.load_state_dict(_wsd, strict=False)
        print(f'[WSP-Conv1D] Loaded 84h cycle7 checkpoint (missing={len(_miss)}, unexpected={len(_unexp)})', flush=True)

        if len(_miss) == 0:
            _wtdf = _wpd.read_parquet(_w_test_hits[0])
            _w_has_bpi = 'base_peak_intensity' in _wtdf.columns
            _wbins, _wmids, _wws = [], [], []
            for _r in _wtdf.itertuples(index=False):
                _v = _wnp.zeros(2000, dtype=_wnp.float32)
                _mz = _wnp.asarray(_r.ms2_mzs, dtype=_wnp.float32)
                _it = _wnp.asarray(_r.ms2_normalized_intensities, dtype=_wnp.float32)
                _ok = (_mz > 0) & (_mz < 1000.0) & (_it > 0)
                if _ok.any():
                    _idx = _wnp.clip((_mz[_ok] * 2.0).astype(_wnp.int32), 0, 1999)
                    _wnp.maximum.at(_v, _idx, _wnp.sqrt(_it[_ok]))
                _wv = 1.0
                if _w_has_bpi:
                    try:
                        _bv = float(getattr(_r, 'base_peak_intensity', 0.0) or 0.0)
                        if _wnp.isfinite(_bv) and _bv > 0:
                            _wv = float(_wnp.clip(_wnp.log1p(_bv) / 10.0, 0.5, 1.5))
                    except Exception:
                        _wv = 1.0
                _wbins.append(_v); _wmids.append(str(_r.molecule_id)); _wws.append(_wv)

            _wemb_sum = {}
            with _wth.no_grad():
                for _s in range(0, len(_wbins), 256):
                    _t = _wth.from_numpy(_wnp.stack(_wbins[_s:_s+256]))[:, None, :].to(_wdev)
                    _e, _ = _wm.spectrum_encoder(_t)
                    _en = _e.cpu().numpy()
                    for _mid, _ev, _wv in zip(_wmids[_s:_s+256], _en, _wws[_s:_s+256]):
                        _wemb_sum[_mid] = _ev * _wv if _mid not in _wemb_sum else (_wemb_sum[_mid] + _ev * _wv)
            _wemb_by_mid = {m: v / max(float(_wnp.linalg.norm(v)), 1e-8) for m, v in _wemb_sum.items()}

            _w_lib_max = {}
            _w_ev_p = (_WP(ROOT) / 'frozen_candidate_evidence.parquet') if 'ROOT' in globals() else _WP('/kaggle/working/frozen_candidate_evidence.parquet')
            if _w_ev_p.exists():
                _w_lib_max = _wpd.read_parquet(_w_ev_p, columns=['molecule_id', 'library_max']).groupby('molecule_id')['library_max'].max().to_dict()

            _wsdf = _wpd.read_csv(_w_sub_p, dtype=str, keep_default_na=False)
            _wcol = 'smiles' if 'smiles' in _wsdf.columns else 'predicted_smiles'
            _g_prom = globals().get('GNPS_MPLEX_PROMOTED', set())
            _wnew, _wmod = [], 0
            for _mid, _raw in zip(_wsdf['molecule_id'].astype(str), _wsdf[_wcol].astype(str)):
                _sep = ';' if ';' in _raw else ' '
                _cands = [s for s in _raw.split(_sep) if s]
                _qe = _wemb_by_mid.get(_mid)
                if _qe is None or len(_cands) < 3 or float(_w_lib_max.get(_mid, 0.0)) >= 0.90 or _mid in _g_prom:
                    _wnew.append(_raw); continue
                _top25 = _cands[:25]
                _fps = _wnp.zeros((len(_top25), 2048), dtype=_wnp.float32)
                for _ci, _s in enumerate(_top25):
                    _mol = _WChem.MolFromSmiles(_s)
                    if _mol is not None:
                        _bv = _WAllChem.GetMorganFingerprintAsBitVect(_mol, 2, nBits=2048)
                        for _b in _bv.GetOnBits(): _fps[_ci, _b] = 1.0
                with _wth.no_grad():
                    _me = _wm.molecule_encoder(_wth.from_numpy(_fps).to(_wdev)).cpu().numpy()
                _ws = (_me @ _qe).astype(_wnp.float64)
                _std = float(_ws.std())
                if _std < 1e-6 or not _wnp.isfinite(_ws).all():
                    _wnew.append(_raw); continue
                _wz = (_ws - float(_ws.mean())) / _std
                # Conservative Ranks 2-25 orthogonal Conv1D diversity boost (Rank 1 strictly locked!)
                _tail = [(1.0 / (4.0 + i + 1) + 0.03 * float(_wz[i]), i, _top25[i]) for i in range(1, len(_top25))]
                _tail.sort(key=lambda x: (-x[0], x[1]))
                _re = [_top25[0]] + [x[2] for x in _tail]
                if _re != _top25:
                    _wmod += 1
                _wnew.append(_sep.join(_re + _cands[25:]))

            _wsdf[_wcol] = _wnew
            _wtmp = _w_sub_p.with_name('submission.wsp4f.tmp.csv')
            _wsdf.to_csv(_wtmp, index=False)
            assert _wpd.read_csv(_wtmp, dtype=str, keep_default_na=False).equals(_wsdf), 'WSP CSV roundtrip failed'
            _w_os.replace(_wtmp, _w_sub_p)
            print(f'[WSP-Conv1D] R2-25 diversity boost complete in {_w_time.time()-_t0_wsp:.1f}s: modified={_wmod}/{len(_wsdf)} (R1 locked)', flush=True)
    else:
        print('[WSP-Conv1D] checkpoint not attached, skipped.', flush=True)
except Exception as _we:
    print(f'[WSP-Conv1D] non-fatal fallback: {_we}', flush=True)
"""


def _make_code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads((TITAN_DIR / "casmi_titan_v66ag_dreams_icegl.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((TITAN_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))

    # Remove old cosine DreaMS cell (last cell of TITAN) and replace with our 4 new upgraded stages
    assert "dreams_fp_head.pt" in "".join(nb["cells"][-1]["source"])
    base_cells = nb["cells"][:-1]

    base_cells[0]["source"] = [
        "# CASMI26 APEX 4-FAMILY + BAYESIAN CSI:FINGERID + GNPS MULTIPLEX (190k) + B4+ (1.07M RECALL)\n",
        "\n",
        "100% legal offline GPU pipeline combining 4 independent model families + expanded Class-1 & Class-2 recall:\n",
        "1. Family 1 (TITAN 0.517+): V66AG + Analog + `vtpid` + NLC + Quad-Neural VT (`+ours_v120`) + Formula-Consensus + Working Py3.13 ICEBERG+GLACIER H1N1\n",
        "2. Class-1 Recall: `GNPS Multiplex Clean` (+190,603 CC0-1.0 reference spectra)\n",
        "3. Family 3 (DreaMS 201M): Quality-weighted (`base_peak_intensity`) + Bayesian CSI:FingerID Present+Absent (+ CLIP 512d v6 auto)\n",
        "4. Family 2 (Cyril E112, CC0-1.0): 335 MB 4096-bit Decoy-Finetuned + 1.07M Class-2 Recall Rescue (`COCONUT 471k + ChEBI/LMSD 151k + PubChemLite 445k`)\n",
        "5. Family 4 (WSP 84h Conv1D, Apache-2.0): QuadScaleResidualConv1D Dual-Encoder (Ranks 2-25 diversity boost, R1 locked)\n",
    ]

    nb["cells"] = base_cells + [
        _make_code_cell(GNPS_MULTIPLEX_CELL),
        _make_code_cell(DREAMS_CSI_CLIP_CELL),
        _make_code_cell(E112_B4PLUS_CELL),
        _make_code_cell(WSP_CONV1D_CELL),
    ]

    # Compile-check EVERY code cell
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            clean = [l for l in "".join(c["source"]).splitlines() if not l.lstrip().startswith(("%", "!"))]
            compile("\n".join(clean), f"<apex4f_cell_{idx}>", "exec")

    out_nb = OUT_DIR / "casmi_apex_4family.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta["id"] = "redaelkrouchni2/casmi26-apex-4family-csi-gnps-b4plus"
    meta["title"] = "CASMI26 Apex 4Family CSI GNPS B4Plus"
    meta["code_file"] = "casmi_apex_4family.ipynb"
    for ds in (
        "mrcyrilgoud/casmi-cyril-e112-model",
        "mrcyrilgoud/casmiteamsrc",
        "xianyu3/casmi26-gnps-multiplex-clean-20261128",
        "nawapbastola/casmi26-b4plus-banks",
    ):
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    # Attach DreaMS v6 CLIP kernel output directly so once v6 finishes it is automatically picked up!
    if "redaelkrouchni2/casmi26-dreams-v6-clip-dual-encoder" not in meta["kernel_sources"]:
        meta["kernel_sources"].append("redaelkrouchni2/casmi26-dreams-v6-clip-dual-encoder")

    out_meta = OUT_DIR / "kernel-metadata.json"
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB) — ALL {len(nb['cells'])} cells compiled cleanly!")


if __name__ == "__main__":
    main()
