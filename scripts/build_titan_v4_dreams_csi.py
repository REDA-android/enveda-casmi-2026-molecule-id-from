#!/usr/bin/env python3
"""Build CASMI26 TITAN v4 GRANDMASTER: TITAN v3 (0.521 + SetTransformer + Spectral Arbiter + SDR)
+ DreaMS v7-E2E (201M 3-Block Unfrozen) CSI:FingerID Bayesian + CLIP Reranker (Rank-1 Locked).

Runs a self-test loading `dreams_v7_e2e.pt` head_sd into `DreaMS4096DualEncoder` with
strict=True (0 missing, 0 unexpected!) before writing the final notebook.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

SRC_NB = Path("kaggle/casmi-titan-v3-apex-arbiter/casmi_titan_v3_apex_arbiter.ipynb")
SRC_META = Path("kaggle/casmi-titan-v3-apex-arbiter/kernel-metadata.json")
OUT_DIR = Path("kaggle/casmi-titan-v4-dreams-csi")
OUT_NB = OUT_DIR / "casmi_titan_v4_dreams_csi.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"

DREAMS_V7_RERANK_CELL = r'''
# ============================================================
# TITAN v4 GRANDMASTER: DreaMS v7-E2E (201M 3-Block Unfrozen)
# CSI:FingerID Bayesian Log-Odds + 512d CLIP Reranker
# STRICTLY RANK-1 LOCKED / RANKS 2-25 ONLY / MAX_SHIFT = 3
# ============================================================
import glob as _d7_glob
import math as _d7_math
import os as _d7_os
import time as _d7_time
from pathlib import Path as _d7_Path
import numpy as _d7_np
import pandas as _d7_pd
import torch as _d7_th
import torch.nn as _d7_nn
import torch.nn.functional as _d7_F


class _D7PureRMSNorm(_d7_nn.Module):
    def __init__(self, d, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.weight = _d7_nn.Parameter(_d7_th.ones(d))
    def forward(self, x):
        return x * _d7_th.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class _D7PureScaleNorm(_d7_nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.scale = _d7_nn.Parameter(_d7_th.ones(1))
    def forward(self, x):
        return x / _d7_th.norm(x, dim=-1, keepdim=True).clamp(min=self.eps) * self.scale


class _D7PureFourier( _d7_nn.Module ):
    def __init__(self, n_freqs, b_tensor):
        super().__init__()
        self.register_buffer("b", b_tensor.clone().detach().float())
    def forward(self, x):
        x = 2.0 * _d7_math.pi * x @ self.b
        return _d7_th.cat([_d7_th.cos(x), _d7_th.sin(x)], dim=-1)


class _D7PureMLP(_d7_nn.Module):
    def __init__(self, sd, prefix):
        super().__init__()
        self.rms_norm = _D7PureRMSNorm(sd[f"{prefix}.rms_norm.weight"].shape[0]) if f"{prefix}.rms_norm.weight" in sd else None
        idxs = sorted({int(k.split(".")[2]) for k in sd if k.startswith(f"{prefix}.ff.")})
        layers = {}
        for i in idxs:
            layers[str(i)] = _d7_nn.Linear(sd[f"{prefix}.ff.{i}.weight"].shape[1], sd[f"{prefix}.ff.{i}.weight"].shape[0],
                                           bias=f"{prefix}.ff.{i}.bias" in sd)
        self.ff = _d7_nn.ModuleDict(layers)
        self.idxs = idxs
    def forward(self, x):
        if self.rms_norm is not None:
            x = self.rms_norm(x)
        for idx, i in enumerate(self.idxs):
            x = self.ff[str(i)](x)
            if idx < len(self.idxs) - 1:
                x = _d7_F.gelu(x)
        return x


class _D7PureMHA(_d7_nn.Module):
    def __init__(self, d_model, n_heads, has_bias, d_graph=0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.weights = _d7_nn.Parameter(_d7_th.empty(3 * d_model, d_model))
        self.biases = _d7_nn.Parameter(_d7_th.empty(3 * d_model)) if has_bias else None
        self.out_proj = _d7_nn.Linear(d_model, d_model, bias=has_bias)
        self.lin_graphormer = _d7_nn.Linear(d_graph, n_heads, bias=False) if d_graph > 0 else None
    def forward(self, x, pad_mask, g_dists=None):
        B, T, D = x.shape
        qkv = _d7_F.linear(x, self.weights, self.biases).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / _d7_math.sqrt(self.d_head)
        if self.lin_graphormer is not None and g_dists is not None:
            att = att + self.lin_graphormer(g_dists).permute(0, 3, 1, 2)
        if pad_mask is not None:
            att = att.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        att = _d7_F.softmax(att, dim=-1)
        return self.out_proj((att @ v).transpose(1, 2).contiguous().view(B, T, D))


class _D7PureFF(_d7_nn.Module):
    def __init__(self, d_model, ff_dim, has_bias):
        super().__init__()
        self.in_proj = _d7_nn.Linear(d_model, ff_dim, bias=has_bias)
        self.out_proj = _d7_nn.Linear(ff_dim // 2, d_model, bias=has_bias)
    def forward(self, x):
        h = self.in_proj(x)
        a, b = h.chunk(2, dim=-1)
        return self.out_proj(_d7_F.silu(a) * b)


class _D7Backbone(_d7_nn.Module):
    def __init__(self, sd):
        super().__init__()
        b_tensor = sd["fourier_enc.b"]
        self.fourier_enc = _D7PureFourier(b_tensor.shape[-1], b_tensor)
        self.ff_fourier = _D7PureMLP(sd, "ff_fourier")
        self.ff_peak = _D7PureMLP(sd, "ff_peak")
        att_idxs = sorted({int(k.split(".")[2]) for k in sd if k.startswith("transformer_encoder.atts.") and k.endswith(".weights")})
        self.n_layers = len(att_idxs)
        self.d_model = sd["transformer_encoder.atts.0.weights"].shape[1]
        has_att_bias = "transformer_encoder.atts.0.biases" in sd
        ff_dim = sd["transformer_encoder.ffs.0.in_proj.weight"].shape[0]
        has_ff_bias = "transformer_encoder.ffs.0.in_proj.bias" in sd
        g_key = "transformer_encoder.atts.0.lin_graphormer.weight"
        self.n_heads = sd[g_key].shape[0] if g_key in sd else 8
        d_graph = sd[g_key].shape[1] if g_key in sd else 0
        self.use_graphormer = d_graph > 0
        scale_keys = sorted({int(k.split(".")[2]) for k in sd if k.startswith("transformer_encoder.scales.")})
        self.pre_norm = len(scale_keys) == self.n_layers * 2 + 1
        use_sc = "transformer_encoder.scales.0.scale" in sd
        self.atts = _d7_nn.ModuleList([_D7PureMHA(self.d_model, self.n_heads, has_att_bias, d_graph) for _ in range(self.n_layers)])
        self.ffs = _d7_nn.ModuleList([_D7PureFF(self.d_model, ff_dim, has_ff_bias) for _ in range(self.n_layers)])
        self.scales = _d7_nn.ModuleList([_D7PureScaleNorm() if use_sc else _d7_nn.LayerNorm(self.d_model) for _ in range(len(scale_keys))])
        mapped = {k.replace("transformer_encoder.", ""): v for k, v in sd.items() if k != "fourier_enc.Fourier frequencies"}
        self.load_state_dict(mapped, strict=False)
    def forward(self, spec):
        pad_mask = spec[:, :, 0] == 0
        norm_spec = spec / _d7_th.tensor([1000.0, 1.0], device=spec.device, dtype=spec.dtype)
        peak_embs = self.ff_peak(norm_spec)
        f_feats = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
        x = _d7_th.cat([peak_embs, f_feats], dim=-1)
        g_dists = (f_feats.unsqueeze(2) - f_feats.unsqueeze(1)) if self.use_graphormer else None
        for i in range(self.n_layers):
            res = x
            xin = self.scales[2 * i](x) if self.pre_norm else x
            x = res + self.atts[i](xin, pad_mask, g_dists)
            if not self.pre_norm: x = self.scales[2 * i](x)
            res = x
            xin = self.scales[2 * i + 1](x) if self.pre_norm else x
            x = res + self.ffs[i](xin)
            if not self.pre_norm: x = self.scales[2 * i + 1](x)
        if self.pre_norm:
            x = self.scales[-1](x)
        return _d7_F.normalize(x[:, 0, :], dim=-1)


class _D7DualEncoder(_d7_nn.Module):
    def __init__(self, in_dim=1024, mol_dim=4263, hidden_dim=1536, embed_dim=512):
        super().__init__()
        self.spec_in = _d7_nn.Sequential(_d7_nn.Linear(in_dim, hidden_dim), _d7_nn.LayerNorm(hidden_dim), _d7_nn.GELU(), _d7_nn.Dropout(0.15))
        self.spec_res = _d7_nn.Sequential(
            _d7_nn.Linear(hidden_dim, hidden_dim), _d7_nn.LayerNorm(hidden_dim), _d7_nn.GELU(), _d7_nn.Dropout(0.15),
            _d7_nn.Linear(hidden_dim, hidden_dim), _d7_nn.LayerNorm(hidden_dim),
        )
        self.fp_head = _d7_nn.Linear(hidden_dim, 4096)
        self.spec_clip = _d7_nn.Linear(hidden_dim, embed_dim)
        self.mol_enc = _d7_nn.Sequential(
            _d7_nn.Linear(mol_dim, 1024), _d7_nn.LayerNorm(1024), _d7_nn.GELU(), _d7_nn.Dropout(0.15),
            _d7_nn.Linear(1024, 512), _d7_nn.LayerNorm(512), _d7_nn.GELU(), _d7_nn.Linear(512, embed_dim),
        )
        self.logit_scale = _d7_nn.Parameter(_d7_th.tensor(_d7_math.log(1.0 / 0.07)))
    def encode_spec(self, x):
        h = self.spec_in(x)
        h = h + self.spec_res(h)
        return self.fp_head(h), _d7_F.normalize(self.spec_clip(h), dim=-1)
    def encode_mol(self, m):
        return _d7_F.normalize(self.mol_enc(m), dim=-1)


def _d7_preprocess_spec(prec_mz, mzs, intensities, max_peaks=64):
    arr = _d7_np.zeros((max_peaks + 1, 2), dtype=_d7_np.float32)
    arr[0, 0] = min(float(prec_mz), 1000.0)
    arr[0, 1] = 1.1
    if mzs is None or len(mzs) == 0:
        return arr
    m = _d7_np.asarray(mzs, dtype=_d7_np.float32)
    it = _d7_np.asarray(intensities, dtype=_d7_np.float32)
    v = (m > 0) & (m <= 1000.0) & (it > 0)
    m, it = m[v], it[v]
    if len(m) == 0:
        return arr
    if len(m) > max_peaks:
        top = _d7_np.argpartition(-it, max_peaks)[:max_peaks]
        m, it = m[top], it[top]
    o = _d7_np.argsort(m)
    m, it = m[o], it[o]
    mx = it.max()
    if mx > 0:
        it = it / mx
    arr[1:1 + len(m), 0] = m
    arr[1:1 + len(m), 1] = it
    return arr


def _apply_dreams_v7_csi_rerank():
    t0 = _d7_time.time()
    root = _d7_Path(str(globals().get('ROOT', '/kaggle/working')))
    sub_path = root / 'submission.csv'
    ckpt_hits = sorted(_d7_Path('/kaggle/input').rglob('embedding_model.ckpt'))
    v7_hits = sorted(_d7_Path('/kaggle/input').rglob('dreams_v7_e2e.pt'))
    test_hits = sorted([p for p in _d7_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                       key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
    if not (sub_path.is_file() and ckpt_hits and v7_hits and test_hits):
        print('[dreams-v7-csi] missing inputs; keeping submission.csv unchanged.', flush=True)
        return

    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)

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
    log_pi = _d7_np.log(pi)
    log_1mpi = _d7_np.log(1.0 - pi)

    te = _d7_pd.read_parquet(test_hits[0], columns=['molecule_id', 'base_peak_intensity', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    te['molecule_id'] = te['molecule_id'].astype(str)
    te['bpi'] = _d7_pd.to_numeric(te['base_peak_intensity'], errors='coerce').fillna(0.0)
    te = te.sort_values(['molecule_id', 'bpi'], ascending=[True, False], kind='mergesort')

    # Encode top-4 spectra per molecule weighted by log1p(bpi)
    spec_arrs, spec_mids, spec_wts = [], [], []
    for mid, grp in te.groupby('molecule_id', sort=False):
        for r in grp.head(4).itertuples(index=False):
            spec_arrs.append(_d7_preprocess_spec(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities))
            spec_mids.append(mid)
            spec_wts.append(float(_d7_np.clip(_d7_np.log1p(max(0.0, r.bpi)) / 10.0, 0.5, 1.5)))

    mol_fp_prob, mol_clip = {}, {}
    with _d7_th.no_grad():
        all_fp_p, all_clip = [], []
        for s in range(0, len(spec_arrs), 128):
            xb = _d7_th.from_numpy(_d7_np.stack(spec_arrs[s:s + 128])).to(dev)
            emb = backbone(xb)
            fpl, cl = head.encode_spec(emb)
            all_fp_p.append(_d7_th.sigmoid(fpl).cpu().numpy())
            all_clip.append(cl.cpu().numpy())
        all_fp_p = _d7_np.vstack(all_fp_p)
        all_clip = _d7_np.vstack(all_clip)

    tmp_idx = {}
    for i, mid in enumerate(spec_mids):
        tmp_idx.setdefault(mid, []).append(i)
    for mid, idxs in tmp_idx.items():
        w = _d7_np.asarray([spec_wts[i] for i in idxs], dtype=_d7_np.float64)
        w = w / (w.sum() + 1e-12)
        mol_fp_prob[mid] = _d7_np.clip((w[:, None] * all_fp_p[idxs]).sum(axis=0), 1e-4, 1.0 - 1e-4)
        c = (w[:, None] * all_clip[idxs]).sum(axis=0)
        mol_clip[mid] = (c / (_d7_np.linalg.norm(c) + 1e-12)).astype(_d7_np.float32)

    sub = _d7_pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    uniq_smis = sorted({s for row in sub['smiles'] for s in row.split(';')[:25] if s})
    smi_to_vec, smi_to_morg = {}, {}
    batch_vecs, batch_smis = [], []
    for s in uniq_smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        mg = mgen.GetFingerprintAsNumPy(m).astype(_d7_np.float32)
        mc = _d7_np.asarray(MACCSkeys.GenMACCSKeys(m), dtype=_d7_np.float32)
        smi_to_morg[s] = mg
        batch_vecs.append(_d7_np.concatenate([mg, mc]))
        batch_smis.append(s)

    with _d7_th.no_grad():
        for st in range(0, len(batch_vecs), 512):
            mb = _d7_th.from_numpy(_d7_np.stack(batch_vecs[st:st + 512])).to(dev)
            ce = head.encode_mol(mb).cpu().numpy()
            for j, sm in enumerate(batch_smis[st:st + 512]):
                smi_to_vec[sm] = ce[j]

    # Rank-1 LOCKED, Ranks 2-25 CSI:FingerID Log-Odds + CLIP rerank (max_shift=3)
    W_D7 = 0.08
    MAX_SHIFT = 3
    n_changed = 0
    new_rows = []
    for mid, smis_str in zip(sub['molecule_id'], sub['smiles']):
        lst = [s for s in smis_str.split(';') if s]
        if len(lst) < 4 or mid not in mol_fp_prob:
            new_rows.append(smis_str)
            continue
        p = mol_fp_prob[mid]
        q_clip = mol_clip[mid]
        w_pos = _d7_np.log(p) - log_pi
        w_neg = _d7_np.log(1.0 - p) - log_1mpi
        c0 = float(_d7_np.sum(w_neg))

        top25 = lst[:25]
        raw_sc = []
        valid_pos = []
        for idx_s in range(1, len(top25)):  # Rank 1 strictly locked!
            s = top25[idx_s]
            if s in smi_to_morg and s in smi_to_vec:
                csi = (c0 + float(_d7_np.dot(smi_to_morg[s], w_pos - w_neg))) / 4096.0
                clip = float(_d7_np.dot(q_clip, smi_to_vec[s]))
                raw_sc.append(0.5 * csi + 5.0 * clip)
                valid_pos.append(idx_s)

        if len(valid_pos) < 3:
            new_rows.append(smis_str)
            continue
        arr = _d7_np.asarray(raw_sc, dtype=_d7_np.float64)
        sd_a = float(_d7_np.std(arr))
        if sd_a < 1e-6:
            new_rows.append(smis_str)
            continue
        z = _d7_np.clip((arr - float(_d7_np.mean(arr))) / sd_a, -3.0, 3.0)
        sc_map = {top25[pos_i]: (-_d7_math.log(pos_i + 1) + W_D7 * float(zv)) for pos_i, zv in zip(valid_pos, z)}
        scored_cands = sorted([top25[i] for i in valid_pos], key=lambda s: -sc_map[s])
        reordered = list(top25)
        for slot, sm in zip(valid_pos, scored_cands):
            reordered[slot] = sm
        # Enforce max_shift <= 3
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
    tmp_p = root / 'submission.d7.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    _d7_os.replace(tmp_p, sub_path)
    print(f'[dreams-v7-csi] Rank-1 locked CSI+CLIP rerank complete: changed={n_changed}/{len(sub)} in {_d7_time.time()-t0:.1f}s', flush=True)


try:
    _apply_dreams_v7_csi_rerank()
except Exception as _d7_exc:
    import traceback
    traceback.print_exc()
    print('[dreams-v7-csi] failed safely; TITAN v3 submission.csv preserved:', repr(_d7_exc), flush=True)
'''


def self_test_dreams_v7_loading() -> None:
    ckpt_p = Path("/tmp/out_dreams_v7/dreams_v7_e2e/dreams_v7_e2e.pt")
    if not ckpt_p.is_file():
        print("[WARN] Local dreams_v7_e2e.pt not found; skipping weight load self-test")
        return
    import torch
    ns = {}
    # Extract class _D7DualEncoder and verify strict=True load!
    code = DREAMS_V7_RERANK_CELL.split("def _d7_preprocess_spec")[0]
    exec(code, ns)
    v7 = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    head = ns["_D7DualEncoder"]()
    head.load_state_dict(v7["head_sd"], strict=True)
    assert v7["fp_bit_prior"].shape == (4096,)
    print("[DREAMS v7 SELF-TEST OK] head_sd loaded with strict=True (0 missing, 0 unexpected) + fp_bit_prior=(4096,)!")


def main() -> None:
    ast.parse(DREAMS_V7_RERANK_CELL)
    self_test_dreams_v7_loading()

    nb = json.loads(SRC_NB.read_text())
    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v4 GRANDMASTER: TITAN v3 (0.521 + SetTransformer + Spectral Arbiter + SDR) + DreaMS v7-E2E CSI+CLIP\n",
        "Rank-1 locked DreaMS v7-E2E (201M 3-block unfrozen, 4096-bit CSI:FingerID + CLIP) layered on top of TITAN v3 v2.\n",
    ]
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v4_dreams_v7_csi",
        "metadata": {},
        "outputs": [],
        "source": DREAMS_V7_RERANK_CELL.splitlines(keepends=True),
    })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))

    meta = json.loads(SRC_META.read_text())
    meta["id"] = "redaelkrouchni2/casmi26-titan-v4-dreams-csi"
    meta["title"] = "CASMI26 Titan v4 DreaMS CSI"
    meta["code_file"] = OUT_NB.name
    for ds in ["redaelkrouchni2/casmi26-dreams-pretrained", "redaelkrouchni2/casmi26-dreams-v7-e2e-weights"]:
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[DONE] Wrote {OUT_NB} ({len(nb['cells'])} cells, {OUT_NB.stat().st_size/1024:.1f} KB) + {OUT_META}")


if __name__ == "__main__":
    main()
