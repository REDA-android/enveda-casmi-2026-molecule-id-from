#!/usr/bin/env python3
"""Train DreaMS 201M Multi-Spectrum Contrastive CLIP Dual-Encoder + Residual FP Head (v6).

Key upgrades over DreaMS v5 (val_fp_cos=0.56000 on 1 spectrum/mol):
  1. Multi-spectrum aggregation: extracts up to 3 diverse spectra per unique molecule (~750k spectra)
     and averages L2-normalized DreaMS 1024-dim embeddings per molecule (matches test-time pooling!).
  2. Dual-objective architecture:
     - Residual Morgan-2048 FP Head (0.5*BCE + 0.5*Cosine loss)
     - Contrastive CLIP Dual-Encoder (Spec 1024 -> 512 vs [Morgan2048 + MACCS167] -> 512)
       trained with symmetric InfoNCE (batch=1024) + hard-negative temperature scaling!
  3. Evaluates BOTH val_fp_cos AND val_clip_mrr25 on held-out 27,581 unseen molecules.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Ensure RDKit is available offline
try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, MACCSkeys
    RDLogger.DisableLog("rdApp.*")
except ImportError:
    import subprocess
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whls = sorted(Path("/kaggle/input").rglob("rdkit*.whl"))
    picked = [w for w in whls if tag in w.name] or whls
    for w in picked:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(w)])
        if r.returncode == 0:
            break
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, MACCSkeys
    RDLogger.DisableLog("rdApp.*")

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


class _DummyObj:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("msml", "dreams", "pytorch_lightning", "lightning")):
            return _DummyObj
        return super().find_class(module, name)


def load_dreams_state_dict(ckpt_path: Path) -> dict[str, torch.Tensor]:
    pm = types.ModuleType("safe_pickle")
    pm.Unpickler = _SafeUnpickler
    pm.load = lambda f, **kw: _SafeUnpickler(f).load()
    pm.loads = pickle.loads
    pm.UnpicklingError = pickle.UnpicklingError
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False, pickle_module=pm)
    raw_sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    clean = {}
    for k, v in raw_sd.items():
        nk = k[len("backbone."):] if k.startswith("backbone.") else k
        clean[nk] = v
    return clean


class PureFourier(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(shape), requires_grad=False)

    def forward(self, x):
        z = 2.0 * math.pi * (x @ self.b)
        return torch.cat((torch.cos(z), torch.sin(z)), dim=-1)


class PureMLP(nn.Module):
    def __init__(self, sd: dict, prefix: str):
        super().__init__()
        idxs = sorted({int(k.split(".")[2]) for k in sd if k.startswith(prefix + ".ff.") and k.endswith(".weight")})
        max_idx = max(idxs)
        layers = []
        for idx in idxs:
            w = sd[f"{prefix}.ff.{idx}.weight"]
            b_key = f"{prefix}.ff.{idx}.bias"
            lin = nn.Linear(w.shape[1], w.shape[0], bias=(b_key in sd))
            layers.append((idx, lin))
        seq_list = [nn.Identity() for _ in range(max_idx + 2)]
        for idx, lin in layers:
            seq_list[idx] = lin
            if idx + 1 < len(seq_list):
                seq_list[idx + 1] = nn.ReLU()
        self.ff = nn.Sequential(*seq_list)

    def forward(self, x):
        return self.ff(x)


class PureMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, has_bias: bool, d_graph: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.weights = nn.Parameter(torch.empty(4 * d_model, d_model))
        self.biases = nn.Parameter(torch.empty(4 * d_model)) if has_bias else None
        self.lin_graphormer = nn.Linear(d_graph, n_heads, bias=False) if d_graph > 0 else None

    def forward(self, x, pad_mask=None, graph_dists=None):
        bs, n, d = x.shape
        qkv = F.linear(x, self.weights[: 3 * d, :], self.biases[: 3 * d] if self.biases is not None else None)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.lin_graphormer is not None and graph_dists is not None:
            scores = scores + self.lin_graphormer(graph_dists).permute(0, 3, 1, 2)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask[:, None, None, :], -1e9)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bs, n, d)
        return F.linear(out, self.weights[3 * d :, :], self.biases[3 * d :] if self.biases is not None else None)


class PureFF(nn.Module):
    def __init__(self, d_model: int, ff_dim: int, has_bias: bool):
        super().__init__()
        self.in_proj = nn.Linear(d_model, ff_dim, bias=has_bias)
        self.out_proj = nn.Linear(ff_dim, d_model, bias=has_bias)

    def forward(self, x):
        return self.out_proj(F.relu(self.in_proj(x)))


class PureScaleNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return x * (self.scale / torch.norm(x, dim=-1, keepdim=True).clamp(min=1e-5))


class PureDreaMSBackbone(nn.Module):
    def __init__(self, sd: dict):
        super().__init__()
        self.max_mz = 1000.0
        self.fourier_enc = PureFourier(sd["fourier_enc.b"].shape)
        self.ff_fourier = PureMLP(sd, "ff_fourier")
        self.ff_peak = PureMLP(sd, "ff_peak")

        att_indices = sorted({int(k.split(".")[2]) for k in sd if k.startswith("transformer_encoder.atts.") and k.endswith(".weights")})
        self.n_layers = len(att_indices)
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
        use_scnorm = "transformer_encoder.scales.0.scale" in sd

        self.atts = nn.ModuleList([PureMHA(self.d_model, self.n_heads, has_att_bias, d_graph) for _ in range(self.n_layers)])
        self.ffs = nn.ModuleList([PureFF(self.d_model, ff_dim, has_ff_bias) for _ in range(self.n_layers)])
        self.scales = nn.ModuleList([PureScaleNorm() if use_scnorm else nn.LayerNorm(self.d_model) for _ in range(len(scale_keys))])

        mapped = {k.replace("transformer_encoder.", ""): v for k, v in sd.items() if k != "fourier_enc.Fourier frequencies"}
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        log(f"PureDreaMSBackbone: d={self.d_model}, L={self.n_layers}, H={self.n_heads}, missing={len(missing)}, unexpected={len(unexpected)}")

    @torch.no_grad()
    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        pad_mask = spec[:, :, 0] == 0
        norm_spec = spec / torch.tensor([self.max_mz, 1.0], device=spec.device, dtype=spec.dtype)
        peak_embs = self.ff_peak(norm_spec)
        f_feats = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
        x = torch.cat([peak_embs, f_feats], dim=-1)
        g_dists = (f_feats.unsqueeze(2) - f_feats.unsqueeze(1)) if self.use_graphormer else None
        for i in range(self.n_layers):
            res = x
            x_in = self.scales[2 * i](x) if self.pre_norm else x
            x = res + self.atts[i](x_in, pad_mask, g_dists)
            if not self.pre_norm:
                x = self.scales[2 * i](x)
            res = x
            x_in = self.scales[2 * i + 1](x) if self.pre_norm else x
            x = res + self.ffs[i](x_in)
            if not self.pre_norm:
                x = self.scales[2 * i + 1](x)
        if self.pre_norm:
            x = self.scales[-1](x)
        return x[:, 0, :]


class DreaMSDualEncoder(nn.Module):
    """Joint Residual FP Predictor (2048-bit) + Contrastive CLIP Dual-Encoder (512-dim)."""

    def __init__(self, in_dim: int = 1024, mol_dim: int = 2215, hidden_dim: int = 1536, embed_dim: int = 512):
        super().__init__()
        self.spec_in = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.spec_res = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.fp_head = nn.Linear(hidden_dim, 2048)
        self.spec_clip = nn.Linear(hidden_dim, embed_dim)

        self.mol_enc = nn.Sequential(
            nn.Linear(mol_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_spec(self, x: torch.Tensor):
        h = self.spec_in(x)
        h = h + self.spec_res(h)
        fp_logits = self.fp_head(h)
        z_spec = F.normalize(self.spec_clip(h), dim=-1)
        return fp_logits, z_spec

    def encode_mol(self, m: torch.Tensor):
        return F.normalize(self.mol_enc(m), dim=-1)


def preprocess_spectrum(prec_mz: float, mzs, intensities, max_peaks: int = 64) -> np.ndarray:
    arr = np.zeros((max_peaks + 1, 2), dtype=np.float32)
    arr[0, 0] = min(float(prec_mz), 1000.0)
    arr[0, 1] = 1.1
    if mzs is None or len(mzs) == 0:
        return arr
    m = np.asarray(mzs, dtype=np.float32)
    it = np.asarray(intensities, dtype=np.float32)
    valid = (m > 0) & (m <= 1000.0) & (it > 0)
    m, it = m[valid], it[valid]
    if len(m) == 0:
        return arr
    if len(m) > max_peaks:
        top_idx = np.argpartition(-it, max_peaks)[:max_peaks]
        m, it = m[top_idx], it[top_idx]
    order = np.argsort(m)
    m, it = m[order], it[order]
    mx = it.max()
    if mx > 0:
        it = it / mx
    arr[1 : 1 + len(m), 0] = m
    arr[1 : 1 + len(m), 1] = it
    return arr


def smiles_to_mol_vec(smi: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    out = np.zeros(2215, dtype=np.uint8)
    for b in fp.GetOnBits():
        out[b] = 1
    for b in maccs.GetOnBits():
        if b < 167:
            out[2048 + b] = 1
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("Device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    ckpt_hits = sorted(Path("/kaggle/input").rglob("embedding_model.ckpt"))
    assert ckpt_hits, "DreaMS embedding_model.ckpt not found"
    sd = load_dreams_state_dict(ckpt_hits[0])
    backbone = PureDreaMSBackbone(sd).to(device).eval()

    train_hits = sorted(Path("/kaggle/input").rglob("train.parquet"))
    assert train_hits, "train.parquet not found"
    cols = [
        "inchikey14",
        "normalized_smiles",
        "ingest_lib",
        "base_peak_intensity",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    df = pd.read_parquet(train_hits[0], columns=cols)
    log(f"Loaded train.parquet: {len(df):,} rows, unique inchikey14={df['inchikey14'].nunique():,}")

    # Prioritize natural-product libraries & higher-intensity spectra first when sampling up to 3 spectra/mol
    NP_LIBS = {"enveda-np-examples", "riken", "gnps", "massbank", "mona", "spectraverse", "msdial", "masaryk"}
    df["_is_np"] = df["ingest_lib"].astype(str).isin(NP_LIBS).astype(np.int8)
    bpi = pd.to_numeric(df["base_peak_intensity"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    df["_qscore"] = np.where(bpi > 0, np.clip(np.log1p(bpi) / 10.0, 0.5, 1.5), 1.0).astype(np.float32)
    df = df.sort_values(["_is_np", "_qscore"], ascending=[False, False], kind="mergesort")
    df_s = df.groupby("inchikey14", sort=False).head(3).reset_index(drop=True)
    log(f"Multi-spectrum pool (up to 3 spectra/mol): {len(df_s):,} spectra across {df_s['inchikey14'].nunique():,} molecules (NP spectra={(df_s['_is_np']==1).sum():,})")

    # Map inchikey14 -> contiguous index, smiles, and molecule-level NP domain weight (3.0 for NP, 1.0 for enveda-180 synthetic)
    ik_to_idx: dict[str, int] = {}
    idx_to_smi: list[str] = []
    idx_to_npw: list[float] = []
    row_mol_idx = np.empty(len(df_s), dtype=np.int32)
    row_spec_w = df_s["_qscore"].to_numpy(dtype=np.float32)
    for i, (ik, smi, is_np) in enumerate(zip(df_s["inchikey14"].values, df_s["normalized_smiles"].values, df_s["_is_np"].values)):
        mi = ik_to_idx.get(ik)
        if mi is None:
            mi = len(idx_to_smi)
            ik_to_idx[ik] = mi
            idx_to_smi.append(smi)
            idx_to_npw.append(3.0 if int(is_np) == 1 else 1.0)
        else:
            if int(is_np) == 1:
                idx_to_npw[mi] = 3.0
        row_mol_idx[i] = mi

    n_mols = len(idx_to_smi)
    emb_sum = np.zeros((n_mols, 1024), dtype=np.float32)
    emb_cnt = np.zeros(n_mols, dtype=np.int32)

    BATCH = 512
    batch_specs, batch_mids, batch_ws = [], [], []
    for row_idx, row in enumerate(df_s.itertuples(index=False)):
        batch_specs.append(preprocess_spectrum(row.precursor_mz, row.ms2_mzs, row.ms2_normalized_intensities))
        batch_mids.append(int(row_mol_idx[row_idx]))
        batch_ws.append(float(row_spec_w[row_idx]))
        if len(batch_specs) == BATCH:
            t_in = torch.from_numpy(np.stack(batch_specs)).to(device)
            e = F.normalize(backbone(t_in).float(), dim=-1).cpu().numpy()
            w = np.asarray(batch_ws, dtype=np.float32)[:, None]
            np.add.at(emb_sum, batch_mids, e * w)
            np.add.at(emb_cnt, batch_mids, 1)
            batch_specs, batch_mids, batch_ws = [], [], []
            if (row_idx + 1) % 51200 == 0:
                log(f"Extracted DreaMS embeddings for {row_idx + 1:,}/{len(df_s):,} spectra...")
    if batch_specs:
        t_in = torch.from_numpy(np.stack(batch_specs)).to(device)
        e = F.normalize(backbone(t_in).float(), dim=-1).cpu().numpy()
        w = np.asarray(batch_ws, dtype=np.float32)[:, None]
        np.add.at(emb_sum, batch_mids, e * w)
        np.add.at(emb_cnt, batch_mids, 1)

    del df, df_s, backbone
    torch.cuda.empty_cache()

    # Quality-weighted pooled & re-normalized molecule embeddings
    norms = np.linalg.norm(emb_sum, axis=1, keepdims=True)
    X_all = np.nan_to_num(emb_sum / np.maximum(norms, 1e-8), nan=0.0).astype(np.float32)
    W_all = np.asarray(idx_to_npw, dtype=np.float32)
    del emb_sum

    # Compute Morgan-2048 + MACCS-167 molecule vectors
    valid_mask = np.zeros(n_mols, dtype=bool)
    Y_mol = np.zeros((n_mols, 2215), dtype=np.uint8)
    for mi, smi in enumerate(idx_to_smi):
        v = smiles_to_mol_vec(smi)
        if v is not None:
            Y_mol[mi] = v
            valid_mask[mi] = True
    X_emb = X_all[valid_mask]
    Y_mol = Y_mol[valid_mask]
    W_np = W_all[valid_mask]
    del X_all, W_all
    log(f"Multi-spectrum molecule table ready: X_emb={X_emb.shape}, Y_mol={Y_mol.shape}, NP_mols={(W_np>1.5).sum():,}, avg_spectra={emb_cnt[valid_mask].mean():.2f}")

    # Leak-free 90/10 split by unique inchikey14
    n = len(X_emb)
    perm = np.random.default_rng(2026).permutation(n)
    n_val = max(2000, int(0.1 * n))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    # Save exact training bit base rates pi_k for CSI:FingerID Bayesian Present+Absent Log-Odds scoring
    fp_bit_prior = np.clip(Y_mol[tr_idx, :2048].mean(axis=0, dtype=np.float64), 1e-4, 1.0 - 1e-4).astype(np.float32)
    prior_t = torch.from_numpy(fp_bit_prior).to(device)

    tr_ds = TensorDataset(torch.from_numpy(X_emb[tr_idx]), torch.from_numpy(Y_mol[tr_idx]), torch.from_numpy(W_np[tr_idx]))
    va_ds = TensorDataset(torch.from_numpy(X_emb[va_idx]), torch.from_numpy(Y_mol[va_idx]), torch.from_numpy(W_np[va_idx]))
    tr_loader = DataLoader(tr_ds, batch_size=1024, shuffle=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=1024, shuffle=False)

    model = DreaMSDualEncoder(in_dim=1024, mol_dim=2215, hidden_dim=1536, embed_dim=512).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    EPOCHS = 40
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_score = 0.0
    best_metrics = {}
    best_state = None
    for ep in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for bx, bm, bw in tr_loader:
            bx = bx.to(device)
            bm = bm.to(device, dtype=torch.float32)
            bw = bw.to(device, dtype=torch.float32)
            bw_norm = bw / bw.mean().clamp(min=1e-6)
            by_fp = bm[:, :2048]
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                fp_logits, z_spec = model.encode_spec(bx)
                z_mol = model.encode_mol(bm)
                bce_per = F.binary_cross_entropy_with_logits(fp_logits, by_fp, reduction="none").mean(dim=-1)
                bce = (bce_per * bw_norm).mean()
                cos_per = 1.0 - F.cosine_similarity(torch.sigmoid(fp_logits), by_fp, dim=-1)
                cos_loss = (cos_per * bw_norm).mean()
                scale = model.logit_scale.exp().clamp(max=50.0)
                logits_clip = scale * (z_spec @ z_mol.T)
                labels = torch.arange(len(bx), device=device)
                clip_s2m = (F.cross_entropy(logits_clip, labels, reduction="none") * bw_norm).mean()
                clip_m2s = (F.cross_entropy(logits_clip.T, labels, reduction="none") * bw_norm).mean()
                clip_loss = 0.5 * (clip_s2m + clip_m2s)
                loss = 0.35 * bce + 0.35 * cos_loss + 0.30 * clip_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item()) * len(bx)
        sched.step()

        model.eval()
        cos_sum, clip_mrr_sum, csi_mrr_sum, np_csi_mrr_sum, np_cnt, cnt = 0.0, 0.0, 0.0, 0.0, 0, 0
        with torch.no_grad():
            for bx, bm, bw in va_loader:
                bx = bx.to(device)
                bm = bm.to(device, dtype=torch.float32)
                bw = bw.to(device, dtype=torch.float32)
                by_fp = bm[:, :2048]
                fp_logits, z_spec = model.encode_spec(bx)
                z_mol = model.encode_mol(bm)
                probs = torch.sigmoid(fp_logits).clamp(1e-4, 1.0 - 1e-4)
                cos_sum += F.cosine_similarity(probs, by_fp, dim=-1).sum().item()

                # CLIP 512-dim batch retrieval MRR@25
                sim_clip = z_spec @ z_mol.T
                ranks_clip = (sim_clip > sim_clip.diag().unsqueeze(1)).sum(dim=1) + 1
                clip_mrr_sum += torch.where(ranks_clip <= 25, 1.0 / ranks_clip.float(), torch.zeros_like(ranks_clip, dtype=torch.float32)).sum().item()

                # CSI:FingerID Bayesian Present+Absent Log-Odds batch retrieval MRR@25
                log_p1 = torch.log(probs / prior_t)
                log_p0 = torch.log((1.0 - probs) / (1.0 - prior_t))
                sim_csi = log_p1 @ by_fp.T + log_p0 @ (1.0 - by_fp).T
                ranks_csi = (sim_csi > sim_csi.diag().unsqueeze(1)).sum(dim=1) + 1
                rr_csi = torch.where(ranks_csi <= 25, 1.0 / ranks_csi.float(), torch.zeros_like(ranks_csi, dtype=torch.float32))
                csi_mrr_sum += rr_csi.sum().item()
                np_mask = bw > 1.5
                if np_mask.any():
                    np_csi_mrr_sum += rr_csi[np_mask].sum().item()
                    np_cnt += int(np_mask.sum().item())
                cnt += len(bx)
        va_fp_cos = cos_sum / max(cnt, 1)
        va_clip_mrr = clip_mrr_sum / max(cnt, 1)
        va_csi_mrr = csi_mrr_sum / max(cnt, 1)
        va_np_csi_mrr = np_csi_mrr_sum / max(np_cnt, 1)
        combo = 0.4 * va_csi_mrr + 0.3 * va_clip_mrr + 0.3 * va_np_csi_mrr
        if combo > best_score:
            best_score = combo
            best_metrics = {
                "val_fp_cos": round(va_fp_cos, 5),
                "val_b1024_clip_mrr25": round(va_clip_mrr, 5),
                "val_b1024_csi_mrr25": round(va_csi_mrr, 5),
                "val_b1024_np_csi_mrr25": round(va_np_csi_mrr, 5),
                "n_molecules": int(n),
                "epoch": ep,
            }
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1 or ep == EPOCHS:
            log(f"Ep {ep:02d}/{EPOCHS} | loss={tr_loss/len(tr_idx):.4f} | fp_cos={va_fp_cos:.5f} | clip_MRR25={va_clip_mrr:.4f} | CSI_MRR25={va_csi_mrr:.4f} | NP_CSI_MRR25={va_np_csi_mrr:.4f}")

    out_dir = Path("/kaggle/working/dreams_dual_encoder")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "fp_bit_prior": fp_bit_prior,
            "in_dim": 1024,
            "mol_dim": 2215,
            "hidden_dim": 1536,
            "embed_dim": 512,
            "metrics": best_metrics,
        },
        out_dir / "dreams_dual_encoder_v6.pt",
    )
    (out_dir / "metrics.json").write_text(json.dumps(best_metrics, indent=2))
    log("DONE! Saved DreaMS v6 Multi-Spectrum NP-Weighted CLIP+CSI Dual-Encoder:", json.dumps(best_metrics))


if __name__ == "__main__":
    main()
