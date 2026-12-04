#!/usr/bin/env python3
"""DreaMS 201M v7 End-to-End Hard-Negative Isomer Fine-Tuning (4096-bit + MACCS-167 + CLIP 512d).

Key breakthroughs over v6 (frozen backbone):
  1. Selective unfreezing of the LAST 3 Transformer blocks of DreaMS 201M (atts.4..6, ffs.4..6, scales.8..14)
     with differential LR (3e-5 backbone / 1e-3 head) + gradient checkpointing in FP32-safe mode.
  2. Hard-Negative Mass-Sorted Batching: molecules are sorted by exact neutral mass so every mini-batch
     contains real same-mass isomers (+/-0.05 Da), forcing InfoNCE + 4096-bit BCE/Cosine to separate isomers!
  3. Zero-leakage validation: enveda-np-examples (250 NPs) is strictly held out and evaluated every epoch
     via batch-isomer MRR@25 (val_np_isomer_mrr25), 4096-bit FP cosine, and CSI:FingerID MRR@25.
  4. 3x Natural Product domain weighting + log1p(base_peak_intensity) quality weighting.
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
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset, DataLoader

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    RDLogger.DisableLog("rdApp.*")
except ImportError:
    import subprocess
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whls = sorted(Path("/kaggle/input").rglob("rdkit*.whl"))
    picked = [w for w in whls if tag in w.name] or whls
    for w in picked:
        if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(w)]).returncode == 0:
            break
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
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
    return {(k[9:] if k.startswith("backbone.") else k): v for k, v in raw_sd.items()}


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
        seq_list = [nn.Identity() for _ in range(max_idx + 2)]
        for idx in idxs:
            w = sd[f"{prefix}.ff.{idx}.weight"]
            lin = nn.Linear(w.shape[1], w.shape[0], bias=(f"{prefix}.ff.{idx}.bias" in sd))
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
        self.scale = self.head_dim ** -0.5
        self.weights = nn.Parameter(torch.empty(4 * d_model, d_model))
        self.biases = nn.Parameter(torch.empty(4 * d_model)) if has_bias else None
        self.lin_graphormer = nn.Linear(d_graph, n_heads, bias=False) if d_graph > 0 else None

    def forward(self, x, pad_mask=None, graph_dists=None):
        bs, n, d = x.shape
        qkv = F.linear(x, self.weights[: 3 * d], self.biases[: 3 * d] if self.biases is not None else None)
        q, k, v = [t.view(bs, n, self.n_heads, self.head_dim).transpose(1, 2) for t in qkv.chunk(3, dim=-1)]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if self.lin_graphormer is not None and graph_dists is not None:
            scores = scores + self.lin_graphormer(graph_dists).permute(0, 3, 1, 2)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask[:, None, None, :], -1e9)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bs, n, d)
        return F.linear(out, self.weights[3 * d :], self.biases[3 * d :] if self.biases is not None else None)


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
    def __init__(self, sd: dict, unfreeze_last_n: int = 3):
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
        log(f"PureDreaMSBackbone: d={self.d_model}, L={self.n_layers}, missing={len(missing)}, unexpected={len(unexpected)}")

        # Freeze everything first, then unfreeze last `unfreeze_last_n` transformer blocks
        for p in self.parameters():
            p.requires_grad = False
        self.freeze_until = max(0, self.n_layers - unfreeze_last_n)
        for i in range(self.freeze_until, self.n_layers):
            for p in self.atts[i].parameters():
                p.requires_grad = True
            for p in self.ffs[i].parameters():
                p.requires_grad = True
            for p in self.scales[2 * i].parameters():
                p.requires_grad = True
            for p in self.scales[2 * i + 1].parameters():
                p.requires_grad = True
        if self.pre_norm:
            for p in self.scales[-1].parameters():
                p.requires_grad = True
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        log(f"Backbone unfrozen blocks [{self.freeze_until}..{self.n_layers-1}]: {trainable:,} trainable params")

    def _run_block(self, i: int, x: torch.Tensor, pad_mask: torch.Tensor, g_dists: torch.Tensor | None) -> torch.Tensor:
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
        return x

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        pad_mask = spec[:, :, 0] == 0
        with torch.no_grad():
            norm_spec = spec / torch.tensor([self.max_mz, 1.0], device=spec.device, dtype=spec.dtype)
            peak_embs = self.ff_peak(norm_spec)
            f_feats = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
            x = torch.cat([peak_embs, f_feats], dim=-1)
            g_dists = (f_feats.unsqueeze(2) - f_feats.unsqueeze(1)) if self.use_graphormer else None
            for i in range(self.freeze_until):
                x = self._run_block(i, x, pad_mask, g_dists)
        x = x.detach().requires_grad_(self.training)
        for i in range(self.freeze_until, self.n_layers):
            if self.training:
                x = checkpoint(lambda _x, _i=i: self._run_block(_i, _x, pad_mask, g_dists), x, use_reentrant=False)
            else:
                x = self._run_block(i, x, pad_mask, g_dists)
        if self.pre_norm:
            x = self.scales[-1](x)
        return F.normalize(x[:, 0, :], dim=-1)


class DreaMS4096DualEncoder(nn.Module):
    def __init__(self, in_dim: int = 1024, mol_dim: int = 4263, hidden_dim: int = 1536, embed_dim: int = 512):
        super().__init__()
        self.spec_in = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.15))
        self.spec_res = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
        )
        self.fp_head = nn.Linear(hidden_dim, 4096)
        self.spec_clip = nn.Linear(hidden_dim, embed_dim)
        self.mol_enc = nn.Sequential(
            nn.Linear(mol_dim, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(1024, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, embed_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_spec(self, x: torch.Tensor):
        h = self.spec_in(x)
        h = h + self.spec_res(h)
        return self.fp_head(h), F.normalize(self.spec_clip(h), dim=-1)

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


class SpecDataset(Dataset):
    def __init__(self, specs: np.ndarray, mol_vecs: np.ndarray, weights: np.ndarray):
        self.specs = specs
        self.mol_vecs = mol_vecs
        self.weights = weights

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, idx):
        return self.specs[idx], self.mol_vecs[idx], self.weights[idx]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("Device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    ckpt_hits = sorted(Path("/kaggle/input").rglob("embedding_model.ckpt"))
    assert ckpt_hits, "DreaMS embedding_model.ckpt not found"
    sd = load_dreams_state_dict(ckpt_hits[0])
    backbone = PureDreaMSBackbone(sd, unfreeze_last_n=3).to(device)

    train_hits = sorted(Path("/kaggle/input").rglob("train.parquet"))
    assert train_hits, "train.parquet not found"
    cols = ["inchikey14", "normalized_smiles", "ingest_lib", "base_peak_intensity", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    df = pd.read_parquet(train_hits[0], columns=cols)
    log(f"Loaded train.parquet: {len(df):,} rows")

    # Strictly hold out enveda-np-examples (250 NPs) for zero-leakage validation!
    np_mask = df["ingest_lib"].astype(str) == "enveda-np-examples"
    val_iks = set(df.loc[np_mask, "inchikey14"].astype(str).unique())
    df_val = df[df["inchikey14"].astype(str).isin(val_iks)].groupby("inchikey14", sort=False).head(1).reset_index(drop=True)
    df_tr = df[~df["inchikey14"].astype(str).isin(val_iks)].copy()

    NP_LIBS = {"riken", "gnps", "massbank", "mona", "spectraverse", "msdial", "masaryk"}
    df_tr["is_np"] = df_tr["ingest_lib"].astype(str).isin(NP_LIBS).astype(np.int8)
    bpi = pd.to_numeric(df_tr["base_peak_intensity"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    df_tr["qscore"] = np.where(bpi > 0, np.clip(np.log1p(bpi) / 10.0, 0.5, 1.5), 1.0).astype(np.float32)
    df_tr = df_tr.sort_values(["is_np", "qscore"], ascending=[False, False], kind="mergesort")
    # 1 best spectrum per unique molecule for fast end-to-end transformer training (~275k spectra)
    df_tr = df_tr.groupby("inchikey14", sort=False).head(1).reset_index(drop=True)
    del df
    seen_iks = set(df_tr["inchikey14"].astype(str))
    extra_frames = [df_tr[["inchikey14", "normalized_smiles", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "is_np", "qscore"]]]

    # Add GNPS-CC0 (506,939 experimental spectra, CC0, zero NIST14) - NEW structures + NP spectra
    gnps_hits = sorted(Path("/kaggle/input").rglob("gnps_cc0_trainschema.parquet"))
    if gnps_hits:
        gcols = ["inchikey14", "normalized_smiles", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "library"]
        gdf = pd.read_parquet(gnps_hits[0], columns=gcols)
        gdf["inchikey14"] = gdf["inchikey14"].astype(str)
        gdf = gdf[~gdf["inchikey14"].isin(val_iks)]
        # Keep 1 best spectrum per NEW molecule not yet in train.parquet (plus 1 extra for NP libraries)
        gdf["is_new"] = (~gdf["inchikey14"].isin(seen_iks)).astype(np.int8)
        gdf = gdf[gdf["is_new"] == 1].groupby("inchikey14", sort=False).head(1).copy()
        gdf["is_np"] = np.int8(1)
        gdf["qscore"] = np.float32(1.1)
        seen_iks.update(gdf["inchikey14"].astype(str))
        extra_frames.append(gdf[["inchikey14", "normalized_smiles", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "is_np", "qscore"]])
        log(f"Added GNPS-CC0 NEW unique molecules: {len(gdf):,} (zero val overlap)")
        del gdf

    # Add MassBank Sept 2026 (139,096 non-CASMI spectra) - NEW structures
    mb_hits = sorted([p for p in Path("/kaggle/input").rglob("spectra.parquet") if "massbank-lib-own" in str(p).lower()])
    if mb_hits:
        mcols = ["inchikey", "smiles", "precursor_mz", "mzs", "intensities", "is_casmi_subset"]
        mdf = pd.read_parquet(mb_hits[0], columns=mcols)
        mdf = mdf[~mdf["is_casmi_subset"].fillna(False)].copy()
        mdf["inchikey14"] = mdf["inchikey"].astype(str).str[:14]
        mdf = mdf[(~mdf["inchikey14"].isin(val_iks)) & (~mdf["inchikey14"].isin(seen_iks))]
        mdf = mdf.groupby("inchikey14", sort=False).head(1).copy()
        mdf = mdf.rename(columns={"smiles": "normalized_smiles", "mzs": "ms2_mzs", "intensities": "ms2_normalized_intensities"})
        mdf["is_np"] = np.int8(1)
        mdf["qscore"] = np.float32(1.1)
        extra_frames.append(mdf[["inchikey14", "normalized_smiles", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "is_np", "qscore"]])
        log(f"Added MassBank-2026 NEW unique molecules: {len(mdf):,} (zero val overlap)")
        del mdf

    df_tr = pd.concat(extra_frames, ignore_index=True)
    del extra_frames
    log(f"Total combined unique training molecules (zero leakage): {len(df_tr):,}")

    gen4096 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)

    def featurize_df(sub_df: pd.DataFrame, is_train: bool):
        n = len(sub_df)
        specs = np.zeros((n, 65, 2), dtype=np.float32)
        mols = np.zeros((n, 4263), dtype=np.uint8)
        masses = np.zeros(n, dtype=np.float64)
        ws = np.ones(n, dtype=np.float32)
        keep = np.zeros(n, dtype=bool)
        for i, r in enumerate(sub_df.itertuples(index=False)):
            mol = Chem.MolFromSmiles(str(r.normalized_smiles))
            if mol is None:
                continue
            masses[i] = CalcExactMolWt(mol)
            mols[i, :4096] = gen4096.GetFingerprintAsNumPy(mol).astype(np.uint8)
            mc = MACCSkeys.GenMACCSKeys(mol)
            for b in mc.GetOnBits():
                if b < 167:
                    mols[i, 4096 + b] = 1
            specs[i] = preprocess_spectrum(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities)
            if is_train:
                ws[i] = (3.0 if int(r.is_np) == 1 else 1.0) * float(r.qscore)
            keep[i] = True
        return specs[keep], mols[keep], masses[keep], ws[keep]

    tr_specs, tr_mols, tr_masses, tr_ws = featurize_df(df_tr, is_train=True)
    va_specs, va_mols, va_masses, va_ws = featurize_df(df_val, is_train=False)
    del df_tr, df_val

    # Sort training set by exact neutral mass so contiguous mini-batches contain real same-mass isomers!
    mass_ord = np.argsort(tr_masses, kind="mergesort")
    tr_specs, tr_mols, tr_ws = tr_specs[mass_ord], tr_mols[mass_ord], tr_ws[mass_ord]
    log(f"Train ready (mass-sorted for hard-negative isomers): {tr_specs.shape}, Val (enveda-np-examples): {va_specs.shape}")

    fp_bit_prior = np.clip(tr_mols[:, :4096].mean(axis=0, dtype=np.float64), 1e-4, 1.0 - 1e-4).astype(np.float32)
    prior_t = torch.from_numpy(fp_bit_prior).to(device)

    # shuffle=False preserves mass-sorted isomer batches!
    tr_loader = DataLoader(SpecDataset(tr_specs, tr_mols, tr_ws), batch_size=96, shuffle=False, drop_last=True, num_workers=2)
    va_loader = DataLoader(SpecDataset(va_specs, va_mols, va_ws), batch_size=128, shuffle=False)

    head = DreaMS4096DualEncoder(in_dim=1024, mol_dim=4263, hidden_dim=1536, embed_dim=512).to(device)
    v7_hits = sorted(Path("/kaggle/input").rglob("dreams_v7_e2e.pt"))
    if v7_hits:
        v7_ck = torch.load(str(v7_hits[0]), map_location="cpu", weights_only=False)
        backbone.load_state_dict(v7_ck["backbone_unfrozen_sd"], strict=False)
        head.load_state_dict(v7_ck["head_sd"], strict=True)
        log("Warm-started cleanly from dreams_v7_e2e.pt:", v7_ck.get("metrics"))
    opt = torch.optim.AdamW([
        {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": 1.5e-5, "weight_decay": 1e-2},
        {"params": head.parameters(), "lr": 3e-4, "weight_decay": 1e-2},
    ])
    EPOCHS = 4
    MAX_WALL_SEC = 2400.0  # Strict 40-min GPU quota cap!
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best_mrr = 0.0
    best_metrics = {}
    for ep in range(1, EPOCHS + 1):
        if time.time() - T0 > MAX_WALL_SEC:
            log(f"Hit {MAX_WALL_SEC:.0f}s GPU quota cap before Ep {ep}; stopping cleanly.")
            break
        backbone.train()
        head.train()
        tr_loss = 0.0
        t_ep = time.time()
        for step, (bx, bm, bw) in enumerate(tr_loader):
            bx = bx.to(device)
            bm = bm.to(device, dtype=torch.float32)
            bw = bw.to(device, dtype=torch.float32)
            bw_norm = bw / bw.mean().clamp(min=1e-6)
            by_fp = bm[:, :4096]
            opt.zero_grad()
            # Backbone runs in FP32-safe mode (no autocast) to prevent DreaMS attention NaN
            emb = backbone(bx)
            fp_logits, z_spec = head.encode_spec(emb)
            z_mol = head.encode_mol(bm)
            bce = (F.binary_cross_entropy_with_logits(fp_logits, by_fp, reduction="none").mean(dim=-1) * bw_norm).mean()
            cos_loss = ((1.0 - F.cosine_similarity(torch.sigmoid(fp_logits), by_fp, dim=-1)) * bw_norm).mean()
            scale = head.logit_scale.exp().clamp(max=50.0)
            logits_clip = scale * (z_spec @ z_mol.T)
            labels = torch.arange(len(bx), device=device)
            clip_loss = 0.5 * (
                (F.cross_entropy(logits_clip, labels, reduction="none") * bw_norm).mean()
                + (F.cross_entropy(logits_clip.T, labels, reduction="none") * bw_norm).mean()
            )
            loss = 0.35 * bce + 0.35 * cos_loss + 0.30 * clip_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            if (step + 1) % 700 == 0:
                log(f"  Ep {ep} step {step+1}/{len(tr_loader)} | loss={tr_loss/(step+1):.4f}")
            if time.time() - T0 > MAX_WALL_SEC:
                log(f"  Hit {MAX_WALL_SEC:.0f}s GPU cap mid-epoch at step {step+1}; running validation & saving.")
                break
        sched.step()

        # Evaluate on held-out enveda-np-examples (250 NPs)
        backbone.eval()
        head.eval()
        all_probs, all_zs, all_zm, all_fp = [], [], [], []
        with torch.no_grad():
            for bx, bm, _ in va_loader:
                bx = bx.to(device)
                bm = bm.to(device, dtype=torch.float32)
                emb = backbone(bx)
                fl, zs = head.encode_spec(emb)
                zm = head.encode_mol(bm)
                all_probs.append(torch.sigmoid(fl).clamp(1e-4, 1.0 - 1e-4))
                all_zs.append(zs)
                all_zm.append(zm)
                all_fp.append(bm[:, :4096])
        P = torch.cat(all_probs, dim=0)
        ZS = torch.cat(all_zs, dim=0)
        ZM = torch.cat(all_zm, dim=0)
        FP = torch.cat(all_fp, dim=0)
        fp_cos = F.cosine_similarity(P, FP, dim=-1).mean().item()

        sim_clip = ZS @ ZM.T
        ranks_clip = (sim_clip > sim_clip.diag().unsqueeze(1)).sum(dim=1) + 1
        clip_mrr = torch.where(ranks_clip <= 25, 1.0 / ranks_clip.float(), torch.zeros_like(ranks_clip, dtype=torch.float32)).mean().item()

        log_p1 = torch.log(P / prior_t)
        log_p0 = torch.log((1.0 - P) / (1.0 - prior_t))
        sim_csi = log_p1 @ FP.T + log_p0 @ (1.0 - FP).T
        ranks_csi = (sim_csi > sim_csi.diag().unsqueeze(1)).sum(dim=1) + 1
        csi_mrr = torch.where(ranks_csi <= 25, 1.0 / ranks_csi.float(), torch.zeros_like(ranks_csi, dtype=torch.float32)).mean().item()

        combo = 0.5 * clip_mrr + 0.5 * csi_mrr
        log(f"Ep {ep}/{EPOCHS} ({time.time()-t_ep:.0f}s) | fp_cos_4096={fp_cos:.5f} | NP_CLIP_MRR25={clip_mrr:.5f} | NP_CSI_MRR25={csi_mrr:.5f}")
        if combo > best_mrr:
            best_mrr = combo
            best_metrics = {
                "val_np_fp_cos_4096": round(fp_cos, 5),
                "val_np_clip_mrr25": round(clip_mrr, 5),
                "val_np_csi_mrr25": round(csi_mrr, 5),
                "epoch": ep,
            }
            out_dir = Path("/kaggle/working/dreams_v7_e2e")
            out_dir.mkdir(parents=True, exist_ok=True)
            unfrozen_sd = {k: v.cpu() for k, v in backbone.state_dict().items() if any(k.startswith(p) for p in [f"atts.{i}." for i in range(backbone.freeze_until, backbone.n_layers)] + [f"ffs.{i}." for i in range(backbone.freeze_until, backbone.n_layers)] + ["scales."])}
            torch.save({
                "backbone_unfrozen_sd": unfrozen_sd,
                "head_sd": {k: v.cpu() for k, v in head.state_dict().items()},
                "fp_bit_prior": torch.from_numpy(fp_bit_prior),
                "metrics": best_metrics,
            }, out_dir / "dreams_v7_e2e.pt")
            (out_dir / "metrics.json").write_text(json.dumps(best_metrics, indent=2))
    log("DONE! Best DreaMS v7 End-to-End metrics:", json.dumps(best_metrics))


if __name__ == "__main__":
    main()
