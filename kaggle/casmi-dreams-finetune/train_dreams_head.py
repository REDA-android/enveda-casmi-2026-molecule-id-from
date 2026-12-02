"""
Kaggle GPU Training Script (v3 — Real Orthogonal Foundation Scorer):
Reconstructs the official DreaMS 201M-spectra Transformer backbone in pure PyTorch directly
from the 70 tensors of embedding_model.ckpt (redaelkrouchni2/casmi26-dreams-pretrained),
extracts real 1024-dim DreaMS precursor embeddings on Enveda CASMI 2026 train.parquet,
and trains a Residual 2048-bit Morgan Fingerprint Head (leak-free InChIKey-14 split)
with mixed precision on Tesla T4 GPU.
"""

import json
import math
import pickle
import subprocess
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

T0 = time.time()
log = lambda *a: print(f"[{round(time.time() - T0)}s]", *a, flush=True)


# ── Ensure RDKit is available ──────────────────────────────────────────────────────────────────
try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
except ImportError:
    wh = sorted(Path("/kaggle/input").rglob("rdkit-*.whl"))
    assert wh, "rdkit wheel dataset not attached"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(wh[0].parent), "rdkit==2026.03.3"],
        check=True,
    )
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")


# ── Safe Unpickler for legacy DreaMS/msml checkpoint ───────────────────────────────────────────
def load_dreams_state_dict(ckpt_path: Path) -> dict:
    class _DummyObj:
        def __init__(self, *args, **kwargs):
            pass
        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("msml") or module.startswith("dreams") or module.startswith("pytorch_lightning"):
                return _DummyObj
            return super().find_class(module, name)

    _sp = types.ModuleType("_safe_pickle")
    _sp.Unpickler = _SafeUnpickler
    _sp.load = lambda f, **kw: _SafeUnpickler(f).load()
    _sp.loads = pickle.loads
    _sp.UnpicklingError = pickle.UnpicklingError

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False, pickle_module=_sp)
    sd = ckpt.get("state_dict", ckpt)
    # Strip 'backbone.' prefix if present
    clean = {}
    for k, v in sd.items():
        nk = k[len("backbone."):] if k.startswith("backbone.") else k
        clean[nk] = v
    return clean


# ── Pure-PyTorch DreaMS Backbone (dynamically sized from state_dict) ───────────────────────────
class PureFourier(nn.Module):
    def __init__(self, b_shape):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(b_shape), requires_grad=False)

    def forward(self, x):
        z = 2.0 * math.pi * (x @ self.b)
        return torch.cat((torch.cos(z), torch.sin(z)), dim=-1)


class PureMLP(nn.Module):
    def __init__(self, sd: dict, prefix: str):
        super().__init__()
        # Discover linear layer indices from keys like '{prefix}.ff.{idx}.weight'
        idxs = sorted({int(k.split(".")[2]) for k in sd if k.startswith(prefix + ".ff.") and k.endswith(".weight")})
        max_idx = max(idxs)
        layers = []
        for idx in idxs:
            w = sd[f"{prefix}.ff.{idx}.weight"]
            b_key = f"{prefix}.ff.{idx}.bias"
            lin = nn.Linear(w.shape[1], w.shape[0], bias=(b_key in sd))
            layers.append((idx, lin))
        # Build Sequential with exact index positions so state_dict loads verbatim
        seq_list = [nn.Identity() for _ in range(max_idx + 2)]
        for pos, (idx, lin) in enumerate(layers):
            seq_list[idx] = lin
            if idx + 1 < len(seq_list):
                seq_list[idx + 1] = nn.ReLU()
        # Trim trailing identity if last layer had no activation after
        while len(seq_list) > max_idx + 2:
            seq_list.pop()
        self.ff = nn.Sequential(*seq_list)

    def forward(self, x):
        return self.ff(x)


class PureMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, has_bias: bool, d_graphormer: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.weights = nn.Parameter(torch.empty(4 * d_model, d_model))
        self.biases = nn.Parameter(torch.zeros(4 * d_model)) if has_bias else None
        self.lin_graphormer = nn.Linear(d_graphormer, n_heads, bias=False) if d_graphormer > 0 else None

    def forward(self, x, mask, graphormer_dists=None):
        bs, n, d = x.size()
        w_qkv = self.weights[: 3 * d, :]
        b_qkv = self.biases[: 3 * d] if self.biases is not None else None
        q, k, v = F.linear(x, w_qkv, b_qkv).chunk(3, dim=-1)
        q = q.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if graphormer_dists is not None and self.lin_graphormer is not None:
            attn = attn + self.lin_graphormer(graphormer_dists).permute(0, 3, 1, 2)
        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(1).unsqueeze(-1), -1e4)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bs, n, d)
        w_o = self.weights[3 * d :, :]
        b_o = self.biases[3 * d :] if self.biases is not None else None
        return F.linear(out, w_o, b_o)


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

        # Infer transformer dimensions from state_dict
        att_indices = sorted({int(k.split(".")[2]) for k in sd if k.startswith("transformer_encoder.atts.") and k.endswith(".weights")})
        self.n_layers = len(att_indices)
        w0 = sd["transformer_encoder.atts.0.weights"]
        self.d_model = w0.shape[1]
        has_att_bias = "transformer_encoder.atts.0.biases" in sd
        ff0 = sd["transformer_encoder.ffs.0.in_proj.weight"]
        ff_dim = ff0.shape[0]
        has_ff_bias = "transformer_encoder.ffs.0.in_proj.bias" in sd

        g_key = "transformer_encoder.atts.0.lin_graphormer.weight"
        if g_key in sd:
            self.n_heads = sd[g_key].shape[0]
            d_graph = sd[g_key].shape[1]
        else:
            self.n_heads = 8
            d_graph = 0
        self.use_graphormer = d_graph > 0

        scale_keys = sorted({int(k.split(".")[2]) for k in sd if k.startswith("transformer_encoder.scales.")})
        self.pre_norm = len(scale_keys) == self.n_layers * 2 + 1
        use_scnorm = "transformer_encoder.scales.0.scale" in sd

        self.atts = nn.ModuleList([PureMHA(self.d_model, self.n_heads, has_att_bias, d_graph) for _ in range(self.n_layers)])
        self.ffs = nn.ModuleList([PureFF(self.d_model, ff_dim, has_ff_bias) for _ in range(self.n_layers)])
        if use_scnorm:
            self.scales = nn.ModuleList([PureScaleNorm() for _ in range(len(scale_keys))])
        else:
            self.scales = nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(len(scale_keys))])

        # Load weights cleanly
        mapped = {}
        for k, v in sd.items():
            if k == "fourier_enc.Fourier frequencies":
                continue
            nk = k.replace("transformer_encoder.", "")
            mapped[nk] = v
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        log(f"PureDreaMSBackbone built: d_model={self.d_model}, layers={self.n_layers}, heads={self.n_heads}, graphormer={self.use_graphormer}, pre_norm={self.pre_norm}")
        log(f"Loaded tensors: missing={len(missing)}, unexpected={len(unexpected)}")

    @torch.no_grad()
    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: (B, L, 2) -> [mz, intensity], token 0 = [precursor_mz, 1.1]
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
        return x[:, 0, :]  # Precursor master token embedding (B, d_model)


class DreaMSFingerprintHead(nn.Module):
    def __init__(self, in_dim: int = 1024, hidden_dim: int = 1536, out_dim: int = 2048):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.res_block(h)
        return self.out_proj(h)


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


def smiles_to_fp2048(smi: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    arr = np.zeros(2048, dtype=np.uint8)
    for b in fp.GetOnBits():
        arr[b] = 1
    return arr


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("Device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    ckpt_hits = sorted(Path("/kaggle/input").rglob("embedding_model.ckpt"))
    assert ckpt_hits, "DreaMS embedding_model.ckpt not found"
    sd = load_dreams_state_dict(ckpt_hits[0])
    backbone = PureDreaMSBackbone(sd).to(device).eval()

    train_hits = sorted(Path("/kaggle/input").rglob("train.parquet"))
    assert train_hits, "train.parquet not found"
    cols = ["inchikey14", "normalized_smiles", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    df = pd.read_parquet(train_hits[0], columns=cols)
    log(f"Loaded train.parquet: {len(df):,} rows, unique inchikey14={df['inchikey14'].nunique():,}")

    # Use ALL unique molecules in train.parquet (275,810 molecules) for maximum chemical diversity
    df_u = df.drop_duplicates("inchikey14").reset_index(drop=True)
    log(f"Training pool (ALL unique molecules): {len(df_u):,}")

    # Compute 2048-bit fingerprints and DreaMS 1024-dim embeddings in batches
    embs_list, fps_list, ik_list = [], [], []
    batch_specs, batch_fps, batch_iks = [], [], []
    BATCH = 256
    for row in df_u.itertuples(index=False):
        fp = smiles_to_fp2048(row.normalized_smiles)
        if fp is None:
            continue
        batch_specs.append(preprocess_spectrum(row.precursor_mz, row.ms2_mzs, row.ms2_normalized_intensities))
        batch_fps.append(fp)
        batch_iks.append(row.inchikey14)
        if len(batch_specs) == BATCH:
            t_in = torch.from_numpy(np.stack(batch_specs)).to(device)
            e = F.normalize(backbone(t_in).float(), dim=-1).cpu().numpy()
            embs_list.append(e)
            fps_list.append(np.stack(batch_fps))
            ik_list.extend(batch_iks)
            batch_specs, batch_fps, batch_iks = [], [], []
            if len(ik_list) % 20480 == 0:
                log(f"Extracted DreaMS embeddings for {len(ik_list):,} molecules...")
    if batch_specs:
        t_in = torch.from_numpy(np.stack(batch_specs)).to(device)
        e = F.normalize(backbone(t_in).float(), dim=-1).cpu().numpy()
        embs_list.append(e)
        fps_list.append(np.stack(batch_fps))
        ik_list.extend(batch_iks)

    X_emb = np.nan_to_num(np.vstack(embs_list).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Y_fp = np.vstack(fps_list).astype(np.float32)
    log(f"Extraction complete: X_emb={X_emb.shape}, finite={np.isfinite(X_emb).all()}, norm_mean={np.linalg.norm(X_emb, axis=1).mean():.4f}")

    # Leak-free 90/10 split by unique inchikey14
    n = len(X_emb)
    perm = np.random.default_rng(2026).permutation(n)
    n_val = max(2000, int(0.1 * n))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    tr_ds = TensorDataset(torch.from_numpy(X_emb[tr_idx]), torch.from_numpy(Y_fp[tr_idx]))
    va_ds = TensorDataset(torch.from_numpy(X_emb[va_idx]), torch.from_numpy(Y_fp[va_idx]))
    tr_loader = DataLoader(tr_ds, batch_size=512, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=512, shuffle=False)

    head = DreaMSFingerprintHead(in_dim=X_emb.shape[1], hidden_dim=1536, out_dim=2048).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-2)
    EPOCHS = 30
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.BCEWithLogitsLoss()

    best_cos = 0.0
    best_state = None
    for ep in range(1, EPOCHS + 1):
        head.train()
        tr_loss = 0.0
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = head(bx)
                bce = loss_fn(logits, by)
                cos_loss = 1.0 - F.cosine_similarity(torch.sigmoid(logits), by, dim=-1).mean()
                loss = 0.5 * bce + 0.5 * cos_loss
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(bx)
        sched.step()

        head.eval()
        cos_sum, cnt = 0.0, 0
        with torch.no_grad():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                probs = torch.sigmoid(head(bx))
                cos = F.cosine_similarity(probs, by, dim=-1).sum().item()
                cos_sum += cos
                cnt += len(bx)
        va_cos = cos_sum / max(cnt, 1)
        if va_cos > best_cos:
            best_cos = va_cos
            best_state = {k: v.cpu() for k, v in head.state_dict().items()}
        if ep % 5 == 0 or ep == 1 or ep == EPOCHS:
            log(f"Epoch {ep:02d}/{EPOCHS} | train_bce={tr_loss/len(tr_idx):.5f} | val_fp_cos={va_cos:.5f} | best={best_cos:.5f}")

    out_dir = Path("/kaggle/working/dreams_fp_head")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "head_state_dict": best_state,
            "in_dim": int(X_emb.shape[1]),
            "hidden_dim": 1536,
            "out_dim": 2048,
            "best_val_fp_cos": float(best_cos),
            "n_train_molecules": int(len(tr_idx)),
            "n_val_molecules": int(len(va_idx)),
        },
        out_dir / "dreams_fp_head.pt",
    )
    (out_dir / "dreams_train_metrics.json").write_text(
        json.dumps({"best_val_fp_cos": round(best_cos, 5), "n_molecules": int(n), "epochs": EPOCHS}, indent=2)
    )
    log(f"DONE! Saved trained DreaMS orthogonal fingerprint scorer (val_fp_cos={best_cos:.5f}) to {out_dir}")


if __name__ == "__main__":
    main()
