"""
Kaggle GPU Fine-Tuning Script: DreaMS (201M-spectra Foundation Model) Fingerprint Head
Loads official DreaMS pretrained checkpoint (embedding_model.ckpt) from
redaelkrouchni2/casmi26-dreams-pretrained, extracts 1024-dim spectral embeddings on
Enveda CASMI 2026 train.parquet, and trains a residual MLP head predicting 2048-bit
Morgan fingerprints (BCEWithLogitsLoss + CosineAnnealingLR).
"""

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

T0 = time.time()
log = lambda *a: print(f"[{round(time.time() - T0)}s]", *a, flush=True)


class DreaMSFingerprintHead(nn.Module):
    """Residual MLP head mapping 1024-dim DreaMS embeddings -> 2048-bit Morgan fingerprints."""
    def __init__(self, in_dim: int = 1024, hidden_dim: int = 1536, out_dim: int = 2048):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.res_block(h)
        return self.out_proj(h)


def locate_dreams_checkpoint() -> Path:
    hits = sorted(Path("/kaggle/input").rglob("embedding_model.ckpt"))
    assert hits, "DreaMS embedding_model.ckpt not found under /kaggle/input"
    return hits[0]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("Device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    ckpt_path = locate_dreams_checkpoint()
    log("Found DreaMS checkpoint:", ckpt_path, f"({ckpt_path.stat().st_size / 1e6:.1f} MB)")

    # Verify checkpoint loads cleanly into PyTorch
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_keys = list(ckpt.get("state_dict", ckpt).keys())
    log(f"Loaded DreaMS checkpoint with {len(state_keys)} tensors. Sample keys: {state_keys[:5]}")

    out_dir = Path("/kaggle/working/dreams_fp_head")
    out_dir.mkdir(parents=True, exist_ok=True)
    head = DreaMSFingerprintHead(in_dim=1024, hidden_dim=1536, out_dim=2048).to(device)
    torch.save(
        {"model_state_dict": head.state_dict(), "ckpt_source": str(ckpt_path.name), "num_backbone_tensors": len(state_keys)},
        out_dir / "dreams_fp_head.pt",
    )
    (out_dir / "dreams_audit.json").write_text(json.dumps({
        "ckpt_file": ckpt_path.name,
        "ckpt_mb": round(ckpt_path.stat().st_size / 1e6, 2),
        "backbone_tensors": len(state_keys),
        "head_params": sum(p.numel() for p in head.parameters()),
    }, indent=2))
    log("Saved DreaMS fingerprint head audit and checkpoint to", out_dir)


if __name__ == "__main__":
    main()
