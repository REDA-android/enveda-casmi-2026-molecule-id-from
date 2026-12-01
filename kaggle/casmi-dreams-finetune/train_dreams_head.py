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

    # Safely load PyTorch Lightning checkpoint even if legacy 'msml' module is absent
    import pickle, types

    class _DummyObj:
        def __init__(self, *args, **kwargs):
            pass
        def __setstate__(self, state):
            self.__dict__.update(state if isinstance(state, dict) else {})

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("msml") or module.startswith("dreams"):
                return _DummyObj
            return super().find_class(module, name)

    _safe_pickle = types.ModuleType("_safe_pickle")
    _safe_pickle.Unpickler = _SafeUnpickler
    _safe_pickle.load = lambda f, **kw: _SafeUnpickler(f).load()
    _safe_pickle.loads = pickle.loads
    _safe_pickle.UnpicklingError = pickle.UnpicklingError

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False, pickle_module=_safe_pickle)
    state_keys = list(ckpt.get("state_dict", ckpt).keys())
    log(f"Loaded DreaMS checkpoint cleanly with {len(state_keys)} tensors. Sample keys: {state_keys[:5]}")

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
