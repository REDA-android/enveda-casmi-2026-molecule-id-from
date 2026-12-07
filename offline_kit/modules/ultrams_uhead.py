"""CPU float32 adapter for UltraMS U-head (Lever B) and v18 Frontier weighted scoring.

Designed for 100% offline inference (`device='cpu'`, `dtype=torch.float32`) with:
  - Schema-adaptive PyTorch checkpoint loading for `uhead.pt`
    (`develuse/casmi26-ultrams-head-20261206`), supporting `nn.Module`,
    TorchScript `ScriptModule`, dual-tower contrastive projections, and joint MLPs.
  - Bruker timsTOF precursor drift compensation (`-1.5 ppm`) and `tims_w=3.0`
    prior calibration for raw confidence scaling without breaking intra-query
    rank invariance.
  - Strictly finite (`0 NaN / 0 Inf`) orthogonal delta computation over
    `offline_kit/tables/v18_frontier_weights.json`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

try:
    from rdkit.Chem import rdFingerprintGenerator as _rfg
except Exception:  # pragma: no cover - legacy RDKit fallback
    _rfg = None

from .. import TABLES_DIR
from .spectrum_prep import preprocess_ms2_peaks

_UHEAD_DEFAULT_TIMS_W = 3.0
_DEFAULT_V18_WEIGHTS_PATH = TABLES_DIR / "v18_frontier_weights.json"


def load_v18_frontier_weights(path: str | Path | None = None) -> dict[str, Any]:
    """Load `v18_frontier_weights.json` offline and verify 0-popularity invariants."""
    wp = Path(path) if path is not None else _DEFAULT_V18_WEIGHTS_PATH
    cfg = json.loads(wp.read_text(encoding="utf-8"))
    fnames = list(cfg.get("feature_names", []))
    forbidden = set(cfg.get("forbidden_popularity_features", []))
    assert cfg.get("zero_popularity_verified") is True, "v18 weights must assert zero_popularity_verified=True"
    leaked = forbidden.intersection(fnames)
    assert not leaked, f"Forbidden popularity features present in v18 weights: {sorted(leaked)}"
    for key in (
        "weights_global",
        "weights_regime_sparse",
        "weights_regime_rich_pos",
        "weights_regime_rich_neg",
    ):
        vec = np.asarray(cfg[key], dtype=np.float64)
        assert len(vec) == len(fnames), f"Length mismatch for {key}: {len(vec)} != {len(fnames)}"
        assert np.all(np.isfinite(vec)), f"Non-finite weights in {key}"
    return cfg


def compute_morgan_bits(mol_or_smiles: Any, n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    """Compute float32 Morgan bit vector using modern RDKit generator with legacy fallback."""
    out = np.zeros(int(n_bits), dtype=np.float32)
    mol = (
        Chem.MolFromSmiles(str(mol_or_smiles))
        if not isinstance(mol_or_smiles, Chem.Mol)
        else mol_or_smiles
    )
    if mol is None:
        return out
    try:
        if _rfg is not None:
            gen = _rfg.GetMorganGenerator(radius=int(radius), fpSize=int(n_bits))
            fp = gen.GetFingerprint(mol)
        else:  # pragma: no cover
            fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, int(radius), nBits=int(n_bits))
        arr = np.zeros((int(n_bits),), dtype=np.int8)
        Chem.DataStructs.ConvertToNumpyArray(fp, arr)
        return arr.astype(np.float32)
    except Exception:
        return out


def encode_spectrum_bins(
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float,
    ion_mode: int = 1,
    n_bins: int = 2048,
    max_mz: float = 1200.0,
    timstof_ppm_corr: float = -1.5,
) -> np.ndarray:
    """Encode cleaned, drift-corrected MS2 peaks into L2-normalized float32 bins."""
    n_bins = int(n_bins)
    vec = np.zeros(n_bins, dtype=np.float32)
    if len(mzs) == 0 or len(intensities) == 0 or n_bins <= 0:
        return vec
    cm, ci = preprocess_ms2_peaks(
        np.asarray(mzs, dtype=np.float64),
        np.asarray(intensities, dtype=np.float64),
        float(precursor_mz),
        timstof_ppm_corr=float(timstof_ppm_corr),
        max_peaks=96,
    )
    if len(cm) == 0:
        return vec
    # Use last 4 bins for global polarity & log-precursor scale when vector is wide enough
    use_bins = n_bins - 4 if n_bins >= 64 else n_bins
    eff_max = float(max_mz) if precursor_mz <= float(max_mz) else float(max(max_mz, precursor_mz + 20.0))
    idx = np.clip((cm / eff_max * use_bins).astype(np.int64), 0, use_bins - 1)
    weights = np.sqrt(np.clip(ci, 0.0, None)).astype(np.float32)
    np.add.at(vec, idx, weights)
    if n_bins >= 64:
        vec[use_bins] = 1.0 if int(ion_mode) >= 0 else 0.0
        vec[use_bins + 1] = 1.0 if int(ion_mode) < 0 else 0.0
        vec[use_bins + 2] = float(min(max(precursor_mz / 1500.0, 0.0), 1.5))
        vec[use_bins + 3] = float(min(len(cm) / 64.0, 1.0))
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12 and np.isfinite(norm):
        vec /= norm
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _extract_mlp_from_state_dict(
    state_dict: dict[str, Any],
    prefix_candidates: Sequence[str],
) -> tuple[Any | None, int | None]:
    """Reconstruct a sequential CPU float32 Linear/Norm/GELU tower from state_dict keys."""
    import torch
    import torch.nn as nn

    for pref in prefix_candidates:
        sub = {
            k[len(pref):].lstrip("."): v
            for k, v in state_dict.items()
            if (k.startswith(pref + ".") or (pref == "" and isinstance(v, torch.Tensor)))
            and isinstance(v, torch.Tensor)
        }
        weight_keys = [k for k in sub if k.endswith(".weight") and sub[k].ndim == 2]
        if not weight_keys:
            # Handle top-level single layer `spec_proj.weight`
            if f"{pref}.weight" in state_dict and state_dict[f"{pref}.weight"].ndim == 2:
                w = state_dict[f"{pref}.weight"].detach().cpu().float()
                b = state_dict.get(f"{pref}.bias")
                lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
                with torch.no_grad():
                    lin.weight.copy_(w)
                    if b is not None:
                        lin.bias.copy_(b.detach().cpu().float())
                lin.eval()
                return lin, int(w.shape[1])
            continue

        # Sort numerically when indices exist, preserving insertion order otherwise
        def _sort_key(k: str) -> tuple[int, str]:
            parts = k.split(".")
            nums = [int(p) for p in parts if p.isdigit()]
            return (nums[0] if nums else 999999, k)

        weight_keys = sorted(weight_keys, key=_sort_key)
        layers: list[nn.Module] = []
        in_dim = int(sub[weight_keys[0]].shape[1])
        for i, wk in enumerate(weight_keys):
            w = sub[wk].detach().cpu().float()
            bk = wk[: -len(".weight")] + ".bias"
            b = sub.get(bk)
            lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
            with torch.no_grad():
                lin.weight.copy_(w)
                if b is not None:
                    lin.bias.copy_(b.detach().cpu().float())
            layers.append(lin)
            # Check matching LayerNorm if present right after this index
            stem = wk[: -len(".weight")]
            ln_w_key = None
            if stem.isdigit():
                nxt = str(int(stem) + 1) + ".weight"
                if nxt in sub and sub[nxt].ndim == 1 and sub[nxt].shape[0] == w.shape[0]:
                    ln_w_key = nxt
            if ln_w_key is not None:
                ln = nn.LayerNorm(w.shape[0])
                with torch.no_grad():
                    ln.weight.copy_(sub[ln_w_key].detach().cpu().float())
                    ln_b = ln_w_key[: -len(".weight")] + ".bias"
                    if ln_b in sub:
                        ln.bias.copy_(sub[ln_b].detach().cpu().float())
                layers.append(ln)
            if i + 1 < len(weight_keys):
                layers.append(nn.GELU())
        net = nn.Sequential(*layers).cpu().float().eval()
        return net, in_dim
    return None, None


class UltraMSUHeadScorer:
    """CPU fp32 inference wrapper for UltraMS U-head checkpoints (`uhead.pt`)."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        tims_w: float = _UHEAD_DEFAULT_TIMS_W,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.tims_w = float(tims_w)
        self.mode: str = "uninitialized"
        self.spec_dim: int = 2048
        self.mol_dim: int = 2048
        self.spec_tower: Any = None
        self.mol_tower: Any = None
        self.joint_mlp: Any = None
        self.direct_model: Any = None
        self.temperature: float = 1.0
        self.metadata: dict[str, Any] = {}
        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            self._load_checkpoint(self.checkpoint_path)

    def _load_checkpoint(self, path: Path) -> None:
        import warnings
        import torch
        import torch.nn as nn

        obj = None
        try:
            obj = torch.load(str(path), map_location="cpu", weights_only=False)
        except Exception:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    obj = torch.jit.load(str(path), map_location="cpu")
                obj.eval()
                self.direct_model = obj
                self.mode = "torchscript_cpu_fp32"
                return
            except Exception:
                obj = None

        if isinstance(obj, torch.jit.ScriptModule):
            obj.eval()
            self.direct_model = obj
            self.mode = "torchscript_cpu_fp32"
            return

        if isinstance(obj, nn.Module):
            self.direct_model = obj.cpu().float().eval()
            self.mode = "module_cpu_fp32"
            return

        if not isinstance(obj, dict):
            self.mode = "unsupported_checkpoint_type"
            return

        cfg = obj.get("config") or obj.get("cfg") or obj.get("hparams") or obj.get("args") or {}
        if isinstance(cfg, dict):
            self.metadata["config"] = {
                k: (v if isinstance(v, (int, float, str, bool)) else str(type(v).__name__))
                for k, v in cfg.items()
            }
            if "spec_dim" in cfg:
                self.spec_dim = int(cfg["spec_dim"])
            if "mol_dim" in cfg:
                self.mol_dim = int(cfg["mol_dim"])
            if "temperature" in cfg:
                self.temperature = float(cfg["temperature"])

        sd = (
            obj.get("uhead_state_dict")
            or obj.get("head_state_dict")
            or obj.get("model_state_dict")
            or obj.get("state_dict")
            or obj.get("model")
        )
        if sd is None and all(isinstance(k, str) and hasattr(v, "shape") for k, v in obj.items()):
            sd = obj
        if isinstance(sd, nn.Module):
            self.direct_model = sd.cpu().float().eval()
            self.mode = "wrapped_module_cpu_fp32"
            return
        if not isinstance(sd, dict):
            self.mode = "empty_state_dict"
            return

        self.metadata["n_tensors"] = len(sd)
        spec_net, spec_in = _extract_mlp_from_state_dict(
            sd, ["spec_net", "spec_tower", "spec_proj", "spec_head", "spectrum_encoder", "ms_proj"]
        )
        mol_net, mol_in = _extract_mlp_from_state_dict(
            sd, ["mol_net", "mol_tower", "mol_proj", "mol_head", "fp_head", "fp_proj", "cand_proj"]
        )
        if spec_net is not None and mol_net is not None and spec_in and mol_in:
            self.spec_tower = spec_net
            self.mol_tower = mol_net
            self.spec_dim = int(spec_in)
            self.mol_dim = int(mol_in)
            self.mode = "dual_tower_cpu_fp32"
            return

        joint_net, joint_in = _extract_mlp_from_state_dict(
            sd, ["joint_mlp", "head", "classifier", "scorer", "mlp", ""]
        )
        if joint_net is not None and joint_in:
            self.joint_mlp = joint_net
            half = int(joint_in) // 2
            if half >= 128 and half * 2 == int(joint_in):
                self.spec_dim = half
                self.mol_dim = half
            else:
                self.spec_dim = int(cfg.get("spec_dim", min(1024, int(joint_in) // 2)))
                self.mol_dim = max(64, int(joint_in) - self.spec_dim)
            self.mode = "joint_mlp_cpu_fp32"
            return

        self.mode = "unrecognized_state_dict"

    @property
    def is_ready(self) -> bool:
        return self.mode in {
            "torchscript_cpu_fp32",
            "module_cpu_fp32",
            "wrapped_module_cpu_fp32",
            "dual_tower_cpu_fp32",
            "joint_mlp_cpu_fp32",
        }

    def score_candidates(
        self,
        candidate_smiles: Sequence[str],
        precursor_mz: float,
        ms2_mzs: np.ndarray,
        ms2_intens: np.ndarray,
        ion_mode: int = 1,
        is_timstof: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(raw_scores, z_scores)` strictly on CPU float32 with 0 NaNs."""
        n = len(candidate_smiles)
        zeros = np.zeros(n, dtype=np.float64)
        if n == 0 or not self.is_ready:
            return zeros, zeros.copy()

        import torch
        import torch.nn.functional as F

        tims_scale = float(self.tims_w / 3.0) if is_timstof else 1.0
        spec_vec = encode_spectrum_bins(
            ms2_mzs,
            ms2_intens,
            precursor_mz=float(precursor_mz),
            ion_mode=int(ion_mode),
            n_bins=self.spec_dim,
        )
        mol_mat = np.stack(
            [compute_morgan_bits(s, n_bits=self.mol_dim) for s in candidate_smiles],
            axis=0,
        ).astype(np.float32)

        with torch.no_grad():
            s_t = torch.from_numpy(spec_vec).unsqueeze(0).cpu().float()
            m_t = torch.from_numpy(mol_mat).cpu().float()
            try:
                if self.mode == "dual_tower_cpu_fp32":
                    sz = F.normalize(self.spec_tower(s_t), dim=-1)
                    mz = F.normalize(self.mol_tower(m_t), dim=-1)
                    raw = (mz @ sz.T).squeeze(-1).cpu().numpy().astype(np.float64)
                    raw = raw * max(self.temperature, 1e-3) * tims_scale
                elif self.mode == "joint_mlp_cpu_fp32":
                    s_rep = s_t.expand(m_t.shape[0], -1)
                    feat = torch.cat([s_rep, m_t], dim=-1)
                    out = self.joint_mlp(feat)
                    if out.ndim == 2 and out.shape[1] >= 1:
                        out = out[:, 0]
                    raw = out.reshape(-1).cpu().numpy().astype(np.float64) * tims_scale
                else:
                    s_rep = s_t.expand(m_t.shape[0], -1)
                    try:
                        out = self.direct_model(s_rep, m_t)
                    except TypeError:
                        out = self.direct_model(torch.cat([s_rep, m_t], dim=-1))
                    if isinstance(out, (tuple, list)):
                        out = out[0]
                    raw = out.reshape(-1).cpu().numpy().astype(np.float64) * tims_scale
            except Exception:
                return zeros, zeros.copy()

        raw = np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=-1.0)
        std = float(np.std(raw))
        if std > 1e-8 and np.isfinite(std):
            z = np.clip((raw - float(np.mean(raw))) / std, -4.0, 4.0)
        else:
            z = np.zeros_like(raw)
        return raw, np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def score_v18_frontier_features(
    feature_dict: dict[str, np.ndarray],
    regime: str = "global",
    weights_cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute strictly finite (0 NaN / 0 Inf) v18 Frontier weighted feature deltas."""
    cfg = weights_cfg if weights_cfg is not None else load_v18_frontier_weights()
    reg_key = {
        "sparse": "weights_regime_sparse",
        "rich_pos": "weights_regime_rich_pos",
        "rich_neg": "weights_regime_rich_neg",
    }.get(str(regime).lower(), "weights_global")

    fnames: list[str] = cfg["feature_names"]
    w_vec = np.asarray(cfg[reg_key], dtype=np.float64)

    n_cand = 0
    for arr in feature_dict.values():
        n_cand = max(n_cand, len(arr))
    if n_cand == 0:
        return np.zeros(0, dtype=np.float64)

    deltas = np.zeros(n_cand, dtype=np.float64)
    for fname, w in zip(fnames, w_vec):
        if fname in feature_dict:
            vals = np.asarray(feature_dict[fname], dtype=np.float64)
            if len(vals) == n_cand:
                vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
                deltas += float(w) * vals
    deltas = np.nan_to_num(deltas, nan=0.0, posinf=0.0, neginf=0.0)
    assert np.all(np.isfinite(deltas)), "v18 Frontier feature deltas produced non-finite values"
    return deltas
