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
from rdkit.Chem import MACCSkeys, rdMolDescriptors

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


def compute_mol_features(mol_or_smiles: Any, n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    """Compute Morgan bits or Morgan+MACCS167 concatenation matching checkpoint `mol_dim`."""
    n_bits = int(n_bits)
    if n_bits > 512 and (n_bits - 167) in (512, 1024, 2048, 4096):
        m_bits = n_bits - 167
        mol = (
            Chem.MolFromSmiles(str(mol_or_smiles))
            if not isinstance(mol_or_smiles, Chem.Mol)
            else mol_or_smiles
        )
        morg = compute_morgan_bits(mol, n_bits=m_bits, radius=radius)
        mac = np.zeros((167,), dtype=np.float32)
        if mol is not None:
            try:
                mfp = MACCSkeys.GenMACCSKeys(mol)
                arr = np.zeros((167,), dtype=np.int8)
                Chem.DataStructs.ConvertToNumpyArray(mfp, arr)
                mac = arr.astype(np.float32)
            except Exception:
                pass
        return np.concatenate([morg, mac], axis=0).astype(np.float32)
    return compute_morgan_bits(mol_or_smiles, n_bits=n_bits, radius=radius)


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


def _make_activation(act_name: str = "gelu"):
    import torch.nn as nn

    a = str(act_name or "gelu").lower()
    if a == "relu":
        return nn.ReLU()
    if a in ("silu", "swish"):
        return nn.SiLU()
    return nn.GELU()


def _build_sequential_from_sub(
    sub: dict[str, Any],
    activation: str = "gelu",
) -> tuple[Any | None, int | None]:
    import torch
    import torch.nn as nn

    weight_keys = [k for k in sub if k.endswith(".weight") and isinstance(sub[k], torch.Tensor) and sub[k].ndim == 2]
    if not weight_keys:
        return None, None

    def _sort_key(k: str) -> tuple[int, str]:
        parts = k.split(".")
        nums = [int(p) for p in parts if p.isdigit()]
        return (nums[0] if nums else 999999, k)

    weight_keys = sorted(weight_keys, key=_sort_key)
    layers: list[nn.Module] = []
    in_dim = int(sub[weight_keys[0]].shape[1])
    prev_out: int | None = None
    for i, wk in enumerate(weight_keys):
        w = sub[wk].detach().cpu().float()
        if prev_out is not None and int(w.shape[1]) != prev_out:
            return None, None
        bk = wk[: -len(".weight")] + ".bias"
        b = sub.get(bk)
        lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
        with torch.no_grad():
            lin.weight.copy_(w)
            if b is not None and isinstance(b, torch.Tensor):
                lin.bias.copy_(b.detach().cpu().float())
        layers.append(lin)
        prev_out = int(w.shape[0])

        stem = wk[: -len(".weight")]
        stem_parts = stem.split(".")
        if stem_parts[-1].isdigit():
            nxt_stem = ".".join([*stem_parts[:-1], str(int(stem_parts[-1]) + 1)])
            rm_k = f"{nxt_stem}.running_mean"
            rv_k = f"{nxt_stem}.running_var"
            nw_k = f"{nxt_stem}.weight"
            nb_k = f"{nxt_stem}.bias"
            if rm_k in sub and rv_k in sub and sub[rm_k].shape[0] == w.shape[0]:
                has_aff = (nw_k in sub) and (sub[nw_k].ndim == 1) and (sub[nw_k].shape[0] == w.shape[0])
                bn = nn.BatchNorm1d(w.shape[0], affine=has_aff)
                with torch.no_grad():
                    bn.running_mean.copy_(sub[rm_k].detach().cpu().float())
                    bn.running_var.copy_(sub[rv_k].detach().cpu().float())
                    if has_aff:
                        bn.weight.copy_(sub[nw_k].detach().cpu().float())
                        if nb_k in sub:
                            bn.bias.copy_(sub[nb_k].detach().cpu().float())
                    nt_k = f"{nxt_stem}.num_batches_tracked"
                    if nt_k in sub:
                        bn.num_batches_tracked.copy_(sub[nt_k].detach().cpu())
                layers.append(bn)
            elif nw_k in sub and sub[nw_k].ndim == 1 and sub[nw_k].shape[0] == w.shape[0]:
                ln = nn.LayerNorm(w.shape[0])
                with torch.no_grad():
                    ln.weight.copy_(sub[nw_k].detach().cpu().float())
                    if nb_k in sub:
                        ln.bias.copy_(sub[nb_k].detach().cpu().float())
                layers.append(ln)

        if i + 1 < len(weight_keys):
            layers.append(_make_activation(activation))
    net = nn.Sequential(*layers).cpu().float().eval()
    return net, in_dim


def _extract_mlp_from_state_dict(
    state_dict: dict[str, Any],
    prefix_candidates: Sequence[str],
    activation: str = "gelu",
) -> tuple[Any | None, int | None]:
    """Reconstruct a sequential CPU float32 Linear/BatchNorm/LayerNorm tower without cross-tower mixing."""
    import torch
    import torch.nn as nn

    for pref in prefix_candidates:
        if pref == "":
            all_2d = [
                k for k, v in state_dict.items()
                if isinstance(v, torch.Tensor) and k.endswith(".weight") and v.ndim == 2
            ]
            top_groups = {k.split(".")[0] for k in all_2d if len(k.split(".")) >= 3}
            if len(top_groups) > 1:
                continue
            sub = {
                k: v for k, v in state_dict.items()
                if isinstance(v, torch.Tensor) and (len(k.split(".")) <= 2 or len(top_groups) <= 1)
            }
            if len(top_groups) == 1:
                only_p = next(iter(top_groups))
                sub = {k[len(only_p) + 1 :]: v for k, v in sub.items() if k.startswith(only_p + ".")}
            net, in_dim = _build_sequential_from_sub(sub, activation=activation)
            if net is not None:
                return net, in_dim
            continue

        sub = {
            k[len(pref) :].lstrip("."): v
            for k, v in state_dict.items()
            if k.startswith(pref + ".") and isinstance(v, torch.Tensor)
        }
        net, in_dim = _build_sequential_from_sub(sub, activation=activation)
        if net is not None:
            return net, in_dim

        if f"{pref}.weight" in state_dict and isinstance(state_dict[f"{pref}.weight"], torch.Tensor):
            w = state_dict[f"{pref}.weight"]
            if w.ndim == 2:
                w_cpu = w.detach().cpu().float()
                b = state_dict.get(f"{pref}.bias")
                lin = nn.Linear(w_cpu.shape[1], w_cpu.shape[0], bias=b is not None)
                with torch.no_grad():
                    lin.weight.copy_(w_cpu)
                    if b is not None and isinstance(b, torch.Tensor):
                        lin.bias.copy_(b.detach().cpu().float())
                lin.eval()
                return lin, int(w_cpu.shape[1])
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
        self.max_mz: float = 1200.0
        self.activation: str = "gelu"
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
            if "max_mz" in cfg or "mz_max" in cfg:
                self.max_mz = float(cfg.get("max_mz", cfg.get("mz_max", 1200.0)))
            if "activation" in cfg or "act" in cfg:
                self.activation = str(cfg.get("activation") or cfg.get("act") or "gelu").lower()

        sd = (
            obj.get("uhead_state_dict")
            or obj.get("head_state_dict")
            or obj.get("ema_state_dict")
            or obj.get("model_state_dict")
            or obj.get("state_dict")
            or obj.get("state")
            or obj.get("uhead")
            or obj.get("weights")
            or obj.get("params")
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

        if "temperature" not in cfg and "logit_scale" in sd and isinstance(sd["logit_scale"], torch.Tensor):
            try:
                ls = float(sd["logit_scale"].detach().cpu().float().item())
                self.temperature = float(min(100.0, max(1e-2, math.exp(ls))))
            except Exception:
                pass

        self.metadata["n_tensors"] = len(sd)
        top_prefixes: list[str] = []
        for k, v in sd.items():
            if isinstance(v, torch.Tensor) and "." in k:
                p = k.split(".")[0]
                if p not in top_prefixes:
                    top_prefixes.append(p)

        auto_spec_prefs = [p for p in top_prefixes if any(t in p.lower() for t in ("spec", "ms", "mz"))]
        auto_mol_prefs = [p for p in top_prefixes if any(t in p.lower() for t in ("mol", "fp", "cand", "chem", "struct"))]
        spec_net, spec_in = _extract_mlp_from_state_dict(
            sd,
            ["spec_net", "spec_tower", "spec_proj", "spec_head", "spectrum_encoder", "spec_encoder", "ms_proj", *auto_spec_prefs],
            activation=self.activation,
        )
        mol_net, mol_in = _extract_mlp_from_state_dict(
            sd,
            ["mol_net", "mol_tower", "mol_proj", "mol_head", "mol_encoder", "fp_head", "fp_proj", "cand_proj", *auto_mol_prefs],
            activation=self.activation,
        )
        if spec_net is not None and mol_net is not None and spec_in and mol_in:
            self.spec_tower = spec_net
            self.mol_tower = mol_net
            self.spec_dim = int(spec_in)
            self.mol_dim = int(mol_in)
            self.mode = "dual_tower_cpu_fp32"
            return

        auto_joint_prefs = [p for p in top_prefixes if any(t in p.lower() for t in ("joint", "uhead", "head", "mlp", "score", "classifier", "net"))]
        joint_net, joint_in = _extract_mlp_from_state_dict(
            sd,
            ["joint_mlp", "head", "classifier", "scorer", "mlp", *auto_joint_prefs, ""],
            activation=self.activation,
        )
        if joint_net is not None and joint_in:
            self.joint_mlp = joint_net
            if "spec_dim" in cfg and "mol_dim" in cfg and int(cfg["spec_dim"]) + int(cfg["mol_dim"]) == int(joint_in):
                self.spec_dim = int(cfg["spec_dim"])
                self.mol_dim = int(cfg["mol_dim"])
            else:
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
        timstof_ppm_corr: float = -1.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(raw_scores, z_scores)` strictly on CPU float32 with 0 NaNs."""
        n = len(candidate_smiles)
        zeros = np.zeros(n, dtype=np.float64)
        if n == 0 or not self.is_ready:
            return zeros, zeros.copy()

        import torch
        import torch.nn.functional as F

        tims_scale = (
            min(1.35, 1.0 + 0.08 * max(0.0, float(self.tims_w) - 1.0))
            if is_timstof
            else 0.85
        )
        spec_vec = encode_spectrum_bins(
            ms2_mzs,
            ms2_intens,
            precursor_mz=float(precursor_mz),
            ion_mode=int(ion_mode),
            n_bins=self.spec_dim,
            max_mz=self.max_mz,
            timstof_ppm_corr=float(timstof_ppm_corr),
        )
        mol_mat = np.stack(
            [compute_mol_features(s, n_bits=self.mol_dim) for s in candidate_smiles],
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


def score_multi_adduct_ultrams(
    scorer: UltraMSUHeadScorer,
    candidate_smiles: Sequence[str],
    adduct_spectra: Sequence[tuple[float, np.ndarray, np.ndarray, int, bool, float]],
    timstof_ppm_corr: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score multiple adduct groups for one molecule and return (primary_raw, primary_z, multi_adduct_z).

    Each item in `adduct_spectra` is `(precursor_mz, mzs, intens, ion_mode, is_timstof, quality_weight)`,
    ordered primary-first. Weights Bruker timsTOF spectra by `scorer.tims_w` (`3.0`) relative to
    non-timsTOF (`1.0`) when >=2 adduct groups exist.
    """
    n = len(candidate_smiles)
    zeros = np.zeros(n, dtype=np.float64)
    if n == 0 or not adduct_spectra or not scorer.is_ready:
        return zeros, zeros.copy(), zeros.copy()

    raw_0, z_0 = scorer.score_candidates(
        candidate_smiles,
        precursor_mz=float(adduct_spectra[0][0]),
        ms2_mzs=adduct_spectra[0][1],
        ms2_intens=adduct_spectra[0][2],
        ion_mode=int(adduct_spectra[0][3]),
        is_timstof=bool(adduct_spectra[0][4]),
        timstof_ppm_corr=float(timstof_ppm_corr),
    )
    if len(adduct_spectra) == 1:
        return raw_0, z_0, z_0.copy()

    w0 = max(0.1, float(adduct_spectra[0][5])) * (float(scorer.tims_w) if bool(adduct_spectra[0][4]) else 1.0)
    acc_z = z_0 * w0
    acc_w = w0
    for pmz, mzs, its, ion_m, is_t, qw in adduct_spectra[1:3]:
        _, z_g = scorer.score_candidates(
            candidate_smiles,
            precursor_mz=float(pmz),
            ms2_mzs=mzs,
            ms2_intens=its,
            ion_mode=int(ion_m),
            is_timstof=bool(is_t),
            timstof_ppm_corr=float(timstof_ppm_corr),
        )
        w = max(0.1, float(qw)) * (float(scorer.tims_w) if bool(is_t) else 1.0)
        acc_z += w * z_g
        acc_w += w
    multi_z = acc_z / max(acc_w, 1e-12)
    sd = float(np.std(multi_z))
    if sd > 1e-8 and np.isfinite(sd):
        multi_z = np.clip((multi_z - float(np.mean(multi_z))) / sd, -4.0, 4.0)
    else:
        multi_z = z_0.copy()
    return raw_0, z_0, np.nan_to_num(multi_z, nan=0.0, posinf=0.0, neginf=0.0)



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
