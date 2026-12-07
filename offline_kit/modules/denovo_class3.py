"""Targeted Class-3 De Novo generator & safe tail injector (Lever C).

Strictly gated by BOTH:
  1. `lib_max < 0.70` (novel / uncatalogued spectral regime), AND
  2. Current Rank-1 fails subformula feasibility (`unexplained_major > 0.50`).

Generated SMILES from `aideesis/casmi26-dn-model-v1` (`dnv1_best.pt`) must pass:
  - RDKit valence + single-component neutral parse,
  - Precursor neutral-mass tolerance `<= 12.0 ppm` (`adduct_ppm_error`),
  - Subformula feasibility scoring (`score_subformula_feasibility`),
  - Tautomer+stereo-stripped InChIKey14 deduplication (`tautomer_metric_key`),
before being injected ONLY at `rank3+` / tail slots without modifying
Ranks 1-2 or any query with a feasible/library-supported Rank-1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .adduct_physics import adduct_ppm_error
from .smiles_validation import tautomer_metric_key, validate_and_dedup_top25
from .subformula_feasibility import score_subformula_feasibility


def should_trigger_denovo(
    lib_max: float,
    r1_unexplained_major: float,
    lib_thresh: float = 0.70,
    unexp_thresh: float = 0.50,
) -> bool:
    """Gate Lever C cleanly: only unknown spectra whose Rank-1 fails subformula check."""
    return (float(lib_max) < float(lib_thresh)) and (float(r1_unexplained_major) > float(unexp_thresh))


def filter_mass_feasible_smiles(
    generated_smiles: Sequence[str],
    precursor_mz: float,
    adduct: str,
    ms2_mzs: np.ndarray,
    ms2_intens: np.ndarray,
    ion_mode: int = 1,
    ppm_tol: float = 12.0,
    timstof_ppm_corr: float = -1.5,
    max_unexplained_major: float = 0.75,
) -> list[dict[str, Any]]:
    """Filter De Novo SMILES for RDKit validity, `<= 12 ppm` mass error, and subformula fit."""
    kept: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for raw_smi in generated_smiles:
        s = str(raw_smi or "").strip()
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        canon = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        if "." in canon:
            continue
        tkey = tautomer_metric_key(mol)
        if not tkey or tkey in seen_keys:
            continue
        exact_mass = float(rdMolDescriptors.CalcExactMolWt(mol))
        ppm_err = adduct_ppm_error(
            exact_mass,
            float(precursor_mz),
            str(adduct),
            timstof_ppm_corr=float(timstof_ppm_corr),
        )
        if ppm_err is None or not np.isfinite(ppm_err) or float(ppm_err) > float(ppm_tol):
            continue
        sf = score_subformula_feasibility(
            mol,
            precursor_mz=float(precursor_mz),
            ms2_mzs=np.asarray(ms2_mzs, dtype=np.float64),
            ms2_intens=np.asarray(ms2_intens, dtype=np.float64),
            ion_mode=int(ion_mode),
            tol_ppm=float(ppm_tol),
        )
        if float(sf["unexplained_major"]) > float(max_unexplained_major):
            continue
        seen_keys.add(tkey)
        kept.append(
            {
                "smiles": canon,
                "tkey": tkey,
                "ppm_error": float(ppm_err),
                "subform_score": float(sf["subform_score"]),
                "subform_cov": float(sf["subform_cov"]),
                "unexplained_major": float(sf["unexplained_major"]),
            }
        )
    kept.sort(key=lambda r: (-r["subform_score"], r["ppm_error"]))
    return kept


class Class3DeNovoGenerator:
    """Offline loader/decoder wrapper for `aideesis/casmi26-dn-model-v1` (`dnv1_best.pt`)."""

    def __init__(self, checkpoint_path: str | Path | None = None, device: str = "cpu") -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = str(device)
        self.mode: str = "uninitialized"
        self.model: Any = None
        self.vocab: dict[str, Any] = {}
        self.config: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            self._load_checkpoint(self.checkpoint_path)

    def _load_checkpoint(self, path: Path) -> None:
        import warnings
        import torch
        import torch.nn as nn

        obj = None
        try:
            obj = torch.load(str(path), map_location=self.device, weights_only=False)
        except Exception:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    obj = torch.jit.load(str(path), map_location=self.device)
                obj.eval()
                self.model = obj
                self.mode = "torchscript"
                return
            except Exception:
                obj = None

        if isinstance(obj, torch.jit.ScriptModule):
            obj.eval()
            self.model = obj
            self.mode = "torchscript"
            return

        if isinstance(obj, nn.Module):
            self.model = obj.to(self.device).eval()
            self.mode = "nn_module"
            return

        if isinstance(obj, dict):
            self.config = dict(obj.get("config") or obj.get("hparams") or obj.get("args") or {})
            self.vocab = dict(obj.get("vocab") or obj.get("itos") or obj.get("tokenizer") or {})
            inner = obj.get("model")
            if isinstance(inner, nn.Module):
                self.model = inner.to(self.device).eval()
                self.mode = "wrapped_nn_module"
                return
            sd = obj.get("model_state_dict") or obj.get("state_dict") or inner
            if isinstance(sd, dict):
                self.model = sd
                self.metadata["n_tensors"] = len(sd)
                self.metadata["keys_sample"] = list(sd.keys())[:8]
                self.mode = "state_dict_loaded"
                return
        self.mode = "unsupported"

    @property
    def is_ready(self) -> bool:
        return self.mode in {"torchscript", "nn_module", "wrapped_nn_module", "state_dict_loaded"}

    def generate_candidates(
        self,
        precursor_mz: float,
        adduct: str,
        ms2_mzs: np.ndarray,
        ms2_intens: np.ndarray,
        ion_mode: int = 1,
        num_return_sequences: int = 16,
        seed_smiles: Sequence[str] | None = None,
        ppm_tol: float = 12.0,
    ) -> list[dict[str, Any]]:
        """Decode raw candidates (callable checkpoint / embedded seeds) & filter to `<= 12 ppm`."""
        raw_smiles: list[str] = []
        if seed_smiles:
            raw_smiles.extend(str(s) for s in seed_smiles)

        if self.model is not None and callable(getattr(self.model, "generate_smiles", None)):
            try:
                gen = self.model.generate_smiles(
                    precursor_mz=float(precursor_mz),
                    adduct=str(adduct),
                    ms2_mzs=np.asarray(ms2_mzs, dtype=np.float32),
                    ms2_intens=np.asarray(ms2_intens, dtype=np.float32),
                    ion_mode=int(ion_mode),
                    num_return_sequences=int(num_return_sequences),
                )
                if isinstance(gen, (list, tuple)):
                    raw_smiles.extend(str(x) for x in gen)
            except Exception:
                pass
        elif self.model is not None and self.mode in {"torchscript", "nn_module", "wrapped_nn_module"}:
            # Handle generic callable sequence decoders taking `(spec_bins, pre_mz)`
            try:
                import torch
                from .ultrams_uhead import encode_spectrum_bins

                svec = encode_spectrum_bins(
                    ms2_mzs,
                    ms2_intens,
                    precursor_mz=float(precursor_mz),
                    ion_mode=int(ion_mode),
                    n_bins=int(self.config.get("spec_dim", 2048)),
                )
                st = torch.from_numpy(svec).unsqueeze(0).to(self.device)
                pt = torch.tensor([[float(precursor_mz)]], dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    out = None
                    for fn_name in ("generate", "decode", "sample"):
                        if callable(getattr(self.model, fn_name, None)):
                            out = getattr(self.model, fn_name)(st, pt)
                            break
                    if isinstance(out, (list, tuple)) and all(isinstance(x, str) for x in out):
                        raw_smiles.extend(out)
            except Exception:
                pass

        return filter_mass_feasible_smiles(
            raw_smiles,
            precursor_mz=float(precursor_mz),
            adduct=str(adduct),
            ms2_mzs=ms2_mzs,
            ms2_intens=ms2_intens,
            ion_mode=int(ion_mode),
            ppm_tol=float(ppm_tol),
        )


def inject_denovo_rank3_tail(
    existing_ranked: Sequence[str],
    feasible_generated: Sequence[str],
    lib_max: float,
    r1_unexplained_major: float,
    top_n: int = 25,
    min_insert_idx: int = 2,
    max_inject: int = 4,
    lib_thresh: float = 0.70,
    unexp_thresh: float = 0.50,
) -> list[str]:
    """Inject De Novo SMILES ONLY at `rank3+`/tail when Class-3 trigger fires, leaving Ranks 1-2 untouched."""
    base_dedup = validate_and_dedup_top25(list(existing_ranked), top_n=int(top_n), lock_rank1=True)
    if not should_trigger_denovo(lib_max, r1_unexplained_major, lib_thresh=lib_thresh, unexp_thresh=unexp_thresh):
        return base_dedup

    existing_keys = {tautomer_metric_key(s) for s in base_dedup}
    novel_gen: list[str] = []
    for smi in feasible_generated:
        tkey = tautomer_metric_key(smi)
        if not tkey or tkey in existing_keys:
            continue
        existing_keys.add(tkey)
        novel_gen.append(str(smi))

    if not novel_gen:
        return base_dedup

    anchor_k = max(int(min_insert_idx), 2)
    if len(base_dedup) <= anchor_k:
        merged = list(base_dedup) + novel_gen[: max(0, int(top_n) - len(base_dedup))]
        return validate_and_dedup_top25(merged, top_n=int(top_n), lock_rank1=True)

    avail_tail_capacity = max(0, int(top_n) - anchor_k)
    n_inj = min(int(max_inject), len(novel_gen), avail_tail_capacity)
    if n_inj <= 0:
        return base_dedup

    if len(base_dedup) + n_inj <= int(top_n):
        merged = list(base_dedup) + novel_gen[:n_inj]
    else:
        keep_head = max(anchor_k, int(top_n) - n_inj)
        merged = list(base_dedup[:keep_head]) + novel_gen[:n_inj]

    return validate_and_dedup_top25(merged, top_n=int(top_n), lock_rank1=True)
