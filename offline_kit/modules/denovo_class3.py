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

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdChemReactions, rdMolDescriptors

from .adduct_physics import adduct_ppm_error, neutral_mass_from_adduct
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
            adduct=str(adduct),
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


def _normalize_id_to_tok(vocab_obj: Any) -> dict[int, str]:
    id_to_tok: dict[int, str] = {}
    if isinstance(vocab_obj, list):
        for i, tok in enumerate(vocab_obj):
            id_to_tok[int(i)] = str(tok)
    elif isinstance(vocab_obj, dict):
        if "id_to_token" in vocab_obj and isinstance(vocab_obj["id_to_token"], dict):
            vocab_obj = vocab_obj["id_to_token"]
        elif "itos" in vocab_obj and isinstance(vocab_obj["itos"], (list, dict)):
            return _normalize_id_to_tok(vocab_obj["itos"])
        elif "vocab" in vocab_obj and isinstance(vocab_obj["vocab"], (list, dict)):
            return _normalize_id_to_tok(vocab_obj["vocab"])
        for k, v in vocab_obj.items():
            if isinstance(v, int):
                id_to_tok[int(v)] = str(k)
            elif str(k).isdigit():
                id_to_tok[int(k)] = str(v)
    return id_to_tok


@lru_cache(maxsize=1)
def _compiled_class3_reactions() -> list[tuple[str, float, Any]]:
    """Exact-mass biochemical transformation SMARTS rules for Class-3 analogue editing."""
    specs = [
        ("O_methylation", 14.015650, "[OX2H1:1]>>[O:1]C"),
        ("N_methylation", 14.015650, "[NX3;H1,H2;!$(NC=O):1]>>[N:1]C"),
        ("O_demethylation", -14.015650, "[OX2:1][CH3]>>[O:1]"),
        ("N_demethylation", -14.015650, "[NX3:1][CH3]>>[N:1]"),
        ("arom_hydroxylation", 15.994915, "[c;H1:1]>>[c:1]O"),
        ("aliph_hydroxylation", 15.994915, "[CX4;H1,H2:1]>>[C:1]O"),
        ("dehydroxylation", -15.994915, "[c,C:1][OX2H1]>>[*:1]"),
        ("O_acetylation", 42.010565, "[OX2H1:1]>>[O:1]C(=O)C"),
        ("N_acetylation", 42.010565, "[NX3;H1,H2:1]>>[N:1]C(=O)C"),
        ("deacetylation", -42.010565, "[O,N:1]C(=O)[CH3]>>[*:1]"),
        ("O_methoxylation", 30.010565, "[c;H1:1]>>[c:1]OC"),
        ("demethoxylation", -30.010565, "[c:1]OC>>[c:1]"),
        ("O_sulfation", 79.956815, "[c,C:1][OX2H1]>>[*:1]OS(=O)(=O)O"),
        ("desulfation", -79.956815, "[c,C:1]OS(=O)(=O)[OX2H1,OX1-]>>[*:1]O"),
        ("O_glucosylation", 162.052824, "[c,C:1][OX2H1]>>[*:1]O[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O"),
        ("deglycosylation", -162.052824, "[c,C:1]OC1OC(CO)C(O)C(O)C1O>>[*:1]O"),
        ("O_glucuronidation", 176.032088, "[c,C:1][OX2H1]>>[*:1]OC1OC(C(=O)O)C(O)C(O)C1O"),
        ("deglucuronidation", -176.032088, "[c,C:1]OC1OC(C(=O)[OX2H1,OX1-])C(O)C(O)C1O>>[*:1]O"),
        ("O_pentosylation", 132.042259, "[c,C:1][OX2H1]>>[*:1]OC1OCC(O)C(O)C1O"),
        ("O_rhamnosylation", 146.057909, "[c,C:1][OX2H1]>>[*:1]OC1OC(C)C(O)C(O)C1O"),
        ("O_malonylation", 86.000394, "[OX2H1:1]>>[O:1]C(=O)CC(=O)O"),
        ("demalonylation", -86.000394, "[O:1]C(=O)CC(=O)[OX2H1,OX1-]>>[*:1]"),
        ("C_prenylation", 68.062600, "[c;H1:1]>>[c:1]CC=C(C)C"),
        ("O_prenylation", 68.062600, "[OX2H1:1]>>[O:1]CC=C(C)C"),
        ("deprenylation", -68.062600, "[c,O:1]CC=C(C)C>>[*:1]"),
        ("O_coumaroylation", 146.036779, "[OX2H1:1]>>[O:1]C(=O)/C=C/c1ccc(O)cc1"),
        ("O_caffeoylation", 162.031694, "[OX2H1:1]>>[O:1]C(=O)/C=C/c1ccc(O)c(O)c1"),
        ("O_feruloylation", 176.047344, "[OX2H1:1]>>[O:1]C(=O)/C=C/c1ccc(O)c(OC)c1"),
        ("O_galloylation", 152.010959, "[OX2H1:1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1"),
        ("dehydration", -18.010565, "[CX4:1]([OX2H1])[CX4;H1,H2:2]>>[C:1]=[C:2]"),
        ("hydration", 18.010565, "[C:1]=[C:2]>>[C:1](O)[C:2]"),
        ("hydrogenation", 2.015650, "[C:1]=[C:2]>>[C:1][C:2]"),
        ("dehydrogenation", -2.015650, "[CX4;H1,H2:1]-[CX4;H1,H2:2]>>[C:1]=[C:2]"),
        ("carboxylation", 43.989829, "[c;H1:1]>>[c:1]C(=O)O"),
        ("decarboxylation", -43.989829, "[c,C:1]C(=O)[OX2H1,OX1-]>>[*:1]"),
        ("formylation", 27.994915, "[c,N,O;H1,H2:1]>>[*:1]C=O"),
        ("ethylation", 28.031300, "[OX2H1:1]>>[O:1]CC"),
        ("C_O_ketone_reduction", 2.015650, "[CX3:1]=[OX1:2]>>[CH1:1][OX2H1:2]"),
        ("CHOH_ketone_oxidation", -2.015650, "[CX4;H1,H2:1][OX2H1:2]>>[C:1]=[O:2]"),
        ("O_sinapoylation", 206.057909, "[OX2H1:1]>>[O:1]C(=O)/C=C/c1cc(OC)c(O)c(OC)c1"),
        ("desinapoylation", -206.057909, "[OX2:1]C(=O)C=Cc1cc(OC)c(O)c(OC)c1>>[OX2H1:1]"),
        ("O_benzoylation", 104.026215, "[OX2H1:1]>>[O:1]C(=O)c1ccccc1"),
        ("debenzoylation", -104.026215, "[OX2:1]C(=O)c1ccccc1>>[OX2H1:1]"),
        ("O_tigloylation", 82.041865, "[OX2H1:1]>>[O:1]C(=O)/C(=C/C)/C"),
        ("O_isovalerylation", 84.057515, "[OX2H1:1]>>[O:1]C(=O)CC(C)C"),
        ("O_rutinosylation", 308.110732, "[OX2H1:1]>>[O:1]C1OC(COC2OC(C)C(O)C(O)C2O)C(O)C(O)C1O"),
        ("derutinosylation", -308.110732, "[OX2:1]C1OC(COC2OC(C)C(O)C(O)C2O)C(O)C(O)C1O>>[OX2H1:1]"),
        ("O_succinylation", 100.016044, "[OX2H1:1]>>[O:1]C(=O)CCC(=O)O"),
        ("chlorination", 33.961028, "[c;H1:1]>>[c:1]Cl"),
        ("dechlorination", -33.961028, "[c,C:1]Cl>>[*:1]"),
        ("methylenation_catechol", 12.000000, "[OX2H1:1]-[c:2]:[c:3]-[OX2H1:4]>>[c:2]1:[c:3]-[O:4]-C-[O:1]-1"),
        ("O_glucosyl_malonylation", 248.053217, "[OX2H1:1]>>[O:1]C1OC(COC(=O)CC(=O)O)C(O)C(O)C1O"),
        ("O_glucosyl_acetylation", 204.063388, "[OX2H1:1]>>[O:1]C1OC(COC(=O)C)C(O)C(O)C1O"),
        ("O_glucosyl_galloylation", 314.063782, "[OX2H1:1]>>[O:1]C1OC(COC(=O)c2cc(O)c(O)c(O)c2)C(O)C(O)C1O"),
        ("hydroxyl_plus_sulfation", 95.951730, "[c;H1:1]>>[c:1]OS(=O)(=O)O"),
        ("hydroxyl_plus_glucuronidation", 192.027003, "[c;H1:1]>>[c:1]OC1OC(C(=O)O)C(O)C(O)C1O"),
        ("hydroxyl_plus_glucosylation", 178.047738, "[c;H1:1]>>[c:1]O[C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O"),
        ("demethyl_plus_ortho_hydroxyl", 1.979265, "[c:1]([OX2:2][CH3]):[c;H1:3]>>[c:1]([OX2H1:2]):[c:3][OX2H1]"),
        ("O_deethylation", -28.031300, "[OX2:1][CH2][CH3]>>[O:1]"),
        ("N_deethylation", -28.031300, "[NX3:1][CH2][CH3]>>[N:1]"),
        ("C_glucosylation", 162.052824, "[c;H1:1]>>[c:1][C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O"),
        ("demethyl_plus_sulfation", 65.941165, "[OX2:1][CH3]>>[O:1]S(=O)(=O)O"),
        ("oxidative_decarboxylation", -27.994915, "[c:1]C(=O)[OX2H1,OX1-]>>[c:1]O"),
    ]
    out: list[tuple[str, float, Any]] = []
    for name, dm, rsmarts in specs:
        try:
            rxn = rdChemReactions.ReactionFromSmarts(rsmarts)
            if rxn is not None:
                out.append((name, float(dm), rxn))
        except Exception:
            continue
    return out


def _generate_gems_regioisomers(mol: Chem.Mol, max_out: int = 16) -> list[str]:
    """Generate formula-preserving aromatic & aliphatic substituent-shift isomers (-OH, -CH3, -OCH3, -NH2, -F/Cl/Br)."""
    if mol is None or mol.GetNumAtoms() > 75:
        return []
    arom_chs = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetIsAromatic() and a.GetSymbol() == "C" and a.GetTotalNumHs() >= 1
    ]
    aliph_chs = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if (not a.GetIsAromatic()) and a.GetSymbol() == "C" and a.GetHybridization() == Chem.HybridizationType.SP3 and a.GetTotalNumHs() >= 1
    ]

    mobile_arom: list[tuple[int, int]] = []   # (arom_c_idx, subst_root_idx)
    mobile_aliph: list[tuple[int, int]] = []  # (aliph_c_idx, subst_root_idx)
    for a in mol.GetAtoms():
        if a.GetIsAromatic() or a.GetIdx() >= mol.GetNumAtoms():
            continue
        nbrs = a.GetNeighbors()
        # Terminal single-atom substituents (-OH, -CH3, -NH2, -F, -Cl, -Br)
        if a.GetDegree() == 1:
            anu = int(a.GetAtomicNum())
            if anu in (6, 7, 8, 9, 17, 35) and a.GetTotalNumHs() == {6: 3, 7: 2, 8: 1, 9: 0, 17: 0, 35: 0}[anu]:
                nbr = nbrs[0]
                if nbr.GetIsAromatic() and nbr.GetSymbol() == "C":
                    mobile_arom.append((nbr.GetIdx(), a.GetIdx()))
                elif (not nbr.GetIsAromatic()) and nbr.GetSymbol() == "C" and anu in (6, 8) and nbr.GetHybridization() == Chem.HybridizationType.SP3:
                    mobile_aliph.append((nbr.GetIdx(), a.GetIdx()))
        # Aromatic methoxy (-OCH3): degree-2 oxygen bonded to one aromatic C and one terminal -CH3
        elif a.GetDegree() == 2 and a.GetAtomicNum() == 8:
            ar_nbrs = [nb for nb in nbrs if nb.GetIsAromatic() and nb.GetSymbol() == "C"]
            me_nbrs = [nb for nb in nbrs if (not nb.GetIsAromatic()) and nb.GetAtomicNum() == 6 and nb.GetDegree() == 1 and nb.GetTotalNumHs() == 3]
            if len(ar_nbrs) == 1 and len(me_nbrs) == 1:
                mobile_arom.append((ar_nbrs[0].GetIdx(), a.GetIdx()))

    seen: set[str] = set()
    out: list[str] = []
    base_can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    seen.add(base_can)

    def _shift_pairs(mobile_list: list[tuple[int, int]], dst_sites: list[int]) -> None:
        if not mobile_list or not dst_sites:
            return
        for src_nbr, term_idx in mobile_list[:6]:
            for dst_idx in dst_sites[:12]:
                if dst_idx == src_nbr or dst_idx == term_idx:
                    continue
                try:
                    rw = Chem.RWMol(mol)
                    rw.RemoveBond(src_nbr, term_idx)
                    rw.AddBond(dst_idx, term_idx, Chem.BondType.SINGLE)
                    cand_mol = rw.GetMol()
                    Chem.SanitizeMol(cand_mol)
                    can = Chem.MolToSmiles(cand_mol, isomericSmiles=True, canonical=True)
                    if "." not in can and can not in seen:
                        seen.add(can)
                        out.append(can)
                        if len(out) >= max_out:
                            return
                except Exception:
                    continue

    _shift_pairs(mobile_arom, arom_chs)
    if len(out) < max_out and len(aliph_chs) >= 2:
        _shift_pairs(mobile_aliph, aliph_chs)
    return out


class Class3DeNovoGenerator:
    """Offline loader/decoder wrapper for `aideesis/casmi26-dn-model-v1` (`dnv1_best.pt`)."""

    def __init__(self, checkpoint_path: str | Path | None = None, device: str = "cpu") -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = str(device)
        self.mode: str = "uninitialized"
        self.model: Any = None
        self.helper_module: Any = None
        self.vocab: dict[str, Any] = {}
        self.id_to_tok: dict[int, str] = {}
        self.config: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            self._load_adjacent_decoder(self.checkpoint_path)
            self._load_checkpoint(self.checkpoint_path)

    def _load_adjacent_decoder(self, path: Path) -> None:
        import importlib.util

        for mod_name in ("decode.py", "inference.py", "dn_model.py", "model.py", "decoder.py", "generate.py"):
            mp = path.parent / mod_name
            if not mp.is_file():
                continue
            try:
                spec = importlib.util.spec_from_file_location(f"_ok_c3_{mp.stem}", str(mp))
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    if any(
                        callable(getattr(mod, fn, None))
                        for fn in ("generate_smiles", "decode_spectrum", "decode", "generate")
                    ):
                        self.helper_module = mod
                        return
            except Exception:
                continue

    def _load_adjacent_vocab(self, path: Path) -> None:
        if self.vocab:
            return
        for cand_name in ("vocab.json", "tokenizer.json", "itos.json", "dn_vocab.json", "alphabet.json", "vocab.txt"):
            vp = path.parent / cand_name
            if vp.is_file():
                try:
                    if vp.suffix == ".txt":
                        toks = [ln.rstrip("\n") for ln in vp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                        if toks:
                            self.vocab = {str(i): t for i, t in enumerate(toks)}
                            self.id_to_tok = {i: t for i, t in enumerate(toks)}
                            return
                    else:
                        raw = json.loads(vp.read_text(encoding="utf-8"))
                        if isinstance(raw, (dict, list)):
                            self.vocab = raw if isinstance(raw, dict) else {str(i): t for i, t in enumerate(raw)}
                            self.id_to_tok = _normalize_id_to_tok(raw)
                            return
                except Exception:
                    continue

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
            self._load_adjacent_vocab(path)
            return

        if isinstance(obj, dict):
            self.config = dict(obj.get("config") or obj.get("hparams") or obj.get("args") or {})
            raw_v = (
                obj.get("vocab")
                or obj.get("itos")
                or obj.get("tokenizer")
                or obj.get("idx2char")
                or obj.get("char2idx")
                or obj.get("token_to_id")
                or obj.get("tokens")
                or obj.get("alphabet")
                or {}
            )
            if isinstance(raw_v, (dict, list)):
                self.vocab = raw_v if isinstance(raw_v, dict) else {str(i): t for i, t in enumerate(raw_v)}
                self.id_to_tok = _normalize_id_to_tok(raw_v)
            self._load_adjacent_vocab(path)
            inner = obj.get("model")
            if isinstance(inner, nn.Module):
                self.model = inner.to(self.device).eval()
                self.mode = "wrapped_nn_module"
                return
            sd = obj.get("ema_state_dict") or obj.get("model_state_dict") or obj.get("model_state") or obj.get("state_dict") or inner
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

    def _try_state_dict_decode(
        self,
        precursor_mz: float,
        ion_mode: int,
        ms2_mzs: np.ndarray,
        ms2_intens: np.ndarray,
    ) -> list[str]:
        """Best-effort greedy token decode if `state_dict_loaded` includes vocab + linear LM head."""
        if not isinstance(self.model, dict) or len(self.id_to_tok) < 12:
            return []
        try:
            import torch
            from .ultrams_uhead import encode_spectrum_bins

            vsize = max(self.id_to_tok.keys()) + 1
            head_w = None
            head_b = None
            for k, v in self.model.items():
                if not isinstance(v, torch.Tensor) or v.ndim != 2:
                    continue
                if v.shape[0] == vsize and any(t in k.lower() for t in ("lm_head", "out", "proj", "head", "fc")):
                    head_w = v.detach().cpu().float()
                    bk = k[: -len(".weight")] + ".bias" if k.endswith(".weight") else ""
                    if bk in self.model and isinstance(self.model[bk], torch.Tensor):
                        head_b = self.model[bk].detach().cpu().float()
                    break
            spec_proj_w = None
            for k, v in self.model.items():
                if isinstance(v, torch.Tensor) and v.ndim == 2 and head_w is not None:
                    if v.shape[0] == head_w.shape[1] and any(t in k.lower() for t in ("spec", "enc", "src")):
                        spec_proj_w = v.detach().cpu().float()
                        break
            if head_w is None or spec_proj_w is None:
                return []
            svec = encode_spectrum_bins(
                ms2_mzs,
                ms2_intens,
                precursor_mz=float(precursor_mz),
                ion_mode=int(ion_mode),
                n_bins=int(spec_proj_w.shape[1]),
            )
            st = torch.from_numpy(svec).float()
            h = torch.tanh(spec_proj_w @ st)
            logits = head_w @ h
            if head_b is not None:
                logits = logits + head_b
            top_ids = torch.topk(logits, min(16, len(logits))).indices.tolist()
            toks = [self.id_to_tok.get(int(idx), "") for idx in top_ids]
            joined = "".join(t for t in toks if t not in {"<pad>", "<bos>", "<eos>", "<unk>", ""})
            return [joined] if joined else []
        except Exception:
            return []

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
        timstof_ppm_corr: float = -1.5,
    ) -> list[dict[str, Any]]:
        """Decode raw candidates (callable checkpoint / embedded seeds) & filter to `<= 12 ppm`."""
        raw_smiles: list[str] = []
        if seed_smiles:
            raw_smiles.extend(str(s) for s in seed_smiles)

        if self.helper_module is not None:
            for fn_name in ("generate_smiles", "decode_spectrum", "decode", "generate"):
                fn = getattr(self.helper_module, fn_name, None)
                if not callable(fn):
                    continue
                try:
                    gen = fn(
                        precursor_mz=float(precursor_mz),
                        adduct=str(adduct),
                        ms2_mzs=np.asarray(ms2_mzs, dtype=np.float32),
                        ms2_intens=np.asarray(ms2_intens, dtype=np.float32),
                        ion_mode=int(ion_mode),
                        num_return_sequences=int(num_return_sequences),
                        checkpoint_path=str(self.checkpoint_path) if self.checkpoint_path else None,
                    )
                    if isinstance(gen, (list, tuple)):
                        raw_smiles.extend(str(x) for x in gen)
                        break
                except TypeError:
                    try:
                        gen = fn(np.asarray(ms2_mzs, dtype=np.float32), np.asarray(ms2_intens, dtype=np.float32), float(precursor_mz))
                        if isinstance(gen, (list, tuple)):
                            raw_smiles.extend(str(x) for x in gen)
                            break
                    except Exception:
                        pass
                except Exception:
                    pass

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
        elif self.mode == "state_dict_loaded":
            raw_smiles.extend(
                self._try_state_dict_decode(precursor_mz, ion_mode, ms2_mzs, ms2_intens)
            )

        return filter_mass_feasible_smiles(
            raw_smiles,
            precursor_mz=float(precursor_mz),
            adduct=str(adduct),
            ms2_mzs=ms2_mzs,
            ms2_intens=ms2_intens,
            ion_mode=int(ion_mode),
            ppm_tol=float(ppm_tol),
            timstof_ppm_corr=float(timstof_ppm_corr),
        )


def synthesize_class3_mass_feasible_candidates(
    precursor_mz: float,
    adduct: str,
    ms2_mzs: np.ndarray,
    ms2_intens: np.ndarray,
    seed_smiles: Sequence[str] = (),
    analogue_smiles: Sequence[str] = (),
    r1_unexplained_major: float = 1.0,
    generator: Class3DeNovoGenerator | None = None,
    ion_mode: int = 1,
    ppm_tol: float = 12.0,
    timstof_ppm_corr: float = -1.5,
    max_candidates: int = 24,
) -> list[dict[str, Any]]:
    """Synthesize Class-3 candidates via De Novo checkpoint + biochemical reaction edits + regioisomer shifts."""
    raw_pool: list[str] = [str(s) for s in seed_smiles if str(s or "").strip()]
    if generator is not None and generator.is_ready:
        for row in generator.generate_candidates(
            precursor_mz=float(precursor_mz),
            adduct=str(adduct),
            ms2_mzs=ms2_mzs,
            ms2_intens=ms2_intens,
            ion_mode=int(ion_mode),
            ppm_tol=float(ppm_tol),
            timstof_ppm_corr=float(timstof_ppm_corr),
        ):
            raw_pool.append(str(row["smiles"]))

    m_target = neutral_mass_from_adduct(
        float(precursor_mz),
        str(adduct),
        timstof_ppm_corr=float(timstof_ppm_corr),
    )
    if m_target is not None and m_target > 0.0:
        dm_tol = max(0.025, float(m_target) * float(ppm_tol) * 2.0e-6)
        rxns = _compiled_class3_reactions()
        for ana_s in list(analogue_smiles)[:12]:
            mol_a = Chem.MolFromSmiles(str(ana_s or ""))
            if mol_a is None:
                continue
            m_a = float(rdMolDescriptors.CalcExactMolWt(mol_a))
            dm = float(m_target) - m_a
            for _, rule_dm, rxn in rxns:
                if abs(dm - rule_dm) > dm_tol:
                    continue
                try:
                    prods = rxn.RunReactants((mol_a,))
                    for pt in prods[:12]:
                        pm = pt[0]
                        Chem.SanitizeMol(pm)
                        ps = Chem.MolToSmiles(pm, isomericSmiles=True, canonical=True)
                        if "." not in ps:
                            raw_pool.append(ps)
                except Exception:
                    continue

        gems_used = 0
        seen_seed_tk: set[str] = set()
        seed_mass_tol = max(0.05, m_target * max(float(ppm_tol), 25.0) * 1e-6)
        for seed_s in list(seed_smiles):
            mol_s = Chem.MolFromSmiles(str(seed_s or ""))
            if mol_s is None:
                continue
            tk_s = tautomer_metric_key(mol_s) or str(seed_s)
            if tk_s in seen_seed_tk:
                continue
            seen_seed_tk.add(tk_s)
            m_s = float(rdMolDescriptors.CalcExactMolWt(mol_s))
            if abs(m_s - m_target) <= seed_mass_tol:
                raw_pool.extend(_generate_gems_regioisomers(mol_s, max_out=16))
                gems_used += 1
                if gems_used >= 6:
                    break

    max_unexp = 0.75
    if np.isfinite(r1_unexplained_major) and float(r1_unexplained_major) < 1.0:
        max_unexp = min(0.75, max(0.25, float(r1_unexplained_major) - 1e-4))

    feasible = filter_mass_feasible_smiles(
        raw_pool,
        precursor_mz=float(precursor_mz),
        adduct=str(adduct),
        ms2_mzs=ms2_mzs,
        ms2_intens=ms2_intens,
        ion_mode=int(ion_mode),
        ppm_tol=float(ppm_tol),
        timstof_ppm_corr=float(timstof_ppm_corr),
        max_unexplained_major=max_unexp,
    )
    if feasible:
        from .adduct_physics import score_adduct_chemical_prior
        from .frag_evidence import score_bond_cleavage_evidence

        for row_f in feasible:
            fe = score_bond_cleavage_evidence(
                row_f["smiles"],
                precursor_mz=float(precursor_mz),
                ms2_mzs=np.asarray(ms2_mzs, dtype=np.float64),
                ms2_intens=np.asarray(ms2_intens, dtype=np.float64),
                ion_mode=int(ion_mode),
                adduct=str(adduct),
            )
            acp = float(score_adduct_chemical_prior(row_f["smiles"], [str(adduct)]))
            row_f["frag_ev_asym"] = float(fe["frag_ev_asym"])
            row_f["adduct_chem_prior"] = acp
            row_f["_rank_score"] = (
                float(row_f["subform_score"])
                + 0.35 * float(fe["frag_ev_asym"])
                + 0.10 * acp
                - 0.005 * float(row_f["ppm_error"])
            )
        feasible.sort(key=lambda r: (-r["_rank_score"], r["ppm_error"]))
    return feasible[: int(max_candidates)]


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
