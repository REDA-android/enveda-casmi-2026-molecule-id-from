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
        ("dehydration", -18.010565, "[CX4:1]([OX2H1])[CX4;H1,H2:2]>>[C:1]=[C:2]"),
        ("hydrogenation", 2.015650, "[C:1]=[C:2]>>[C:1][C:2]"),
        ("dehydrogenation", -2.015650, "[CX4;H1,H2:1]-[CX4;H1,H2:2]>>[C:1]=[C:2]"),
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


def _generate_gems_regioisomers(mol: Chem.Mol, max_out: int = 12) -> list[str]:
    """Generate formula-preserving aromatic substituent-shift isomers (GEMS-inspired 1-hop edits)."""
    if mol is None or mol.GetNumAtoms() > 75:
        return []
    arom_chs = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetIsAromatic() and a.GetSymbol() == "C" and a.GetTotalNumHs() >= 1
    ]
    if not arom_chs:
        return []

    mobile_substs: list[tuple[int, int, int]] = []  # (nbr_idx, term_idx, atomic_num)
    for a in mol.GetAtoms():
        if a.GetDegree() != 1:
            continue
        anu = int(a.GetAtomicNum())
        if anu not in (8, 9, 17, 35, 6):
            continue
        if a.GetTotalNumHs() != {"6": 3, "8": 1, "9": 0, "17": 0, "35": 0}[str(anu)]:
            continue
        nbr = a.GetNeighbors()[0]
        if nbr.GetIsAromatic() and nbr.GetSymbol() == "C":
            mobile_substs.append((nbr.GetIdx(), a.GetIdx(), anu))
    if not mobile_substs:
        return []

    seen: set[str] = set()
    out: list[str] = []
    base_can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    seen.add(base_can)
    for src_nbr, term_idx, anu in mobile_substs[:4]:
        for dst_idx in arom_chs:
            if dst_idx == src_nbr:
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
                        return out
            except Exception:
                continue
    return out


class Class3DeNovoGenerator:
    """Offline loader/decoder wrapper for `aideesis/casmi26-dn-model-v1` (`dnv1_best.pt`)."""

    def __init__(self, checkpoint_path: str | Path | None = None, device: str = "cpu") -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = str(device)
        self.mode: str = "uninitialized"
        self.model: Any = None
        self.vocab: dict[str, Any] = {}
        self.id_to_tok: dict[int, str] = {}
        self.config: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            self._load_checkpoint(self.checkpoint_path)

    def _load_adjacent_vocab(self, path: Path) -> None:
        if self.vocab:
            return
        for cand_name in ("vocab.json", "tokenizer.json", "itos.json", "dn_vocab.json"):
            vp = path.parent / cand_name
            if vp.is_file():
                try:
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
            raw_v = obj.get("vocab") or obj.get("itos") or obj.get("tokenizer") or {}
            if isinstance(raw_v, (dict, list)):
                self.vocab = raw_v if isinstance(raw_v, dict) else {str(i): t for i, t in enumerate(raw_v)}
                self.id_to_tok = _normalize_id_to_tok(raw_v)
            self._load_adjacent_vocab(path)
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
        for ana_s in list(analogue_smiles)[:8]:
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
                    for pt in prods[:6]:
                        pm = pt[0]
                        Chem.SanitizeMol(pm)
                        ps = Chem.MolToSmiles(pm, isomericSmiles=True, canonical=True)
                        if "." not in ps:
                            raw_pool.append(ps)
                except Exception:
                    continue

        for seed_s in list(seed_smiles)[:3]:
            mol_s = Chem.MolFromSmiles(str(seed_s or ""))
            if mol_s is None:
                continue
            m_s = float(rdMolDescriptors.CalcExactMolWt(mol_s))
            if abs(m_s - m_target) <= max(0.05, m_target * max(float(ppm_tol), 25.0) * 1e-6):
                raw_pool.extend(_generate_gems_regioisomers(mol_s, max_out=12))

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
