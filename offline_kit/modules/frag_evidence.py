"""Topological <=2-Bond Cleavage EvidenceRank & Ring-Cleavage (RDA) Scorer (100% Offline).

Inspired by MS2Forge EvidenceRank (2026) and the 241-isomer MetFrag-lite ablation (+0.065 MRR):
separates same-formula structural isomers that `subformula_feasibility` treats identically by
enumerating actual connected subgraph fragments produced by:
  - 0 cleavages (intact molecule)
  - 1-bond cleavages (acyclic bridges, weight = 1.0)
  - 2-bond cleavages (acyclic bond pairs AND 2-bond intra-ring Retro-Diels-Alder / sugar
    cleavage pairs, weight = 0.60)
and matching observed MS2 fragment ions across adduct-specific carriers + H rearrangements [-2..+3].
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from rdkit import Chem

from .subformula_feasibility import _ELEM_MASS, _H_MASS, _candidate_ion_shifts
from .smiles_validation import tautomer_metric_key


_SECONDARY_LOSSES: tuple[tuple[tuple[tuple[str, int], ...], float], ...] = (
    ((("O", 1),), 18.010565),           # -H2O
    ((("O", 1),), 27.994915),           # -CO
    ((("O", 2),), 43.989829),           # -CO2
    ((("N", 1),), 17.026549),           # -NH3
    ((("F", 1),), 20.006228),           # -HF
    ((("Cl", 1),), 35.976678),          # -HCl
    ((("S", 1), ("O", 3)), 79.956815),  # -SO3 (sulfate / sulfonate)
    ((("S", 1), ("O", 4)), 97.967379),  # -H2SO4 (sulfate ester elimination)
    ((("P", 1), ("O", 4)), 97.976896),  # -H3PO4 (phosphate)
    ((("C", 1), ("O", 1)), 15.023475),  # -CH3 (methoxy radical loss)
    ((("C", 1), ("N", 1)), 15.023475),  # -CH3 (N-methyl radical loss)
    ((("C", 1), ("O", 1)), 32.026215),  # -CH3OH (methyl ester / methoxy loss)
    ((("C", 2), ("O", 1)), 28.031300),  # -C2H4 (ethyl ester / ether elimination)
    ((("C", 2), ("O", 1)), 42.010565),  # -C2H2O (acetyl ketene loss)
    ((("C", 6), ("O", 5)), 162.052824), # -C6H10O5 (hexose sugar elimination)
    ((("C", 6), ("O", 6)), 176.032088), # -C6H8O6 (glucuronide elimination)
)


@lru_cache(maxsize=8192)
def _enumerate_bond_cleavage_masses(
    smiles_or_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[tuple[float, float], ...]] | None:
    """Enumerate sorted unique neutral masses for (<=1 cut, lvl1-NL, 2 cuts) + complementary 1-cut/RDA pairs."""
    mol = Chem.MolFromSmiles(smiles_or_key)
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > 70:
        return None
    n_atoms = mol.GetNumAtoms()
    atom_masses = np.zeros(n_atoms, dtype=np.float64)
    elem_counts: dict[str, int] = {}
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_atoms)]
    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        if sym not in _ELEM_MASS:
            return None
        elem_counts[sym] = elem_counts.get(sym, 0) + 1
        atom_masses[i] = _ELEM_MASS[sym] + float(atom.GetTotalNumHs()) * _H_MASS
    total_mass = float(np.sum(atom_masses))
    if total_mass <= 0.0:
        return None

    edges: list[tuple[int, int, bool]] = []
    for b in mol.GetBonds():
        u = int(b.GetBeginAtomIdx())
        v = int(b.GetEndAtomIdx())
        eid = len(edges)
        in_ring = bool(b.IsInRing())
        edges.append((u, v, in_ring))
        adj[u].append((v, eid))
        adj[v].append((u, eid))

    lvl1_masses: list[float] = [total_mass]
    lvl2_masses: list[float] = []
    comp_pairs: list[tuple[float, float]] = []

    # 1. Acyclic (bridge) 1-bond cleavages via BFS component split; store subtree bitmasks for O(1) 2-acyclic pairs
    acyclic_eids = [eid for eid, (_, _, ir) in enumerate(edges) if not ir]
    acyc_sides: list[tuple[int, float]] = []  # (bitmask_side_u, mass_side_u)
    for eid in acyclic_eids:
        u, v, _ = edges[eid]
        seen_mask = 1 << u
        stack = [u]
        mass_u = float(atom_masses[u])
        while stack:
            cur = stack.pop()
            for nb, ne in adj[cur]:
                if ne == eid:
                    continue
                bit = 1 << nb
                if not (seen_mask & bit):
                    seen_mask |= bit
                    mass_u += float(atom_masses[nb])
                    stack.append(nb)
        if 12.0 <= mass_u < total_mass - 1.0:
            lvl1_masses.append(mass_u)
        rem_m = total_mass - mass_u
        if 12.0 <= rem_m < total_mass - 1.0:
            lvl1_masses.append(rem_m)
        if 18.0 <= mass_u < total_mass - 18.0 and 18.0 <= rem_m < total_mass - 18.0:
            comp_pairs.append((round(mass_u, 6), round(rem_m, 6)))
        acyc_sides.append((seen_mask, mass_u))

    # 1b. Atom-gated secondary small-neutral losses from intact / 1-bond cleavage fragments
    active_losses = [
        loss_m
        for reqs, loss_m in _SECONDARY_LOSSES
        if all(elem_counts.get(el, 0) >= min_c for el, min_c in reqs)
    ]
    lvl15_masses: list[float] = []
    if active_losses:
        for bm in set(round(x, 6) for x in lvl1_masses):
            for loss_m in active_losses:
                cand_m = bm - loss_m
                if 18.0 <= cand_m < total_mass - 1.0:
                    lvl15_masses.append(cand_m)

    # 2. Pairs of acyclic bond cleavages -> exact 3-fragment decomposition via bitmask inclusion
    n_acyc = len(acyc_sides)
    for i in range(n_acyc):
        mask_i, m_i = acyc_sides[i]
        for j in range(i + 1, n_acyc):
            mask_j, m_j = acyc_sides[j]
            if (mask_i & mask_j) == mask_j:
                parts = (m_j, m_i - m_j, total_mass - m_i)
            elif (mask_i & mask_j) == mask_i:
                parts = (m_i, m_j - m_i, total_mass - m_j)
            elif (mask_i & mask_j) == 0:
                parts = (m_i, m_j, total_mass - m_i - m_j)
            else:
                parts = (total_mass - m_i, total_mass - m_j, m_i + m_j - total_mass)
            for pm in parts:
                if 12.0 <= pm < total_mass - 1.0:
                    lvl2_masses.append(pm)

    # 3. 2-bond intra-ring cleavages (Retro-Diels-Alder, sugar/lactone/heterocycle ring cuts + RDA complementary pairs!)
    ring_info = mol.GetRingInfo()
    ring_bond_groups = [tuple(rb) for rb in ring_info.BondRings() if 4 <= len(rb) <= 8]
    seen_ring_pairs: set[tuple[int, int]] = set()
    for rb in ring_bond_groups[:8]:
        m_rb = len(rb)
        for a_i in range(m_rb):
            for b_i in range(a_i + 1, m_rb):
                e1, e2 = int(rb[a_i]), int(rb[b_i])
                pair = (e1, e2) if e1 < e2 else (e2, e1)
                if pair in seen_ring_pairs:
                    continue
                seen_ring_pairs.add(pair)
                if len(seen_ring_pairs) > 220:
                    break
                u1 = edges[e1][0]
                seen_r = 1 << u1
                stack_r = [u1]
                mass_r = float(atom_masses[u1])
                while stack_r:
                    cur = stack_r.pop()
                    for nb, ne in adj[cur]:
                        if ne == e1 or ne == e2:
                            continue
                        bit = 1 << nb
                        if not (seen_r & bit):
                            seen_r |= bit
                            mass_r += float(atom_masses[nb])
                            stack_r.append(nb)
                if mass_r < total_mass - 1.0:
                    if mass_r >= 12.0:
                        lvl2_masses.append(mass_r)
                    rem_r = total_mass - mass_r
                    if rem_r >= 12.0:
                        lvl2_masses.append(rem_r)
                    if 18.0 <= mass_r < total_mass - 18.0 and 18.0 <= rem_r < total_mass - 18.0:
                        comp_pairs.append((round(mass_r, 6), round(rem_r, 6)))

    # 3b. Common RDA / 2-bond secondary neutral losses (-H2O, -CO, -CH3) on O-containing scaffolds
    if lvl2_masses and elem_counts.get("O", 0) >= 1:
        rda_sec = [18.010565, 27.994915]
        if elem_counts.get("C", 0) >= 2:
            rda_sec.append(15.023475)
        for rm in set(round(x, 6) for x in lvl2_masses):
            for loss_m in rda_sec:
                cm = rm - loss_m
                if 24.0 <= cm < total_mass - 1.0:
                    lvl15_masses.append(cm)

    a1 = np.unique(np.round(np.asarray(lvl1_masses, dtype=np.float64), 6))
    a1.sort()
    a15 = np.unique(np.round(np.asarray(lvl15_masses, dtype=np.float64), 6)) if lvl15_masses else np.empty(0, dtype=np.float64)
    a15.sort()
    if lvl2_masses:
        a2 = np.unique(np.round(np.asarray(lvl2_masses, dtype=np.float64), 6))
        a2.sort()
    else:
        a2 = np.empty(0, dtype=np.float64)
    uniq_pairs = tuple(sorted(set(comp_pairs)))[:96]
    return a1, a15, a2, uniq_pairs


def _nearest_hit_err(sorted_masses: np.ndarray, target: float, tol: float) -> float | None:
    if len(sorted_masses) == 0 or target <= 0.0:
        return None
    pos = int(np.searchsorted(sorted_masses, target - tol, side="left"))
    best: float | None = None
    if pos < len(sorted_masses):
        d = abs(float(sorted_masses[pos]) - target)
        if d <= tol:
            best = d
    if pos > 0:
        d = abs(float(sorted_masses[pos - 1]) - target)
        if d <= tol and (best is None or d < best):
            best = d
    return best


def score_bond_cleavage_evidence(
    mol_or_smiles: Any,
    precursor_mz: float,
    ms2_mzs: np.ndarray,
    ms2_intens: np.ndarray,
    ion_mode: int = 1,
    adduct: str | None = None,
    tol_da: float = 0.005,
    tol_ppm: float = 12.0,
    w15: float = 0.75,
    w2: float = 0.60,
    frag_cache: dict[str, Any] | None = None,
    cache_key: str | None = None,
) -> dict[str, float]:
    """Score how well a candidate's <=2-bond topological cleavages & complementary pairs explain MS2 peaks."""
    if isinstance(mol_or_smiles, Chem.Mol):
        canon_smi = Chem.MolToSmiles(mol_or_smiles, isomericSmiles=False, canonical=True)
    else:
        mol_tmp = Chem.MolFromSmiles(str(mol_or_smiles or ""))
        if mol_tmp is None:
            return {
                "frag_ev_cov": 0.0,
                "frag_ev_unexp_major": 1.0,
                "frag_ev_top5_hit": 0.0,
                "frag_ev_asym": -1.0,
                "frag_ev_ent_cov": 0.0,
                "frag_ev_comp_pair": 0.0,
                "frag_ev_comp_cov": -0.5,
                "frag_ev_spec": -0.5,
            }
        canon_smi = Chem.MolToSmiles(mol_tmp, isomericSmiles=False, canonical=True)

    ck = cache_key or tautomer_metric_key(canon_smi) or canon_smi
    if frag_cache is not None and ck in frag_cache:
        levels = frag_cache[ck]
    else:
        levels = _enumerate_bond_cleavage_masses(canon_smi)
        if frag_cache is not None:
            frag_cache[ck] = levels

    if levels is None or ms2_mzs is None or len(ms2_mzs) == 0:
        return {
            "frag_ev_cov": 0.0,
            "frag_ev_unexp_major": 0.0,
            "frag_ev_top5_hit": 0.0,
            "frag_ev_asym": 0.0,
            "frag_ev_ent_cov": 0.0,
            "frag_ev_comp_pair": 0.0,
            "frag_ev_comp_cov": 0.0,
            "frag_ev_spec": 0.0,
        }

    mzs_arr = np.asarray(ms2_mzs, dtype=np.float64)
    its_arr = np.asarray(ms2_intens, dtype=np.float64)
    valid = np.isfinite(mzs_arr) & np.isfinite(its_arr) & (mzs_arr > 10.0) & (its_arr > 0.0)
    if precursor_mz > 0.0:
        valid &= np.abs(mzs_arr - float(precursor_mz)) > 0.8
    mzs_arr = mzs_arr[valid]
    its_arr = its_arr[valid]
    if len(mzs_arr) == 0:
        return {
            "frag_ev_cov": 0.0,
            "frag_ev_unexp_major": 0.0,
            "frag_ev_top5_hit": 0.0,
            "frag_ev_asym": 0.0,
            "frag_ev_ent_cov": 0.0,
            "frag_ev_comp_pair": 0.0,
            "frag_ev_comp_cov": 0.0,
            "frag_ev_spec": 0.0,
        }

    a1, a15, a2, comp_pairs = levels
    base_shifts = _candidate_ion_shifts(ion_mode=int(ion_mode), adduct=adduct)
    h_shifts = (0, -1, 1, -2, 2)
    off_pairs: list[tuple[float, float]] = []
    seen_off: set[float] = set()
    for dh in h_shifts:
        h_w = 1.0 if abs(dh) <= 1 else 0.65
        for sh in base_shifts:
            off_v = round(sh + dh * _H_MASS, 7)
            if off_v not in seen_off:
                seen_off.add(off_v)
                off_pairs.append((off_v, h_w))

    tot_it = float(np.sum(its_arr)) + 1e-12
    probs = its_arr / tot_it
    ent_weights = -probs * np.log(np.clip(probs, 1e-12, 1.0))
    tot_ent = float(np.sum(ent_weights)) + 1e-12

    top5_idx = set(np.argsort(-its_arr)[:5].tolist())
    top5_tot = float(np.sum(its_arr[list(top5_idx)])) + 1e-12
    cred_it = 0.0
    spec_it = 0.0
    cred_ent = 0.0
    unexp_maj = 0.0
    top5_hit = 0
    matched_targets: list[tuple[float, float]] = []

    for idx_p, (mz_v, it_v, ew_v) in enumerate(zip(mzs_arr, its_arr, ent_weights)):
        tol = max(float(tol_da), float(mz_v) * float(tol_ppm) * 1e-6)
        tol5 = max(0.002, float(mz_v) * 5.0 * 1e-6)
        hit_w = 0.0
        best_spec = 0.0
        for off, h_w in off_pairs:
            target = float(mz_v) + off
            err = _nearest_hit_err(a1, target, tol)
            if err is not None:
                hit_w = 1.0
                best_spec = h_w * (1.15 if err <= tol5 else 1.0)
                matched_targets.append((target, tol))
                break
        if hit_w == 0.0 and len(a2) > 0:
            for off, h_w in off_pairs:
                target = float(mz_v) + off
                err = _nearest_hit_err(a2, target, tol)
                if err is not None:
                    hit_w = float(w2)
                    best_spec = float(w2) * h_w * (1.15 if err <= tol5 else 1.0)
                    matched_targets.append((target, tol))
                    break
        if hit_w == 0.0 and len(a15) > 0:
            for off, h_w in off_pairs:
                target = float(mz_v) + off
                err = _nearest_hit_err(a15, target, tol)
                if err is not None:
                    hit_w = float(w15)
                    best_spec = float(w15) * h_w * (1.15 if err <= tol5 else 1.0)
                    break
        if hit_w > 0.0:
            cred_it += float(it_v) * hit_w
            spec_it += float(it_v) * best_spec
            cred_ent += float(ew_v) * hit_w
            if idx_p in top5_idx:
                top5_hit += 1
        elif idx_p in top5_idx:
            unexp_maj += float(it_v)

    comp_hits = 0
    if comp_pairs and matched_targets:
        for mu, mv in comp_pairs:
            has_u = any(abs(t - mu) <= tl for t, tl in matched_targets)
            if has_u and any(abs(t - mv) <= tl for t, tl in matched_targets):
                comp_hits += 1
    comp_pair_score = float(min(1.0, comp_hits / 2.0)) if comp_pairs else 0.0

    cov = float(cred_it / tot_it)
    ent_cov = float(cred_ent / tot_ent) if tot_ent > 1e-9 else cov
    unexp_frac = float(unexp_maj / top5_tot)
    top5_hit_frac = float(top5_hit / max(1, len(top5_idx)))
    asym = float(cov - 1.15 * unexp_frac)
    comp_cov = float(0.55 * ent_cov + 0.45 * comp_pair_score - 0.50 * unexp_frac)
    comp_pen = 1.0 + 0.12 * float(np.log1p(len(a1) + 0.5 * len(a2)))
    frag_spec = float((spec_it / tot_it) / comp_pen - 0.85 * unexp_frac)
    return {
        "frag_ev_cov": cov,
        "frag_ev_unexp_major": unexp_frac,
        "frag_ev_top5_hit": top5_hit_frac,
        "frag_ev_asym": asym,
        "frag_ev_ent_cov": ent_cov,
        "frag_ev_comp_pair": comp_pair_score,
        "frag_ev_comp_cov": comp_cov,
        "frag_ev_spec": frag_spec,
    }


def compute_isotope_m2_match(candidate_smiles: list[str], m2_strength: float) -> np.ndarray:
    """Zero-pop Cl/Br/S M+2 fragment isotope compatibility vector across candidates."""
    n = len(candidate_smiles)
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or float(m2_strength) < 0.25:
        return out
    w = min(1.0, float(m2_strength))
    for i, smi in enumerate(candidate_smiles):
        mol = Chem.MolFromSmiles(str(smi or ""))
        if mol is None:
            continue
        atoms = {a.GetAtomicNum() for a in mol.GetAtoms()}
        if 17 in atoms or 35 in atoms:
            out[i] = 0.35 * w
        elif 16 in atoms:
            out[i] = 0.12 * w
        else:
            out[i] = -0.15 * w
    return out
