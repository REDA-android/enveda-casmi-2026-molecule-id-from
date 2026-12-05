"""Offline In-Process MAGMa 1.3 Fragmentation Engine with Asymmetric Peak Penalty."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np


def init_magma_engine(search_roots: tuple[str, ...] = ("/kaggle/input", "/tmp/casmi_tools")):
    """Load MAGMa 1.3 `fragmentation_py` in-process with zero external DB/lxml dependencies."""
    hits = []
    for root in search_roots:
        rp = Path(root)
        if rp.exists():
            hits = sorted(rp.rglob("fragmentation_py.py"))
            if hits:
                break
    if not hits:
        return None
    mdir = str(hits[0].parent)
    for mod in (
        "lxml",
        "lxml.etree",
        "sqlalchemy",
        "sqlalchemy.ext",
        "sqlalchemy.ext.declarative",
        "sqlalchemy.orm",
        "sqlalchemy.sql",
        "sqlalchemy.types",
    ):
        sys.modules.setdefault(mod, types.ModuleType(mod))
    if mdir not in sys.path:
        sys.path.insert(0, mdir)
    import pars as _m_pars  # type: ignore
    import types as _m_types_mod  # type: ignore

    pkg = types.ModuleType("magma")
    pkg.pars = _m_pars
    pkg.types = _m_types_mod
    sys.modules["magma"] = pkg
    import fragmentation_py as _m_frag  # type: ignore

    return _m_frag


def score_mol_magma_asymmetric(
    frag_mod,
    mol_block: str,
    ion_mode: int,
    peaks_mz: np.ndarray,
    peaks_rel_it: np.ndarray,
    prec_mz: float,
    major_peak_thresh: float = 0.10,
    major_penalty_weight: float = 1.0,
    max_heavy_atoms_mbb2: int = 40,
    max_heavy_atoms_mbb1: int = 65,
    frag_cache: dict[tuple[str, int], object] | None = None,
    cache_key: str | None = None,
) -> dict[str, float] | None:
    """Score candidate with MAGMa 1.3 bond cleavage + asymmetric penalty on unexplained major peaks.

    When `frag_cache` and `cache_key` (e.g. `inchikey14`) are supplied, `FragmentEngine` bond-cleavage
    trees are computed once per unique `(cache_key, ion_mode)` across the entire test batch.
    """
    ck = (str(cache_key), int(ion_mode)) if (frag_cache is not None and cache_key) else None
    if ck is not None and ck in frag_cache:
        fe = frag_cache[ck]
        if fe is None:
            return None
    else:
        fe = None
        try:
            fe_try = frag_mod.FragmentEngine(
                mol=mol_block,
                max_broken_bonds=2,
                max_water_losses=1,
                ionisation_mode=int(ion_mode),
                skip_fragmentation=False,
                molcharge=0,
            )
            if fe_try.accepted() and fe_try.natoms <= max_heavy_atoms_mbb1:
                if fe_try.natoms > max_heavy_atoms_mbb2:
                    fe_try = frag_mod.FragmentEngine(
                        mol=mol_block,
                        max_broken_bonds=1,
                        max_water_losses=1,
                        ionisation_mode=int(ion_mode),
                        skip_fragmentation=False,
                        molcharge=0,
                    )
                if fe_try.accepted():
                    fe_try.generate_fragments()
                    if hasattr(fe_try, "fragment_masses_np"):
                        fe = fe_try
        except (KeyError, ValueError, RuntimeError):
            fe = None
        if ck is not None:
            frag_cache[ck] = fe
        if fe is None:
            return None

    tot_it = float(np.sum(peaks_rel_it))
    if tot_it <= 1e-12:
        return {"magma_bbs": 0.0, "unexplained_major": 0.0, "top5_unexplained_frac": 0.0, "asymmetric_score": 0.0}

    prec_ppm = 1.0 + 12.0e-6
    # Identify indices of top-5 most intense non-precursor peaks (returned as separate CV-weighted feature)
    valid_i = [idx for idx, mz in enumerate(peaks_mz) if abs(float(mz) - float(prec_mz)) >= 0.8]
    top5_set = set(sorted(valid_i, key=lambda idx: -float(peaks_rel_it[idx]))[:5])
    expl_score = 0.0
    unexpl_major_it = 0.0
    top5_unexpl = 0
    for idx, (mz, it) in enumerate(zip(peaks_mz, peaks_rel_it)):
        if abs(float(mz) - float(prec_mz)) < 0.8:
            continue
        hits = fe.find_fragments(float(mz), 0, prec_ppm, 0.004)
        if hits:
            best_bbs = min(float(h[1]) for h in hits)
            expl_score += float(it) / (1.0 + max(0.0, best_bbs))
        else:
            if float(it) >= major_peak_thresh:
                unexpl_major_it += float(it)
            if idx in top5_set:
                top5_unexpl += 1

    bbs = float(expl_score / tot_it)
    unexpl_frac = float(unexpl_major_it / tot_it)
    top5_miss_frac = float(top5_unexpl / max(1, len(top5_set)))
    return {
        "magma_bbs": bbs,
        "unexplained_major": unexpl_frac,
        "top5_unexplained_frac": top5_miss_frac,
        "asymmetric_score": float(bbs - major_penalty_weight * unexpl_frac),
    }
