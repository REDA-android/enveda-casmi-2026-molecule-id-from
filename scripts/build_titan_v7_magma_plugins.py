#!/usr/bin/env python3
"""Build CASMI26 TITAN v7-PLUGINS: TITAN v6-B (0.521 + Engine-2 kyuoma45 + DreaMS v7-E2E CSI)
+ Offline MAGMa 1.3 Bond-Cleavage Substructure + Spectral Coverage Reranker (Rank-1 Locked).

Uses the verified `MAGMa 1.3` (`redaelkrouchni2/casmi26-magma-13-offline`, Apache-2.0)
in-process `FragmentEngine` (~3.5 ms/candidate) + intensity-weighted `spectral_coverage`
on Ranks 2-25 ONLY (`Rank-1 STRICTLY LOCKED`, `MAX_SHIFT = 3`, `timsTOF -1.5 ppm` drift-corrected).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

SRC_NB = Path("kaggle/casmi-titan-v6-dreams-safe/casmi_titan_v6_dreams_safe.ipynb")
SRC_META = Path("kaggle/casmi-titan-v6-dreams-safe/kernel-metadata.json")
OUT_DIR = Path("kaggle/casmi-titan-v7-magma")
OUT_NB = OUT_DIR / "casmi_titan_v7_magma.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"

MAGMA_RERANK_CELL = r'''
# ============================================================
# TITAN v7: Offline MAGMa 1.3 Bond-Cleavage + Spectral Coverage
# STRICTLY RANK-1 LOCKED / RANKS 2-25 ONLY / MAX_SHIFT = 3
# ============================================================
import glob as _mg_glob
import math as _mg_math
import os as _mg_os
import sys as _mg_sys
import time as _mg_time
import types as _mg_types
from pathlib import Path as _mg_Path
import numpy as _mg_np
import pandas as _mg_pd


def _init_magma_engine():
    hits = sorted(_mg_Path('/kaggle/input').rglob('fragmentation_py.py'))
    if not hits:
        hits = sorted(_mg_Path('/tmp/casmi_tools').rglob('fragmentation_py.py'))
    if not hits:
        return None
    mdir = str(hits[0].parent)
    for mod in ('lxml', 'lxml.etree', 'sqlalchemy', 'sqlalchemy.ext', 'sqlalchemy.ext.declarative',
                'sqlalchemy.orm', 'sqlalchemy.sql', 'sqlalchemy.types'):
        _mg_sys.modules.setdefault(mod, _mg_types.ModuleType(mod))
    if mdir not in _mg_sys.path:
        _mg_sys.path.insert(0, mdir)
    import pars as _m_pars
    import types as _m_types_mod
    pkg = _mg_types.ModuleType('magma')
    pkg.pars = _m_pars
    pkg.types = _m_types_mod
    _mg_sys.modules['magma'] = pkg
    import fragmentation_py as _m_frag
    return _m_frag


def _score_mol_magma(frag_mod, mb_str, ion_mode, peaks_mz, peaks_it, prec_mz):
    fe = frag_mod.FragmentEngine(
        mol=mb_str,
        max_broken_bonds=2,
        max_water_losses=1,
        ionisation_mode=ion_mode,
        skip_fragmentation=False,
        molcharge=0,
    )
    if not fe.accepted():
        return None
    fe.generate_fragments()
    if not hasattr(fe, 'fragment_masses_np'):
        return None
    tot_it = float(_mg_np.sum(peaks_it))
    if tot_it <= 1e-12:
        return 0.0
    prec_ppm = 1.0 + 12.0e-6
    expl_score = 0.0
    for mz, it in zip(peaks_mz, peaks_it):
        if abs(float(mz) - prec_mz) < 0.8:
            continue
        hits = fe.find_fragments(float(mz), 0, prec_ppm, 0.004)
        if hits:
            best_bbs = min(float(h[1]) for h in hits)
            expl_score += float(it) / (1.0 + max(0.0, best_bbs))
    return expl_score / tot_it


def _apply_magma_v7_rerank():
    t0 = _mg_time.time()
    frag_mod = _init_magma_engine()
    if frag_mod is None:
        print('[magma-v7] MAGMa 1.3 not found; keeping submission.csv unchanged.', flush=True)
        return
    root = _mg_Path(str(globals().get('ROOT', '/kaggle/working')))
    sub_path = root / 'submission.csv'
    test_hits = sorted([p for p in _mg_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                       key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
    if not (sub_path.is_file() and test_hits):
        print('[magma-v7] missing inputs; skipped.', flush=True)
        return

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    ALLOWED_ELEMS = {'C', 'H', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Br', 'I'}

    te = _mg_pd.read_parquet(test_hits[0], columns=['molecule_id', 'ionization_mode', 'base_peak_intensity', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    te['molecule_id'] = te['molecule_id'].astype(str)
    te['bpi'] = _mg_pd.to_numeric(te['base_peak_intensity'], errors='coerce').fillna(0.0)
    te = te.sort_values(['molecule_id', 'bpi'], ascending=[True, False], kind='mergesort')

    # Best spectrum per molecule (preprocessed: sorted, >0.01 rel intensity, top 40 peaks)
    mol_spec = {}
    for mid, grp in te.groupby('molecule_id', sort=False):
        r = grp.iloc[0]
        mzs = _mg_np.asarray(r.ms2_mzs, dtype=_mg_np.float64)
        its = _mg_np.asarray(r.ms2_normalized_intensities, dtype=_mg_np.float64)
        if len(mzs) == 0:
            continue
        mx = float(_mg_np.max(its))
        if mx <= 0:
            continue
        its = its / mx
        keep = (mzs > 0) & (its >= 0.01)
        mzs, its = mzs[keep], its[keep]
        if len(mzs) > 40:
            top = _mg_np.argpartition(-its, 40)[:40]
            mzs, its = mzs[top], its[top]
        o = _mg_np.argsort(mzs)
        ion_mode = 1 if str(r.ionization_mode).lower() == 'positive' else -1
        # timsTOF -1.5 ppm drift correction
        prec_mz = float(r.precursor_mz) * (1.0 - (-1.5) * 1e-6)
        mol_spec[mid] = (ion_mode, mzs[o], its[o], prec_mz)

    sub = _mg_pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    mb_cache = {}
    def get_mb(s):
        if s in mb_cache:
            return mb_cache[s]
        if '.' in s:
            mb_cache[s] = None; return None
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumAtoms() > 65:
            mb_cache[s] = None; return None
        if any(a.GetSymbol() not in ALLOWED_ELEMS for a in m.GetAtoms()):
            mb_cache[s] = None; return None
        mb_cache[s] = Chem.MolToMolBlock(m)
        return mb_cache[s]

    W_MAGMA = 0.06
    MAX_SHIFT = 3
    BUDGET_S = 180.0
    n_changed = 0
    new_rows = []
    for mid, smis_str in zip(sub['molecule_id'], sub['smiles']):
        lst = [s for s in smis_str.split(';') if s]
        if len(lst) < 4 or mid not in mol_spec or (_mg_time.time() - t0) > BUDGET_S:
            new_rows.append(smis_str)
            continue
        ion_mode, mzs, its, prec_mz = mol_spec[mid]
        top25 = lst[:25]
        raw_sc, valid_pos = [], []
        # Score Ranks 2..15 with MAGMa (Rank 1 strictly locked!)
        for idx_s in range(1, min(15, len(top25))):
            mb = get_mb(top25[idx_s])
            if mb is None:
                continue
            sc = _score_mol_magma(frag_mod, mb, ion_mode, mzs, its, prec_mz)
            if sc is not None:
                raw_sc.append(sc)
                valid_pos.append(idx_s)
        if len(valid_pos) < 3:
            new_rows.append(smis_str)
            continue
        arr = _mg_np.asarray(raw_sc, dtype=_mg_np.float64)
        sd_a = float(_mg_np.std(arr))
        if sd_a < 1e-6:
            new_rows.append(smis_str)
            continue
        z = _mg_np.clip((arr - float(_mg_np.mean(arr))) / sd_a, -3.0, 3.0)
        sc_map = {top25[pos_i]: (-_mg_math.log(pos_i + 1) + W_MAGMA * float(zv)) for pos_i, zv in zip(valid_pos, z)}
        scored = sorted([top25[i] for i in valid_pos], key=lambda s: -sc_map[s])
        reordered = list(top25)
        for slot, sm in zip(valid_pos, scored):
            reordered[slot] = sm
        orig_idx = {s: i for i, s in enumerate(top25)}
        if any(abs(orig_idx[s] - i) > MAX_SHIFT for i, s in enumerate(reordered)):
            new_rows.append(smis_str)
            continue
        if reordered != top25:
            n_changed += 1
        new_rows.append(';'.join(reordered + lst[25:]))

    out_df = sub.copy()
    out_df['smiles'] = new_rows
    assert len(out_df) == len(sub) and out_df['molecule_id'].tolist() == sub['molecule_id'].tolist()
    tmp_p = root / 'submission.magma.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    _mg_os.replace(tmp_p, sub_path)
    print(f'[magma-v7] Rank-1 locked MAGMa 1.3 + Spectral Coverage complete: changed={n_changed}/{len(sub)} in {_mg_time.time()-t0:.1f}s', flush=True)


try:
    _apply_magma_v7_rerank()
except Exception as _mg_exc:
    import traceback
    traceback.print_exc()
    print('[magma-v7] failed safely; submission.csv preserved:', repr(_mg_exc), flush=True)
'''


def self_test_magma() -> None:
    import numpy as np
    from rdkit import Chem
    ns = {}
    code = MAGMA_RERANK_CELL.split("def _apply_magma_v7_rerank")[0]
    exec(code, ns)
    frag_mod = ns["_init_magma_engine"]()
    assert frag_mod is not None, "MAGMa 1.3 not found in /tmp/casmi_tools"
    mb = Chem.MolToMolBlock(Chem.MolFromSmiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C"))
    sc = ns["_score_mol_magma"](frag_mod, mb, 1, np.array([83.0604, 110.0714, 138.0664, 195.088]), np.array([0.002, 0.024, 1.0, 0.042]), 195.088)
    assert sc is not None and 0.05 < sc <= 1.0, f"Unexpected MAGMa caffeine score: {sc}"
    print(f"[MAGMa 1.3 SELF-TEST OK] Caffeine intensity-weighted bond_break score = {sc:.4f}")


def main() -> None:
    ast.parse(MAGMA_RERANK_CELL)
    self_test_magma()
    nb = json.loads(SRC_NB.read_text())
    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v7-MAGMa: 0.521 + Engine-2 kyuoma45 + DreaMS v7-E2E CSI + Offline MAGMa 1.3 (Rank-1 Locked)\n",
        "All orthogonal scientific engines stacked with Rank-1 strictly locked.\n",
    ]
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v7_magma_cell",
        "metadata": {},
        "outputs": [],
        "source": MAGMA_RERANK_CELL.splitlines(keepends=True),
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))
    meta = json.loads(SRC_META.read_text())
    meta["id"] = "redaelkrouchni2/casmi26-titan-v7-magma"
    meta["title"] = "CASMI26 Titan v7 MAGMa"
    meta["code_file"] = OUT_NB.name
    if "redaelkrouchni2/casmi26-magma-13-offline" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("redaelkrouchni2/casmi26-magma-13-offline")
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[DONE] Wrote {OUT_NB} ({len(nb['cells'])} cells, {OUT_NB.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
