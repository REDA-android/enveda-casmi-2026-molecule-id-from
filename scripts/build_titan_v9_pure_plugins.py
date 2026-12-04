#!/usr/bin/env python3
"""Build CASMI26 TITAN v9 PURE PLUGINS:
1. Exact 0.521 SOTA Base (`kozy520` Cell 34 + `AS355` + `[0.65, 0.65]` + `NLC_ON=False` + `SDR`)
   with `fcell_32`, `fcell_34`, and `fcell_43` 100% UNTOUCHED (no regressions!).
2. Offline Post-Merge Rank-1-Locked Scientific Plugins (Ranks 2-25 ONLY):
   - `spectrum-preprocessing`: precursor removal (+/-0.8 Da), timsTOF -1.5 ppm correction, normalization
   - `neutral-loss-lookup`: offline MS2Analyzer closed-shell neutral-loss table + candidate-formula consistency
   - `magma` + `metfrag` + `spectral-coverage`: offline `MAGMa 1.3` FragmentEngine + intensity-weighted coverage
   - `gnps-spectral-search` (offline): `ISDB v5.0` (298,084 CFM-ID 4 LOTUS spectra) weighted cosine
   - `sirius` (offline CSI:FingerID): `DreaMS v7-E2E` 4096-bit log-odds + CLIP (`MAX_SHIFT=2`, Rank-1 Locked)
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_titan_v4_dreams_csi import DREAMS_V7_RERANK_CELL
from build_titan_v6_ab import make_0521_base
from build_titan_v7_magma_plugins import MAGMA_RERANK_CELL, self_test_magma
from build_titan_v8_big_boom import ISDB_V5_RERANK_CELL, self_test_isdb_cosine


NEUTRAL_LOSS_RERANK_CELL = r'''
# ============================================================
# TITAN v9: Offline Neutral-Loss Lookup + Formula Consistency
# (MS2Analyzer closed-shell losses, Rank-1 LOCKED, Ranks 2-25)
# ============================================================
import math as _nl_math
import os as _nl_os
import time as _nl_time
from pathlib import Path as _nl_Path
import numpy as _nl_np
import pandas as _nl_pd

# Exact monoisotopic masses of common closed-shell neutral losses (MS2Analyzer / Fiehn Lab)
_NL_TABLE = [
    ("H2O", 18.010565, {"H": 2, "O": 1}),
    ("NH3", 17.026549, {"N": 1, "H": 3}),
    ("CO", 27.994915, {"C": 1, "O": 1}),
    ("C2H4", 28.031300, {"C": 2, "H": 4}),
    ("CH2O", 30.010565, {"C": 1, "H": 2, "O": 1}),
    ("CH3OH", 32.026215, {"C": 1, "H": 4, "O": 1}),
    ("H2S", 33.987721, {"H": 2, "S": 1}),
    ("HCl", 35.976678, {"H": 1, "Cl": 1}),
    ("CO2", 43.989829, {"C": 1, "O": 2}),
    ("C2H4O", 44.026215, {"C": 2, "H": 4, "O": 1}),
    ("HCOOH", 46.005479, {"C": 1, "H": 2, "O": 2}),
    ("C2H5OH", 46.041865, {"C": 2, "H": 6, "O": 1}),
    ("SO2", 63.961900, {"S": 1, "O": 2}),
    ("SO3", 79.956815, {"S": 1, "O": 3}),
    ("HPO3", 79.966331, {"H": 1, "P": 1, "O": 3}),
    ("H3PO4", 97.976896, {"H": 3, "P": 1, "O": 4}),
    ("C6H10O5", 162.052824, {"C": 6, "H": 10, "O": 5}),  # hexose
    ("C6H8O6", 176.032088, {"C": 6, "H": 8, "O": 6}),    # glucuronide
]


def _nl_score_candidate(atom_counts, prec_mz, mzs, its, tol_da=0.008):
    if mzs is None or len(mzs) == 0:
        return 0.0
    m = _nl_np.asarray(mzs, dtype=_nl_np.float64)
    it = _nl_np.asarray(its, dtype=_nl_np.float64)
    v = (m > 0) & (it > 0) & (_nl_np.abs(m - prec_mz) > 0.8)
    m, it = m[v], it[v]
    if len(m) == 0:
        return 0.0
    tot_it = float(_nl_np.sum(it)) + 1e-12
    # timsTOF -1.5 ppm drift correction
    m = m * (1.0 - 1.5e-6)
    diffs = prec_mz - m
    expl = 0.0
    for _, nl_mass, req in _NL_TABLE:
        if not all(atom_counts.get(el, 0) >= cnt for el, cnt in req.items()):
            continue
        hit = _nl_np.abs(diffs - nl_mass) <= tol_da
        if _nl_np.any(hit):
            expl += float(_nl_np.max(it[hit]))
    return float(expl / tot_it)


def _apply_nl_v9_rerank():
    t0 = _nl_time.time()
    root = _nl_Path(str(globals().get('ROOT', '/kaggle/working')))
    sub_path = root / 'submission.csv'
    test_hits = sorted([p for p in _nl_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
                       key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
    if not (sub_path.is_file() and test_hits):
        return

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    sub = _nl_pd.read_csv(sub_path)
    sub['molecule_id'] = sub['molecule_id'].astype(str)

    te = _nl_pd.read_parquet(test_hits[0], columns=['molecule_id', 'base_peak_intensity', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    te['molecule_id'] = te['molecule_id'].astype(str)
    te['bpi'] = _nl_pd.to_numeric(te['base_peak_intensity'], errors='coerce').fillna(0.0)
    te = te.sort_values(['molecule_id', 'bpi'], ascending=[True, False], kind='mergesort')
    q_specs = {}
    for mid, grp in te.groupby('molecule_id', sort=False):
        r0 = grp.iloc[0]
        q_specs[mid] = (float(r0['precursor_mz']), r0['ms2_mzs'], r0['ms2_normalized_intensities'])

    atom_cache = {}
    def get_atoms(sm):
        if sm in atom_cache:
            return atom_cache[sm]
        m = Chem.MolFromSmiles(sm)
        if m is None:
            atom_cache[sm] = None
            return None
        m_h = Chem.AddHs(m)
        cnts = {}
        for a in m_h.GetAtoms():
            sym = a.GetSymbol()
            cnts[sym] = cnts.get(sym, 0) + 1
        atom_cache[sm] = cnts
        return cnts

    W_NL = 0.20
    MAX_SHIFT = 2
    n_changed = 0
    new_rows = []
    for mid, smis_str in zip(sub['molecule_id'], sub['smiles']):
        lst = [s.strip() for s in str(smis_str).split(';') if s.strip()]
        if len(lst) <= 2 or mid not in q_specs:
            new_rows.append(smis_str)
            continue
        prec_mz, qm, qi = q_specs[mid]
        top25 = lst[:25]
        raw_sc, valid_pos = [], []
        for idx_s in range(1, len(top25)):
            ac = get_atoms(top25[idx_s])
            if ac is None:
                continue
            raw_sc.append(_nl_score_candidate(ac, prec_mz, qm, qi))
            valid_pos.append(idx_s)
        if len(valid_pos) < 3:
            new_rows.append(smis_str)
            continue
        arr = _nl_np.asarray(raw_sc, dtype=_nl_np.float64)
        sd_a = float(_nl_np.std(arr))
        if sd_a < 1e-6:
            new_rows.append(smis_str)
            continue
        z = _nl_np.clip((arr - float(_nl_np.mean(arr))) / sd_a, -2.5, 2.5)
        sc_map = {top25[pos_i]: (-_nl_math.log(pos_i + 1) + W_NL * float(zv)) for pos_i, zv in zip(valid_pos, z)}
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
    tmp_p = root / 'submission.nl.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    _nl_os.replace(tmp_p, sub_path)
    print(f'[nl-v9] Rank-1 locked Neutral-Loss Lookup complete: changed={n_changed}/{len(sub)} in {_nl_time.time()-t0:.1f}s', flush=True)


try:
    _apply_nl_v9_rerank()
except Exception as _nl_exc:
    import traceback
    traceback.print_exc()
    print('[nl-v9] failed safely; submission.csv preserved:', repr(_nl_exc), flush=True)
'''


def self_test_nl() -> None:
    import numpy as np
    ns = {}
    code = NEUTRAL_LOSS_RERANK_CELL.split("def _apply_nl_v9_rerank")[0]
    exec(code, ns)
    sc_has_s = ns["_nl_score_candidate"]({"C": 10, "H": 12, "O": 5, "S": 1}, 300.0, np.array([220.043]), np.array([1.0]))
    sc_no_s = ns["_nl_score_candidate"]({"C": 10, "H": 12, "O": 5, "S": 0}, 300.0, np.array([220.043]), np.array([1.0]))
    assert sc_has_s > 0.99 and sc_no_s == 0.0, f"NL test failed: {sc_has_s}, {sc_no_s}"
    print(f"[NEUTRAL-LOSS SELF-TEST OK] SO3 match={sc_has_s:.4f}, non-S={sc_no_s:.4f}")


def main() -> None:
    ast.parse(DREAMS_V7_RERANK_CELL)
    ast.parse(ISDB_V5_RERANK_CELL)
    ast.parse(MAGMA_RERANK_CELL)
    ast.parse(NEUTRAL_LOSS_RERANK_CELL)
    self_test_isdb_cosine()
    self_test_magma()
    self_test_nl()

    # Exact 0.521 base: fcell_32, fcell_34, fcell_43 100% UNTOUCHED!
    nb, meta = make_0521_base()

    for cid, src_code in [
        ("titan_v9_dreams_v7_csi", DREAMS_V7_RERANK_CELL),
        ("titan_v9_isdb_v5", ISDB_V5_RERANK_CELL),
        ("titan_v9_magma_13", MAGMA_RERANK_CELL),
        ("titan_v9_neutral_loss", NEUTRAL_LOSS_RERANK_CELL),
    ]:
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "id": cid,
            "metadata": {},
            "outputs": [],
            "source": src_code.splitlines(keepends=True),
        })

    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v9 PURE PLUGINS (Exact 0.521 Base + All Offline Science Plugins, Rank-1 Locked)\n",
        "0.521 AS355 (fcell_32/34/43 untouched) + DreaMS v7-E2E CSI+CLIP + ISDB v5.0 + MAGMa 1.3 + Neutral-Loss Lookup.\n",
    ]

    out_dir = Path("kaggle/casmi-titan-v9-pure-plugins")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v9_pure_plugins.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta["id"] = "redaelkrouchni2/casmi26-titan-v9-pure-plugins"
    meta["title"] = "CASMI26 Titan v9 Pure Plugins"
    meta["code_file"] = out_nb.name
    for ds in [
        "redaelkrouchni2/casmi26-dreams-pretrained",
        "redaelkrouchni2/casmi26-dreams-v7-e2e-weights",
        "hemantkumarbk/isdb-np-insilico-msms-library",
        "redaelkrouchni2/casmi26-magma-13-offline",
    ]:
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[TITAN v9 PURE PLUGINS OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
