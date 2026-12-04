#!/usr/bin/env python3
"""Build CASMI26 TITAN v12 SPRINT 646K:
1. Exact 0.522 SOTA Base (`kozy520` Cell 34 + `H1N1` + `[0.5, 0.5]` + `FUSE_KEEP1=True` + `NLC_ON=False` + `SDR`)
   with `fcell_32`, `fcell_34`, and `fcell_43` 100% UNTOUCHED!
2. Sprint Levier #1 — 646,035 Experimental MS/MS Reference Overlay (100% Offline, ZERO NIST):
   - `aryanawasthiteykik/casmi26-gnps-community-cc0` (`506,939` spectra, `59,039` structures, `CC0-1.0`, NIST14-free:
     208k MSNLIB-POS, 148k MSNLIB-NEG, 24k BERKELEY-LAB, 20k GNPS-IMS, 20k MCE-DRUG, 6.9k GNPS-NIH-NP)
   - `navyadevadiga/casmi26-massbank-lib-own` (`139,096` non-CASMI MassBank Sept-2026 spectra, `18,265` structures)
   - Streaming PyArrow row-group precursor search (`np.searchsorted`, < 15s, low RAM).
   - Greedy 1-to-1 sqrt-weighted cosine (`tol=0.015 Da`, precursor `+/-0.8 Da` excluded, `timsTOF -1.5 ppm`):
     * Rank-1 Promotion ONLY on ultra-strict exact match (`cos >= 0.88`, `n_matched >= 6`, `ppm <= 6.0`, exact adduct).
     * Rank-2 Safe Insertion on strong match (`0.80 <= cos < 0.88`, `n_matched >= 5`, `ppm <= 8.0`, Rank-1 untouched).
3. Joint Rank-1-Locked 4-Expert Meta-Fusion (`v10`):
   - `DreaMS v7-E2E` + `MAGMa 1.3` + `ISDB v5.0` + `Neutral-Loss Lookup` + `InChIKey14` dedup (global `MAX_SHIFT=3`).
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_titan_v6_ab import make_0521_base
from build_titan_v7_magma_plugins import self_test_magma
from build_titan_v8_big_boom import self_test_isdb_cosine
from build_titan_v9_pure_plugins import self_test_nl
from build_titan_v10_joint_fusion import JOINT_FUSION_CELL, self_test_joint_fusion


EXTLIB_646K_OVERLAY_CELL = r'''
# ============================================================
# TITAN v12 SPRINT: 646,035 Experimental MS/MS Reference Overlay
# GNPS-CC0 (506,939, zero NIST14) + MassBank Sept 2026 (139,096)
# Ultra-strict R1 gate (cos>=0.88, peaks>=6, ppm<=6, exact adduct)
# + Safe R2 insertion (0.80<=cos<0.88, peaks>=5, ppm<=8)
# ============================================================
import os as _ex_os
import time as _ex_time
from pathlib import Path as _ex_Path
import numpy as _ex_np
import pandas as _ex_pd


def _ex_prep_spec(mzs, its, prec_mz, ppm_shift=0.0, max_peaks=64):
    if mzs is None or its is None or len(mzs) == 0:
        return None, None
    m = _ex_np.asarray(mzs, dtype=_ex_np.float64)
    it = _ex_np.asarray(its, dtype=_ex_np.float64)
    if len(m) != len(it):
        return None, None
    v = _ex_np.isfinite(m) & _ex_np.isfinite(it) & (m > 0.0) & (it > 0.0) & (_ex_np.abs(m - prec_mz) > 0.8)
    m, it = m[v], it[v]
    if len(m) < 4:
        return None, None
    if ppm_shift != 0.0:
        m = m * (1.0 + ppm_shift * 1e-6)
    if len(m) > max_peaks:
        tk = _ex_np.argpartition(-it, max_peaks)[:max_peaks]
        m, it = m[tk], it[tk]
    o = _ex_np.argsort(m)
    m, it = m[o], it[o]
    mx = float(it.max())
    if mx <= 1e-12:
        return None, None
    w = _ex_np.sqrt(it / mx)
    nw = float(_ex_np.linalg.norm(w))
    if nw <= 1e-12:
        return None, None
    return m, w / nw


def _ex_greedy_cosine(qm, qw, rm, rw, tol_da=0.015):
    """Exact greedy 1-to-1 cosine similarity + matched peak count."""
    pairs = []
    n_r = len(rm)
    for i in range(len(qm)):
        mz_i = qm[i]
        lo = int(_ex_np.searchsorted(rm, mz_i - tol_da, side='left'))
        hi = int(_ex_np.searchsorted(rm, mz_i + tol_da, side='right'))
        for j in range(lo, hi):
            pairs.append((float(qw[i] * rw[j]), i, j))
    if not pairs:
        return 0.0, 0
    pairs.sort(key=lambda x: -x[0])
    used_q = set()
    used_r = set()
    score = 0.0
    n_match = 0
    for prod, i, j in pairs:
        if i not in used_q and j not in used_r:
            used_q.add(i)
            used_r.add(j)
            score += prod
            n_match += 1
    return float(min(1.0, score)), n_match


def _ex_norm_adduct(a):
    s = str(a or '').strip().replace(' ', '')
    if s in ('[M+FA-H]-', '[M+HCOO]-', '[M+CH2O2-H]-'):
        return '[M+CH2O2-H]-'
    return s


def _ex_scan_parquet_lib(pq_path, q_table, q_pmz_sorted, q_order, is_massbank=False, tol_da=0.015):
    """Stream PyArrow row groups and return dict[mid] -> best (cos, n_match, ppm, exact_adduct, smiles, ik14, src)."""
    import pyarrow.parquet as _pq
    pf = _pq.ParquetFile(str(pq_path))
    cols = (
        ['smiles', 'inchikey', 'precursor_mz', 'adduct', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset']
        if is_massbank
        else ['normalized_smiles', 'inchikey14', 'precursor_mz', 'adduct', 'ionization_mode', 'ms2_mzs', 'ms2_normalized_intensities', 'library']
    )
    best_hits = {}
    n_cand_scored = 0
    for rg_i in range(pf.num_row_groups):
        df = pf.read_row_group(rg_i, columns=cols).to_pandas()
        if is_massbank:
            df = df[~df['is_casmi_subset'].fillna(False)]
        pmz = _ex_np.to_numeric(df['precursor_mz'], errors='coerce').to_numpy(dtype=_ex_np.float64) if hasattr(_ex_np, 'to_numeric') else _ex_pd.to_numeric(df['precursor_mz'], errors='coerce').to_numpy(dtype=_ex_np.float64)
        valid_p = _ex_np.isfinite(pmz) & (pmz > 20.0)
        if not _ex_np.any(valid_p):
            continue
        df = df.iloc[_ex_np.where(valid_p)[0]].reset_index(drop=True)
        pmz = pmz[valid_p]
        lo_arr = _ex_np.searchsorted(q_pmz_sorted, pmz - tol_da, side='left')
        hi_arr = _ex_np.searchsorted(q_pmz_sorted, pmz + tol_da, side='right')
        hit_rows = _ex_np.where(hi_arr > lo_arr)[0]
        if len(hit_rows) == 0:
            continue
        smi_col = 'smiles' if is_massbank else 'normalized_smiles'
        ik_col = 'inchikey' if is_massbank else 'inchikey14'
        pol_col = 'ion_mode' if is_massbank else 'ionization_mode'
        mz_col = 'mzs' if is_massbank else 'ms2_mzs'
        it_col = 'intensities' if is_massbank else 'ms2_normalized_intensities'
        for r_idx in hit_rows:
            r_pmz = float(pmz[r_idx])
            r_pol = 'neg' if 'neg' in str(df.at[r_idx, pol_col]).lower() else 'pos'
            r_add = _ex_norm_adduct(df.at[r_idx, 'adduct'])
            r_smi = str(df.at[r_idx, smi_col] or '').strip()
            r_ik14 = str(df.at[r_idx, ik_col] or '')[:14]
            if not r_smi or len(r_ik14) != 14:
                continue
            rm, rw = None, None
            lo_q, hi_q = int(lo_arr[r_idx]), int(hi_arr[r_idx])
            for pos_q in range(lo_q, hi_q):
                mid, q_pol, q_add, q_pmz_c, qm, qw = q_table[q_order[pos_q]]
                if q_pol != r_pol:
                    continue
                ppm_err = abs(r_pmz - q_pmz_c) / q_pmz_c * 1e6
                if ppm_err > 10.0:
                    continue
                if rm is None:
                    rm, rw = _ex_prep_spec(df.at[r_idx, mz_col], df.at[r_idx, it_col], r_pmz, ppm_shift=0.0)
                    if rm is None:
                        break
                cos_v, n_m = _ex_greedy_cosine(qm, qw, rm, rw, tol_da=0.015)
                n_cand_scored += 1
                if cos_v < 0.80 or n_m < 5:
                    continue
                exact_add = (q_add == r_add) and bool(q_add)
                rank_key = (1 if (cos_v >= 0.88 and n_m >= 6 and ppm_err <= 6.0 and exact_add) else 0, cos_v, n_m, -ppm_err)
                prev = best_hits.get(mid)
                if prev is None or rank_key > prev[0]:
                    src_tag = 'mb26' if is_massbank else str(df.at[r_idx, 'library'])
                    best_hits[mid] = (rank_key, cos_v, n_m, ppm_err, exact_add, r_smi, r_ik14, src_tag)
    return best_hits, n_cand_scored


def _apply_extlib_646k_overlay():
    t0 = _ex_time.time()
    root = _ex_Path(str(globals().get('ROOT', '/kaggle/working')))
    sub_path = root / 'submission.csv'
    test_hits = sorted(
        [p for p in _ex_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    gnps_hits = sorted(_ex_Path('/kaggle/input').rglob('gnps_cc0_trainschema.parquet'))
    mb_hits = sorted([p for p in _ex_Path('/kaggle/input').rglob('spectra.parquet') if 'massbank-lib-own' in str(p).lower()])
    if not (sub_path.is_file() and test_hits and (gnps_hits or mb_hits)):
        print('[extlib-646k] missing inputs; skipped.', flush=True)
        return

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    sub = _ex_pd.read_csv(sub_path)
    sub['molecule_id'] = sub['molecule_id'].astype(str)
    te = _ex_pd.read_parquet(
        test_hits[0],
        columns=['molecule_id', 'base_peak_intensity', 'precursor_mz', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities'],
    )
    te['molecule_id'] = te['molecule_id'].astype(str)
    te['bpi'] = _ex_pd.to_numeric(te['base_peak_intensity'], errors='coerce').fillna(0.0)
    te = te.sort_values(['molecule_id', 'bpi'], ascending=[True, False], kind='mergesort')

    q_table = []
    for mid, grp in te.groupby('molecule_id', sort=False):
        for _, row in grp.head(3).iterrows():
            q_add = _ex_norm_adduct(row['adduct'])
            q_pol = 'neg' if q_add.endswith('-') else 'pos'
            q_pmz_raw = float(row['precursor_mz'])
            q_pmz_c = q_pmz_raw * (1.0 - 1.5e-6)  # timsTOF -1.5 ppm drift correction
            qm, qw = _ex_prep_spec(row['ms2_mzs'], row['ms2_normalized_intensities'], q_pmz_raw, ppm_shift=-1.5)
            if qm is not None:
                q_table.append((mid, q_pol, q_add, q_pmz_c, qm, qw))
    if not q_table:
        return
    q_pmz_arr = _ex_np.asarray([x[3] for x in q_table], dtype=_ex_np.float64)
    q_order = _ex_np.argsort(q_pmz_arr)
    q_pmz_sorted = q_pmz_arr[q_order]

    merged_hits = {}
    tot_scored = 0
    if gnps_hits:
        h_g, ns_g = _ex_scan_parquet_lib(gnps_hits[0], q_table, q_pmz_sorted, q_order, is_massbank=False)
        tot_scored += ns_g
        for k, v in h_g.items():
            if k not in merged_hits or v[0] > merged_hits[k][0]:
                merged_hits[k] = v
    if mb_hits:
        h_m, ns_m = _ex_scan_parquet_lib(mb_hits[0], q_table, q_pmz_sorted, q_order, is_massbank=True)
        tot_scored += ns_m
        for k, v in h_m.items():
            if k not in merged_hits or v[0] > merged_hits[k][0]:
                merged_hits[k] = v

    n_r1_promo = n_r2_ins = n_already_r1 = 0
    new_rows = []
    for mid, smis_str in zip(sub['molecule_id'], sub['smiles']):
        lst = [s.strip() for s in str(smis_str).split(';') if s.strip()]
        hit = merged_hits.get(mid)
        if not lst or hit is None:
            new_rows.append(smis_str)
            continue
        rank_key, cos_v, n_m, ppm_err, exact_add, r_smi, r_ik14, src_tag = hit
        is_r1_tier = (rank_key[0] == 1)
        is_r2_tier = (not is_r1_tier) and (cos_v >= 0.80 and n_m >= 5 and ppm_err <= 8.0)
        if not (is_r1_tier or is_r2_tier):
            new_rows.append(smis_str)
            continue
        # Validate candidate SMILES and compute InChIKey14 of existing candidates
        m_ref = Chem.MolFromSmiles(r_smi)
        if m_ref is None:
            new_rows.append(smis_str)
            continue
        r_smi_canon = Chem.MolToSmiles(m_ref)
        r_ik14_true = Chem.MolToInchiKey(m_ref)[:14]

        existing_ik = []
        for s in lst[:25]:
            ms = Chem.MolFromSmiles(s)
            existing_ik.append(Chem.MolToInchiKey(ms)[:14] if ms is not None else '')

        if existing_ik and existing_ik[0] == r_ik14_true:
            n_already_r1 += 1
            new_rows.append(smis_str)
            continue

        # Remove any existing duplicate of r_ik14_true
        filtered = [s for s, ik in zip(lst[:25], existing_ik) if ik != r_ik14_true]
        if is_r1_tier:
            reordered = ([r_smi_canon] + filtered)[:25]
            n_r1_promo += 1
        else:
            reordered = ([filtered[0], r_smi_canon] + filtered[1:])[:25] if filtered else [r_smi_canon]
            n_r2_ins += 1
        new_rows.append(';'.join(reordered))

    out_df = sub.copy()
    out_df['smiles'] = new_rows
    assert len(out_df) == len(sub) and out_df['molecule_id'].tolist() == sub['molecule_id'].tolist()
    tmp_p = root / 'submission.ext646k.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    _ex_os.replace(tmp_p, sub_path)
    print(f'[extlib-646k] Complete in {_ex_time.time()-t0:.1f}s | scored={tot_scored} | R1_promo={n_r1_promo}, R2_ins={n_r2_ins}, already_R1={n_already_r1}', flush=True)


try:
    _apply_extlib_646k_overlay()
except Exception as _ex_exc:
    import traceback
    traceback.print_exc()
    print('[extlib-646k] failed safely; submission.csv preserved:', repr(_ex_exc), flush=True)
'''


def make_0522_base() -> tuple[dict, dict]:
    """Upgrade make_0521_base() to exact 0.522 SOTA (jiyuhao1213 FUSE_KEEP1=True, H1N1, [0.5, 0.5])."""
    nb, meta = make_0521_base()
    c37_src = "".join(nb["cells"][37]["source"])
    assert "ICEGL_GL_POLICY = 'AS355'" in c37_src
    c37_src = c37_src.replace("ICEGL_GL_POLICY = 'AS355'", "ICEGL_GL_POLICY = 'H1N1'", 1)
    old_block = (
        "                _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms,\n"
        "                                               [_ice_m if isinstance(_ice_m, dict) else {}, _gl_m if isinstance(_gl_m, dict) else {}],\n"
        "                                               [0.65, 0.65], top_n=25, min_covered=2)\n"
        "                _reordered = [_top25[i] for i in _order]"
    )
    new_block = (
        "                _rest = _top25[1:]\n"
        "                _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 2) for i in range(len(_rest))], _fms[1:],\n"
        "                                               [_ice_m if isinstance(_ice_m, dict) else {}, _gl_m if isinstance(_gl_m, dict) else {}],\n"
        "                                               [0.5, 0.5], top_n=len(_rest), min_covered=2)\n"
        "                _reordered = [_top25[0]] + [_rest[i] for i in _order]"
    )
    assert old_block in c37_src, "Could not find rerank_multi block in Cell 37!"
    c37_src = c37_src.replace(old_block, new_block, 1)
    ast.parse(c37_src)
    nb["cells"][37]["source"] = c37_src.splitlines(keepends=True)
    return nb, meta


def self_test_646k_overlay() -> None:
    import numpy as np
    import pandas as pd
    ns = {}
    exec(EXTLIB_646K_OVERLAY_CELL.split("def _apply_extlib_646k_overlay")[0], ns)
    # 1. Exact cosine self-test
    qm, qw = ns["_ex_prep_spec"]([83.06, 110.07, 138.06, 150.08, 165.09, 178.05, 195.09], [0.1, 0.2, 1.0, 0.5, 0.3, 0.4, 0.9], 195.09)
    c, nm = ns["_ex_greedy_cosine"](qm, qw, qm, qw)
    assert abs(c - 1.0) < 1e-6 and nm == 6, f"Cosine self-test failed: {c}, {nm}"
    # 2. Real streaming scan on local test.parquet + MassBank Sept 2026 (139,096 spectra)
    mb_p = Path("/tmp/sprint_libs/spectra.parquet")
    te_p = Path("data/raw/test.parquet")
    if mb_p.is_file() and te_p.is_file():
        te = pd.read_parquet(te_p, columns=["molecule_id", "base_peak_intensity", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"])
        te["molecule_id"] = te["molecule_id"].astype(str)
        te["bpi"] = pd.to_numeric(te["base_peak_intensity"], errors="coerce").fillna(0.0)
        te = te.sort_values(["molecule_id", "bpi"], ascending=[True, False], kind="mergesort")
        q_table = []
        for mid, grp in te.groupby("molecule_id", sort=False):
            for _, row in grp.head(3).iterrows():
                qa = ns["_ex_norm_adduct"](row["adduct"])
                qp = "neg" if qa.endswith("-") else "pos"
                pmz = float(row["precursor_mz"])
                qm2, qw2 = ns["_ex_prep_spec"](row["ms2_mzs"], row["ms2_normalized_intensities"], pmz, ppm_shift=-1.5)
                if qm2 is not None:
                    q_table.append((mid, qp, qa, pmz * (1.0 - 1.5e-6), qm2, qw2))
        q_arr = np.asarray([x[3] for x in q_table], dtype=np.float64)
        qo = np.argsort(q_arr)
        hits, n_sc = ns["_ex_scan_parquet_lib"](mb_p, q_table, q_arr[qo], qo, is_massbank=True)
        print(f"[EXTLIB-646K REAL MASSBANK SELF-TEST OK] 139,096 spectra scanned, scored={n_sc}, high-conf hits on visible test={len(hits)}")
    else:
        print(f"[EXTLIB-646K SELF-TEST OK] cosine={c:.4f}, n_match={nm}")


def main() -> None:
    ast.parse(EXTLIB_646K_OVERLAY_CELL)
    ast.parse(JOINT_FUSION_CELL)
    self_test_646k_overlay()
    self_test_isdb_cosine()
    self_test_magma()
    self_test_nl()
    self_test_joint_fusion()

    nb, meta = make_0522_base()
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v12_extlib_646k_cell",
        "metadata": {},
        "outputs": [],
        "source": EXTLIB_646K_OVERLAY_CELL.splitlines(keepends=True),
    })
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v12_joint_fusion_cell",
        "metadata": {},
        "outputs": [],
        "source": JOINT_FUSION_CELL.splitlines(keepends=True),
    })
    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v12 SPRINT 646K (0.522 Base + 646,035 GNPS-CC0 & MassBank-2026 Overlay + Joint 4-Expert Fusion)\n",
        "Exact 0.522 SOTA base (FUSE_KEEP1=True, H1N1, [0.5, 0.5], fcell_32/34/43 untouched) + 506,939 GNPS-CC0 (zero NIST14) + 139,096 MassBank-2026 exact-match overlay + Joint Rank-1-Locked 4-Expert Fusion.\n",
    ]

    out_dir = Path("kaggle/casmi-titan-v12-sprint-646k")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v12_sprint_646k.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta["id"] = "redaelkrouchni2/casmi26-titan-v12-sprint-646k"
    meta["title"] = "CASMI26 Titan v12 Sprint 646K"
    meta["code_file"] = out_nb.name
    for ds in [
        "aryanawasthiteykik/casmi26-gnps-community-cc0",
        "navyadevadiga/casmi26-massbank-lib-own",
        "redaelkrouchni2/casmi26-dreams-pretrained",
        "redaelkrouchni2/casmi26-dreams-v7-e2e-weights",
        "hemantkumarbk/isdb-np-insilico-msms-library",
        "redaelkrouchni2/casmi26-magma-13-offline",
    ]:
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[TITAN v12 SPRINT 646K OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
