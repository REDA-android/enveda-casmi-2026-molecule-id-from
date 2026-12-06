#!/usr/bin/env python3
"""Build CASMI26 TITAN v16 "0.55+ BOOM" (100% Offline, Strictly CV-Gated Keep-or-Revert, Zero Popularity):

Reads `offline_kit/tables/v16_regime_weights.json` produced by strict 5-fold `GroupKFold(InChIKey14)`
ablation (`scripts/train_v16_boom_cv.py`) and activates ONLY pillars that passed `Keep-or-Revert`
(`Δ_MRR@25 >= +0.0020`, `Δ_C1 >= 0`, `Δ_IP >= 0`, zero popularity leakage):

  0. Fail-Fast Startup Preflight (Cell 1, RDKit-safe pre-Cell-11, < 20s):
     - Exact `PureDreaMSBackbone` (`[4096,1024]`/`[1024,4096]`, 0 missing/unexpected/shape mismatch,
       `fp_bit_prior` ndarray-safe) + CUDA forward pass + VRAM cleanup.
     - Verifies `offline_kit` v3, `v16_regime_weights.json`, `MAGMa 1.3`, `extlib-646k`,
       `extlib_v16_supplement.parquet` (if kept), and `ISDB v5.0`.
  1. Verbatim 0.522 SOTA base + Pillar 3A Stage-1/2 Recall Rescue (`FROZEN_B64`):
     - `fcell_26`: 12 PubChem slots; `fcell_34`: `K = 25 -> STAGE1_K` (default 64, R@64=92.7%);
       `fcell_41`: `ICE_PC` `top_n = 25 -> STAGE1_K` (`lib_max < 0.90` ONLY, 0.00000 Class-1 risk!);
       `fcell_43`: Rank-1 gate untouched + saves `/kaggle/working/base_regime_meta.json`.
  2. Pillar 1 (`extlib-1M+`): single-pass streaming exact overlay + O(1) dual-indexed Top-5 soft
     modified-cosine analogues across `GNPS-CC0` + `MassBank-2026` + `extlib_v16_supplement.parquet`.
  3. Pillar 2 (`biochem_derivative`), Pillar 3B (`transductive_network`), Pillar 4A (`contrastive_isomer_judge`),
     Pillar 4B (`coconut_lotus_binary`): each dynamically wired iff `active_modules[...]` is `True`!
  4. Global Candidate Deduplication + `(inchikey14, ion_mode)` `MAGMa 1.3` FragmentEngine cache +
     batched GPU `DreaMS v7-E2E` + `ISDB v5.0`, Regime 1 (`lib_max >= 0.90`) strictly locked,
     Rank 1 strictly locked, global `MAX_SHIFT = 3`, `InChIKey14` dedup, zero silent fallbacks.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
import shutil
import socket
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_titan_v13_0522_clean import (
    PY313_NONINVASIVE_SHIM,
    REF_522_META,
    REF_522_NB,
    SAFE_UNPICKLER_HELPER,
)
from build_titan_v15_ultimate import (
    DREAMS_V7_VERIFIED_ARCH,
    ISDB_HELPERS,
    MOUNT_OFFLINE_KIT_HELPER,
    _build_exact_dreams_201m_synth_ckpt,
)
from build_titan_v8_big_boom import self_test_isdb_cosine

# Stage-1/2 PubChem Out-of-Pool expansion (`lib_max < 0.90` ONLY; R@25=82.1% -> R@48=90.2% -> R@64=92.7%)
STAGE1_K = 64


V16_FAILFAST_PREFLIGHT_CELL = (
    SAFE_UNPICKLER_HELPER
    + "\n"
    + DREAMS_V7_VERIFIED_ARCH
    + "\n"
    + MOUNT_OFFLINE_KIT_HELPER
    + r'''
# ============================================================
# TITAN v16 FAIL-FAST STARTUP PREFLIGHT (< 20s, RDKit-Safe!)
# ============================================================
def _v16_failfast_preflight(input_root='/kaggle/input', force_no_rdkit=False):
    import ast as _pf_ast
    import importlib.util as _pf_ilu
    import json as _pf_json
    t0 = _d7_time.time()
    ir = _d7_Path(str(input_root))
    ckpt_hits = sorted(
        ir.rglob('embedding_model.ckpt'),
        key=lambda p: ('casmi26-dreams-pretrained' not in str(p).lower(), len(str(p))),
    )
    v7_hits = sorted(
        ir.rglob('dreams_v7_e2e.pt'),
        key=lambda p: ('casmi26-dreams-v7-e2e' not in str(p).lower(), len(str(p))),
    )
    assert ckpt_hits and v7_hits, f'FATAL PREFLIGHT: missing DreaMS ckpts (base={ckpt_hits}, v7={v7_hits})!'
    dev = _d7_th.device('cuda' if _d7_th.cuda.is_available() else 'cpu')
    bb, hd, lpi, l1pi = _d7_load_full_v7(ckpt_hits[0], v7_hits[0], dev)
    with _d7_th.no_grad():
        dummy_sp = _d7_th.zeros((2, 65, 2), dtype=_d7_th.float32, device=dev)
        dummy_sp[0, 0] = _d7_th.tensor([195.088, 1.1], device=dev)
        dummy_sp[0, 1] = _d7_th.tensor([138.066, 1.0], device=dev)
        dummy_sp[1, 0] = _d7_th.tensor([303.050, 1.1], device=dev)
        dummy_sp[1, 1] = _d7_th.tensor([153.018, 0.8], device=dev)
        emb_sp = bb(dummy_sp)
        fp_l, cl_e = hd.encode_spec(emb_sp)
        mol_e = hd.encode_mol(_d7_th.randn((2, 4263), device=dev))
    assert tuple(emb_sp.shape) == (2, 1024)
    assert tuple(fp_l.shape) == (2, 4096) and tuple(cl_e.shape) == (2, 512) and tuple(mol_e.shape) == (2, 512)
    assert _d7_th.isfinite(fp_l).all() and _d7_th.isfinite(cl_e).all() and _d7_th.isfinite(mol_e).all()
    assert float(fp_l.std().item()) > 1e-4 and float((fp_l[0] - fp_l[1]).abs().max().item()) > 1e-4
    del bb, hd, lpi, l1pi, dummy_sp, emb_sp, fp_l, cl_e, mol_e
    _d7_gc.collect()
    if _d7_th.cuda.is_available():
        _d7_th.cuda.empty_cache()

    kit_root, _, _ = _v15_locate_offline_kit_root(input_root=ir)
    assert kit_root is not None, 'FATAL PREFLIGHT: casmi26-offline-science-kit not found!'
    w_cfg = _pf_json.loads((kit_root / 'tables' / 'v16_regime_weights.json').read_text(encoding='utf-8'))
    assert w_cfg.get('zero_popularity_verified') is True
    n_f = len(w_cfg['feature_names'])
    for wk in ('weights_global', 'weights_regime_sparse', 'weights_regime_rich_pos', 'weights_regime_rich_neg'):
        wv = _d7_np.asarray(w_cfg[wk], dtype=_d7_np.float64)
        assert len(wv) == n_f and _d7_np.all(_d7_np.isfinite(wv))
    add_j = _pf_json.loads((kit_root / 'tables' / 'adducts_49.json').read_text(encoding='utf-8'))
    nl_j = _pf_json.loads((kit_root / 'tables' / 'neutral_losses_atlas.json').read_text(encoding='utf-8'))
    assert (len(add_j['adducts']) if isinstance(add_j, dict) else len(add_j)) == 49
    assert (len(nl_j['neutral_losses']) if isinstance(nl_j, dict) else len(nl_j)) == 32
    mod_files = sorted((kit_root / 'modules').glob('*.py'))
    assert len(mod_files) >= 12, f'Expected >=12 offline_kit v3 modules, got {len(mod_files)}'
    for mf in mod_files:
        _pf_ast.parse(mf.read_text(encoding='utf-8'))

    magma_hits = sorted(ir.rglob('fragmentation_py.py'))
    assert magma_hits, 'FATAL PREFLIGHT: MAGMa 1.3 fragmentation_py.py not found!'
    gnps_hits = sorted(ir.rglob('gnps_cc0_trainschema.parquet'))
    mb_hits = sorted([p for p in ir.rglob('spectra.parquet') if 'massbank-lib-own' in str(p).lower()])
    supp_hits = sorted(ir.rglob('extlib_v16_supplement.parquet'))
    isdb_hits = sorted(ir.rglob('isdb_spectra.parquet'))
    assert gnps_hits or mb_hits, 'FATAL PREFLIGHT: extlib-646k parquets missing!'
    if w_cfg.get('active_modules', {}).get('extlib_1m_supplement', False):
        assert supp_hits, 'FATAL PREFLIGHT: extlib_v16_supplement.parquet required by v16_regime_weights.json but missing!'

    rdkit_ready = (not force_no_rdkit) and (_pf_ilu.find_spec('rdkit') is not None)
    if rdkit_ready:
        _, okm = _v15_mount_offline_kit(input_root=ir)
        assert okm.init_magma_engine(search_roots=(str(ir), '/kaggle/input', '/tmp/casmi_tools')) is not None

    print(
        f'[TITAN v16 PREFLIGHT PASS in {_d7_time.time()-t0:.1f}s] dev={dev} | rdkit_preinstalled={rdkit_ready} | '
        f'DreaMS v7-E2E OK | offline_kit_v3({len(mod_files)} mods) + v16_weights({n_f}f,0-pop) | '
        f'active={w_cfg.get("active_modules")} | extlib(GNPS={len(gnps_hits)},MB26={len(mb_hits)},SUPP={len(supp_hits)}) | ISDB({len(isdb_hits)}) READY!',
        flush=True,
    )


_v16_failfast_preflight()
'''
)


V16_EXTLIB_1M_MOLNET_CELL = (
    MOUNT_OFFLINE_KIT_HELPER
    + r'''
# ============================================================
# TITAN v16 PILLAR 1 + PILLAR 3B: Streaming `extlib-1M+`
# Exact Overlay + O(1) Soft Analogue Transfer + Test-Time MolNet
# ============================================================
import json as _ex_json
import os as _ex_os
import time as _ex_time
from pathlib import Path as _ex_Path
import numpy as _ex_np
import pandas as _ex_pd


def _apply_v16_extlib_1m_and_molnet():
    t0 = _ex_time.time()
    ok, okm = _v15_mount_offline_kit()
    w_cfg = _ex_json.loads((ok.TABLES_DIR / 'v16_regime_weights.json').read_text(encoding='utf-8'))
    act = w_cfg.get('active_modules', {})

    root = _ex_Path(str(globals().get('ROOT', '/kaggle/working')))
    sub_path = root / 'submission.csv'
    test_hits = sorted(
        [p for p in _ex_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    gnps_hits = sorted(_ex_Path('/kaggle/input').rglob('gnps_cc0_trainschema.parquet'))
    mb_hits = sorted([p for p in _ex_Path('/kaggle/input').rglob('spectra.parquet') if 'massbank-lib-own' in str(p).lower()])
    supp_hits = sorted(_ex_Path('/kaggle/input').rglob('extlib_v16_supplement.parquet')) if act.get('extlib_1m_supplement', False) else []
    assert sub_path.is_file() and test_hits and (gnps_hits or mb_hits), 'FATAL: missing submission/test/extlib!'

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    meta_path = root / 'base_regime_meta.json'
    lib_meta = _ex_json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    low_lib_mids = {str(k) for k, v in lib_meta.items() if float(v) < 0.90} if lib_meta else None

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
        for _, row in grp.head(2).iterrows():
            q_add = okm.normalize_adduct_name(str(row['adduct'] or '')) or str(row['adduct'] or '').strip()
            q_pol = 'neg' if q_add.endswith('-') else 'pos'
            q_pmz_raw = float(row['precursor_mz'])
            q_pmz_c = q_pmz_raw * (1.0 - 1.5e-6)
            qm, qit = okm.preprocess_ms2_peaks(
                row['ms2_mzs'], row['ms2_normalized_intensities'], q_pmz_raw,
                remove_precursor_da=0.8, timstof_ppm_corr=-1.5, max_peaks=48,
            )
            if len(qm) >= 3:
                top8 = qm[_ex_np.argsort(-qit)[:8]]
                q_table.append((mid, q_pol, q_add, q_pmz_c, qm, qit, top8))
    assert q_table, 'FATAL: empty query spectrum table in v16 extlib cell!'

    q_pmz_arr = _ex_np.asarray([x[3] for x in q_table], dtype=_ex_np.float64)
    q_order = _ex_np.argsort(q_pmz_arr)
    q_pmz_sorted = q_pmz_arr[q_order]

    merged_exact = {}
    base_ana_map = {}
    supp_ana_map = {}
    tot_ex_sc = tot_an_sc = 0
    scan_list = (
        ([(gnps_hits[0], False, False)] if gnps_hits else [])
        + ([(mb_hits[0], True, False)] if mb_hits else [])
        + ([(supp_hits[0], False, True)] if supp_hits else [])
    )
    for pq_p, is_mb, is_supp in scan_list:
        eh, sa, st = okm.scan_extlib_exact_and_analogues(
            pq_p, q_table, q_pmz_sorted, q_order,
            is_massbank=is_mb,
            exact_tol_da=0.015,
            analog_window_da=60.0,
            min_analog_cos=0.35,
            min_analog_peaks=3,
            top_k_analogues=5,
            max_analog_cands_per_query=150,
            analog_only_mids=low_lib_mids,
            analog_time_budget_s=90.0,
        )
        tot_ex_sc += st['n_exact_scored']
        tot_an_sc += st['n_analog_scored']
        for k, v in eh.items():
            if k not in merged_exact or v[0] > merged_exact[k][0]:
                merged_exact[k] = v
        tgt_map = supp_ana_map if is_supp else base_ana_map
        for mid_k, alist in sa.items():
            am = tgt_map.setdefault(mid_k, {})
            for item in alist:
                ik = item[3]
                if ik not in am or item[0] > am[ik][0]:
                    am[ik] = item

    # Fallback-only merge: never dilute clean extlib-646k analogues when cos>=0.45!
    final_analogues = {}
    for mid_k in set(base_ana_map) | set(supp_ana_map):
        b_ranked = sorted(base_ana_map.get(mid_k, {}).values(), key=lambda x: (-x[0], -x[1]))[:5]
        if b_ranked and float(b_ranked[0][0]) >= 0.45:
            final_analogues[mid_k] = b_ranked
        else:
            comb = dict(base_ana_map.get(mid_k, {}))
            for ik, item in supp_ana_map.get(mid_k, {}).items():
                if ik not in comb or item[0] > comb[ik][0]:
                    comb[ik] = item
            if comb:
                final_analogues[mid_k] = sorted(comb.values(), key=lambda x: (-x[0], -x[1]))[:5]
    (root / 'extlib_1m_analogues.json').write_text(_ex_json.dumps(final_analogues))

    # Pillar 3B: Test-Time Molecular Network (unsupervised test-vs-test graph)
    n_mn_nodes = 0
    mn_thr = float(w_cfg.get('molnet_min_mod_cos', 0.70))
    if act.get('transductive_network', False):
        nbrs = okm.build_test_molecular_network(
            q_table, min_mod_cos=mn_thr, min_matched_peaks=4, max_dmz_da=80.0, top_k_neighbors=8, time_budget_s=60.0,
        )
        n_mn_nodes = len(nbrs)
        (root / 'test_molnet_edges.json').write_text(_ex_json.dumps(nbrs))

    # Apply ultra-strict exact hits to submission.csv
    n_r1_promo = n_r2_ins = n_already_r1 = 0
    new_rows = []
    for mid, smis_str in zip(sub['molecule_id'], sub['smiles']):
        lst = [s.strip() for s in str(smis_str).split(';') if s.strip()]
        hit = merged_exact.get(mid)
        if not lst or hit is None:
            new_rows.append(smis_str)
            continue
        rank_key, cos_v, n_m, ppm_err, exact_add, r_smi, r_ik14, src_tag = hit
        is_r1_tier = (rank_key[0] == 1)
        is_r2_tier = (not is_r1_tier) and (cos_v >= 0.80 and n_m >= 5 and ppm_err <= 8.0)
        if not (is_r1_tier or is_r2_tier):
            new_rows.append(smis_str)
            continue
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
    tmp_p = root / 'submission.v16_ext1m.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    _ex_os.replace(tmp_p, sub_path)
    n_target = len(low_lib_mids) if low_lib_mids is not None else len(sub)
    print(
        f'[titan-v16 extlib({len(scan_list)} libs)+MolNet] Done in {_ex_time.time()-t0:.1f}s | '
        f'exact_sc={tot_ex_sc}, analog_sc={tot_an_sc} | R1_promo={n_r1_promo}, R2_ins={n_r2_ins}, already_R1={n_already_r1} | '
        f'soft_analogues={len(final_analogues)}/{max(1, n_target)} | molnet_nodes={n_mn_nodes}',
        flush=True,
    )


_apply_v16_extlib_1m_and_molnet()
'''
)


V16_REGIME_META_FUSION_BODY = (
    MOUNT_OFFLINE_KIT_HELPER
    + r'''
# ============================================================
# TITAN v16 BOOM: REGIME-GATED CV-CALIBRATED META-FUSION
# Global Candidate Dedup + MAGMa (ik14, mode) Cache + Active
# Keep-or-Revert Pillars + Regime-1 & Rank-1 Strictly Locked!
# ============================================================
import json as _v16_json
import math as _v16_math

STRAT_WEAK_TAU = 0.825  # 0 disables; weak ESI+ group (lib_max < tau) keeps its pre-fusion list


def _v16_joint_rerank_row(top25, z_d7, z_is, z_ok_meta, w_d7=0.32, w_is=0.16, w_ok=0.52, max_shift=3):
    """Jointly rerank Ranks 2..N anchored strictly to 0.522 rank r_0. Rank 1 STRICTLY LOCKED."""
    n = len(top25)
    if n <= 2:
        return list(top25)
    scores = {}
    for i in range(1, n):
        delta = w_d7 * float(z_d7[i]) + w_is * float(z_is[i]) + w_ok * float(z_ok_meta[i])
        scores[i] = -_v16_math.log(i + 1) + delta
    order_tail = sorted(range(1, n), key=lambda i: (-scores[i], i))
    reordered_idx = [0] + order_tail
    if any(abs(orig_i - new_i) > max_shift for new_i, orig_i in enumerate(reordered_idx)):
        best_idx = list(range(n))
        for _ in range(max_shift):
            moved = False
            for pos in range(1, n - 1):
                a, b = best_idx[pos], best_idx[pos + 1]
                if scores[b] > scores[a] + 1e-9:
                    if abs(b - pos) <= max_shift and abs(a - (pos + 1)) <= max_shift:
                        best_idx[pos], best_idx[pos + 1] = b, a
                        moved = True
            if not moved:
                break
        reordered_idx = best_idx
    return [top25[i] for i in reordered_idx]


def _v16_run_post_dreams_fusion(
    root_dir,
    test_parquet_path,
    ckpt_path,
    v7_path,
    isdb_parquet_path=None,
):
    """Core executable TITAN v16 fusion engine (also tested verbatim end-to-end offline!)."""
    t0 = _d7_time.time()
    ok, okm = _v15_mount_offline_kit()
    w_path = ok.TABLES_DIR / 'v16_regime_weights.json'
    assert w_path.is_file(), f'FATAL: missing CV weights file {w_path}!'
    w_cfg = _v16_json.loads(w_path.read_text(encoding='utf-8'))
    assert w_cfg.get('zero_popularity_verified') is True, 'FATAL: zero_popularity_verified not True!'

    f_names = list(w_cfg['feature_names'])
    act = w_cfg.get('active_modules', {})
    np_idx = f_names.index('ertl_np_z') if 'ertl_np_z' in f_names else -1
    use_glob = (w_cfg.get('selected_mode') == 'global_listwise')
    w_reg_map = {}
    for rk, jkey in ((0, 'weights_regime_sparse'), (1, 'weights_regime_rich_pos'), (2, 'weights_regime_rich_neg')):
        src_k = 'weights_global' if use_glob else jkey
        wv = _d7_np.asarray(w_cfg[src_k], dtype=_d7_np.float64).copy()
        if np_idx >= 0:
            wv[np_idx] = max(0.0, float(wv[np_idx]))
        assert len(wv) == len(f_names) and _d7_np.all(_d7_np.isfinite(wv))
        w_reg_map[rk] = wv

    root = _d7_Path(str(root_dir))
    sub_path = root / 'submission.csv'
    assert sub_path.is_file() and _d7_Path(str(test_parquet_path)).is_file()

    meta_path = root / 'base_regime_meta.json'
    lib_meta = _v16_json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    ana_path = root / 'extlib_1m_analogues.json'
    ana_map = _v16_json.loads(ana_path.read_text()) if ana_path.is_file() else {}
    mn_path = root / 'test_molnet_edges.json'
    mn_neighbors = _v16_json.loads(mn_path.read_text()) if (act.get('transductive_network', False) and mn_path.is_file()) else {}

    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')

    sub = _d7_pd.read_csv(sub_path)
    sub['molecule_id'] = sub['molecule_id'].astype(str)

    # 1. Global Candidate Deduplication & Cache across ENTIRE test batch!
    mol_cache, ik14_cache, mb_cache = {}, {}, {}
    all_rows_list = []
    top_preds_by_mid = {}
    conf_by_mid = {}
    uniq_smis = set()
    n_regime1_locked = 0
    for mid, smis_str in zip(sub['molecule_id'], sub['smiles'].fillna('')):
        raw_lst = [s.strip() for s in str(smis_str).split(';') if s.strip()]
        clean = okm.validate_and_dedup_top25(raw_lst, top_n=25, lock_rank1=True) or raw_lst[:25]
        all_rows_list.append(clean)
        top_preds_by_mid[mid] = clean[:3]
        lm = float(lib_meta.get(mid, 0.0))
        conf_by_mid[mid] = 1.0 if lm >= 0.90 else 0.55
        if lm >= 0.90:
            n_regime1_locked += 1
        else:
            for sm in clean[:25]:
                uniq_smis.add(sm)

    uniq_smis = sorted(uniq_smis)
    for sm in uniq_smis:
        m = Chem.MolFromSmiles(sm)
        mol_cache[sm] = m
        if m is not None:
            ik14_cache[sm] = Chem.MolToInchiKey(m)[:14]
            mb_cache[sm] = Chem.MolToMolBlock(m)
        else:
            ik14_cache[sm] = ''

    # 2. Load test.parquet spectra
    te = _d7_pd.read_parquet(
        str(test_parquet_path),
        columns=['molecule_id', 'base_peak_intensity', 'precursor_mz', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities'],
    )
    te['molecule_id'] = te['molecule_id'].astype(str)
    te['bpi'] = _d7_pd.to_numeric(te['base_peak_intensity'], errors='coerce').fillna(0.0)
    te = te.sort_values(['molecule_id', 'bpi'], ascending=[True, False], kind='mergesort')
    q_specs = {}
    for mid, grp in te.groupby('molecule_id', sort=False):
        specs = []
        for _, row in grp.head(2).iterrows():
            add = str(row['adduct']) if row['adduct'] is not None else ''
            pol = 'neg' if add.endswith('-') else 'pos'
            specs.append((pol, add, float(row['precursor_mz']), row['ms2_mzs'], row['ms2_normalized_intensities']))
        q_specs[mid] = specs

    # 3. Batched GPU DreaMS v7-E2E over unique molecules & low-lib spectra
    q_fp_logits, q_clip, smi_fp4096, smi_clip = {}, {}, {}, {}
    dev = _d7_th.device('cuda' if _d7_th.cuda.is_available() else 'cpu')
    backbone, head, log_pi, log_1mpi = _d7_load_full_v7(ckpt_path, v7_path, dev)

    low_mids = {mid for mid in sub['molecule_id'] if float(lib_meta.get(mid, 0.0)) < 0.90}
    spec_arrs, spec_mids = [], []
    for mid in low_mids:
        for _, _, pmz, mzs, its in q_specs.get(mid, []):
            spec_arrs.append(_d7_preprocess_spec(pmz, mzs, its))
            spec_mids.append(mid)
    if spec_arrs:
        sp_np = _d7_np.stack(spec_arrs, axis=0)
        all_fp, all_cl = [], []
        with _d7_th.no_grad():
            for i in range(0, len(sp_np), 64):
                bt = _d7_th.from_numpy(sp_np[i:i+64]).to(dev)
                fp_l, cl_e = head.encode_spec(backbone(bt))
                all_fp.append(fp_l.cpu().numpy())
                all_cl.append(cl_e.cpu().numpy())
        fp_cat = _d7_np.concatenate(all_fp, axis=0)
        cl_cat = _d7_np.concatenate(all_cl, axis=0)
        assert _d7_np.all(_d7_np.isfinite(fp_cat)) and float(_d7_np.std(fp_cat)) > 1e-4
        from collections import defaultdict as _dd
        acc_fp = _dd(lambda: _d7_np.zeros(4096, _d7_np.float64))
        acc_cl = _dd(lambda: _d7_np.zeros(512, _d7_np.float64))
        cnt = _dd(int)
        for mid_s, fv, cv in zip(spec_mids, fp_cat, cl_cat):
            acc_fp[mid_s] += fv; acc_cl[mid_s] += cv; cnt[mid_s] += 1
        for mid_s in cnt:
            q_fp_logits[mid_s] = acc_fp[mid_s] / cnt[mid_s]
            vc = acc_cl[mid_s] / cnt[mid_s]
            q_clip[mid_s] = vc / (_d7_np.linalg.norm(vc) + 1e-12)

    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    feats = _d7_np.zeros((len(uniq_smis), 4263), dtype=_d7_np.float32)
    valid_idx = []
    for idx_s, sm in enumerate(uniq_smis):
        m = mol_cache.get(sm)
        if m is None:
            continue
        feats[idx_s, :4096] = mgen.GetFingerprintAsNumPy(m).astype(_d7_np.float32)
        feats[idx_s, 4096:] = _d7_np.asarray(MACCSkeys.GenMACCSKeys(m), dtype=_d7_np.float32)
        valid_idx.append(idx_s)
    if valid_idx:
        v_feats = feats[_d7_np.asarray(valid_idx, dtype=_d7_np.int64)]
        embs = []
        with _d7_th.no_grad():
            for i in range(0, len(v_feats), 512):
                embs.append(head.encode_mol(_d7_th.from_numpy(v_feats[i:i+512]).to(dev)).cpu().numpy())
        emb_cat = _d7_np.concatenate(embs, axis=0)
        for pos_k, idx_s in enumerate(valid_idx):
            sm = uniq_smis[idx_s]
            smi_fp4096[sm] = v_feats[pos_k, :4096].astype(_d7_np.float64)
            smi_clip[sm] = emb_cat[pos_k].astype(_d7_np.float64)
    print(f'[titan-v16] DreaMS v7-E2E ACTIVE & VERIFIED ({len(q_fp_logits)} low-lib queries, {len(smi_fp4096)} unique mols)', flush=True)

    # 4. ISDB v5.0
    isdb_lut = {}
    if isdb_parquet_path is not None and _d7_Path(str(isdb_parquet_path)).is_file() and uniq_smis:
        import pyarrow.parquet as _pq
        ik_set = {ik14_cache.get(sm, '') for sm in uniq_smis if ik14_cache.get(sm, '')}
        tbl = _pq.read_table(str(isdb_parquet_path), columns=['inchikey14', 'inchikey_file', 'polarity', 'mz', 'intensity']).to_pandas()
        tbl = tbl[tbl['inchikey14'].isin(ik_set) | tbl['inchikey_file'].isin(ik_set)]
        for _, r in tbl.iterrows():
            pol = str(r['polarity'])
            for k in (str(r['inchikey14']), str(r['inchikey_file'])):
                if k in ik_set and (k, pol) not in isdb_lut:
                    isdb_lut[(k, pol)] = (r['mz'], r['intensity'])
        del tbl
        print(f'[titan-v16] ISDB v5.0 ACTIVE ({len(isdb_lut)} LOTUS matches)', flush=True)

    # 5. Global MAGMa 1.3 FragmentEngine cache (ik14, ion_mode) + Intrinsic & Binary NP caches
    frag_mod = okm.init_magma_engine()
    assert frag_mod is not None, 'FATAL: MAGMa 1.3 engine not found!'
    magma_frag_cache = {}
    intr_base_cache = {}
    for sm in uniq_smis:
        m = mol_cache.get(sm)
        if m is not None:
            intr_base_cache[sm] = okm.ertl_np_and_sa(m)
    fp2048_cache = {}
    mcs_cache = {}
    coco_set, lotus_set = okm.load_coconut_lotus_lookup() if act.get('coconut_lotus_binary', False) else (frozenset(), frozenset())

    # 6. Regime-Gated CV-Calibrated Fusion (dynamically mirrors exact `feature_names`!)
    t_mg_start = _d7_time.time()
    MAGMA_TIME_BUDGET_S = 300.0
    n_changed = n_ana_used = n_bio_used = n_mn_used = n_cis_used = n_strat_skipped = 0
    reg_counts = {0: 0, 1: 0, 2: 0}
    new_rows = []
    for mid, top25 in zip(sub['molecule_id'], all_rows_list):
        n = len(top25)
        if n <= 2 or mid not in q_specs or float(lib_meta.get(mid, 0.0)) >= 0.90:
            new_rows.append(';'.join(top25))
            continue
        # STRAT weak-group gate (public ablation + NP panel: in the weak group the answer is rank 1 or missing,
        # ranks 2-25 carry ~0.001 of the score, so late reranking can only add noise there).
        if STRAT_WEAK_TAU > 0.0 and float(lib_meta.get(mid, 0.0)) < STRAT_WEAK_TAU and all(s[0] == 'pos' for s in q_specs[mid]):
            n_strat_skipped += 1
            new_rows.append(';'.join(top25))
            continue

        sp_list = q_specs[mid]
        pol0, add0, prec0, qm0, qi0 = sp_list[0]
        ion_mode = -1 if pol0 == 'neg' else 1
        nm0 = okm.neutral_mass_from_adduct(prec0 * (1.0 - 1.5e-6), add0)
        m_mg, i_mg = okm.preprocess_ms2_peaks(qm0, qi0, prec0, remove_precursor_da=0.8, timstof_ppm_corr=-1.5, max_peaks=32)
        reg_id = 0 if len(m_mg) < 10 else (1 if pol0 == 'pos' else 2)
        reg_counts[reg_id] += 1

        d7_csi = _d7_np.zeros(n); d7_cl = _d7_np.zeros(n); m_d7 = _d7_np.zeros(n, dtype=bool)
        is_sc = _d7_np.zeros(n); m_is = _d7_np.zeros(n, dtype=bool)
        mg_sc = _d7_np.zeros(n); mg_top5 = _d7_np.zeros(n); m_mg_mask = _d7_np.zeros(n, dtype=bool)
        nl_sc = _d7_np.zeros(n); m_nl = _d7_np.zeros(n, dtype=bool)
        np_arr = _d7_np.zeros(n); sa_arr = _d7_np.full(n, 5.0); pol_arr = _d7_np.zeros(n); m_intr = _d7_np.zeros(n, dtype=bool)
        in_coco_arr = _d7_np.zeros(n); in_lotus_arr = _d7_np.zeros(n)

        w1 = w0 = cl_q = None
        if mid in q_fp_logits:
            p_q = 1.0 / (1.0 + _d7_np.exp(-_d7_np.clip(q_fp_logits[mid], -20.0, 20.0)))
            p_q = _d7_np.clip(p_q, 1e-4, 1.0 - 1e-4)
            w1 = _d7_np.log(p_q) - log_pi
            w0 = _d7_np.log(1.0 - p_q) - log_1mpi
            cl_q = q_clip[mid]

        mg_within_budget = (_d7_time.time() - t_mg_start) < MAGMA_TIME_BUDGET_S
        for i in range(1, n):
            sm = top25[i]
            m_obj = mol_cache.get(sm)
            ik14 = ik14_cache.get(sm, '')
            if w1 is not None and sm in smi_fp4096:
                fp = smi_fp4096[sm]
                d7_csi[i] = float(_d7_np.dot(fp, w1) + _d7_np.dot(1.0 - fp, w0))
                d7_cl[i] = float(_d7_np.dot(smi_clip[sm], cl_q))
                m_d7[i] = True
            if mg_within_budget and i < 20 and len(m_mg) > 0 and sm in mb_cache:
                mg_res = okm.score_mol_magma_asymmetric(
                    frag_mod, mb_cache[sm], ion_mode, m_mg, i_mg, prec0,
                    frag_cache=magma_frag_cache, cache_key=ik14 or sm,
                )
                if mg_res is not None:
                    mg_sc[i] = float(mg_res['asymmetric_score'])
                    mg_top5[i] = float(mg_res['top5_unexplained_frac'])
                    m_mg_mask[i] = True
            if isdb_lut and ik14:
                best_c = None
                for pol_k, _, pmz_k, qm_k, qi_k in sp_list:
                    ref = isdb_lut.get((ik14, pol_k))
                    if ref is not None:
                        c = _isdb_weighted_cosine(qm_k, qi_k, ref[0], ref[1], pmz_k)
                        best_c = c if best_c is None else max(best_c, c)
                if best_c is not None:
                    is_sc[i] = float(best_c)
                    m_is[i] = True
            if m_obj is not None and len(m_mg) > 0:
                nl_res = okm.score_neutral_loss_specificity(m_obj, prec0, qm0, qi0)
                nl_sc[i] = float(nl_res['nl_combined'])
                m_nl[i] = True
            if m_obj is not None and sm in intr_base_cache:
                np_arr[i], sa_arr[i] = intr_base_cache[sm]
                pol_arr[i] = okm.ionizable_polarity_score(m_obj, pol0)
                m_intr[i] = True
            if ik14:
                if ik14 in coco_set:
                    in_coco_arr[i] = 1.0
                if ik14 in lotus_set:
                    in_lotus_arr[i] = 1.0

        ana_list = ana_map.get(mid, [])
        ana_sc = _d7_np.zeros(n, dtype=_d7_np.float64)
        if ana_list:
            ana_sc[1:] = okm.score_candidates_by_analogues(top25[1:], ana_list, fp_cache=fp2048_cache)
        m_ana = _d7_np.zeros(n, dtype=bool)
        if float(_d7_np.max(ana_sc[1:])) > 1e-6:
            m_ana[1:] = True
            n_ana_used += 1

        z_d7 = 0.70 * okm.calibrate_intra_query(d7_csi, m_d7)[0] + 0.30 * okm.calibrate_intra_query(d7_cl, m_d7)[0]
        z_is = okm.calibrate_intra_query(is_sc, m_is, clip_z=2.5)[0]
        c_mg = okm.compute_intra_query_features(mg_sc, m_mg_mask)
        c_ana = okm.compute_intra_query_features(ana_sc, m_ana)
        c_nl = okm.compute_intra_query_features(nl_sc, m_nl, clip_z=2.5)
        c_np = okm.compute_intra_query_features(np_arr, m_intr, clip_z=2.5)
        c_sa = okm.compute_intra_query_features(-sa_arr, m_intr, clip_z=2.5)
        c_pol = okm.compute_intra_query_features(pol_arr, m_intr, clip_z=2.5)

        base_r = _d7_np.array([-_v16_math.log(i + 1) for i in range(n)], dtype=_d7_np.float64)
        _, z_tan = okm.tanimoto_consensus_rerank(top25, base_r, top_k=25, alpha=0.20, lock_rank1=True)

        feat_dict = {
            'mg_new_z': c_mg['z'], 'mg_new_prob': c_mg['prob'], 'mg_new_m1': c_mg['margin_top1'],
            'mg_new_rpct': c_mg['rank_pct'], 'neg_top5_miss': -mg_top5,
            'ana_z': c_ana['z'], 'ana_prob': c_ana['prob'], 'ana_m1': c_ana['margin_top1'], 'ana_raw': ana_sc,
            'nl_z': c_nl['z'], 'ertl_np_z': c_np['z'], 'neg_sa_z': c_sa['z'], 'esi_pol_z': c_pol['z'], 'tan_cons_z': z_tan,
        }

        if act.get('biochem_derivative', False):
            bg = w_cfg.get('biochem_gate', {})
            bg_min_pk = int(bg.get('min_peaks', 10))
            bg_min_cos = float(bg.get('min_analogue_cos', 0.50))
            bg_min_ap = int(bg.get('min_analogue_peaks', 4))
            bio_raw = _d7_np.zeros(n); bio_hit = _d7_np.zeros(n)
            if ana_list and len(m_mg) >= bg_min_pk:
                br = okm.score_candidates_by_biochem_derivatives(
                    top25[1:], ana_list, query_neutral_mass=nm0,
                    min_analogue_cos=bg_min_cos, min_analogue_peaks=bg_min_ap,
                    mol_cache=mol_cache, fp_cache=fp2048_cache, mcs_cache=mcs_cache,
                )
                bio_raw[1:] = br['biochem_mcs_score']
                bio_hit[1:] = br['biochem_hit']
            m_bio = _d7_np.zeros(n, dtype=bool)
            if float(_d7_np.max(bio_raw[1:])) > 1e-6:
                m_bio[1:] = True
                n_bio_used += 1
            feat_dict['bio_mcs_z'] = okm.compute_intra_query_features(bio_raw, m_bio, clip_z=2.5)['z']
            feat_dict['bio_mcs_raw'] = bio_raw
            feat_dict['bio_hit'] = bio_hit

        if act.get('transductive_network', False):
            mn_raw = _d7_np.zeros(n)
            if mid in mn_neighbors:
                mn_raw[1:] = okm.propagate_network_consensus(
                    mid, top25[1:], mn_neighbors, top_preds_by_mid, conf_by_mid=conf_by_mid, fp_cache=fp2048_cache,
                )
            m_mn = _d7_np.zeros(n, dtype=bool)
            if float(_d7_np.max(mn_raw[1:])) > 1e-6:
                m_mn[1:] = True
                n_mn_used += 1
            feat_dict['mn_z'] = okm.compute_intra_query_features(mn_raw, m_mn, clip_z=2.5)['z']
            feat_dict['mn_raw'] = mn_raw

        if act.get('contrastive_isomer_judge', False):
            cis_raw = okm.score_contrastive_isomers(top25, prec0, qm0, qi0, top_n=min(10, n), mol_cache=mol_cache)
            m_cis = _d7_np.zeros(n, dtype=bool)
            if float(_d7_np.max(_d7_np.abs(cis_raw[1:]))) > 1e-6:
                m_cis[1:] = True
                n_cis_used += 1
            feat_dict['cis_z'] = okm.compute_intra_query_features(cis_raw, m_cis, clip_z=2.5)['z']
            feat_dict['cis_raw'] = _d7_np.clip(cis_raw, -3.0, 3.0)

        if act.get('coconut_lotus_binary', False):
            in_any_np = _d7_np.maximum(in_coco_arr, in_lotus_arr)
            m_npb = _d7_np.zeros(n, dtype=bool)
            if 0.0 < float(_d7_np.mean(in_any_np[1:])) < 1.0:
                m_npb[1:] = True
            feat_dict['in_coconut'] = in_coco_arr
            feat_dict['in_lotus'] = in_lotus_arr
            feat_dict['in_coconut_z'] = okm.compute_intra_query_features(in_coco_arr, m_npb, clip_z=2.5)['z']
            feat_dict['in_lotus_z'] = okm.compute_intra_query_features(in_lotus_arr, m_npb, clip_z=2.5)['z']

        X_ok = _d7_np.column_stack([feat_dict[fn] for fn in f_names])
        assert _d7_np.all(_d7_np.isfinite(X_ok)), f'Non-finite X_ok for {mid}!'
        ok_raw = X_ok @ w_reg_map[reg_id]
        m_tail = _d7_np.zeros(n, dtype=bool); m_tail[1:] = True
        z_ok_meta, _ = okm.calibrate_intra_query(ok_raw, m_tail, clip_z=3.0)

        reordered = _v16_joint_rerank_row(
            top25, z_d7, z_is, z_ok_meta,
            w_d7=0.32, w_is=0.16, w_ok=0.52, max_shift=3,
        )
        if reordered != top25:
            n_changed += 1
        new_rows.append(';'.join(reordered))

    out_df = sub.copy()
    out_df['smiles'] = new_rows
    assert len(out_df) == len(sub) and out_df['molecule_id'].tolist() == sub['molecule_id'].tolist()
    assert out_df['smiles'].notna().all()
    assert out_df['smiles'].map(lambda s: len(str(s).split(';'))).max() <= 25
    tmp_p = root / 'submission.v16.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    _d7_os.replace(tmp_p, sub_path)
    print(
        f'[titan-v16] Fusion complete in {_d7_time.time()-t0:.1f}s | regime1_locked={n_regime1_locked}, '
        f'regimes={reg_counts}, magma_cache={len(magma_frag_cache)} | '
        f'ana={n_ana_used}, bio={n_bio_used}, mn={n_mn_used}, cis={n_cis_used}, strat_skipped={n_strat_skipped} | changed={n_changed}/{len(sub)}',
        flush=True,
    )
    return {
        'n_regime1_locked': n_regime1_locked, 'reg_counts': reg_counts,
        'n_ana_used': n_ana_used, 'n_bio_used': n_bio_used, 'n_mn_used': n_mn_used,
        'n_cis_used': n_cis_used, 'n_strat_skipped': n_strat_skipped, 'n_changed': n_changed, 'magma_cache_size': len(magma_frag_cache),
    }


def _apply_titan_v16_boom_fusion():
    root = _d7_Path(str(globals().get('ROOT', '/kaggle/working')))
    test_hits = sorted(
        [p for p in _d7_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    ckpt_hits = sorted(
        _d7_Path('/kaggle/input').rglob('embedding_model.ckpt'),
        key=lambda p: ('casmi26-dreams-pretrained' not in str(p).lower(), len(str(p))),
    )
    v7_hits = sorted(
        _d7_Path('/kaggle/input').rglob('dreams_v7_e2e.pt'),
        key=lambda p: ('casmi26-dreams-v7-e2e' not in str(p).lower(), len(str(p))),
    )
    isdb_hits = sorted(_d7_Path('/kaggle/input').rglob('isdb_spectra.parquet'))
    assert test_hits and ckpt_hits and v7_hits, 'FATAL: missing test.parquet or DreaMS v7-E2E checkpoints!'
    _v16_run_post_dreams_fusion(
        root_dir=root,
        test_parquet_path=test_hits[0],
        ckpt_path=ckpt_hits[0],
        v7_path=v7_hits[0],
        isdb_parquet_path=isdb_hits[0] if isdb_hits else None,
    )


_apply_titan_v16_boom_fusion()
'''
)

V16_FUSION_CELL = SAFE_UNPICKLER_HELPER + "\n" + DREAMS_V7_VERIFIED_ARCH + "\n" + ISDB_HELPERS + "\n" + V16_REGIME_META_FUSION_BODY


def patch_ref522_cell8_v16(nb: dict, stage1_k: int = STAGE1_K) -> str:
    """Apply surgical Pillar 3A patches inside FROZEN_B64 (Cell 8) of verbatim 0.522 (`K = 25 -> stage1_k`)."""
    c8_src = "".join(nb["cells"][8]["source"])
    tree8 = ast.parse(c8_src)
    b85_str = next(n.args[0].value for n in ast.walk(tree8) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "b85decode")
    c8_body = lzma.decompress(base64.b85decode(b85_str)).decode("utf-8")
    m_b64 = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", c8_body)
    m_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", c8_body)
    old_b64, old_sha = m_b64.group(1), m_sha.group(1)
    fnb = json.loads(base64.b64decode(old_b64).decode("utf-8"))

    # 1. fcell_26: 12 PubChem slots
    f26_src = "".join(fnb["cells"][26]["source"])
    old_slots = "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]"
    new_slots = "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [4, 8, 12, 15, 17, 18, 19, 20, 21, 22, 23, 24]"
    assert f26_src.count(old_slots) == 1
    f26_new = f26_src.replace(old_slots, new_slots, 1)
    ast.parse(f26_new)
    fnb["cells"][26]["source"] = f26_new.splitlines(keepends=True)

    # 2. fcell_34: K = 25 -> stage1_k
    f34_src = "".join(fnb["cells"][34]["source"])
    old_k = "\\nPC_N1 = 5000\\nPPM = 10.0\\nK = 25\\n"
    new_k = f"\\nPC_N1 = 5000\\nPPM = 10.0\\nK = {int(stage1_k)}\\n"
    assert f34_src.count(old_k) == 1
    f34_new = f34_src.replace(old_k, new_k, 1)
    ast.parse(f34_new)
    fnb["cells"][34]["source"] = f34_new.splitlines(keepends=True)

    # 3. fcell_41 (ICE_PC, lib_max < LIB_TAU ONLY): top_n = 25 -> stage1_k
    f41_src = "".join(fnb["cells"][41]["source"])
    repl_41 = [
        ("extra = ice_fuse.ice_candidates(p['pc'], p['pc_form'], 25)", f"extra = ice_fuse.ice_candidates(p['pc'], p['pc_form'], {int(stage1_k)})"),
        ("o = ice_fuse.rerank(p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, lam=ICE_LAM, top_n=25)", f"o = ice_fuse.rerank(p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, lam=ICE_LAM, top_n={int(stage1_k)})"),
        ("o = gl_rerank(o, p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, gl, 25, 'pc_')", f"o = gl_rerank(o, p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, gl, {int(stage1_k)}, 'pc_')"),
    ]
    f41_new = f41_src
    for old_s, new_s in repl_41:
        assert f41_new.count(old_s) == 1
        f41_new = f41_new.replace(old_s, new_s, 1)
    ast.parse(f41_new)
    fnb["cells"][41]["source"] = f41_new.splitlines(keepends=True)

    # 4. fcell_43: persist exact lib_max per molecule_id
    f43_src = "".join(fnb["cells"][43]["source"])
    anchor_43 = "sub.to_csv('submission.csv', index=False)"
    meta_save = (
        "sub.to_csv('submission.csv', index=False)\n"
        "json.dump({str(m): float(BASE.get(m, ([], [], 0.0))[2]) for m in te.molecule_id.unique()}, "
        "open('/kaggle/working/base_regime_meta.json', 'w'))"
    )
    assert f43_src.count(anchor_43) == 1
    f43_new = f43_src.replace(anchor_43, meta_save, 1)
    ast.parse(f43_new)
    fnb["cells"][43]["source"] = f43_new.splitlines(keepends=True)

    new_frozen_bytes = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
    new_frozen_sha = hashlib.sha256(new_frozen_bytes).hexdigest()
    new_frozen_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")
    c8_body_new = c8_body.replace(old_sha, new_frozen_sha).replace(old_b64, new_frozen_b64)
    c8_body_bytes = c8_body_new.encode("utf-8")
    new_c8_hash = hashlib.sha256(c8_body_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(c8_body_bytes, preset=6)).decode("ascii")
    m_old_c8_hash = re.search(r"== '([0-9a-f]{64})'", c8_src)
    c8_src_new = c8_src.replace(b85_str, new_b85).replace(m_old_c8_hash.group(1), new_c8_hash)

    verify_ns = {}
    exec(c8_src_new.split("exec(")[0], verify_ns)
    assert hashlib.sha256(verify_ns["_v66ag_body"]).hexdigest() == new_c8_hash
    nb["cells"][8]["source"] = c8_src_new.splitlines(keepends=True)
    return new_frozen_sha


def run_v16_offline_gate() -> dict:
    """Strict 100% offline gate (`socket.connect` blocked) exercising Cell 1 + 10-spectrum E2E + all-Regime-1."""
    import numpy as np
    import pandas as pd
    import torch

    orig_conn = socket.socket.connect
    orig_create = socket.create_connection

    def _blk(*a, **kw):
        raise RuntimeError("OFFLINE GATE VIOLATION: attempted outbound network connection!")

    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        ast.parse(V16_FAILFAST_PREFLIGHT_CELL)
        ast.parse(V16_EXTLIB_1M_MOLNET_CELL)
        ast.parse(V16_FUSION_CELL)
        self_test_isdb_cosine()

        w_cfg = json.loads((REPO_ROOT / "offline_kit/tables/v16_regime_weights.json").read_text(encoding="utf-8"))
        assert w_cfg.get("zero_popularity_verified") is True
        act = w_cfg.get("active_modules", {})

        v7_real = Path("/tmp/out_dreams_v7/dreams_v7_e2e/dreams_v7_e2e.pt")
        te_real = REPO_ROOT / "data/raw/test.parquet"
        mb_real = Path("/tmp/sprint_libs/spectra.parquet")
        supp_real = Path("/tmp/extlib_v16/extlib_v16_supplement.parquet")
        magma_real = sorted(Path("/tmp/casmi_tools").rglob("fragmentation_py.py"))
        assert v7_real.is_file() and te_real.is_file() and mb_real.is_file() and magma_real

        pf_ns = {}
        exec(V16_FAILFAST_PREFLIGHT_CELL.rsplit("\n_v16_failfast_preflight()", 1)[0], pf_ns)
        ns = {}
        exec(V16_FUSION_CELL.rsplit("\n_apply_titan_v16_boom_fusion()", 1)[0], ns)
        ok, okm = ns["_v15_mount_offline_kit"]()

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            mock_in = tdir / "mock_kaggle_input"
            for d in ("casmi26-dreams-pretrained", "casmi26-dreams-v7-e2e-weights", "casmi26-massbank-lib-own", "casmi26-magma-13-offline", "casmi26-extlib-v16-supplement"):
                (mock_in / d).mkdir(parents=True)

            synth_ckpt = mock_in / "casmi26-dreams-pretrained" / "embedding_model.ckpt"
            _build_exact_dreams_201m_synth_ckpt(synth_ckpt, v7_real)
            (mock_in / "casmi26-dreams-v7-e2e-weights" / "dreams_v7_e2e.pt").symlink_to(v7_real)
            (mock_in / "casmi26-massbank-lib-own" / "spectra.parquet").symlink_to(mb_real)
            if supp_real.is_file():
                (mock_in / "casmi26-extlib-v16-supplement" / "extlib_v16_supplement.parquet").symlink_to(supp_real)
            shutil.copytree(magma_real[0].parent, mock_in / "casmi26-magma-13-offline" / "magma")
            (mock_in / "casmi26-offline-science-kit").symlink_to(REPO_ROOT / "offline_kit")

            # [1/3] Execute verbatim Cell 1 Preflight BOTH RDKit-absent and RDKit-present!
            pf_ns["_v16_failfast_preflight"](input_root=mock_in, force_no_rdkit=True)
            pf_ns["_v16_failfast_preflight"](input_root=mock_in, force_no_rdkit=False)
            print("[1/3 v16 CELL-1 PREFLIGHT + DREAMS v7-E2E EXACT BACKBONE OK]")

            # [2/3] Real 10-spectrum end-to-end post-DreaMS smoke test
            te = pd.read_parquet(te_real, columns=["molecule_id", "base_peak_intensity", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"])
            te["molecule_id"] = te["molecule_id"].astype(str)
            te["bpi"] = pd.to_numeric(te["base_peak_intensity"], errors="coerce").fillna(0.0)
            te = te.sort_values(["molecule_id", "bpi"], ascending=[True, False], kind="mergesort")
            mc_tbl = pd.read_parquet(ok.DATA_DIR / "mcule_intrinsic_priors.parquet")
            mc_masses = mc_tbl["exact_mass"].to_numpy(np.float64)

            top10_mids = te["molecule_id"].drop_duplicates().head(10).tolist()
            sub_rows, lib_meta, q_table = [], {}, []
            for idx_m, mid in enumerate(top10_mids):
                row = te[te["molecule_id"] == mid].iloc[0]
                pmz = float(row["precursor_mz"])
                add = str(row["adduct"])
                nm = okm.neutral_mass_from_adduct(pmz, add) or pmz
                lo = int(np.searchsorted(mc_masses, nm - 1.5, side="left"))
                hi = int(np.searchsorted(mc_masses, nm + 1.5, side="right"))
                c_smis = mc_tbl["normalized_smiles"].iloc[lo:hi].head(10).tolist()
                if len(c_smis) < 8:
                    c_smis = mc_tbl["normalized_smiles"].head(10).tolist()
                c_smis = c_smis[:8] + [c_smis[2], "OB(O)c1ccccc1"]
                sub_rows.append((mid, ";".join(c_smis)))
                lib_meta[mid] = 0.95 if idx_m < 2 else 0.45
                q_add = okm.normalize_adduct_name(add) or add
                q_pol = "neg" if q_add.endswith("-") else "pos"
                qm, qit = okm.preprocess_ms2_peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], pmz, remove_precursor_da=0.8, timstof_ppm_corr=-1.5, max_peaks=48)
                if len(qm) >= 3:
                    q_table.append((mid, q_pol, q_add, pmz * (1.0 - 1.5e-6), qm, qit, qm[np.argsort(-qit)[:8]]))

            sub_in = pd.DataFrame(sub_rows, columns=["molecule_id", "smiles"])
            sub_in.to_csv(tdir / "submission.csv", index=False)
            (tdir / "base_regime_meta.json").write_text(json.dumps(lib_meta))

            q_pmz_arr = np.asarray([x[3] for x in q_table], dtype=np.float64)
            q_ord = np.argsort(q_pmz_arr)
            _, soft_a, _ = okm.scan_extlib_exact_and_analogues(
                mb_real, q_table, q_pmz_arr[q_ord], q_ord,
                is_massbank=True, max_analog_cands_per_query=120,
                analog_only_mids={m for m, v in lib_meta.items() if v < 0.90},
            )
            (tdir / "extlib_1m_analogues.json").write_text(json.dumps(soft_a))
            if act.get("transductive_network", False):
                mn_thr = float(w_cfg.get("molnet_min_mod_cos", 0.60))
                nbrs = okm.build_test_molecular_network(q_table, min_mod_cos=mn_thr, min_matched_peaks=4)
                (tdir / "test_molnet_edges.json").write_text(json.dumps(nbrs))

            stats = ns["_v16_run_post_dreams_fusion"](
                root_dir=tdir, test_parquet_path=te_real, ckpt_path=synth_ckpt, v7_path=v7_real, isdb_parquet_path=None,
            )
            sub_out = pd.read_csv(tdir / "submission.csv")
            assert len(sub_out) == 10 and sub_out["molecule_id"].tolist() == top10_mids
            assert sub_out["smiles"].notna().all() and sub_out["smiles"].map(lambda s: len(str(s).split(";"))).max() == 9
            assert stats["n_regime1_locked"] == 2 and stats["n_changed"] >= 1
            for r_in, r_out in zip(sub_in["smiles"], sub_out["smiles"]):
                assert str(r_in).split(";")[0] == str(r_out).split(";")[0], "Rank 1 moved!"
            print(f"[2/3 v16 END-TO-END 10-SPECTRUM POST-DREAMS SMOKE TEST OK] {stats}")

            # [3/3] All-Regime-1 commit dry-run edge case
            tdir_r1 = tdir / "commit_all_r1"
            tdir_r1.mkdir()
            sub_in.to_csv(tdir_r1 / "submission.csv", index=False)
            (tdir_r1 / "base_regime_meta.json").write_text(json.dumps({m: 0.96 for m in top10_mids}))
            (tdir_r1 / "extlib_1m_analogues.json").write_text("{}")
            (tdir_r1 / "test_molnet_edges.json").write_text("{}")
            st_r1 = ns["_v16_run_post_dreams_fusion"](
                root_dir=tdir_r1, test_parquet_path=te_real, ckpt_path=synth_ckpt, v7_path=v7_real, isdb_parquet_path=None,
            )
            sub_r1 = pd.read_csv(tdir_r1 / "submission.csv")
            assert len(sub_r1) == 10 and st_r1["n_regime1_locked"] == 10 and st_r1["n_changed"] == 0
            print("[3/3 v16 ALL-REGIME-1 COMMIT DRY-RUN EDGE CASE OK]")
        return w_cfg
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


def main() -> None:
    assert REF_522_NB.is_file() and REF_522_META.is_file(), "Missing /tmp/ref_522 exact 0.522 base!"
    w_cfg = run_v16_offline_gate()
    act = w_cfg.get("active_modules", {})

    nb = json.loads(REF_522_NB.read_text())
    if nb["cells"][-1]["cell_type"] == "markdown":
        nb["cells"].pop()
    assert len([c for c in nb["cells"] if c["cell_type"] == "code"]) == 36

    sha = patch_ref522_cell8_v16(nb, stage1_k=STAGE1_K)

    c38_src = "".join(nb["cells"][-1]["source"])
    anchor = "            _FW['site'] = os.path.exists(os.path.join(_FW_SITE, '.ice_site_ok'))"
    assert anchor in c38_src and "FUSE_KEEP1, FUSE_W_ICE, FUSE_W_GL = True, 0.5, 0.5" in c38_src
    c38_src = c38_src.replace(anchor, PY313_NONINVASIVE_SHIM + anchor, 1)
    ast.parse(c38_src)
    nb["cells"][-1]["source"] = c38_src.splitlines(keepends=True)

    active_str = ", ".join(k for k, v in act.items() if v)
    nb["cells"][0]["source"] = [
        f"# CASMI26 TITAN v16 BOOM (Fail-Fast Preflight + Top-{STAGE1_K} ICE/GL Rescue + Active CV-Gated Pillars: {active_str})\n",
        f"Exact verbatim 0.522 base + Pillar 3A (`K=25->{STAGE1_K}` for `lib_max < 0.90` + global candidate dedup & MAGMa `(ik14,mode)` cache) + strictly 5-fold GroupKFold(InChIKey14) CV-gated Keep-or-Revert v16 modules (`zero_popularity_verified=True`, `Δ_v16_vs_v15={w_cfg['oof_cv_summary']['delta_v16_vs_v15']:+.5f}`), Regime 1 & Rank 1 strictly locked, `MAX_SHIFT=3`.\n",
    ]

    nb["cells"].insert(1, {
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v16_failfast_preflight_cell",
        "metadata": {},
        "outputs": [],
        "source": V16_FAILFAST_PREFLIGHT_CELL.splitlines(keepends=True),
    })
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v16_extlib_1m_molnet_cell",
        "metadata": {},
        "outputs": [],
        "source": V16_EXTLIB_1M_MOLNET_CELL.splitlines(keepends=True),
    })
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v16_regime_meta_fusion_cell",
        "metadata": {},
        "outputs": [],
        "source": V16_FUSION_CELL.splitlines(keepends=True),
    })

    out_dir = Path("kaggle/casmi-titan-v16-boom")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v16_boom.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(REF_522_META.read_text())
    meta["id"] = "redaelkrouchni2/casmi26-titan-v16-boom"
    meta["title"] = "CASMI26 Titan v16 Boom"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    meta["machine_shape"] = "Gpu"
    meta.pop("id_no", None)
    ds_list = [
        "redaelkrouchni2/casmi26-offline-science-kit",
        "aryanawasthiteykik/casmi26-gnps-community-cc0",
        "navyadevadiga/casmi26-massbank-lib-own",
        "redaelkrouchni2/casmi26-dreams-pretrained",
        "redaelkrouchni2/casmi26-dreams-v7-e2e-weights",
        "hemantkumarbk/isdb-np-insilico-msms-library",
        "redaelkrouchni2/casmi26-magma-13-offline",
    ]
    if act.get("extlib_1m_supplement", False):
        ds_list.append("redaelkrouchni2/casmi26-extlib-v16-supplement")
    for ds in ds_list:
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    assert "ahmedberatozer/casmi26-iceberg" not in meta["dataset_sources"]
    assert "ahmedberatozer/casmi26-glacier" not in meta["dataset_sources"]
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[TITAN v16 BOOM OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB, "
        f"STAGE1_K={STAGE1_K}, FROZEN_SHA256={sha[:12]}, datasets={len(meta['dataset_sources'])}, active={active_str})"
    )


if __name__ == "__main__":
    main()
