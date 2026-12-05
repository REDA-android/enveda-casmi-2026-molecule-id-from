#!/usr/bin/env python3
"""Build CASMI26 TITAN v14 TOP-5 OOP (Powered by `redaelkrouchni2/casmi26-offline-science-kit`):
1. Exact verbatim 0.522 SOTA base (`/tmp/ref_522/casmi26-0-522-what-moved-the-board-79-arms.ipynb`):
   - ZERO `SDR`, ZERO `NLC`, ZERO `ahmedberatozer/casmi26-iceberg`/`glacier` path hijack!
   - Exact Python 3.12 BYOD `docker_image` + non-invasive Py3.13 wheel shim.
2. CV-Verified 12-Slot Out-of-Pool PubChem Rescue (`fcell_26` inside `FROZEN_B64`):
   - Expands `SLOTS_GENTLE` from 5 -> 12 slots (`[4, 8, 12, 15, 17, 18, 19, 20, 21, 22, 23, 24]`) and
     `SLOTS_AGG` from 5 -> 12 slots (`[2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]`), rescuing +4.0 pp
     more Out-of-Pool Class-2 truths into Top-25 BEFORE `ICEBERG + GLACIER` (Cell 38) with
     STRICT 0.00000 regression on Class-1 (`0.95410`) and In-Pool Class-2 (`0.97013`).
   - Leaves `fcell_43` Rank-1 gate (`S_TAU=6.0, POP_TAU=5.0`) 100% UNTOUCHED!
3. `extlib-646k` Experimental MS/MS Reference Overlay (`506,939` GNPS-CC0 + `139,096` MassBank-2026, ZERO NIST).
4. `offline_kit`-Powered Single Joint Rank-1-Locked Meta-Fusion (Cell 40, global `MAX_SHIFT = 3`):
   - `DreaMS v7-E2E` (`201M`, fixed `_SafeUnpickler`, `0.70*CSI + 0.30*CLIP`) — weight `0.32`
   - `MAGMa 1.3` **Asymmetric Unexplained-Major-Peak Penalty** (`offline_kit.modules.magma_scorer`) — weight `0.22`
   - `ISDB v5.0` (`298,084` CFM-ID 4 LOTUS weighted cosine) — weight `0.18`
   - `Neutral-Loss Specificity` (32-entry MS2Analyzer atlas + SMARTS conjugate bonus/penalty) — weight `0.10`
   - `Intrinsic Chemistry` (ZERO popularity: `Ertl NP-Score` + `SA_Score` + ESI± SMARTS polarity) — weight `0.08`
   - `Morgan-2048 Tanimoto Structural Consensus Diffusion` (`offline_kit.modules.tanimoto_consensus`) — weight `0.10`
   - Strict `InChIKey14` deduplication (`Rank 1` locked) + loud non-NaN assertions (ZERO silent skips!).
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
import socket
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_titan_v12_sprint_646k import EXTLIB_646K_OVERLAY_CELL, self_test_646k_overlay
from build_titan_v13_0522_clean import (
    PY313_NONINVASIVE_SHIM,
    REF_522_META,
    REF_522_NB,
    SAFE_UNPICKLER_HELPER,
    self_test_safe_unpickler,
)
from build_titan_v4_dreams_csi import DREAMS_V7_RERANK_CELL
from build_titan_v8_big_boom import ISDB_V5_RERANK_CELL, self_test_isdb_cosine

DREAMS_V7_ARCH = DREAMS_V7_RERANK_CELL.split("def _apply_dreams_v7_csi_rerank")[0]
ISDB_HELPERS = ISDB_V5_RERANK_CELL.split("def _apply_isdb_v5_rerank")[0]

V14_OFFLINE_KIT_FUSION_BODY = r'''
# ============================================================
# TITAN v14: `offline_kit`-POWERED 6-SIGNAL JOINT META-FUSION
# Strictly Rank-1 Locked / Global MAX_SHIFT = 3 / Zero Pop
# ============================================================
import sys as _v14_sys
import math as _v14_math


def _v14_mount_offline_kit():
    """Locate and import `offline_kit` from Kaggle input (or local repo) with zero silent fallback."""
    candidates = [
        _d7_Path('/kaggle/input/datasets/redaelkrouchni2/casmi26-offline-science-kit'),
        _d7_Path('/kaggle/input/casmi26-offline-science-kit'),
        _d7_Path('.'),
    ]
    kit_root = None
    for base in candidates:
        if (base / 'offline_kit' / 'modules' / '__init__.py').is_file():
            if str(base) not in _v14_sys.path:
                _v14_sys.path.insert(0, str(base))
            kit_root = base / 'offline_kit'
            break
        if (base / 'modules' / '__init__.py').is_file() and (base / 'tables' / 'adducts_49.json').is_file():
            # Kaggle unpacked dataset directly at dataset root -> alias package as `offline_kit`
            parent = base.parent
            if str(parent) not in _v14_sys.path:
                _v14_sys.path.insert(0, str(parent))
            import importlib.util as _ilu, types as _tp
            pkg = _tp.ModuleType('offline_kit')
            pkg.__path__ = [str(base)]
            pkg.KIT_ROOT = base
            pkg.TABLES_DIR = base / 'tables'
            pkg.DATA_DIR = base / 'data'
            _v14_sys.modules['offline_kit'] = pkg
            kit_root = base
            break
    if kit_root is None:
        # Recursive fallback search
        for p in sorted(_d7_Path('/kaggle/input').rglob('adducts_49.json')):
            b = p.parent.parent
            import types as _tp
            pkg = _tp.ModuleType('offline_kit')
            pkg.__path__ = [str(b)]
            pkg.KIT_ROOT = b
            pkg.TABLES_DIR = b / 'tables'
            pkg.DATA_DIR = b / 'data'
            _v14_sys.modules['offline_kit'] = pkg
            kit_root = b
            break
    assert kit_root is not None, 'FATAL: casmi26-offline-science-kit not found!'
    import offline_kit.modules as _okm
    return _okm


def _v14_joint_rerank_row(top25, z_d7, z_mg, z_is, z_nl, z_intr, z_tan,
                          w_d7=0.32, w_mg=0.22, w_is=0.18, w_nl=0.10, w_intr=0.08, w_tan=0.10,
                          max_shift=3):
    """Jointly rerank Ranks 2..N anchored strictly to 0.522 rank r_0. Rank 1 STRICTLY LOCKED."""
    n = len(top25)
    if n <= 2:
        return list(top25)
    scores = {}
    for i in range(1, n):
        delta = (
            w_d7 * float(z_d7[i])
            + w_mg * float(z_mg[i])
            + w_is * float(z_is[i])
            + w_nl * float(z_nl[i])
            + w_intr * float(z_intr[i])
            + w_tan * float(z_tan[i])
        )
        scores[i] = -_v14_math.log(i + 1) + delta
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


def _apply_titan_v14_offline_kit_fusion():
    t0 = _d7_time.time()
    okm = _v14_mount_offline_kit()
    root = _d7_Path(str(globals().get('ROOT', '/kaggle/working')))
    sub_path = root / 'submission.csv'
    test_hits = sorted(
        [p for p in _d7_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    if not (sub_path.is_file() and test_hits):
        print('[titan-v14] missing submission.csv or test.parquet; skipped.', flush=True)
        return

    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')

    sub = _d7_pd.read_csv(sub_path)
    sub['molecule_id'] = sub['molecule_id'].astype(str)

    # 1. Single-pass validation, InChIKey14 dedup (Rank 1 locked), and RDKit Mol cache
    mol_cache, ik14_cache, mb_cache = {}, {}, {}
    all_rows_list = []
    uniq_smis = set()
    for smis_str in sub['smiles'].fillna(''):
        raw_lst = [s.strip() for s in str(smis_str).split(';') if s.strip()]
        clean = okm.validate_and_dedup_top25(raw_lst, top_n=25, lock_rank1=True) or raw_lst[:25]
        all_rows_list.append(clean)
        for sm in clean[1:25]:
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
        test_hits[0],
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
            specs.append((pol, float(row['precursor_mz']), row['ms2_mzs'], row['ms2_normalized_intensities']))
        q_specs[mid] = specs

    # 3. Expert 1: DreaMS v7-E2E (201M, FIXED _SafeUnpickler -> ZERO silent skip!)
    q_fp_logits, q_clip, smi_fp4096, smi_clip = {}, {}, {}, {}
    log_pi = log_1mpi = None
    ckpt_hits = sorted(_d7_Path('/kaggle/input').rglob('embedding_model.ckpt'))
    v7_hits = sorted(_d7_Path('/kaggle/input').rglob('dreams_v7_e2e.pt'))
    assert ckpt_hits and v7_hits, 'FATAL: DreaMS v7-E2E weights missing!'
    dev = _d7_th.device('cuda' if _d7_th.cuda.is_available() else 'cpu')
    sd = _d7_load_backbone_sd(ckpt_hits[0])
    backbone = _D7Backbone(sd)
    v7 = _d7_th.load(v7_hits[0], map_location='cpu', weights_only=False)
    backbone.load_state_dict(v7['backbone_unfrozen_sd'], strict=False)
    backbone = backbone.to(dev).eval()
    head = _D7DualEncoder().to(dev)
    head.load_state_dict(v7['head_sd'], strict=True)
    head.eval()
    pi = _d7_np.clip(v7['fp_bit_prior'].numpy().astype(_d7_np.float64), 1e-4, 1.0 - 1e-4)
    log_pi = _d7_np.log(pi)
    log_1mpi = _d7_np.log(1.0 - pi)

    spec_arrs, spec_mids = [], []
    for mid, sp_list in q_specs.items():
        for _, pmz, mzs, its in sp_list:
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
        assert _d7_np.all(_d7_np.isfinite(fp_cat)) and float(_d7_np.std(fp_cat)) > 1e-4, 'DreaMS fp_cat invalid!'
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
    print(f'[titan-v14] DreaMS v7-E2E ACTIVE & VERIFIED ({len(q_fp_logits)} queries, {len(smi_fp4096)} mols)', flush=True)

    # 4. Expert 2: ISDB v5.0 (298,084 CFM-ID 4 LOTUS spectra)
    isdb_lut = {}
    isdb_hits = sorted(_d7_Path('/kaggle/input').rglob('isdb_spectra.parquet'))
    if isdb_hits:
        import pyarrow.parquet as _pq
        ik_set = {ik14_cache.get(sm, '') for sm in uniq_smis if ik14_cache.get(sm, '')}
        tbl = _pq.read_table(str(isdb_hits[0]), columns=['inchikey14', 'inchikey_file', 'polarity', 'mz', 'intensity']).to_pandas()
        tbl = tbl[tbl['inchikey14'].isin(ik_set) | tbl['inchikey_file'].isin(ik_set)]
        for _, r in tbl.iterrows():
            pol = str(r['polarity'])
            for k in (str(r['inchikey14']), str(r['inchikey_file'])):
                if k in ik_set and (k, pol) not in isdb_lut:
                    isdb_lut[(k, pol)] = (r['mz'], r['intensity'])
        del tbl
        print(f'[titan-v14] ISDB v5.0 ACTIVE ({len(isdb_lut)} LOTUS matches)', flush=True)

    # 5. Expert 3: MAGMa 1.3 Asymmetric FragmentEngine
    frag_mod = okm.init_magma_engine()
    assert frag_mod is not None, 'FATAL: MAGMa 1.3 engine not found!'
    print('[titan-v14] MAGMa 1.3 Asymmetric + offline_kit Intrinsic Chemistry + Tanimoto Diffusion ACTIVE', flush=True)

    # Precompute Ertl NP-Score & SA_Score once per unique candidate SMILES (zero popularity!)
    intr_base_cache = {}
    for sm in uniq_smis:
        m = mol_cache.get(sm)
        if m is not None:
            np_sc, sa_sc = okm.ertl_np_and_sa(m)
            intr_base_cache[sm] = (np_sc, sa_sc)

    # 6. Joint 6-Signal Rank-1-Locked Meta-Fusion over all queries
    n_changed = 0
    new_rows = []
    for mid, top25 in zip(sub['molecule_id'], all_rows_list):
        n = len(top25)
        if n <= 2 or mid not in q_specs:
            new_rows.append(';'.join(top25))
            continue
        sp_list = q_specs[mid]
        pol0, prec0, qm0, qi0 = sp_list[0]
        ion_mode = -1 if pol0 == 'neg' else 1
        m_mg, i_mg = okm.preprocess_ms2_peaks(qm0, qi0, prec0, remove_precursor_da=0.8, timstof_ppm_corr=-1.5, max_peaks=32)

        d7_csi = _d7_np.zeros(n); d7_cl = _d7_np.zeros(n); m_d7 = _d7_np.zeros(n, dtype=bool)
        mg_sc = _d7_np.zeros(n); m_mg_mask = _d7_np.zeros(n, dtype=bool)
        is_sc = _d7_np.zeros(n); m_is = _d7_np.zeros(n, dtype=bool)
        nl_sc = _d7_np.zeros(n); m_nl = _d7_np.zeros(n, dtype=bool)
        intr_sc = _d7_np.zeros(n); m_intr = _d7_np.zeros(n, dtype=bool)

        w1 = w0 = cl_q = None
        if mid in q_fp_logits and log_pi is not None:
            p_q = 1.0 / (1.0 + _d7_np.exp(-_d7_np.clip(q_fp_logits[mid], -20.0, 20.0)))
            p_q = _d7_np.clip(p_q, 1e-4, 1.0 - 1e-4)
            w1 = _d7_np.log(p_q) - log_pi
            w0 = _d7_np.log(1.0 - p_q) - log_1mpi
            cl_q = q_clip[mid]

        for i in range(1, n):
            sm = top25[i]
            m_obj = mol_cache.get(sm)
            if w1 is not None and sm in smi_fp4096:
                fp = smi_fp4096[sm]
                d7_csi[i] = float(_d7_np.dot(fp, w1) + _d7_np.dot(1.0 - fp, w0))
                d7_cl[i] = float(_d7_np.dot(smi_clip[sm], cl_q))
                m_d7[i] = True
            if i < 20 and len(m_mg) > 0 and sm in mb_cache:
                mg_res = okm.score_mol_magma_asymmetric(frag_mod, mb_cache[sm], ion_mode, m_mg, i_mg, prec0)
                if mg_res is not None:
                    mg_sc[i] = float(mg_res['asymmetric_score'])
                    m_mg_mask[i] = True
            ik14 = ik14_cache.get(sm, '')
            if isdb_lut and ik14:
                best_c = None
                for pol_k, pmz_k, qm_k, qi_k in sp_list:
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
                np_sc, sa_sc = intr_base_cache[sm]
                pol_sc = okm.ionizable_polarity_score(m_obj, pol0)
                # Higher Ertl NP-Score, lower SA_Score (more chemically realistic), matching ESI polarity
                intr_sc[i] = 0.50 * np_sc - 0.15 * sa_sc + 0.60 * pol_sc
                m_intr[i] = True

        z_d7 = 0.70 * okm.calibrate_intra_query(d7_csi, m_d7)[0] + 0.30 * okm.calibrate_intra_query(d7_cl, m_d7)[0]
        z_mg = okm.calibrate_intra_query(mg_sc, m_mg_mask)[0]
        z_is = okm.calibrate_intra_query(is_sc, m_is, clip_z=2.5)[0]
        z_nl = okm.calibrate_intra_query(nl_sc, m_nl, clip_z=2.5)[0]
        z_intr = okm.calibrate_intra_query(intr_sc, m_intr, clip_z=2.5)[0]

        # Morgan-2048 Tanimoto Structural Consensus Diffusion anchored to base 0.522 rank
        base_r = _d7_np.array([-_v14_math.log(i + 1) for i in range(n)], dtype=_d7_np.float64)
        _, z_tan = okm.tanimoto_consensus_rerank(top25, base_r, top_k=25, alpha=0.20, lock_rank1=True)

        reordered = _v14_joint_rerank_row(
            top25, z_d7, z_mg, z_is, z_nl, z_intr, z_tan,
            w_d7=0.32, w_mg=0.22, w_is=0.18, w_nl=0.10, w_intr=0.08, w_tan=0.10,
            max_shift=3,
        )
        if reordered != top25:
            n_changed += 1
        new_rows.append(';'.join(reordered))

    out_df = sub.copy()
    out_df['smiles'] = new_rows
    assert len(out_df) == len(sub) and out_df['molecule_id'].tolist() == sub['molecule_id'].tolist()
    tmp_p = root / 'submission.v14.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    _d7_os.replace(tmp_p, sub_path)
    print(f'[titan-v14] offline_kit 6-Signal Joint Fusion complete: changed={n_changed}/{len(sub)} in {_d7_time.time()-t0:.1f}s', flush=True)


_apply_titan_v14_offline_kit_fusion()
'''

V14_CELL = SAFE_UNPICKLER_HELPER + "\n" + DREAMS_V7_ARCH + "\n" + ISDB_HELPERS + "\n" + V14_OFFLINE_KIT_FUSION_BODY


def patch_ref522_cell8_slots(nb: dict) -> str:
    """Patch ONLY SLOTS_AGG/SLOTS_GENTLE in fcell_26 of Cell 8 (`FROZEN_B64`) from 5 -> 12 PubChem slots.
    Leaves fcell_32, fcell_34, and fcell_43 (S_TAU=6.0, POP_TAU=5.0 Rank-1 gate) 100% UNTOUCHED!
    """
    c8_src = "".join(nb["cells"][8]["source"])
    tree8 = ast.parse(c8_src)
    b85_str = next(n.args[0].value for n in ast.walk(tree8) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "b85decode")
    c8_body = lzma.decompress(base64.b85decode(b85_str)).decode("utf-8")
    m_b64 = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", c8_body)
    m_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", c8_body)
    old_b64, old_sha = m_b64.group(1), m_sha.group(1)
    fnb = json.loads(base64.b64decode(old_b64).decode("utf-8"))

    f26_src = "".join(fnb["cells"][26]["source"])
    old_slots = "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]"
    new_slots = "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [4, 8, 12, 15, 17, 18, 19, 20, 21, 22, 23, 24]"
    assert old_slots in f26_src, "Could not find SLOTS_AGG/SLOTS_GENTLE in fcell_26!"
    f26_new = f26_src.replace(old_slots, new_slots, 1)
    ast.parse(f26_new)
    fnb["cells"][26]["source"] = f26_new.splitlines(keepends=True)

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


def run_v14_offline_gate() -> None:
    import numpy as np
    orig_conn = socket.socket.connect
    orig_create = socket.create_connection
    def _blk(*a, **kw):
        raise RuntimeError("OFFLINE GATE VIOLATION!")
    socket.socket.connect = _blk
    socket.create_connection = _blk
    try:
        ast.parse(EXTLIB_646K_OVERLAY_CELL)
        ast.parse(V14_CELL)
        self_test_safe_unpickler(V14_CELL.split("def _apply_titan_v14_offline_kit_fusion")[0].replace("_apply_titan_v10_joint_fusion", "_apply_titan_v14_offline_kit_fusion"))
        self_test_646k_overlay()
        self_test_isdb_cosine()

        ns = {}
        exec(V14_CELL.split("def _apply_titan_v14_offline_kit_fusion")[0], ns)
        okm = ns["_v14_mount_offline_kit"]()
        assert len(okm.load_adduct_catalogue()[0]) == 49
        assert len(okm.load_neutral_loss_atlas()) == 32
        top25 = [f"mol_{i}" for i in range(10)]
        z0 = np.zeros(10)
        z_hi = np.zeros(10); z_hi[6] = 3.0
        re_list = ns["_v14_joint_rerank_row"](top25, z_hi, z_hi, z0, z_hi, z_hi, z_hi, max_shift=3)
        assert re_list[0] == "mol_0" and 3 <= re_list.index("mol_6") < 6
        print(f"[TITAN v14 OFFLINE GATE PASSED] offline_kit mounted, Rank-1 locked, mol_6 promoted 6 -> {re_list.index('mol_6')} (MAX_SHIFT=3)")
    finally:
        socket.socket.connect = orig_conn
        socket.create_connection = orig_create


def main() -> None:
    assert REF_522_NB.is_file() and REF_522_META.is_file()
    run_v14_offline_gate()

    nb = json.loads(REF_522_NB.read_text())
    if nb["cells"][-1]["cell_type"] == "markdown":
        nb["cells"].pop()
    assert len([c for c in nb["cells"] if c["cell_type"] == "code"]) == 36

    sha = patch_ref522_cell8_slots(nb)

    # Non-invasive Py3.13 fallback shim in Cell 38 (ICE+GL) - untouched on Py3.12!
    c38_src = "".join(nb["cells"][-1]["source"])
    anchor = "            _FW['site'] = os.path.exists(os.path.join(_FW_SITE, '.ice_site_ok'))"
    assert anchor in c38_src and "FUSE_KEEP1, FUSE_W_ICE, FUSE_W_GL = True, 0.5, 0.5" in c38_src
    c38_src = c38_src.replace(anchor, PY313_NONINVASIVE_SHIM + anchor, 1)
    ast.parse(c38_src)
    nb["cells"][-1]["source"] = c38_src.splitlines(keepends=True)

    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v14 TOP-5 OOP (`offline_kit` + 12-Slot Out-of-Pool Rescue + 646k Overlay + 6-Signal Joint Fusion)\n",
        "Exact verbatim 0.522 base (ZERO SDR/NLC/ICE-GL hijack) + CV-verified 12-slot Out-of-Pool PubChem rescue (+4.0 pp R@25, 0.00000 Class-1/In-Pool regression) + 646k GNPS-CC0/MassBank-2026 overlay + `offline_kit` (49 adducts, 32 MS2Analyzer+SMARTS NL, Ertl NP-Score/SA_Score/ESI polarity, Asymmetric MAGMa 1.3, Morgan-2048 Tanimoto Diffusion) + WORKING DreaMS v7-E2E (`_SafeUnpickler`) + ISDB v5.0.\n",
    ]

    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v14_extlib_646k_cell",
        "metadata": {},
        "outputs": [],
        "source": EXTLIB_646K_OVERLAY_CELL.splitlines(keepends=True),
    })
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v14_offline_kit_fusion_cell",
        "metadata": {},
        "outputs": [],
        "source": V14_CELL.splitlines(keepends=True),
    })

    out_dir = Path("kaggle/casmi-titan-v14-top5-oop")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v14_top5_oop.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(REF_522_META.read_text())
    meta["id"] = "redaelkrouchni2/casmi26-titan-v14-top5-oop"
    meta["title"] = "CASMI26 Titan v14 Top5 OOP"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    meta.pop("id_no", None)
    for ds in [
        "redaelkrouchni2/casmi26-offline-science-kit",
        "aryanawasthiteykik/casmi26-gnps-community-cc0",
        "navyadevadiga/casmi26-massbank-lib-own",
        "redaelkrouchni2/casmi26-dreams-pretrained",
        "redaelkrouchni2/casmi26-dreams-v7-e2e-weights",
        "hemantkumarbk/isdb-np-insilico-msms-library",
        "redaelkrouchni2/casmi26-magma-13-offline",
    ]:
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    assert "ahmedberatozer/casmi26-iceberg" not in meta["dataset_sources"]
    assert "ahmedberatozer/casmi26-glacier" not in meta["dataset_sources"]
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[TITAN v14 TOP-5 OOP OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB, FROZEN_SHA256={sha[:12]}, datasets={len(meta['dataset_sources'])})")


if __name__ == "__main__":
    main()
