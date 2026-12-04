#!/usr/bin/env python3
"""Build CASMI26 TITAN v11 — 4-FAMILY ISOMER CONSENSUS (Class-2 Rank-1 Unlock):
1. Exact 0.521 SOTA Base (`kozy520` Cell 34 + `AS355` + `[0.65, 0.65]` + `NLC_ON=False` + `SDR`)
   with `fcell_32`, `fcell_34`, and `fcell_43` 100% UNTOUCHED (zero upstream regressions!).
2. Joint 4-Family Isomer Fusion + STRICT 4-FAMILY CONSENSUS RANK-1 UNLOCK:
   - Reads `_ice_out` (`ice_work/ice_out.json`) + `_gl_out` (`gl_work/gl_out.json`) from Cell 37.
   - Scores Ranks 1-25 (including Rank 1!) with:
     * Family 1: `ICEBERG` (GNN forward MS2)
     * Family 2: `GLACIER` (GNN forward MS2)
     * Family 3: `DreaMS v7-E2E` (`201M` Transformer spectral foundation model, `0.70*CSI + 0.30*CLIP`)
     * Family 4: `MAGMa 1.3` (`FragmentEngine` combinatorial bond-cleavage + `spectral_coverage` + `timsTOF -1.5 ppm`)
     * Plus `ISDB v5.0` (CFM-ID 4 LOTUS) & `neutral-loss-lookup` (`MS2Analyzer`) on Ranks 2-25.
   - **STRICT CLASS-2 RANK-1 UNLOCK RULE**:
     A candidate `j` in Ranks 2-5 (`1 <= j <= 4`) may ONLY take Rank 1 if:
       (a) `CalcMolFormula(j) == CalcMolFormula(0)` (same-formula isomer only — NEVER breaks formula/Class-1!),
       (b) `z_d7[j] - z_d7[0] >= 0.60` (DreaMS v7-E2E strongly prefers `j`),
       (c) `z_mg[j] - z_mg[0] >= 0.30` (MAGMa 1.3 bond-cleavage strictly prefers `j`),
       (d) At least ONE of `ICEBERG` or `GLACIER` strictly prefers `j` (`score[j] > score[0]`) and neither strongly opposes (`score[0] - score[j] < 0.08`).
   - All other queries keep Rank 1 100% LOCKED and use Joint Meta-Fusion (global `MAX_SHIFT = 3`).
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
from build_titan_v10_joint_fusion import (
    DREAMS_V7_ARCH,
    ISDB_HELPERS,
    MAGMA_HELPERS,
    NL_HELPERS,
)

V11_CONSENSUS_BODY = r'''
# ============================================================
# TITAN v11: 4-FAMILY ISOMER CONSENSUS (Class-2 Rank-1 Unlock)
# ICEBERG + GLACIER + DreaMS v7-E2E + MAGMa 1.3 (+ ISDB + NL)
# ============================================================
def _v11_zscore_masked(vals, valid_mask, clip_v=3.0):
    arr = _d7_np.asarray(vals, dtype=_d7_np.float64)
    m = _d7_np.asarray(valid_mask, dtype=bool)
    out = _d7_np.zeros_like(arr)
    if int(m.sum()) < 2:
        return out
    sub = arr[m]
    sd = float(_d7_np.std(sub))
    if not _d7_np.isfinite(sd) or sd < 1e-6:
        return out
    out[m] = _d7_np.clip((sub - float(_d7_np.mean(sub))) / sd, -clip_v, clip_v)
    return out


def _v11_try_consensus_r1(top25, forms, z_d7, z_mg, ice_m, gl_m):
    """Return index j in 1..4 to promote to Rank 1 iff 4-family same-formula consensus holds, else 0."""
    if len(top25) < 2 or not forms or not forms[0]:
        return 0
    f0 = forms[0]
    s0 = top25[0]
    ice0 = ice_m.get(s0) if isinstance(ice_m, dict) else None
    gl0 = gl_m.get(s0) if isinstance(gl_m, dict) else None
    best_j, best_margin = 0, 0.0
    for j in range(1, min(5, len(top25))):
        if forms[j] != f0:
            continue
        dz_d7 = float(z_d7[j]) - float(z_d7[0])
        dz_mg = float(z_mg[j]) - float(z_mg[0])
        if dz_d7 < 0.60 or dz_mg < 0.30:
            continue
        sj = top25[j]
        icej = ice_m.get(sj) if isinstance(ice_m, dict) else None
        glj = gl_m.get(sj) if isinstance(gl_m, dict) else None
        fwd_pro, fwd_veto = False, False
        if ice0 is not None and icej is not None:
            if float(icej) > float(ice0) + 1e-4:
                fwd_pro = True
            elif float(ice0) - float(icej) > 0.08:
                fwd_veto = True
        if gl0 is not None and glj is not None:
            if float(glj) > float(gl0) + 1e-4:
                fwd_pro = True
            elif float(gl0) - float(glj) > 0.08:
                fwd_veto = True
        if fwd_pro and not fwd_veto:
            margin = dz_d7 + 0.7 * dz_mg
            if margin > best_margin:
                best_margin, best_j = margin, j
    return best_j


def _v11_joint_rerank_row(top25, forms, z_d7, z_mg, z_is, z_nl, ice_m, gl_m,
                          w_d7=0.35, w_mg=0.25, w_is=0.20, w_nl=0.10, max_shift=3):
    n = len(top25)
    if n <= 2:
        return list(top25), False
    # 1. Check strict 4-family same-formula consensus Rank-1 unlock
    promo_j = _v11_try_consensus_r1(top25, forms, z_d7, z_mg, ice_m, gl_m)
    r1_moved = promo_j > 0
    if r1_moved:
        # Promote promo_j to slot 0, keep remaining order as anchor
        rem = [i for i in range(n) if i != promo_j]
        base_order = [promo_j] + rem
    else:
        base_order = list(range(n))

    # 2. Joint meta-fusion on slots 1..n-1 with global MAX_SHIFT=3
    scores = {}
    for pos_i in range(1, n):
        orig_i = base_order[pos_i]
        delta = (
            w_d7 * float(z_d7[orig_i])
            + w_mg * float(z_mg[orig_i])
            + w_is * float(z_is[orig_i])
            + w_nl * float(z_nl[orig_i])
        )
        scores[pos_i] = -_d7_math.log(pos_i + 1) + delta
    order_tail = sorted(range(1, n), key=lambda p: (-scores[p], p))
    re_pos = [0] + order_tail
    if any(abs(orig_p - new_p) > max_shift for new_p, orig_p in enumerate(re_pos)):
        best_p = list(range(n))
        for _ in range(max_shift):
            moved = False
            for pos in range(1, n - 1):
                a, b = best_p[pos], best_p[pos + 1]
                if scores[b] > scores[a] + 1e-9:
                    if abs(b - pos) <= max_shift and abs(a - (pos + 1)) <= max_shift:
                        best_p[pos], best_p[pos + 1] = b, a
                        moved = True
            if not moved:
                break
        re_pos = best_p
    return [top25[base_order[p]] for p in re_pos], r1_moved


def _apply_titan_v11_consensus():
    import json as _v11_json
    t0 = _d7_time.time()
    root = _d7_Path(str(globals().get('ROOT', '/kaggle/working')))
    sub_path = root / 'submission.csv'
    test_hits = sorted(
        [p for p in _d7_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    if not (sub_path.is_file() and test_hits):
        print('[titan-v11] missing submission.csv or test.parquet; skipped.', flush=True)
        return

    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')

    # Load ICEBERG & GLACIER outputs from Cell 37 if available
    ice_all = globals().get('_ice_out', {})
    gl_all = globals().get('_gl_out', {})
    if not ice_all and (root / 'ice_work' / 'ice_out.json').is_file():
        ice_all = _v11_json.loads((root / 'ice_work' / 'ice_out.json').read_text())
    if not gl_all and (root / 'gl_work' / 'gl_out.json').is_file():
        gl_all = _v11_json.loads((root / 'gl_work' / 'gl_out.json').read_text())

    sub = _d7_pd.read_csv(sub_path)
    sub['molecule_id'] = sub['molecule_id'].astype(str)

    mol_cache, ik14_cache, form_cache, mb_cache, atom_cache = {}, {}, {}, {}, {}
    all_rows_list = []
    uniq_smis = set()
    for smis_str in sub['smiles'].fillna(''):
        lst = [s.strip() for s in str(smis_str).split(';') if s.strip()]
        clean, seen_ik = [], set()
        for idx_s, sm in enumerate(lst):
            if sm not in mol_cache:
                m = Chem.MolFromSmiles(sm)
                mol_cache[sm] = m
                if m is not None:
                    ik14_cache[sm] = Chem.MolToInchiKey(m)[:14]
                    form_cache[sm] = rdMolDescriptors.CalcMolFormula(m)
                else:
                    ik14_cache[sm] = ''
                    form_cache[sm] = ''
            ik = ik14_cache[sm]
            if idx_s == 0:
                clean.append(sm)
                if ik:
                    seen_ik.add(ik)
            else:
                if mol_cache[sm] is not None and (not ik or ik not in seen_ik):
                    clean.append(sm)
                    if ik:
                        seen_ik.add(ik)
            if len(clean) >= 25:
                break
        if not clean:
            clean = lst[:25]
        all_rows_list.append(clean)
        for sm in clean[:25]:  # Include Rank 0 for 4-family consensus!
            uniq_smis.add(sm)

    uniq_smis = sorted(uniq_smis)
    for sm in uniq_smis:
        m = mol_cache.get(sm)
        if m is not None:
            mb_cache[sm] = Chem.MolToMolBlock(m)
            mh = Chem.AddHs(m)
            cnts = {}
            for a in mh.GetAtoms():
                sym = a.GetSymbol()
                cnts[sym] = cnts.get(sym, 0) + 1
            atom_cache[sm] = cnts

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

    # DreaMS v7-E2E
    q_fp_logits, q_clip, smi_fp4096, smi_clip = {}, {}, {}, {}
    log_pi = log_1mpi = None
    ckpt_hits = sorted(_d7_Path('/kaggle/input').rglob('embedding_model.ckpt'))
    v7_hits = sorted(_d7_Path('/kaggle/input').rglob('dreams_v7_e2e.pt'))
    if ckpt_hits and v7_hits:
        try:
            dev = _d7_th.device('cuda' if _d7_th.cuda.is_available() else 'cpu')
            raw_ck = _d7_th.load(ckpt_hits[0], map_location='cpu', weights_only=False)
            sd = raw_ck['state_dict'] if isinstance(raw_ck, dict) and 'state_dict' in raw_ck else raw_ck
            sd = {k.replace('model.', ''): v for k, v in sd.items()}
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
        except Exception as _e1:
            print('[titan-v11] DreaMS v7-E2E skipped:', repr(_e1), flush=True)

    # ISDB v5.0
    isdb_lut = {}
    isdb_hits = sorted(_d7_Path('/kaggle/input').rglob('isdb_spectra.parquet'))
    if isdb_hits:
        try:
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
        except Exception as _e2:
            print('[titan-v11] ISDB v5.0 skipped:', repr(_e2), flush=True)

    frag_mod = _init_magma_engine()

    n_changed = n_r1 = 0
    new_rows = []
    for mid, top25 in zip(sub['molecule_id'], all_rows_list):
        n = len(top25)
        if n <= 2 or mid not in q_specs:
            new_rows.append(';'.join(top25))
            continue
        sp_list = q_specs[mid]
        pol0, prec0, qm0, qi0 = sp_list[0]
        ion_mode = -1 if pol0 == 'neg' else 1
        m_arr = _d7_np.asarray(qm0, dtype=_d7_np.float64) if qm0 is not None else _d7_np.array([])
        i_arr = _d7_np.asarray(qi0, dtype=_d7_np.float64) if qi0 is not None else _d7_np.array([])
        if len(m_arr) > 0:
            v_mg = (m_arr > 0) & (i_arr > 0) & (_d7_np.abs(m_arr - prec0) > 0.8)
            m_mg, i_mg = m_arr[v_mg] * (1.0 - 1.5e-6), i_arr[v_mg]
            if len(m_mg) > 32:
                tk = _d7_np.argpartition(-i_mg, 32)[:32]
                m_mg, i_mg = m_mg[tk], i_mg[tk]
        else:
            m_mg, i_mg = _d7_np.array([]), _d7_np.array([])

        d7_csi = _d7_np.zeros(n); d7_cl = _d7_np.zeros(n); m_d7 = _d7_np.zeros(n, dtype=bool)
        mg_sc = _d7_np.zeros(n); m_mg_mask = _d7_np.zeros(n, dtype=bool)
        is_sc = _d7_np.zeros(n); m_is = _d7_np.zeros(n, dtype=bool)
        nl_sc = _d7_np.zeros(n); m_nl = _d7_np.zeros(n, dtype=bool)

        w1 = w0 = cl_q = None
        if mid in q_fp_logits and log_pi is not None:
            p_q = 1.0 / (1.0 + _d7_np.exp(-_d7_np.clip(q_fp_logits[mid], -20.0, 20.0)))
            p_q = _d7_np.clip(p_q, 1e-4, 1.0 - 1e-4)
            w1 = _d7_np.log(p_q) - log_pi
            w0 = _d7_np.log(1.0 - p_q) - log_1mpi
            cl_q = q_clip[mid]

        for i in range(0, n):  # Score Rank 0 too for 4-family consensus!
            sm = top25[i]
            if w1 is not None and sm in smi_fp4096:
                fp = smi_fp4096[sm]
                d7_csi[i] = float(_d7_np.dot(fp, w1) + _d7_np.dot(1.0 - fp, w0))
                d7_cl[i] = float(_d7_np.dot(smi_clip[sm], cl_q))
                m_d7[i] = True
            if frag_mod is not None and i < 20 and len(m_mg) > 0 and sm in mb_cache:
                sc_m = _score_mol_magma(frag_mod, mb_cache[sm], ion_mode, m_mg, i_mg, prec0)
                if sc_m is not None:
                    mg_sc[i] = float(sc_m)
                    m_mg_mask[i] = True
            if i >= 1:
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
                if sm in atom_cache and len(m_arr) > 0:
                    nl_sc[i] = _nl_score_candidate(atom_cache[sm], prec0, qm0, qi0)
                    m_nl[i] = True

        z_d7 = 0.70 * _v11_zscore_masked(d7_csi, m_d7) + 0.30 * _v11_zscore_masked(d7_cl, m_d7)
        z_mg = _v11_zscore_masked(mg_sc, m_mg_mask)
        z_is = _v11_zscore_masked(is_sc, m_is, clip_v=2.5)
        z_nl = _v11_zscore_masked(nl_sc, m_nl, clip_v=2.5)
        forms = [form_cache.get(sm, '') for sm in top25]

        reordered, r1_moved = _v11_joint_rerank_row(
            top25, forms, z_d7, z_mg, z_is, z_nl,
            ice_all.get(mid, {}), gl_all.get(mid, {}),
            w_d7=0.35, w_mg=0.25, w_is=0.20, w_nl=0.10, max_shift=3,
        )
        if reordered != top25:
            n_changed += 1
        if r1_moved:
            n_r1 += 1
        new_rows.append(';'.join(reordered))

    out_df = sub.copy()
    out_df['smiles'] = new_rows
    assert len(out_df) == len(sub) and out_df['molecule_id'].tolist() == sub['molecule_id'].tolist()
    tmp_p = root / 'submission.v11.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    _d7_os.replace(tmp_p, sub_path)
    print(f'[titan-v11] 4-Family Consensus complete: changed={n_changed}/{len(sub)}, r1_unlocked={n_r1} in {_d7_time.time()-t0:.1f}s', flush=True)


try:
    _apply_titan_v11_consensus()
except Exception as _v11_exc:
    import traceback
    traceback.print_exc()
    print('[titan-v11] failed safely; submission.csv preserved:', repr(_v11_exc), flush=True)
'''

V11_CELL = DREAMS_V7_ARCH + "\n" + MAGMA_HELPERS + "\n" + ISDB_HELPERS + "\n" + NL_HELPERS + "\n" + V11_CONSENSUS_BODY


def self_test_v11() -> None:
    import numpy as np
    ns = {}
    exec(V11_CELL.split("def _apply_titan_v11_consensus")[0], ns)
    top25 = [f"m{i}" for i in range(6)]
    forms = ["C10H12O2"] * 6
    # Case 1: 4-family agreement on m2 -> promotes m2 to Rank 1!
    z_d7 = np.array([0.0, 0.1, 1.2, 0.0, 0.0, 0.0])
    z_mg = np.array([0.0, 0.1, 0.8, 0.0, 0.0, 0.0])
    ice = {"m0": 0.40, "m2": 0.55}
    gl = {"m0": 0.45, "m2": 0.50}
    re1, mv1 = ns["_v11_joint_rerank_row"](top25, forms, z_d7, z_mg, np.zeros(6), np.zeros(6), ice, gl)
    assert mv1 and re1[0] == "m2", f"Expected m2 R1 unlock, got {re1}, {mv1}"
    # Case 2: Different formula -> NEVER unlocks Rank 1!
    forms_diff = ["C10H12O2", "C10H12O2", "C10H14O", "C10H12O2", "C10H12O2", "C10H12O2"]
    re2, mv2 = ns["_v11_joint_rerank_row"](top25, forms_diff, z_d7, z_mg, np.zeros(6), np.zeros(6), ice, gl)
    assert not mv2 and re2[0] == "m0", f"Different formula should NOT unlock R1: {re2}"
    # Case 3: GLACIER vetoes -> NEVER unlocks Rank 1!
    gl_veto = {"m0": 0.60, "m2": 0.40}
    re3, mv3 = ns["_v11_joint_rerank_row"](top25, forms, z_d7, z_mg, np.zeros(6), np.zeros(6), ice, gl_veto)
    assert not mv3 and re3[0] == "m0", f"GLACIER veto failed: {re3}"
    print("[TITAN v11 4-FAMILY CONSENSUS SELF-TEST OK] agree->R1 unlock, diff-formula->blocked, veto->blocked")


def main() -> None:
    ast.parse(V11_CELL)
    self_test_isdb_cosine()
    self_test_magma()
    self_test_nl()
    self_test_v11()

    nb, meta = make_0521_base()
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v11_4family_consensus_cell",
        "metadata": {},
        "outputs": [],
        "source": V11_CELL.splitlines(keepends=True),
    })
    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v11: 4-Family Isomer Consensus (Class-2 Rank-1 Unlock)\n",
        "Exact 0.521 untouched base + ICEBERG + GLACIER + DreaMS v7-E2E + MAGMa 1.3 strict 4-family same-formula Rank-1 consensus.\n",
    ]

    out_dir = Path("kaggle/casmi-titan-v11-consensus")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v11_consensus.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta["id"] = "redaelkrouchni2/casmi26-titan-v11-consensus"
    meta["title"] = "CASMI26 Titan v11 4-Family Consensus"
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
    print(f"[TITAN v11 CONSENSUS OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
