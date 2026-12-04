#!/usr/bin/env python3
"""Build CASMI26 TITAN v10 JOINT FUSION:
1. Exact 0.521 SOTA Base (`kozy520` Cell 34 + `AS355` + `[0.65, 0.65]` + `NLC_ON=False` + `SDR`)
   with `fcell_32`, `fcell_34`, and `fcell_43` 100% UNTOUCHED (zero regressions!).
2. SINGLE JOINT RANK-1-LOCKED META-FUSION CELL (eliminating sequential reranking drift from v9):
   - Anchors strictly to the exact 0.521 baseline rank `r_0` (`-log(r_0 + 1)`).
   - Shared single-pass `test.parquet` + `RDKit Mol` cache (~3x faster).
   - Computes 4 orthogonal offline scientific experts jointly on Ranks 2-25 (Rank 1 STRICTLY LOCKED):
     * `DreaMS v7-E2E` (`201M`, `0.70 * CSI:FingerID_4096 + 0.30 * CLIP_512`) — weight `0.35`
     * `MAGMa 1.3` (`FragmentEngine` + intensity-weighted `spectral_coverage`, Ranks 2-20) — weight `0.25`
     * `ISDB v5.0` (`298,084` CFM-ID 4 LOTUS spectra weighted cosine, masked if absent) — weight `0.20`
     * `neutral-loss-lookup` (`MS2Analyzer` 18 closed-shell losses + `timsTOF -1.5 ppm`) — weight `0.10`
   - Enforces a SINGLE global `MAX_SHIFT = 3` relative to the exact 0.521 base.
   - Applies non-destructive `rdkit-smiles-validation` (`InChIKey14` dedup, Rank 1 locked).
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
from build_titan_v9_pure_plugins import NEUTRAL_LOSS_RERANK_CELL, self_test_nl

DREAMS_V7_ARCH = DREAMS_V7_RERANK_CELL.split("def _apply_dreams_v7_csi_rerank")[0]
MAGMA_HELPERS = MAGMA_RERANK_CELL.split("def _apply_magma_v7_rerank")[0]
ISDB_HELPERS = ISDB_V5_RERANK_CELL.split("def _apply_isdb_v5_rerank")[0]
NL_HELPERS = NEUTRAL_LOSS_RERANK_CELL.split("def _apply_nl_v9_rerank")[0]

JOINT_FUSION_BODY = r'''
# ============================================================
# TITAN v10: SINGLE JOINT RANK-1-LOCKED SCIENTIFIC META-FUSION
# Anchored strictly to exact 0.521 rank r_0 (GLOBAL MAX_SHIFT=3)
# ============================================================
def _v10_zscore_masked(vals, valid_mask, clip_v=3.0):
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


def _v10_joint_rerank_row(top25, z_d7, z_mg, z_is, z_nl, w_d7=0.35, w_mg=0.25, w_is=0.20, w_nl=0.10, max_shift=3):
    """Jointly rerank Ranks 2..N (indices 1..N-1) anchored strictly to 0.521 rank r_0. Rank 1 LOCKED."""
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
        )
        scores[i] = -_d7_math.log(i + 1) + delta
    order_tail = sorted(range(1, n), key=lambda i: (-scores[i], i))
    # Enforce global MAX_SHIFT relative to exact 0.521 base rank
    reordered_idx = [0] + order_tail
    if any(abs(orig_i - new_i) > max_shift for new_i, orig_i in enumerate(reordered_idx)):
        # Bounded greedy swap fallback: keep every move within max_shift of orig_i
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


def _apply_titan_v10_joint_fusion():
    t0 = _d7_time.time()
    root = _d7_Path(str(globals().get('ROOT', '/kaggle/working')))
    sub_path = root / 'submission.csv'
    test_hits = sorted(
        [p for p in _d7_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    if not (sub_path.is_file() and test_hits):
        print('[titan-v10] missing submission.csv or test.parquet; skipped.', flush=True)
        return

    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')

    sub = _d7_pd.read_csv(sub_path)
    sub['molecule_id'] = sub['molecule_id'].astype(str)

    # 1. Single-pass RDKit Mol / InChIKey14 / MolBlock / AtomCounts cache
    mol_cache, ik14_cache, mb_cache, atom_cache = {}, {}, {}, {}
    all_rows_list = []
    uniq_smis = set()
    for smis_str in sub['smiles'].fillna(''):
        lst = [s.strip() for s in str(smis_str).split(';') if s.strip()]
        # Non-destructive rdkit-smiles-validation + InChIKey14 dedup (Rank 1 strictly preserved)
        clean, seen_ik = [], set()
        for idx_s, sm in enumerate(lst):
            if sm not in mol_cache:
                m = Chem.MolFromSmiles(sm)
                mol_cache[sm] = m
                if m is not None:
                    ik14_cache[sm] = Chem.MolToInchiKey(m)[:14]
                else:
                    ik14_cache[sm] = ''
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
        for sm in clean[1:25]:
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

    # 2. Single-pass test.parquet load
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

    # 3. Expert 1: DreaMS v7-E2E (201M, CSI:FingerID 4096-bit + CLIP 512d)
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
            print(f'[titan-v10] DreaMS v7-E2E ready ({len(q_fp_logits)} queries, {len(smi_fp4096)} mols)', flush=True)
        except Exception as _e1:
            print('[titan-v10] DreaMS v7-E2E skipped:', repr(_e1), flush=True)

    # 4. Expert 2: ISDB v5.0 (298,084 CFM-ID 4 LOTUS spectra)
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
            print(f'[titan-v10] ISDB v5.0 ready ({len(isdb_lut)} matching LOTUS spectra)', flush=True)
        except Exception as _e2:
            print('[titan-v10] ISDB v5.0 skipped:', repr(_e2), flush=True)

    # 5. Expert 3: MAGMa 1.3 FragmentEngine
    frag_mod = _init_magma_engine()
    print(f'[titan-v10] MAGMa 1.3 ready={frag_mod is not None}', flush=True)

    # 6. Joint Rank-1-Locked Meta-Fusion over all queries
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
        # Preprocess top-32 MS2 peaks for MAGMa (timsTOF -1.5 ppm)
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

        # Precompute DreaMS query weights
        w1 = w0 = cl_q = None
        if mid in q_fp_logits and log_pi is not None:
            p_q = 1.0 / (1.0 + _d7_np.exp(-_d7_np.clip(q_fp_logits[mid], -20.0, 20.0)))
            p_q = _d7_np.clip(p_q, 1e-4, 1.0 - 1e-4)
            w1 = _d7_np.log(p_q) - log_pi
            w0 = _d7_np.log(1.0 - p_q) - log_1mpi
            cl_q = q_clip[mid]

        for i in range(1, n):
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

        z_d7 = 0.70 * _v10_zscore_masked(d7_csi, m_d7) + 0.30 * _v10_zscore_masked(d7_cl, m_d7)
        z_mg = _v10_zscore_masked(mg_sc, m_mg_mask)
        z_is = _v10_zscore_masked(is_sc, m_is, clip_v=2.5)
        z_nl = _v10_zscore_masked(nl_sc, m_nl, clip_v=2.5)

        reordered = _v10_joint_rerank_row(top25, z_d7, z_mg, z_is, z_nl, w_d7=0.35, w_mg=0.25, w_is=0.20, w_nl=0.10, max_shift=3)
        if reordered != top25:
            n_changed += 1
        new_rows.append(';'.join(reordered))

    out_df = sub.copy()
    out_df['smiles'] = new_rows
    assert len(out_df) == len(sub) and out_df['molecule_id'].tolist() == sub['molecule_id'].tolist()
    tmp_p = root / 'submission.v10.tmp.csv'
    out_df.to_csv(tmp_p, index=False)
    _d7_os.replace(tmp_p, sub_path)
    print(f'[titan-v10] Joint Rank-1-Locked Fusion complete: changed={n_changed}/{len(sub)} in {_d7_time.time()-t0:.1f}s', flush=True)


try:
    _apply_titan_v10_joint_fusion()
except Exception as _v10_exc:
    import traceback
    traceback.print_exc()
    print('[titan-v10] failed safely; submission.csv preserved:', repr(_v10_exc), flush=True)
'''

JOINT_FUSION_CELL = DREAMS_V7_ARCH + "\n" + MAGMA_HELPERS + "\n" + ISDB_HELPERS + "\n" + NL_HELPERS + "\n" + JOINT_FUSION_BODY


def self_test_joint_fusion() -> None:
    import numpy as np
    ns = {}
    exec(JOINT_FUSION_CELL.split("def _apply_titan_v10_joint_fusion")[0], ns)
    top25 = [f"mol_{i}" for i in range(10)]
    z0 = np.zeros(10)
    z_strong = np.zeros(10)
    z_strong[5] = 3.0  # Strong agreement at rank 6 (index 5)
    re = ns["_v10_joint_rerank_row"](top25, z_strong, z_strong, z0, z0, max_shift=3)
    assert re[0] == "mol_0", "Rank 1 was NOT locked!"
    assert re.index("mol_5") >= 2, f"Global MAX_SHIFT=3 violated: mol_5 moved to {re.index('mol_5')}"
    assert re.index("mol_5") < 5, f"mol_5 should have been promoted: {re}"
    print(f"[TITAN v10 JOINT FUSION SELF-TEST OK] Rank-1 locked, mol_5 promoted 5 -> {re.index('mol_5')} (within MAX_SHIFT=3)")


def main() -> None:
    ast.parse(JOINT_FUSION_CELL)
    self_test_isdb_cosine()
    self_test_magma()
    self_test_nl()
    self_test_joint_fusion()

    nb, meta = make_0521_base()
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v10_joint_fusion_cell",
        "metadata": {},
        "outputs": [],
        "source": JOINT_FUSION_CELL.splitlines(keepends=True),
    })
    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v10 JOINT FUSION (Exact 0.521 Untouched Base + Single Joint Rank-1-Locked 4-Expert Meta-Fusion)\n",
        "Eliminates sequential reranking drift: DreaMS v7-E2E + MAGMa 1.3 + ISDB v5.0 + Neutral-Loss Lookup + InChIKey14 Dedup, anchored to exact 0.521 rank (GLOBAL MAX_SHIFT=3).\n",
    ]

    out_dir = Path("kaggle/casmi-titan-v10-joint-fusion")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v10_joint_fusion.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta["id"] = "redaelkrouchni2/casmi26-titan-v10-joint-fusion"
    meta["title"] = "CASMI26 Titan v10 Joint Fusion"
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
    print(f"[TITAN v10 JOINT FUSION OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
