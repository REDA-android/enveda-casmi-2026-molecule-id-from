#!/usr/bin/env python3
"""Build kaggle/casmi-apex-3family-titan-e112-dreams/ — True 3-Family Independent Ensemble.

Combines THREE completely independent model families with zero shared training code:
  - Family 1 (TITAN 0.517+): V66AG + Analog + vtpid + NLC (R2-25) + Quad-Neural VT (v2+x1full+v80+ours_v120)
                             + Formula-Consensus Overlay + Working Py3.13 ICEBERG+GLACIER H1N1 [0.5, 0.5]
  - Family 3 (DreaMS 201M):  Official DreaMS 201M Foundation Model + trained v5 head (275,810 mols, val_fp_cos=0.56000)
  - Family 2 (Cyril E112):   100% independent CC0-1.0 335 MB fp-e114-decoys (4096-bit Morgan + isomer-decoy finetuned
                             + MACCS aux + precursor ppm log-lik + depth-1 frag + 3-way analogue bank kNN)
                             + 471,132 COCONUT Nov-2026 Recall Rescue + Margin-Gated 3-Family Consensus Rerank!
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/antigravity/REDA-android/enveda-casmi-2026-molecule-id-from")
TITAN_DIR = ROOT / "kaggle/casmi-titan-v66ag-dreams-icegl"
OUT_DIR = ROOT / "kaggle/casmi-apex-3family-titan-e112-dreams"

E112_CELL_SOURCE = r"""# ===== Family 2: Independent Cyril E112 (335MB 4096-bit Decoy-Finetuned + Frag + MassLL + 3-Way Analogue + COCONUT 471k) =====
import os as _e_os, sys as _e_sys, time as _e_time
from pathlib import Path as _EP
import numpy as _enp, pandas as _epd, torch as _eth
from rdkit import Chem as _EChem, RDLogger as _ERDL
from rdkit.Chem.MolStandardize import rdMolStandardize as _EMStd
_ERDL.DisableLog('rdApp.*')

_t0_e112 = _e_time.time()
try:
    _e_sub_p = (_EP(ROOT) / 'submission.csv') if 'ROOT' in globals() else _EP('/kaggle/working/submission.csv')
    _e_mod_hits = sorted(_EP('/kaggle/input').rglob('ar_selection.json'))
    _e_src_hits = sorted(_EP('/kaggle/input').rglob('featurize.py'))
    _e_test_hits = sorted([p for p in _EP('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)], key=lambda p: len(str(p)))

    if _e_sub_p.exists() and _e_mod_hits and _e_src_hits and _e_test_hits:
        _e_model_dir = _e_mod_hits[0].parent
        # Locate casmi_src directory containing src/features/featurize.py
        _e_src_root = None
        for _hit in _e_src_hits:
            if _hit.parent.name == 'features' and _hit.parent.parent.name == 'src':
                _e_src_root = _hit.parent.parent.parent
                break
        if _e_src_root is None:
            raise FileNotFoundError('casmi_src/src/features/featurize.py not found')

        if str(_e_src_root) not in _e_sys.path:
            _e_sys.path.insert(0, str(_e_src_root))

        # Install autoresearch harness modules into /kaggle/working/ar_code
        import importlib.util as _eilu
        _ks_spec = _eilu.spec_from_file_location('_e112_ks', str(_e_model_dir / 'kaggle_scorer.py'))
        _ks_mod = _eilu.module_from_spec(_ks_spec)
        _ks_spec.loader.exec_module(_ks_mod)
        _ar_work = _EP('/kaggle/working/ar_code')
        _ks_mod.install(_e_model_dir, _ar_work)

        from autoresearch.evaluate import load_module as _e_load_mod
        from src.data.spectra import neutral_mass as _e_neutral_mass
        from src.models.library_search import prepare_queries as _e_prepare_queries

        _e_dev = 'cuda' if _eth.cuda.is_available() else 'cpu'
        _fp_mod = _e_load_mod(_e_model_dir / 'experiment_fp.py')
        _e_scorer = _fp_mod.build_scorer(_e_model_dir, device=_e_dev)
        print(f'[E112] Loaded 335MB fp-e114-decoys on {_e_dev} in {_e_time.time()-_t0_e112:.1f}s (n_bits={_e_scorer.cfg.get("n_bits")})', flush=True)

        # Load 471,132 COCONUT Nov-2026 structures sorted by mass
        _e_db = _epd.read_parquet(_e_model_dir / 'structures.parquet')
        _e_db_masses = _e_db['mass'].values
        _e_db_smiles = _e_db['smiles'].values
        _e_db_iks = _e_db['inchikey14'].values
        print(f'[E112] Loaded COCONUT Nov-2026 table: {len(_e_db):,} structures', flush=True)

        # Prepare test queries using exact team preprocessing
        _e_test_df = _epd.read_parquet(_e_test_hits[0])
        _e_queries = _e_prepare_queries(_e_test_df)

        # Library-max gate (protect exact library matches >= 0.90)
        _e_lib_max = {}
        _e_ev_p = (_EP(ROOT) / 'frozen_candidate_evidence.parquet') if 'ROOT' in globals() else _EP('/kaggle/working/frozen_candidate_evidence.parquet')
        if _e_ev_p.exists():
            _e_lib_max = _epd.read_parquet(_e_ev_p, columns=['molecule_id', 'library_max']).groupby('molecule_id')['library_max'].max().to_dict()

        _e_taut = _EMStd.TautomerEnumerator()
        _e_ik_cache = {}
        def _e_tkey(_smi):
            _k = _e_ik_cache.get(_smi)
            if _k is not None:
                return _k
            _m = _EChem.MolFromSmiles(str(_smi))
            if _m is None:
                _e_ik_cache[_smi] = ''
                return ''
            try:
                _EChem.RemoveStereochemistry(_m)
                _m = _e_taut.Canonicalize(_m)
                _k = _EChem.MolToInchiKey(_m)[:14]
            except Exception:
                _k = _EChem.MolToInchiKey(_m)[:14]
            _e_ik_cache[_smi] = _k
            return _k

        _e_sdf = _epd.read_csv(_e_sub_p, dtype=str, keep_default_na=False)
        _e_col = 'smiles' if 'smiles' in _e_sdf.columns else 'predicted_smiles'
        _e_new_col = []
        _e_mod_cnt = _e_r1_cnt = _e_coco_cnt = 0

        for _mid, _raw in zip(_e_sdf['molecule_id'].astype(str), _e_sdf[_e_col].astype(str)):
            _sep = ';' if ';' in _raw else ' '
            _cands = [s for s in _raw.split(_sep) if s]
            _specs = _e_queries.get(_mid)
            _lmax = float(_e_lib_max.get(_mid, 0.0))
            if not _specs or len(_cands) < 2 or _lmax >= 0.90:
                _e_new_col.append(_raw)
                continue

            _top25 = _cands[:25]
            _seen_iks = {_e_tkey(s) for s in _top25} - {''}

            # Step A: Query COCONUT Nov-2026 within +/-15 ppm for unseen recall rescue (only on Class-2/3 < 0.85)
            _coco_extra = []
            if _lmax < 0.85:
                _qms = [_e_neutral_mass(sp['precursor_mz'], sp['adduct']) for sp in _specs]
                _qms = [m for m in _qms if _enp.isfinite(m) and m > 0]
                if _qms:
                    _qm = float(_enp.median(_qms))
                    _tol = _qm * 15.0 * 1e-6
                    _lo = int(_enp.searchsorted(_e_db_masses, _qm - _tol, side='left'))
                    _hi = int(_enp.searchsorted(_e_db_masses, _qm + _tol, side='right'))
                    if _hi > _lo:
                        _idxs = _enp.arange(_lo, _hi)
                        if len(_idxs) > 350:
                            _ord = _enp.argsort(_enp.abs(_e_db_masses[_idxs] - _qm))[:350]
                            _idxs = _idxs[_ord]
                        for _ix in _idxs:
                            _cik = str(_e_db_iks[_ix])
                            if _cik and _cik not in _seen_iks:
                                _seen_iks.add(_cik)
                                _coco_extra.append(str(_e_db_smiles[_ix]))

            # Step B: Score TITAN top-25 + unseen COCONUT candidates with E112 FPScorer
            _all_smis = _top25 + _coco_extra
            _cands_df = _epd.DataFrame({'smiles': _all_smis})
            _scores = _enp.asarray(_e_scorer.score(_specs, _cands_df), dtype=_enp.float64)
            if len(_scores) != len(_all_smis) or not _enp.isfinite(_scores).any():
                _e_new_col.append(_raw)
                continue
            _scores = _enp.nan_to_num(_scores, nan=-5.0, posinf=5.0, neginf=-5.0)

            _n_titan = len(_top25)
            _titan_z = _scores[:_n_titan]
            _std_t = float(_titan_z.std())
            if _std_t > 1e-6:
                _tz = (_titan_z - float(_titan_z.mean())) / _std_t
            else:
                _tz = _enp.zeros(_n_titan, dtype=_enp.float64)

            # Rescue up to 2 high-conviction unseen COCONUT structures if they decisively beat ALL TITAN candidates
            _rescued = []
            if _coco_extra and _lmax < 0.85:
                _coco_s = _scores[_n_titan:]
                _max_t = float(_titan_z.max())
                _c_ord = _enp.argsort(-_coco_s)
                for _ci in _c_ord[:2]:
                    if float(_coco_s[_ci]) >= _max_t + 0.50 and float(_coco_s[_ci]) >= 1.60:
                        _rescued.append((_coco_extra[int(_ci)], float(_coco_s[_ci])))

            # Step C: Margin-gated Rank 1 protection + Ranks 2-25 Cross-Family Consensus
            _best_r1 = 0
            if _lmax < 0.85:
                for _j in range(1, min(4, _n_titan)):
                    if float(_tz[_j]) - float(_tz[0]) >= 1.15 and float(_tz[_j]) > float(_tz[_best_r1]):
                        _best_r1 = _j

            _tail_items = []
            for _i in range(_n_titan):
                if _i == _best_r1:
                    continue
                _tail_items.append((1.0 / (4.0 + _i + 1) + 0.065 * float(_tz[_i]), _i, _top25[_i]))
            for _rk, (_csmi, _cs) in enumerate(_rescued):
                # Rescued high-conviction COCONUT enters around ranks 6-12 depending on margin
                _tail_items.append((1.0 / (4.0 + 10 + _rk) + 0.065 * min(3.0, _cs), 100 + _rk, _csmi))
                _e_coco_cnt += 1

            _tail_items.sort(key=lambda x: (-x[0], x[1]))
            _merged_raw = [_top25[_best_r1]] + [x[2] for x in _tail_items]

            # Dedup by official tautomer-canonical InChIKey-14, cap at 25
            _final_25, _f_seen = [], set()
            for _s in _merged_raw:
                _tk = _e_tkey(_s) or _s
                if _tk in _f_seen:
                    continue
                _f_seen.add(_tk)
                _final_25.append(_s)
                if len(_final_25) >= 25:
                    break

            if _final_25 != _top25:
                _e_mod_cnt += 1
                if _final_25[0] != _top25[0]:
                    _e_r1_cnt += 1
            _e_new_col.append(_sep.join(_final_25))

        _e_sdf[_e_col] = _e_new_col
        _e_tmp = _e_sub_p.with_name('submission.e112_3fam.tmp.csv')
        _e_sdf.to_csv(_e_tmp, index=False)
        assert _epd.read_csv(_e_tmp, dtype=str, keep_default_na=False).equals(_e_sdf), 'E112 CSV roundtrip failed'
        _e_os.replace(_e_tmp, _e_sub_p)
        print(f'[E112 3-Family Fusion] complete in {_e_time.time()-_t0_e112:.1f}s: modified={_e_mod_cnt}/{len(_e_sdf)}, R1_swaps={_e_r1_cnt}, coconut_rescued={_e_coco_cnt}', flush=True)
    else:
        print(f'[E112] assets missing (mod={len(_e_mod_hits)}, src={len(_e_src_hits)}), keeping TITAN submission.', flush=True)
except Exception as _e112_err:
    import traceback as _etb
    _etb.print_exc()
    print(f'[E112] non-fatal fallback, keeping TITAN submission: {_e112_err}', flush=True)
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads((TITAN_DIR / "casmi_titan_v66ag_dreams_icegl.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((TITAN_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))

    nb["cells"][0]["source"] = [
        "# CASMI26 APEX 3-FAMILY ENSEMBLE: TITAN (V66AG 0.517+NLC+v120+Py3.13 ICE+GL) + DreaMS 201M v5 (0.56000) + Cyril E112 (335MB 4096-bit Decoy + COCONUT 471k)\n",
        "\n",
        "True 3-family independent fusion with zero shared training code across families:\n",
        "1. Family 1 (TITAN 0.517+): V66AG + Analog + `vtpid` + NLC (R2-25) + Quad-Neural VT (`+ours_v120`) + Formula-Consensus + Working Py3.13 ICEBERG+GLACIER H1N1 `[0.5, 0.5]`\n",
        "2. Family 3 (DreaMS 201M): Official DreaMS 201M Foundation Model + trained `v5` head (`275,810` molecules, `val_fp_cos=0.56000`)\n",
        "3. Family 2 (Cyril E112, CC0-1.0): 100% independent 335 MB `fp-e114-decoys` (4096-bit Morgan + isomer-decoy finetuned + mass ppm log-lik + depth-1 frag + 3-way analogue kNN) + `471,132` COCONUT Nov-2026 Recall Rescue\n",
    ]

    e112_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in E112_CELL_SOURCE.splitlines()],
    }
    nb["cells"].append(e112_cell)

    # Syntax-verify ALL 40 cells
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            clean = [l for l in "".join(c["source"]).splitlines() if not l.lstrip().startswith(("%", "!"))]
            compile("\n".join(clean), f"<apex3f_cell_{idx}>", "exec")

    out_nb = OUT_DIR / "casmi_apex_3family.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta["id"] = "redaelkrouchni2/casmi26-apex-3family-titan-e112-dreams"
    meta["title"] = "CASMI26 Apex 3Family Titan E112 DreaMS"
    meta["code_file"] = "casmi_apex_3family.ipynb"
    for ds in ("mrcyrilgoud/casmi-cyril-e112-model", "mrcyrilgoud/casmiteamsrc"):
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)

    out_meta = OUT_DIR / "kernel-metadata.json"
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB) — ALL 40 cells compiled cleanly!")


if __name__ == "__main__":
    main()
