#!/usr/bin/env python3
"""Build the zero-leakage Kaggle utility kernel `redaelkrouchni2/casmi26-cv-probe-fold0` (NO submission).

Reuses the exact TITAN v16 notebook structure and applies 5 surgical probe hooks:
  1. `fcell_30`: replaces the 12-mol smoke switch with `/kaggle/working/probe_comp`:
       - `test.parquet` -> `casmi26-cv-probe-fold0/probe_test.parquet` (399 fold-0 enveda-180 molecules,
         strictly unseen by MassSpecGym ICEBERG/GLACIER and MassBank DreaMS v7)
       - `train.parquet` -> streamed PyArrow copy excluding `(inchikey14 in exclude_ik14) & (ingest_lib == 'enveda-180')`
  2. `fcell_34` & `fcell_37`: swaps FPNet `ModelBank` to `[fpnet_fold0.pt]` ONLY (strictly fold-0 safe!).
  3. `fcell_43`: persists `/kaggle/working/probe_base_scores.json` (per-candidate base `ranker_score` + `lib_max`)
     and `/kaggle/working/submission_after_base.csv`.
  4. Cell 39 / 40 / 41: snapshots `submission_after_icegl.csv`, `submission_after_extlib.csv`, `submission_after_v16.csv`,
     and writes `/kaggle/working/paired_cv_cache.pkl` containing all per-candidate scores (`base`, `ICE`, `GL`, `DreaMS`,
     `v16_meta`, `MolNet`, `biochem`, `lib_max`, `truth`) for instant local Priority-1 ablations!
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_titan_v13_0522_clean import REF_522_META

V16_NB = REPO_ROOT / "kaggle/casmi-titan-v16-boom/casmi_titan_v16_boom.ipynb"
V16_META = REPO_ROOT / "kaggle/casmi-titan-v16-boom/kernel-metadata.json"

PROBE_FCELL30 = r'''"""CASMI26 CV-PROBE (fold_identity=0, zero self-leakage): mount 399-mol probe_test + filtered train.parquet."""
import glob, json, os, time
import pyarrow.dataset as _pds
import pyarrow.parquet as _pq

_t_pr = time.time()
_probe_hits = sorted(glob.glob('/kaggle/input/**/probe_test.parquet', recursive=True), key=len)
assert _probe_hits, 'FATAL: casmi26-cv-probe-fold0 dataset not mounted!'
PROBE_DIR = os.path.dirname(_probe_hits[0])
EXCLUDE_IK14 = sorted(set(json.load(open(os.path.join(PROBE_DIR, 'exclude_ik14.json')))))
PC = '/kaggle/working/probe_comp'
os.makedirs(PC, exist_ok=True)
for _dst_n, _src_p in [
    ('test.parquet', os.path.join(PROBE_DIR, 'probe_test.parquet')),
    ('sample_submission.csv', os.path.join(PROBE_DIR, 'sample_submission.csv')),
]:
    _dp = os.path.join(PC, _dst_n)
    if os.path.lexists(_dp):
        os.unlink(_dp)
    os.symlink(_src_p, _dp)

_out_tr = os.path.join(PC, 'train.parquet')
if not os.path.exists(_out_tr):
    _src_tr = os.path.join(COMP, 'train.parquet')
    _ds = _pds.dataset(_src_tr, format='parquet')
    _flt = ~(_pds.field('inchikey14').isin(EXCLUDE_IK14) & (_pds.field('ingest_lib') == 'enveda-180'))
    _writer = None
    _n_kept = 0
    for _batch in _ds.scanner(filter=_flt).to_batches():
        if _writer is None:
            _writer = _pq.ParquetWriter(_out_tr, _batch.schema, compression='snappy')
        _writer.write_batch(_batch)
        _n_kept += _batch.num_rows
    if _writer is not None:
        _writer.close()
    print(f'[CV-PROBE] filtered train.parquet written ({_n_kept} rows kept, {len(EXCLUDE_IK14)} fold-0 enveda-180 IK14 excluded) in {time.time()-_t_pr:.1f}s', flush=True)

COMP = PC
IS_RERUN = True
ICE_BUDGET = 1800
print('[CV-PROBE] COMP=', COMP, '| IS_RERUN=', IS_RERUN, '| ICE_BUDGET=', ICE_BUDGET, flush=True)
'''

PROBE_PACK_CELL = r'''# ============================================================
# CASMI26 CV-PROBE: Pack all stage snapshots & per-candidate
# scores into `/kaggle/working/paired_cv_cache.pkl`
# ============================================================
import glob as _pk_glob
import json as _pk_json
import os as _pk_os
import pickle as _pk_pkl
import pandas as _pk_pd

_root = str(globals().get('ROOT', '/kaggle/working'))
_truth_hits = sorted(_pk_glob.glob('/kaggle/input/**/truth.parquet', recursive=True), key=len)
assert _truth_hits, 'FATAL: truth.parquet not found!'
_truth_df = _pk_pd.read_parquet(_truth_hits[0])

def _rd_sub(name):
    p = _pk_os.path.join(_root, name)
    if not _pk_os.path.isfile(p):
        return {}
    df = _pk_pd.read_csv(p, dtype=str, keep_default_na=False)
    return {str(m): [s for s in str(sm).split(';') if s] for m, sm in zip(df['molecule_id'], df['smiles'])}

def _rd_json(name):
    p = _pk_os.path.join(_root, name)
    return _pk_json.load(open(p)) if _pk_os.path.isfile(p) else {}

_pack = {
    'truth': _truth_df.to_dict(orient='records'),
    'base_scores': _rd_json('probe_base_scores.json'),
    'base_regime_meta': _rd_json('base_regime_meta.json'),
    'extlib_analogues': _rd_json('extlib_1m_analogues.json'),
    'molnet_edges': _rd_json('test_molnet_edges.json'),
    'ice_scores': _rd_json('ice_work/ice_out.json'),
    'gl_scores': _rd_json('gl_work/gl_out.json'),
    'v16_scores': _rd_json('probe_v16_scores.json'),
    'sub_after_base': _rd_sub('submission_after_base.csv'),
    'sub_after_icegl': _rd_sub('submission_after_icegl.csv'),
    'sub_after_extlib': _rd_sub('submission_after_extlib.csv'),
    'sub_after_v16': _rd_sub('submission.csv'),
}
_out_pkl = _pk_os.path.join(_root, 'paired_cv_cache.pkl')
with open(_out_pkl, 'wb') as _f:
    _pk_pkl.dump(_pack, _f)
print(
    f'[CV-PROBE PACK OK] {_out_pkl} ({_pk_os.path.getsize(_out_pkl)/1e6:.2f} MB) | '
    f'truth={len(_pack["truth"])} | base_scores={len(_pack["base_scores"])} | '
    f'ice={len(_pack["ice_scores"])} | gl={len(_pack["gl_scores"])} | '
    f'sub_base={len(_pack["sub_after_base"])} | sub_icegl={len(_pack["sub_after_icegl"])} | sub_v16={len(_pack["sub_after_v16"])}',
    flush=True,
)
'''


def main() -> None:
    assert V16_NB.is_file() and V16_META.is_file(), "Run scripts/build_titan_v16_boom.py first!"
    nb = json.loads(V16_NB.read_text())

    # Patch FROZEN_B64 inside cell 9 (cell 8 shifted to 9 by Cell 1 preflight)
    c9_src = "".join(nb["cells"][9]["source"])
    tree9 = ast.parse(c9_src)
    b85_str = next(n.args[0].value for n in ast.walk(tree9) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "b85decode")
    c9_body = lzma.decompress(base64.b85decode(b85_str)).decode("utf-8")
    m_b64 = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", c9_body)
    m_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", c9_body)
    old_b64, old_sha = m_b64.group(1), m_sha.group(1)
    fnb = json.loads(base64.b64decode(old_b64).decode("utf-8"))

    # 1. fcell_30: probe_comp with filtered train.parquet & 399-mol probe_test.parquet
    ast.parse(PROBE_FCELL30)
    fnb["cells"][30]["source"] = PROBE_FCELL30.splitlines(keepends=True)

    # 2. fcell_34: use ONLY fpnet_fold0.pt in PubChem Stage-1
    f34_src = "".join(fnb["cells"][34]["source"])
    old_34 = "bank = fpnet.ModelBank(models + [fold0], device=dev)"
    new_34 = "bank = fpnet.ModelBank([fold0], device=dev)"
    assert f34_src.count(old_34) == 1, "Expected exact ModelBank anchor in fcell_34!"
    f34_new = f34_src.replace(old_34, new_34, 1)
    ast.parse(f34_new)
    fnb["cells"][34]["source"] = f34_new.splitlines(keepends=True)

    # 3. fcell_37: use ONLY fpnet_fold0.pt in main Engine
    f37_src = "".join(fnb["cells"][37]["source"])
    old_37 = "bank = fpnet.ModelBank([_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)"
    new_37 = "bank = fpnet.ModelBank([os.path.join(FOLD, 'fpnet_fold0.pt')], device=dev)"
    assert f37_src.count(old_37) == 1, "Expected exact ModelBank anchor in fcell_37!"
    f37_new = f37_src.replace(old_37, new_37, 1)
    ast.parse(f37_new)
    fnb["cells"][37]["source"] = f37_new.splitlines(keepends=True)

    # 4. fcell_43: persist per-candidate base scores + submission_after_base.csv
    f43_src = "".join(fnb["cells"][43]["source"])
    anchor_43 = "sub.to_csv('submission.csv', index=False)"
    probe_save_43 = (
        "sub.to_csv('submission.csv', index=False)\n"
        "sub.to_csv('/kaggle/working/submission_after_base.csv', index=False)\n"
        "json.dump({str(m): {'lib_max': float(BASE[m][2]), 'smis': list(BASE[m][0][:25]), "
        "'scores': [float(x) for x in BASE[m][3][:25]]} for m in te.molecule_id.unique() if m in BASE}, "
        "open('/kaggle/working/probe_base_scores.json', 'w'))"
    )
    assert f43_src.count(anchor_43) == 1
    f43_new = f43_src.replace(anchor_43, probe_save_43, 1)
    ast.parse(f43_new)
    fnb["cells"][43]["source"] = f43_new.splitlines(keepends=True)

    new_frozen_bytes = json.dumps(fnb, separators=(",", ":")).encode("utf-8")
    new_frozen_sha = hashlib.sha256(new_frozen_bytes).hexdigest()
    new_frozen_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")
    c9_body_new = c9_body.replace(old_sha, new_frozen_sha).replace(old_b64, new_frozen_b64)
    c9_body_bytes = c9_body_new.encode("utf-8")
    new_c9_hash = hashlib.sha256(c9_body_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(c9_body_bytes, preset=6)).decode("ascii")
    m_old_c9_hash = re.search(r"== '([0-9a-f]{64})'", c9_src)
    c9_src_new = c9_src.replace(b85_str, new_b85).replace(m_old_c9_hash.group(1), new_c9_hash)
    verify_ns = {}
    exec(c9_src_new.split("exec(")[0], verify_ns)
    assert hashlib.sha256(verify_ns["_v66ag_body"]).hexdigest() == new_c9_hash
    nb["cells"][9]["source"] = c9_src_new.splitlines(keepends=True)

    # 5. Snapshot after ICE+GL (cell 39) & after extlib (cell 40), and point cell 40/41 to probe_test.parquet
    c39_src = "".join(nb["cells"][39]["source"])
    c39_new = c39_src + "\nimport shutil as _pr_sh\n_pr_sh.copyfile('/kaggle/working/submission.csv', '/kaggle/working/submission_after_icegl.csv')\n"
    ast.parse(c39_new)
    nb["cells"][39]["source"] = c39_new.splitlines(keepends=True)

    c40_src = "".join(nb["cells"][40]["source"])
    old_t40 = "[p for p in _ex_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)]"
    new_t40 = "[_ex_Path('/kaggle/working/probe_comp/test.parquet')]"
    assert c40_src.count(old_t40) == 1
    c40_new = c40_src.replace(old_t40, new_t40, 1) + "\nimport shutil as _pr_sh2\n_pr_sh2.copyfile('/kaggle/working/submission.csv', '/kaggle/working/submission_after_extlib.csv')\n"
    ast.parse(c40_new)
    nb["cells"][40]["source"] = c40_new.splitlines(keepends=True)

    c41_src = "".join(nb["cells"][41]["source"])
    old_t41 = "[p for p in _d7_Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)]"
    new_t41 = "[_d7_Path('/kaggle/working/probe_comp/test.parquet')]"
    assert c41_src.count(old_t41) == 1
    c41_new = c41_src.replace(old_t41, new_t41, 1)
    # In the probe kernel, disable STRAT skip so we record z_d7/z_is/z_ok on ALL weak molecules for local ablation!
    c41_new = c41_new.replace("STRAT_WEAK_TAU = 0.825", "STRAT_WEAK_TAU = 0.0", 1)
    c41_new = c41_new.replace("    new_rows = []\n", "    new_rows = []\n    _pr_v16_sc = {}\n", 1)
    c41_new = c41_new.replace(
        "        reordered = _v16_joint_rerank_row(",
        "        _pr_v16_sc[mid] = {'top25': list(top25), 'z_d7': [round(float(x), 5) for x in z_d7], 'z_is': [round(float(x), 5) for x in z_is], 'z_ok': [round(float(x), 5) for x in z_ok_meta]}\n        reordered = _v16_joint_rerank_row(",
        1,
    )
    c41_new = c41_new.replace(
        "    _d7_os.replace(tmp_p, sub_path)",
        "    _d7_os.replace(tmp_p, sub_path)\n    (root / 'probe_v16_scores.json').write_text(_v16_json.dumps(_pr_v16_sc))",
        1,
    )
    ast.parse(c41_new)
    nb["cells"][41]["source"] = c41_new.splitlines(keepends=True)

    ast.parse(PROBE_PACK_CELL)
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "cv_probe_pack_cell",
        "metadata": {},
        "outputs": [],
        "source": PROBE_PACK_CELL.splitlines(keepends=True),
    })

    out_dir = REPO_ROOT / "kaggle/casmi-cv-probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_cv_probe.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(V16_META.read_text())
    meta["id"] = "redaelkrouchni2/casmi26-paired-cv-probe"
    meta["title"] = "CASMI26 Paired CV Probe"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    meta["machine_shape"] = "Gpu"
    if "redaelkrouchni2/casmi26-cv-probe-fold0" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("redaelkrouchni2/casmi26-cv-probe-fold0")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[CV-PROBE BUILD OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB, FROZEN_SHA256={new_frozen_sha[:12]}, datasets={len(meta['dataset_sources'])})")


if __name__ == "__main__":
    main()
