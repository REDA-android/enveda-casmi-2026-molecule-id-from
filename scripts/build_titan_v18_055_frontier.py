#!/usr/bin/env python3
"""Build, verify offline (`socket.connect` blocked), and package TITAN v18 (0.55+ Frontier).

Preserves the exact 0.522 base (`fcell_26` 5 PubChem slots `[2, 4, 6, 8, 10]`, `K=25`,
Py3.13 shim, `base_regime_meta.json`, zero popularity leakage) and integrates all three
0.55+ frontier levers cleanly:
  - Lever A: Guarded DreaMS 725k Block-Cosine Pool Union
      (`n10705013/casmi26-align-weights-1011` + `casmi26-align-train-inputs-1014`)
      applied ONLY on `lib_max < 0.90`, merged via RRF (`K=8, KC=5, W=0.6`),
      deduplicated by `tautomer_metric_key` BEFORE Top-25 truncation.
  - Lever B: UltraMS U-head CPU fp32 expert (`develuse/casmi26-ultrams-head-20261206`,
      `uhead.pt`, `tims_w=3.0` / `-1.5 ppm` timsTOF calibration) + `v18_frontier_weights.json`
      (27 zero-pop features incl. subformula feasibility, multi-CE spectral entropy,
      DreaMS union, and Leave-One-Expert-Out rank stability) + `support_gated_rerank`.
  - Lever C: Targeted Class-3 De Novo (`aideesis/casmi26-dn-model-v1`, `dnv1_best.pt`)
      triggered ONLY when `lib_max < 0.70` AND Rank-1 fails subformula feasibility
      (`unexplained_major > 0.50`); filters generated SMILES for `<= 12 ppm` neutral mass
      and injects strictly at `rank3+` / tail without touching strong Rank-1s.
"""
from __future__ import annotations

import ast
import base64
import gzip
import json
import lzma
import os
import re
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from offline_kit.modules import (
    compute_rank_stability_features,
    merge_multi_ce_spectra,
    score_subformula_feasibility,
    spectral_entropy,
    spectral_entropy_similarity,
    support_gated_rerank,
    tautomer_metric_key,
    validate_and_dedup_top25,
)
from offline_kit.modules.denovo_class3 import (
    Class3DeNovoGenerator,
    filter_mass_feasible_smiles,
    inject_denovo_rank3_tail,
    should_trigger_denovo,
)
from offline_kit.modules.ultrams_uhead import (
    UltraMSUHeadScorer,
    load_v18_frontier_weights,
    score_v18_frontier_features,
)

OUT_DIR = REPO / "kaggle" / "casmi-titan-v18-055-frontier"
NB_OUT = OUT_DIR / "casmi_titan_v18_055_frontier.ipynb"
META_OUT = OUT_DIR / "kernel-metadata.json"

REF_522_NB = Path("/tmp/ref_522/casmi26-public-ensemble-0-522.ipynb")
V17_NB = REPO / "kaggle" / "casmi-titan-v17-dreams-union" / "casmi_titan_v17_dreams_union.ipynb"
V17_META = REPO / "kaggle" / "casmi-titan-v17-dreams-union" / "kernel-metadata.json"
V13_META = REPO / "kaggle" / "casmi-titan-v13-clean-0522" / "kernel-metadata.json"
V17_BKP_FALLBACK = Path("/tmp/pub/casmi26-kz532-dreamsunion/dreams_union_backup.py")

REQUIRED_V18_DATASETS = [
    "n10705013/casmi26-align-weights-1011",
    "n10705013/casmi26-align-train-inputs-1014",
    "develuse/casmi26-ultrams-head-20261206",
    "aideesis/casmi26-dn-model-v1",
]
FORBIDDEN_DATASETS = {
    "ahmedberatozer/casmi26-iceberg",
    "ahmedberatozer/casmi26-glacier",
}


def _md_cell(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def _code_cell(src: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def _encode_b64_gz_text(path: Path) -> str:
    return base64.b64encode(gzip.compress(path.read_bytes(), compresslevel=9)).decode("ascii")


def _extract_v17_dreams_bkp_b64() -> str:
    """Extract DreaMS SSL standalone backbone script (`_V17_DREAMS_BKP_B64`) offline."""
    if V17_BKP_FALLBACK.is_file():
        return base64.b64encode(V17_BKP_FALLBACK.read_bytes()).decode("ascii")
    assert V17_NB.is_file(), f"Missing both {V17_BKP_FALLBACK} and {V17_NB}"
    nb17 = json.loads(V17_NB.read_text(encoding="utf-8"))
    s41 = "".join(nb17["cells"][41].get("source", []))
    m = re.search(r"_V17_DREAMS_BKP_B64\s*=\s*'([^']+)'", s41)
    assert m, "Could not locate _V17_DREAMS_BKP_B64 in v17 notebook!"
    decoded = base64.b64decode(m.group(1)).decode("utf-8")
    assert "class DreaMS" in decoded and "_make_dreams_pickle_module" in decoded
    return m.group(1)


def _extract_verified_0522_base() -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """Load exact 0.522 base cells (`cells[2:40]` from v17 or `REF_522_NB`) and verify invariants."""
    assert V17_NB.is_file(), f"Missing baseline notebook: {V17_NB}"
    nb17 = json.loads(V17_NB.read_text(encoding="utf-8"))
    base_cells = nb17["cells"][2:40]
    assert len(base_cells) == 38, f"Expected 38 base cells (v17 cells[2:40]), got {len(base_cells)}"

    # Verify FROZEN_B64 exact 0.522 invariants: fcell_26 5 PubChem slots, K=25, top_n=25, base_regime_meta
    cell9_src = "".join(base_cells[7].get("source", []))  # original v17 index 9
    b85 = re.search(r"b85decode\(['\"]([^'\"]+)['\"]\)", cell9_src)
    assert b85, "FROZEN_B64 loader cell missing b85decode payload!"
    dec = lzma.decompress(base64.b85decode(b85.group(1))).decode("utf-8")
    fb64 = re.search(r"FROZEN_B64 = '([^']+)'", dec)
    assert fb64, "FROZEN_B64 missing inside decompressed cell 9!"
    frozen_nb = json.loads(base64.b64decode(fb64.group(1)).decode("utf-8"))

    f26 = "".join(frozen_nb["cells"][26].get("source", []))
    f34 = "".join(frozen_nb["cells"][34].get("source", []))
    f41 = "".join(frozen_nb["cells"][41].get("source", []))
    f43 = "".join(frozen_nb["cells"][43].get("source", []))

    assert "[2, 4, 6, 8, 10]" in f26 and "[4, 8, 12, 16, 20]" in f26, (
        "CRITICAL INVARIANT BROKEN: fcell_26 must keep exact 5 PubChem slots [2, 4, 6, 8, 10]!"
    )
    assert "K = 25" in f34, "CRITICAL INVARIANT BROKEN: fcell_34 must preserve K = 25!"
    assert "top_n=25" in f41 or "top_n = 25" in f41, "CRITICAL INVARIANT BROKEN: fcell_41 must keep top_n=25!"
    assert "base_regime_meta.json" in f43, "CRITICAL INVARIANT BROKEN: fcell_43 must emit base_regime_meta.json!"

    # Also build upgraded ExtLib + MolNet cell preserving v17's logic while upgrading dedup to tautomer_metric_key
    s40 = "".join(nb17["cells"][40].get("source", []))
    s40_patched = s40.replace(
        "existing_ik.append(Chem.MolToInchiKey(ms)[:14] if ms is not None else '')",
        "existing_ik.append(okm.tautomer_metric_key(ms) or '' if ms is not None else '')",
    ).replace(
        "r_ik14_true = Chem.MolToInchiKey(m_ref)[:14]",
        "r_ik14_true = okm.tautomer_metric_key(m_ref) or Chem.MolToInchiKey(m_ref)[:14]",
    ).replace(
        "reordered = ([r_smi_canon] + filtered)[:25]",
        "reordered = okm.validate_and_dedup_top25([r_smi_canon] + filtered, top_n=25, lock_rank1=True)",
    ).replace(
        "reordered = ([filtered[0], r_smi_canon] + filtered[1:])[:25] if filtered else [r_smi_canon]",
        "reordered = okm.validate_and_dedup_top25(([filtered[0], r_smi_canon] + filtered[1:]) if filtered else [r_smi_canon], top_n=25, lock_rank1=True)",
    ).replace(
        "[titan-v16 extlib(",
        "[titan-v18 extlib(",
    )
    assert "okm.tautomer_metric_key" in s40_patched and "okm.validate_and_dedup_top25" in s40_patched

    km_v17 = json.loads(V17_META.read_text(encoding="utf-8"))
    nb_meta = nb17.get("metadata", {})
    return base_cells, nb_meta, [s40_patched] + list(km_v17.get("dataset_sources", []))


def _build_embedded_v18_bundle() -> dict[str, str]:
    """Bundle v18 frontier files (`tables/v18_frontier_weights.json` + v18 modules) so Kaggle overlay is self-contained."""
    targets = [
        "__init__.py",
        "tables/v18_frontier_weights.json",
        "modules/__init__.py",
        "modules/smiles_validation.py",
        "modules/subformula_feasibility.py",
        "modules/spectrum_prep.py",
        "modules/rank_stability.py",
        "modules/ultrams_uhead.py",
        "modules/denovo_class3.py",
    ]
    bundle: dict[str, str] = {}
    for rel in targets:
        p = REPO / "offline_kit" / rel
        assert p.is_file(), f"Missing v18 bundle component: {p}"
        bundle[rel] = _encode_b64_gz_text(p)
    return bundle


def _render_mount_helper(bundle: dict[str, str]) -> str:
    bundle_json = json.dumps(bundle, sort_keys=True)
    return f'''
_V18_OVERLAY_BUNDLE_B64 = {bundle_json!r}


def _v18_locate_offline_kit_root(input_root='/kaggle/input'):
    """Pure-Path locator for `casmi26-offline-science-kit` (ZERO RDKit dependency)."""
    from pathlib import Path as _ok_Path

    ir = _ok_Path(str(input_root))
    candidates = [
        ir / 'datasets' / 'redaelkrouchni2' / 'casmi26-offline-science-kit',
        ir / 'casmi26-offline-science-kit',
        _ok_Path('.'),
    ]
    for base in candidates:
        if (base / 'offline_kit' / 'modules' / '__init__.py').is_file():
            return base / 'offline_kit', base, 'package'
        if (base / 'modules' / '__init__.py').is_file() and (base / 'tables').is_dir():
            return base, base, 'flat'
    for sub in sorted(ir.rglob('tables')):
        if sub.is_dir() and (sub.parent / 'modules' / '__init__.py').is_file():
            b = sub.parent
            return b, (b.parent if b.name == 'offline_kit' else b), ('package' if b.name == 'offline_kit' else 'flat')
    return None, None, None


def _v18_sync_overlay_kit(input_root='/kaggle/input', work_dir='/kaggle/working'):
    """Overlay self-contained v18 modules & tables onto mounted `offline_kit` in `/kaggle/working/offline_kit_v18`."""
    import base64 as _b64, gzip as _gz, json as _js, shutil as _sh, sys as _sys
    from pathlib import Path as _P

    mount_root, _, _ = _v18_locate_offline_kit_root(input_root=input_root)
    dst_root = _P(work_dir) / 'offline_kit_v18'
    pkg_dst = dst_root / 'offline_kit'
    if not (pkg_dst / 'tables' / 'v18_frontier_weights.json').is_file():
        pkg_dst.mkdir(parents=True, exist_ok=True)
        if mount_root is not None:
            for sub in ('tables', 'modules', 'data'):
                sdir = mount_root / sub
                if sdir.is_dir():
                    _sh.copytree(sdir, pkg_dst / sub, dirs_exist_ok=True)
            for top_f in ('__init__.py', 'dataset-metadata.json'):
                tf = mount_root / top_f
                if tf.is_file():
                    _sh.copy2(tf, pkg_dst / top_f)
        raw_map = _js.loads(_V18_OVERLAY_BUNDLE_B64)
        for rel, b64gz in raw_map.items():
            out_f = pkg_dst / rel
            out_f.parent.mkdir(parents=True, exist_ok=True)
            out_f.write_bytes(_gz.decompress(_b64.b64decode(b64gz)))
    if str(dst_root) not in _sys.path:
        _sys.path.insert(0, str(dst_root))
    return pkg_dst, dst_root


def _v18_mount_offline_kit(input_root='/kaggle/input', work_dir=None):
    """Import synced v18 `offline_kit` cleanly with zero network/fallback issues."""
    import importlib as _imp, sys as _sys
    wd = str(work_dir if work_dir is not None else globals().get('ROOT', '/kaggle/working'))
    pkg_dst, _ = _v18_sync_overlay_kit(input_root=input_root, work_dir=wd)
    for k in list(_sys.modules.keys()):
        if k == 'offline_kit' or k.startswith('offline_kit.'):
            del _sys.modules[k]
    _imp.invalidate_caches()
    ok = _imp.import_module('offline_kit')
    okm = _imp.import_module('offline_kit.modules')
    assert okm is not None and (pkg_dst / 'tables' / 'v18_frontier_weights.json').is_file()
    return ok, okm


# Backward-compatible aliases for cells referencing _v15_* helpers
_v15_locate_offline_kit_root = _v18_locate_offline_kit_root
_v15_mount_offline_kit = _v18_mount_offline_kit
'''


def _build_cell1_preflight(mount_helper_src: str) -> str:
    return f'''# TITAN v18 (0.55+ Frontier) FAIL-FAST STARTUP PREFLIGHT (RDKit-Safe + 0-Internet)
import gc as _v18_gc
import importlib.util as _v18_ilu
import json as _v18_json
import os as _v18_os
import pickle as _d7_pickle
import sys as _v18_sys
import time as _v18_time
import types as _d7_types
from pathlib import Path as _v18_Path

import numpy as _v18_np
import torch as _v18_th


class _D7DummyObj:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


def _d7_dummy_fn(*args, **kwargs):
    return None


def _d7_make_pickle_mod():
    class _Unpickler(_d7_pickle.Unpickler):
        def find_class(self, module, name):
            if any(k in module for k in ('dreams', 'pytorch_lightning', 'lightning')):
                return _D7DummyObj if (name and name[0].isupper()) else _d7_dummy_fn
            try:
                return super().find_class(module, name)
            except Exception:
                return _D7DummyObj if (name and name[0].isupper()) else _d7_dummy_fn

    mod = _d7_types.ModuleType('_d7_pickle_shim')
    mod.Unpickler = _Unpickler
    mod.load = _d7_pickle.load
    mod.loads = _d7_pickle.loads
    return mod


{mount_helper_src}


def _v18_failfast_preflight(input_root='/kaggle/input', force_no_rdkit=False):
    t0 = _v18_time.time()
    ir = _v18_Path(str(input_root))
    assert ir.is_dir(), f'FATAL PREFLIGHT: missing {{ir}}'

    test_hits = sorted(
        [p for p in ir.rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    assert test_hits, 'FATAL PREFLIGHT: competition test.parquet missing!'

    # Base DreaMS checkpoints + Lever A 725k DreaMS Block-Cosine Pool assets
    ckpt_hits = sorted(ir.rglob('embedding_model.ckpt'), key=lambda p: ('casmi26-dreams-pretrained' not in str(p).lower(), len(str(p))))
    v7_hits = sorted(ir.rglob('dreams_v7_e2e.pt'), key=lambda p: ('casmi26-dreams-v7-e2e' not in str(p).lower(), len(str(p))))
    ad_hits = sorted([p for p in ir.rglob('model.pt') if 'dreams__control' in str(p)], key=lambda p: len(str(p)))
    mv_hits = sorted(ir.rglob('mol_vectors.npy'), key=lambda p: len(str(p)))
    pt_hits = sorted(ir.rglob('pool_table.parquet'), key=lambda p: len(str(p)))
    pm_hits = sorted(ir.rglob('pool_masses.npy'), key=lambda p: len(str(p)))
    assert ckpt_hits and v7_hits, f'FATAL PREFLIGHT: DreaMS v7 ckpts missing ({{ckpt_hits}}, {{v7_hits}})!'
    assert ad_hits and mv_hits and pt_hits and pm_hits, (
        f'FATAL PREFLIGHT: Lever A DreaMS-725k assets missing (ad={{ad_hits}}, mv={{mv_hits}}, pt={{pt_hits}}, pm={{pm_hits}})!'
    )

    # Lever B UltraMS U-head (`develuse/casmi26-ultrams-head-20261206`, `uhead.pt`)
    uhead_hits = sorted(
        [p for p in ir.rglob('uhead*.pt') if 'ultrams' in str(p).lower() or p.name == 'uhead.pt'],
        key=lambda p: ('uhead.pt' != p.name, len(str(p))),
    )
    assert uhead_hits, 'FATAL PREFLIGHT: Lever B UltraMS uhead.pt missing!'

    # Lever C Targeted Class-3 De Novo (`aideesis/casmi26-dn-model-v1`, `dnv1_best.pt`)
    dn_hits = sorted(
        [p for p in ir.rglob('dnv1_best*.pt') if p.name == 'dnv1_best.pt' or 'dn-model' in str(p).lower()],
        key=lambda p: ('dnv1_best.pt' != p.name, len(str(p))),
    )
    assert dn_hits, 'FATAL PREFLIGHT: Lever C Class-3 De Novo dnv1_best.pt missing!'

    # Sync and validate offline_kit v18 tables (0-pop, zero NaNs)
    pkg_dst, _ = _v18_sync_overlay_kit(input_root=ir)
    w_cfg = _v18_json.loads((pkg_dst / 'tables' / 'v18_frontier_weights.json').read_text(encoding='utf-8'))
    assert w_cfg.get('zero_popularity_verified') is True
    n_f = len(w_cfg['feature_names'])
    for wk in ('weights_global', 'weights_regime_sparse', 'weights_regime_rich_pos', 'weights_regime_rich_neg'):
        wv = _v18_np.asarray(w_cfg[wk], dtype=_v18_np.float64)
        assert len(wv) == n_f and _v18_np.all(_v18_np.isfinite(wv)), f'Invalid {{wk}}'

    magma_hits = sorted(ir.rglob('fragmentation_py.py'))
    gnps_hits = sorted(ir.rglob('gnps_cc0_trainschema.parquet'))
    mb_hits = sorted([p for p in ir.rglob('spectra.parquet') if 'massbank-lib-own' in str(p).lower()])
    assert magma_hits and (gnps_hits or mb_hits), 'FATAL PREFLIGHT: MAGMa 1.3 or extlib-646k missing!'

    rdkit_ready = (not force_no_rdkit) and (_v18_ilu.find_spec('rdkit') is not None)
    if rdkit_ready:
        _, okm = _v18_mount_offline_kit(input_root=ir)
        from offline_kit.modules.ultrams_uhead import UltraMSUHeadScorer
        from offline_kit.modules.denovo_class3 import Class3DeNovoGenerator

        assert okm.init_magma_engine(search_roots=(str(ir), '/kaggle/input', '/tmp/casmi_tools')) is not None
        u_test = UltraMSUHeadScorer(uhead_hits[0], tims_w=3.0)
        dn_test = Class3DeNovoGenerator(dn_hits[0], device='cpu')
        print(
            f'[v18 PREFLIGHT DETAIL] UltraMS mode={{u_test.mode}} (spec={{u_test.spec_dim}}, mol={{u_test.mol_dim}}) | '
            f'DeNovo mode={{dn_test.mode}}',
            flush=True,
        )

    dev = 'cuda' if _v18_th.cuda.is_available() else 'cpu'
    _v18_gc.collect()
    print(
        f'[TITAN v18 PREFLIGHT PASS in {{_v18_time.time()-t0:.1f}}s] dev={{dev}} | rdkit={{rdkit_ready}} | '
        f'LeverA=DreaMS725k | LeverB=UltraMS({{uhead_hits[0].name}}) | LeverC=DeNovo({{dn_hits[0].name}}) | '
        f'v18_weights({{n_f}}f,0-pop) READY!',
        flush=True,
    )


_v18_failfast_preflight()
'''


def _build_lever_a_cell(mount_helper_src: str, bkp_b64: str) -> str:
    return f'''# TITAN v18 LEVER A: GUARDED DREAMS 725K BLOCK-COSINE POOL UNION (`lib_max < 0.90` ONLY)
{mount_helper_src}

DREAMS_UNION_K = 8.0
DREAMS_UNION_KC = 5.0
DREAMS_UNION_W = 0.6
DREAMS_UNION_TOPN = 25
DREAMS_UNION_PPM = 10.0
DREAMS_UNION_LIB_LOCK = 0.90

_V17_DREAMS_BKP_B64 = {bkp_b64!r}


def _v18_rrf_union_dedup(cands, chain_cos, extra_smis, okm, top_n=25):
    """Merge chain shortlist and DreaMS-Union pool via RRF (`K=8, KC=5, W=0.6`), tautomer-deduped before Top-25."""
    import numpy as _du_np

    n = len(cands)
    if n == 0:
        return [], {{}}
    cos_arr = _du_np.asarray([float(x) if _du_np.isfinite(x) else -1.0 for x in chain_cos], dtype=_du_np.float64)
    order = _du_np.argsort(-cos_arr, kind='mergesort')
    cosrank = _du_np.empty(n, dtype=_du_np.float64)
    cosrank[order] = _du_np.arange(1, n + 1, dtype=_du_np.float64)
    base_rrf = 1.0 / (DREAMS_UNION_K + _du_np.arange(1, n + 1, dtype=_du_np.float64)) + DREAMS_UNION_W / (
        DREAMS_UNION_KC + cosrank
    )

    score_at = {{}}
    cos_at = {{}}
    for smi, s, c_v in zip(cands, base_rrf, cos_arr):
        if smi not in score_at or s > score_at[smi]:
            score_at[smi] = float(s)
        tkey = okm.tautomer_metric_key(smi)
        if tkey and (tkey not in cos_at or float(c_v) > cos_at[tkey]):
            cos_at[tkey] = float(c_v)

    for p, smi in enumerate(extra_smis, 1):
        if smi not in score_at:
            score_at[smi] = float(DREAMS_UNION_W / (DREAMS_UNION_KC + p))

    ranked_raw = [k for k, _ in sorted(score_at.items(), key=lambda kv: -kv[1])]
    deduped = okm.validate_and_dedup_top25(ranked_raw, top_n=top_n, lock_rank1=False)
    return deduped, cos_at


def _apply_v18_lever_a_dreams_union():
    import base64, gc, importlib.util, json, os, shutil, time
    from argparse import Namespace
    from pathlib import Path
    import numpy as _du_np
    import pandas as pd
    import torch

    t0 = time.time()
    torch.set_grad_enabled(False)
    _, okm = _v18_mount_offline_kit()
    root = Path(str(globals().get('ROOT', '/kaggle/working')))
    sub_p = root / 'submission.csv'
    assert sub_p.is_file(), 'FATAL: missing submission.csv before Lever A!'
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    meta_p = root / 'base_regime_meta.json'
    lib_meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {{}}

    in_root = Path('/kaggle/input')
    def _find(name, need_dir=None):
        hits = sorted([p for p in in_root.rglob(name)], key=lambda p: len(str(p)))
        if need_dir:
            hits = [p for p in hits if need_dir in str(p)]
        return hits[0] if hits else None

    ck = _find('embedding_model.ckpt', need_dir='align-weights') or _find('embedding_model.ckpt')
    ad = _find('model.pt', need_dir='dreams__control')
    mv_p = _find('mol_vectors.npy')
    pool_p = _find('pool_table.parquet')
    pmass_p = _find('pool_masses.npy')
    test_hits = sorted(
        [p for p in in_root.rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    assert all(x is not None for x in (ck, ad, mv_p, pool_p, pmass_p)) and test_hits, 'FATAL: missing Lever A DreaMS-Union assets!'

    bkp_p = root / '_v18_dreams_backbone.py'
    bkp_p.write_text(base64.b64decode(_V17_DREAMS_BKP_B64).decode('utf-8'))
    spec = importlib.util.spec_from_file_location('_v18_dreams_bb', str(bkp_p))
    bbmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bbmod)

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    da = json.loads(base64.b64decode(
        'eyJkX21vZGVsIjogMTAyNCwgIm5fbGF5ZXJzIjogNywgIm5faGVhZHMiOiAxNiwgImRfcGVhayI6IDQ0LCAiZF9mb3VyaWVyIjogOTgwLCAiZF9tel90b2tlbiI6IDAsICJmZl9mb3VyaWVyX2QiOiA1MTIsICJmZl9mb3VyaWVyX2RlcHRoIjogNSwgImZmX3BlYWtfZGVwdGgiOiAxLCAiZmZfb3V0X2RlcHRoIjogMSwgImRyb3BvdXQiOiAwLjEsICJmZl9kcm9wb3V0IjogMC4xLCAiYXR0X2Ryb3BvdXQiOiAwLjEsICJyZXNpZHVhbF9kcm9wb3V0IjogMC4xLCAiYXR0bl9tZWNoIjogImRvdC1wcm9kdWN0IiwgInNjbm9ybSI6IGZhbHNlLCAicHJlX25vcm0iOiB0cnVlLCAibm9fdHJhbnNmb3JtZXJfYmlhcyI6IHRydWUsICJub19mZnNfYmlhcyI6IGZhbHNlLCAidmFuaWxsYV90cmFuc2Zvcm1lciI6IGZhbHNlLCAiY2hhcmdlX2ZlYXR1cmUiOiBmYWxzZSwgImdyYXBob3JtZXJfbXpfZGlmZnMiOiBmYWxzZSwgImdyYXBob3JtZXJfcGFyYW1ldHJpemVkIjogZmFsc2UsICJkX2dyYXBob3JtZXJfcGFyYW1zIjogMCwgImZvdXJpZXJfc3RyYXRlZ3kiOiAibGluX2Zsb2F0X2ludCIsICJmb3VyaWVyX251bV9mcmVxcyI6IDUxMiwgImZvdXJpZXJfbWluX2ZyZXEiOiBmYWxzZSwgImZvdXJpZXJfdHJhaW5hYmxlIjogdHJ1ZSwgInRyYWluX29iamVjdGl2ZSI6ICJtYXNrX2Jpbl9ob3QiLCAicmV0X29yZGVyX2xvc3NfdyI6IDAuMSwgImhvdF9tel9iaW5fc2l6ZSI6IDAuMDV9'
    ).decode())
    da['dformat'] = bbmod.DataFormatA()
    bb = bbmod.DreaMS(Namespace(**da), include_ssl_heads=True)
    pm = bbmod._make_dreams_pickle_module()
    sd = torch.load(str(ck), map_location='cpu', weights_only=False, pickle_module=pm)['state_dict']
    bb.load_state_dict({{k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.')}}, strict=True)
    bb.eval().to(dev)
    Hw = sd['head.weight'].to(dev)
    Hb = sd['head.bias'].to(dev)

    ast_d = {{
        k.split('adapter.', 1)[1]: v
        for k, v in torch.load(str(ad), map_location='cpu', weights_only=False)['state'].items()
        if k.startswith('adapter.')
    }}

    class _Net(torch.nn.Module):
        def __init__(self, seq):
            super().__init__()
            self.net = seq
        def forward(self, x):
            return self.net(x)

    def _mlp(din, dh, dout):
        return _Net(torch.nn.Sequential(
            torch.nn.Linear(din, dh), torch.nn.LayerNorm(dh), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(dh, dout)
        ))

    class _Adapter(torch.nn.Module):
        def __init__(self, d_in=1024, d_out=768, dm=16):
            super().__init__()
            self.norm = torch.nn.LayerNorm(d_in)
            self.pre = _mlp(d_in, 512, d_out)
            self.ce = _Net(torch.nn.Sequential(torch.nn.Linear(3, dm), torch.nn.GELU(), torch.nn.Linear(dm, dm)))
            self.adduct = torch.nn.Embedding(19, dm)
            self.post = _mlp(d_out + 2 * dm, 512, d_out)

        def forward(self, x, ce, ad_i):
            h = self.pre(self.norm(x))
            unk = torch.isnan(ce)
            c = torch.where(unk, torch.zeros_like(ce), ce.clamp_min(0))
            e = self.ce(torch.stack([c / 100.0, torch.log1p(c) / 5.0, unk.float()], dim=-1))
            return self.post(torch.cat([h, e, self.adduct(ad_i)], dim=-1))

    adnet = _Adapter()
    adnet.load_state_dict(ast_d, strict=True)
    adnet.eval().to(dev)

    def _enc(mzs, its, prec, n_peaks=60, prec_intens=1.1):
        try:
            a = _du_np.asarray(mzs, dtype=_du_np.float64)
            b = _du_np.asarray(its, dtype=_du_np.float64)
        except Exception:
            return None
        if a.size < 1 or not _du_np.isfinite(prec) or prec <= 0 or b.size != a.size:
            return None
        m = _du_np.isfinite(a) & _du_np.isfinite(b) & (a > 0) & (b > 0)
        a, b = a[m], b[m]
        if a.size < 1:
            return None
        if a.size > n_peaks:
            keep = _du_np.argsort(-b)[:n_peaks]
            a, b = a[keep], b[keep]
        o = _du_np.argsort(a)
        a, b = a[o], b[o]
        b = b / max(b.max(), 1e-12) * prec_intens
        out = _du_np.zeros((n_peaks + 1, 2), _du_np.float32)
        out[0] = [prec, prec_intens]
        out[1:1 + a.size, 0] = a
        out[1:1 + a.size, 1] = b
        return out

    ADDS = ['[M+H]+','[M-H]-','[M+CH2O2-H]-','[M+Na]+','[M+NH4]+','[2M+Na]+','[2M+H]+','[M+Cl]-',
            '[M-H2O+H]+','[2M-H]-','[M+C2H4O2-H]-','[M+K]+','[M-H2O-H]-','[M]+','[M+H-2H2O]+',
            '[2M+NH4]+','[M+2H]2+','[M-2H]2-']
    te = pd.read_parquet(str(test_hits[0]))
    te['molecule_id'] = te['molecule_id'].astype(str)
    rows = [_enc(te.iloc[i]['ms2_mzs'], te.iloc[i]['ms2_normalized_intensities'], float(te.iloc[i]['precursor_mz'])) for i in range(len(te))]
    ok_idx = [i for i, x in enumerate(rows) if x is not None]
    X_t = torch.from_numpy(_du_np.stack([rows[i] for i in ok_idx])).to(dev)
    E_list = []
    for i in range(0, len(X_t), 256):
        h = bb(X_t[i:i + 256])
        E_list.append((h[:, 0, :] @ Hw.T + Hb).float().cpu())
    emb = torch.cat(E_list).numpy()

    def _ce0(x):
        try:
            a = _du_np.atleast_1d(_du_np.asarray(x, dtype=float))
            return float(a[0]) if a.size else _du_np.nan
        except Exception:
            return _du_np.nan

    ce_arr = pd.to_numeric(te['collision_energy_ev'].map(_ce0), errors='coerce').astype('float64').values
    ce_t = torch.tensor(ce_arr[ok_idx], dtype=torch.float32).to(dev)
    ad_t = torch.tensor([ADDS.index(a) if a in ADDS else 18 for a in te['adduct'].astype(str).values[ok_idx]], dtype=torch.long).to(dev)
    Z = adnet(torch.from_numpy(emb).to(dev), ce_t, ad_t).float().cpu().numpy()
    del bb, adnet, Hw, Hb, X_t, ce_t, ad_t
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    NB, BW = 6, 128
    def _bnorm(arr):
        v = _du_np.asarray(arr, dtype=_du_np.float32).reshape(-1, NB, BW)
        nm_v = _du_np.sqrt((v ** 2).sum(2, keepdims=True)).clip(1e-8)
        return (v / nm_v).reshape(-1, 768)

    zn = _bnorm(Z)
    mol_ids = te['molecule_id'].values[ok_idx]
    qidx, neutm = {{}}, {{}}
    for j, m_id in enumerate(mol_ids):
        qidx.setdefault(m_id, []).append(j)
        nm_v = okm.neutral_mass_from_adduct(float(te.iloc[ok_idx[j]]['precursor_mz']), str(te.iloc[ok_idx[j]]['adduct']))
        neutm.setdefault(m_id, []).append(float(nm_v) if nm_v is not None and _du_np.isfinite(nm_v) else _du_np.nan)

    pool_df = pd.read_parquet(str(pool_p))
    mv = _du_np.load(str(mv_p), mmap_mode='r')
    pmass = _du_np.load(str(pmass_p))
    smis = pool_df['smiles'].astype(str).values
    assert len(pool_df) == mv.shape[0] == len(pmass), 'DreaMS 725k pool arity mismatch!'
    lookup = {{}}
    for r_i, s in enumerate(smis):
        if s not in lookup:
            lookup[s] = r_i
    ord_m = _du_np.argsort(pmass)
    ms_m = pmass[ord_m]

    def _win(mol):
        best = {{}}
        for nm_v in neutm.get(mol, []):
            if not _du_np.isfinite(nm_v):
                continue
            a = _du_np.searchsorted(ms_m, nm_v * (1.0 - DREAMS_UNION_PPM * 1e-6))
            b = _du_np.searchsorted(ms_m, nm_v * (1.0 + DREAMS_UNION_PPM * 1e-6))
            if b <= a:
                continue
            for r in ord_m[a:b][:4000]:
                best[int(r)] = 1
        return list(best)

    n_locked = n_scored = n_changed = n_new_entered = 0
    dreams_sidecar = {{}}
    new_sub = sub.copy()
    for i in range(len(new_sub)):
        mol = str(new_sub.iloc[i]['molecule_id'])
        if float(lib_meta.get(mol, 0.0)) >= DREAMS_UNION_LIB_LOCK:
            n_locked += 1
            continue
        cands = [c.strip() for c in str(new_sub.iloc[i]['smiles']).split(';') if c.strip()]
        js = qidx.get(mol) or []
        if not cands or not js:
            continue
        rows_c = [lookup.get(s) for s in cands]
        valid = [k for k, r in enumerate(rows_c) if r is not None]
        win = _win(mol)
        if not valid and not win:
            continue
        pool_rows = list(dict.fromkeys([rows_c[k] for k in valid] + win))
        cosmap = {{}}
        for j in js:
            c = _bnorm(_du_np.asarray(mv[pool_rows], dtype=_du_np.float32)) @ zn[j] / NB
            for r, s in zip(pool_rows, c):
                if s > cosmap.get(int(r), -9.0):
                    cosmap[int(r)] = float(s)
        chain_cos = [cosmap.get(int(rows_c[k]), -1.0) if rows_c[k] is not None else -1.0 for k in range(len(cands))]
        extra_r = sorted(win, key=lambda r: -cosmap.get(int(r), -9.0))[:DREAMS_UNION_TOPN]
        extra_smis = [str(smis[r]) for r in extra_r]
        out, cos_at = _v18_rrf_union_dedup(cands, chain_cos, extra_smis, okm, top_n=DREAMS_UNION_TOPN)
        for smi_e, r_e in zip(extra_smis, extra_r):
            tk_e = okm.tautomer_metric_key(smi_e)
            if tk_e:
                cos_at[tk_e] = max(cos_at.get(tk_e, -1.0), float(cosmap.get(int(r_e), -1.0)))
        if cos_at:
            dreams_sidecar[mol] = cos_at
        n_scored += 1
        if out != cands:
            n_changed += 1
            if set(out) - set(cands):
                n_new_entered += 1
        new_sub.at[i, 'smiles'] = ';'.join(out)

    (root / 'v18_dreams_scores.json').write_text(json.dumps(dreams_sidecar))
    tmp_p = root / 'submission.v18_dunion.tmp.csv'
    new_sub.to_csv(tmp_p, index=False)
    assert len(new_sub) == len(sub) and new_sub['smiles'].notna().all()
    shutil.copyfile(sub_p, root / 'submission_pre_v18_dreams_union.csv')
    os.replace(tmp_p, sub_p)
    print(
        f'[titan-v18 Lever A DreaMS-725k] Done in {{time.time()-t0:.1f}}s | '
        f'regime1_locked={{n_locked}} | scored={{n_scored}} | changed={{n_changed}} | '
        f'new_pool_entered={{n_new_entered}} | sidecar_mols={{len(dreams_sidecar)}}',
        flush=True,
    )


_apply_v18_lever_a_dreams_union()
'''


def _build_lever_b_cell(mount_helper_src: str) -> str:
    return f'''# TITAN v18 LEVER B: ULTRAMS U-HEAD (CPU FP32, tims_w=3.0) + FRONTIER WEIGHTS + SUPPORT-GATED UNLOCK
{mount_helper_src}


def _v18_zscore(arr):
    import numpy as _znp

    v = _znp.asarray(arr, dtype=_znp.float64)
    v = _znp.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    if len(v) <= 1:
        return _znp.zeros_like(v)
    s = float(_znp.std(v))
    if s <= 1e-8 or not _znp.isfinite(s):
        return _znp.zeros_like(v)
    return _znp.clip((v - float(_znp.mean(v))) / s, -4.0, 4.0)


def _apply_v18_lever_b_ultrams_and_frontier_fusion(input_root='/kaggle/input', root_dir=None):
    import json, os, shutil, time
    from pathlib import Path
    import numpy as _bnp
    import pandas as pd
    from rdkit import Chem

    t0 = time.time()
    root = Path(str(root_dir if root_dir is not None else globals().get('ROOT', '/kaggle/working')))
    in_root = Path(str(input_root))
    ok, okm = _v18_mount_offline_kit(input_root=str(in_root), work_dir=str(root))
    from offline_kit.modules.ultrams_uhead import (
        UltraMSUHeadScorer,
        load_v18_frontier_weights,
        score_v18_frontier_features,
    )

    sub_p = root / 'submission.csv'
    assert sub_p.is_file(), 'FATAL: missing submission.csv before Lever B!'
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    v18_cfg = load_v18_frontier_weights(Path(ok.__file__).resolve().parent / 'tables' / 'v18_frontier_weights.json')

    meta_p = root / 'base_regime_meta.json'
    lib_meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {{}}
    dreams_meta = json.loads((root / 'v18_dreams_scores.json').read_text()) if (root / 'v18_dreams_scores.json').is_file() else {{}}
    ana_meta = json.loads((root / 'extlib_1m_analogues.json').read_text()) if (root / 'extlib_1m_analogues.json').is_file() else {{}}
    mn_meta = json.loads((root / 'test_molnet_edges.json').read_text()) if (root / 'test_molnet_edges.json').is_file() else {{}}

    uhead_hits = sorted(
        [p for p in in_root.rglob('uhead*.pt') if 'ultrams' in str(p).lower() or p.name == 'uhead.pt'],
        key=lambda p: ('uhead.pt' != p.name, len(str(p))),
    )
    assert uhead_hits, 'FATAL: missing develuse/casmi26-ultrams-head-20261206 uhead.pt!'
    u_scorer = UltraMSUHeadScorer(uhead_hits[0], tims_w=float(v18_cfg['tims_config']['tims_w']))

    test_hits = sorted(
        [p for p in in_root.rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    assert test_hits, 'FATAL: missing competition test.parquet!'
    te = pd.read_parquet(str(test_hits[0]))
    te['molecule_id'] = te['molecule_id'].astype(str)

    # Group spectra per molecule_id using multi-CE spectral merging!
    q_grouped = {{}}
    for row in te.itertuples(index=False):
        mid = str(getattr(row, 'molecule_id'))
        pmz = float(getattr(row, 'precursor_mz'))
        add = str(getattr(row, 'adduct'))
        mzs = _bnp.asarray(getattr(row, 'ms2_mzs'), dtype=_bnp.float64)
        its = _bnp.asarray(getattr(row, 'ms2_normalized_intensities'), dtype=_bnp.float64)
        inst = str(getattr(row, 'instrument_type', 'timsTOF')) if hasattr(row, 'instrument_type') else 'timsTOF'
        rec = q_grouped.setdefault(mid, {{'pmz': pmz, 'add': add, 'specs': [], 'is_tims': ('tims' in inst.lower() or 'bruker' in inst.lower())}})
        if len(mzs) > 0 and len(its) > 0:
            rec['specs'].append((mzs, its))

    top_preds_by_mid = {{
        str(mid): [s.strip() for s in str(smis).split(';') if s.strip()][:3]
        for mid, smis in zip(sub['molecule_id'], sub['smiles'])
    }}

    magma_eng = None
    magma_cache = {{}}
    try:
        magma_eng = okm.init_magma_engine(search_roots=(str(in_root), '/kaggle/input', '/tmp/casmi_tools'))
    except Exception:
        magma_eng = None

    subform_gate = {{}}
    n_locked = n_scored = n_changed = n_r1_unlocked = 0
    new_sub = sub.copy()

    for i in range(len(new_sub)):
        mol = str(new_sub.iloc[i]['molecule_id'])
        raw_cands = [c.strip() for c in str(new_sub.iloc[i]['smiles']).split(';') if c.strip()]
        cands = okm.validate_and_dedup_top25(raw_cands, top_n=25, lock_rank1=True)
        if not cands:
            continue

        rec = q_grouped.get(mol)
        if rec is None or not rec['specs']:
            subform_gate[mol] = 0.0
            new_sub.at[i, 'smiles'] = ';'.join(cands)
            continue

        pmz = float(rec['pmz'])
        adduct_str = str(rec['add']).strip()
        ion_mode_int = -1 if (adduct_str.endswith('-') or '-' in adduct_str[-2:]) else 1
        ion_mode_str = 'neg' if ion_mode_int < 0 else 'pos'
        merged_mz, merged_it = okm.merge_multi_ce_spectra(rec['specs'], precursor_mz=pmz, max_peaks=48)
        lib_max = float(lib_meta.get(mol, 0.0))

        # Rank-1 subformula feasibility check MUST run for both gate recording and Lever C!
        sf_list = [
            okm.score_subformula_feasibility(s, precursor_mz=pmz, ms2_mzs=merged_mz, ms2_intens=merged_it, ion_mode=ion_mode_int, tol_ppm=12.0)
            for s in cands
        ]
        r1_unexp = float(sf_list[0]['unexplained_major']) if sf_list else 0.0
        subform_gate[mol] = r1_unexp

        if lib_max >= float(v18_cfg['lever_b_ultrams_uhead']['lib_max_lock']):
            n_locked += 1
            new_sub.at[i, 'smiles'] = ';'.join(cands)
            continue

        n = len(cands)
        # 1. UltraMS U-head orthogonal CPU fp32 score
        u_raw, u_z = u_scorer.score_candidates(
            cands, precursor_mz=pmz, ms2_mzs=merged_mz, ms2_intens=merged_it, ion_mode=ion_mode_int, is_timstof=bool(rec['is_tims'])
        )

        # 2. Subformula feasibility + Intrinsic chemistry + Neutral loss specificity
        sub_scores = _bnp.asarray([x['subform_score'] for x in sf_list], dtype=_bnp.float64)
        neg_unexp = _bnp.asarray([-x['unexplained_major'] for x in sf_list], dtype=_bnp.float64)
        ertl_np = _bnp.zeros(n, dtype=_bnp.float64)
        neg_sa = _bnp.zeros(n, dtype=_bnp.float64)
        esi_pol = _bnp.zeros(n, dtype=_bnp.float64)
        nl_comb = _bnp.zeros(n, dtype=_bnp.float64)
        for k, smi in enumerate(cands):
            np_v, sa_v = okm.ertl_np_and_sa(smi)
            ertl_np[k] = float(np_v)
            neg_sa[k] = -float(sa_v)
            esi_pol[k] = float(okm.ionizable_polarity_score(smi, ion_mode_str))
            try:
                nl_comb[k] = float(okm.score_neutral_loss_specificity(smi, pmz, merged_mz, merged_it).get('nl_combined', 0.0))
            except Exception:
                pass

        # 3. Lever A DreaMS-725k alignment lookup
        d_map = dreams_meta.get(mol, {{}})
        d_raw = _bnp.asarray([float(d_map.get(okm.tautomer_metric_key(s) or '', -1.0)) for s in cands], dtype=_bnp.float64)
        dreams_z = _v18_zscore(d_raw) if float(_bnp.max(d_raw)) > -0.5 else _bnp.zeros(n, dtype=_bnp.float64)

        # 4. ExtLib analogues, biochem derivatives, & Test MolNet propagation
        a_items = ana_meta.get(mol, [])
        ana_vec = okm.score_candidates_by_analogues(cands, a_items) if a_items else _bnp.zeros(n, dtype=_bnp.float64)
        bio_mcs = _bnp.zeros(n, dtype=_bnp.float64)
        bio_hit = _bnp.zeros(n, dtype=_bnp.float64)
        if a_items:
            try:
                q_nm = okm.neutral_mass_from_adduct(pmz, adduct_str)
                bio_out = okm.score_candidates_by_biochem_derivatives(cands, a_items, query_neutral_mass=q_nm)
                bio_mcs = _bnp.asarray(bio_out.get('biochem_mcs_score', bio_mcs), dtype=_bnp.float64)
                bio_hit = _bnp.asarray(bio_out.get('biochem_hit', bio_hit), dtype=_bnp.float64)
            except Exception:
                pass

        mn_vec = _bnp.zeros(n, dtype=_bnp.float64)
        if mol in mn_meta and top_preds_by_mid:
            try:
                mn_vec = _bnp.asarray(okm.propagate_network_consensus(mol, cands, mn_meta, top_preds_by_mid), dtype=_bnp.float64)
            except Exception:
                mn_vec = _bnp.zeros(n, dtype=_bnp.float64)

        # 5. Multi-CE spectral entropy consistency
        ent_sim = _bnp.zeros(n, dtype=_bnp.float64)
        if len(rec['specs']) >= 2 and len(merged_mz) > 0:
            r0_m, r0_i = rec['specs'][0]
            base_ent = float(okm.spectral_entropy_similarity(merged_mz, merged_it, r0_m, r0_i))
            ent_sim = _bnp.clip(base_ent * (0.5 + 0.5 * sub_scores), 0.0, 1.0)

        # 6. MAGMa fragment score (budgeted per query, correct MolBlock signature)
        mg_raw = _bnp.zeros(n, dtype=_bnp.float64)
        mg_top5_miss = _bnp.zeros(n, dtype=_bnp.float64)
        if magma_eng is not None and len(merged_mz) >= 2:
            for k, smi in enumerate(cands[:15]):
                try:
                    m_rd = Chem.MolFromSmiles(smi)
                    if m_rd is None:
                        continue
                    res_m = okm.score_mol_magma_asymmetric(
                        magma_eng,
                        Chem.MolToMolBlock(m_rd),
                        ion_mode_int,
                        merged_mz,
                        merged_it,
                        pmz,
                        frag_cache=magma_cache,
                        cache_key=okm.tautomer_metric_key(m_rd) or smi,
                    )
                    if isinstance(res_m, dict):
                        mg_raw[k] = float(res_m.get('asymmetric_score', 0.0))
                        mg_top5_miss[k] = float(res_m.get('top5_unexplained_frac', 0.0))
                except Exception:
                    pass

        # 7. Tanimoto consensus intra-query (unpack tuple return cleanly)
        base_inv = 1.0 / (_bnp.arange(1, n + 1, dtype=_bnp.float64) + 2.0)
        try:
            _, tan_raw = okm.tanimoto_consensus_rerank(cands, base_inv, lock_rank1=False)
            tan_z = _v18_zscore(tan_raw)
        except Exception:
            tan_z = _bnp.zeros(n, dtype=_bnp.float64)

        # 8. Leave-One-Expert-Out rank stability across independent experts
        expert_cols = [base_inv, u_z, sub_scores, dreams_z]
        if float(_bnp.max(ana_vec)) > 0.0:
            expert_cols.append(_v18_zscore(ana_vec))
        if float(_bnp.max(_bnp.abs(mg_raw))) > 0.0:
            expert_cols.append(_v18_zscore(mg_raw))
        stab = okm.compute_rank_stability_features(_bnp.column_stack(expert_cols))

        regime = 'sparse' if len(merged_mz) < 6 else ('rich_neg' if ion_mode_int < 0 else 'rich_pos')
        feat_dict = {{
            'mg_new_z': _v18_zscore(mg_raw),
            'mg_new_prob': _bnp.clip(mg_raw, 0.0, 1.0),
            'mg_new_m1': _v18_zscore(mg_raw) * 0.5,
            'mg_new_rpct': _bnp.zeros(n, dtype=_bnp.float64),
            'neg_top5_miss': -_bnp.nan_to_num(mg_top5_miss, nan=0.0),
            'ana_z': _v18_zscore(ana_vec),
            'ana_prob': _bnp.clip(ana_vec, 0.0, 1.0),
            'ana_m1': _v18_zscore(ana_vec) * 0.5,
            'ana_raw': _bnp.nan_to_num(ana_vec, nan=0.0),
            'nl_z': _v18_zscore(nl_comb),
            'ertl_np_z': _v18_zscore(ertl_np),
            'neg_sa_z': _v18_zscore(neg_sa),
            'esi_pol_z': _v18_zscore(esi_pol),
            'tan_cons_z': tan_z,
            'mn_z': _v18_zscore(mn_vec),
            'mn_raw': _bnp.nan_to_num(mn_vec, nan=0.0),
            'bio_mcs_z': _v18_zscore(bio_mcs),
            'bio_mcs_raw': _bnp.nan_to_num(bio_mcs, nan=0.0),
            'bio_hit': _bnp.nan_to_num(bio_hit, nan=0.0),
            'ultrams_uhead_z': u_z,
            'ultrams_uhead_raw': u_raw,
            'dreams_union_z': dreams_z,
            'subform_score': _bnp.nan_to_num(sub_scores, nan=0.0),
            'neg_unexp_major': _bnp.nan_to_num(neg_unexp, nan=0.0),
            'spec_entropy_sim': _bnp.nan_to_num(ent_sim, nan=0.0),
            'stab_mrr': stab['stab_mrr'],
            'stab_top3_votes': stab['stab_top3_votes'],
        }}
        combined_deltas = score_v18_frontier_features(feat_dict, regime=regime, weights_cfg=v18_cfg)
        assert _bnp.all(_bnp.isfinite(combined_deltas)), f'Non-finite Lever B delta for {{mol}}'

        base_margin = float(base_inv[0] - base_inv[1]) if n >= 2 else 1.0
        reranked = okm.support_gated_rerank(
            cands,
            combined_deltas,
            lib_max=lib_max,
            base_margin=base_margin,
            r1_unexplained_major=r1_unexp,
            top3_votes=stab['stab_top3_votes'],
            max_shift=int(v18_cfg['lever_b_ultrams_uhead']['max_shift']),
        )
        reranked = okm.validate_and_dedup_top25(reranked, top_n=25, lock_rank1=False)
        n_scored += 1
        if reranked != cands:
            n_changed += 1
            if okm.tautomer_metric_key(reranked[0]) != okm.tautomer_metric_key(cands[0]):
                n_r1_unlocked += 1
        new_sub.at[i, 'smiles'] = ';'.join(reranked)

    (root / 'v18_subform_gate.json').write_text(json.dumps(subform_gate))
    tmp_p = root / 'submission.v18_ultrams.tmp.csv'
    new_sub.to_csv(tmp_p, index=False)
    assert len(new_sub) == len(sub) and new_sub['smiles'].notna().all()
    shutil.copyfile(sub_p, root / 'submission_pre_v18_ultrams.csv')
    os.replace(tmp_p, sub_p)
    print(
        f'[titan-v18 Lever B UltraMS+Stability] Done in {{time.time()-t0:.1f}}s | '
        f'uhead_mode={{u_scorer.mode}} | locked={{n_locked}} | scored={{n_scored}} | '
        f'changed={{n_changed}} | r1_unlocked={{n_r1_unlocked}}',
        flush=True,
    )


_apply_v18_lever_b_ultrams_and_frontier_fusion()
'''


def _build_lever_c_cell(mount_helper_src: str) -> str:
    return f'''# TITAN v18 LEVER C: TARGETED CLASS-3 DE NOVO (`lib_max < 0.70` AND `unexplained_major > 0.50`) + FINAL INTEGRITY GATE
{mount_helper_src}


def _apply_v18_lever_c_denovo_and_finalize(input_root='/kaggle/input', root_dir=None):
    import json, os, shutil, time
    from pathlib import Path
    import numpy as _cnp
    import pandas as pd
    from rdkit import Chem

    t0 = time.time()
    root = Path(str(root_dir if root_dir is not None else globals().get('ROOT', '/kaggle/working')))
    in_root = Path(str(input_root))
    ok, okm = _v18_mount_offline_kit(input_root=str(in_root), work_dir=str(root))
    from offline_kit.modules.denovo_class3 import Class3DeNovoGenerator, inject_denovo_rank3_tail, should_trigger_denovo
    from offline_kit.modules.ultrams_uhead import load_v18_frontier_weights

    sub_p = root / 'submission.csv'
    assert sub_p.is_file(), 'FATAL: missing submission.csv before Lever C!'
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    v18_cfg = load_v18_frontier_weights(Path(ok.__file__).resolve().parent / 'tables' / 'v18_frontier_weights.json')
    lc_cfg = v18_cfg['lever_c_denovo_class3']

    meta_p = root / 'base_regime_meta.json'
    lib_meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {{}}
    gate_meta = json.loads((root / 'v18_subform_gate.json').read_text()) if (root / 'v18_subform_gate.json').is_file() else {{}}

    dn_hits = sorted(
        [p for p in in_root.rglob('dnv1_best*.pt') if p.name == 'dnv1_best.pt' or 'dn-model' in str(p).lower()],
        key=lambda p: ('dnv1_best.pt' != p.name, len(str(p))),
    )
    assert dn_hits, 'FATAL: missing aideesis/casmi26-dn-model-v1 dnv1_best.pt!'
    dev = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    dn_gen = Class3DeNovoGenerator(dn_hits[0], device=dev)

    test_hits = sorted(
        [p for p in in_root.rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    assert test_hits, 'FATAL: missing competition test.parquet!'
    te = pd.read_parquet(str(test_hits[0]))
    te['molecule_id'] = te['molecule_id'].astype(str)
    q_specs = {{}}
    for row in te.itertuples(index=False):
        mid = str(getattr(row, 'molecule_id'))
        rec = q_specs.setdefault(mid, {{'pmz': float(getattr(row, 'precursor_mz')), 'add': str(getattr(row, 'adduct')), 'specs': []}})
        mzs = _cnp.asarray(getattr(row, 'ms2_mzs'), dtype=_cnp.float64)
        its = _cnp.asarray(getattr(row, 'ms2_normalized_intensities'), dtype=_cnp.float64)
        if len(mzs) > 0 and len(its) > 0:
            rec['specs'].append((mzs, its))

    pre_decoded = {{}}
    for cand_json in dn_hits[0].parent.glob('*.json'):
        try:
            obj = json.loads(cand_json.read_text())
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, list):
                        pre_decoded[str(k)] = [str(x) for x in v]
        except Exception:
            pass

    n_triggered = n_injected = 0
    final_rows = []
    for i in range(len(sub)):
        mol = str(sub.iloc[i]['molecule_id'])
        cands = okm.validate_and_dedup_top25(
            [c.strip() for c in str(sub.iloc[i]['smiles']).split(';') if c.strip()],
            top_n=25,
            lock_rank1=True,
        )
        lib_max = float(lib_meta.get(mol, 0.0))
        r1_unexp = float(gate_meta.get(mol, 0.0))
        rec = q_specs.get(mol)
        if rec is not None and rec['specs'] and should_trigger_denovo(
            lib_max, r1_unexp, lib_thresh=float(lc_cfg['lib_max_gate']), unexp_thresh=float(lc_cfg['r1_unexplained_major_gate'])
        ):
            n_triggered += 1
            add_s = rec['add'].strip()
            ion_int = -1 if (add_s.endswith('-') or '-' in add_s[-2:]) else 1
            m_mz, m_it = okm.merge_multi_ce_spectra(rec['specs'], precursor_mz=rec['pmz'], max_peaks=48)
            feasible = dn_gen.generate_candidates(
                precursor_mz=rec['pmz'],
                adduct=rec['add'],
                ms2_mzs=m_mz,
                ms2_intens=m_it,
                ion_mode=ion_int,
                seed_smiles=pre_decoded.get(mol),
                ppm_tol=float(lc_cfg['mass_ppm_tol']),
            )
            gen_smiles = [x['smiles'] for x in feasible]
            merged = inject_denovo_rank3_tail(
                cands,
                gen_smiles,
                lib_max=lib_max,
                r1_unexplained_major=r1_unexp,
                top_n=25,
                min_insert_idx=int(lc_cfg['inject_min_rank_index']),
                max_inject=int(lc_cfg['max_inject']),
                lib_thresh=float(lc_cfg['lib_max_gate']),
                unexp_thresh=float(lc_cfg['r1_unexplained_major_gate']),
            )
            if set(merged) - set(cands):
                n_injected += 1
            cands = merged

        # Strict final per-row audit: <=25 unique tautomer_metric_key SMILES, 0 invalid
        cands = okm.validate_and_dedup_top25(cands, top_n=25, lock_rank1=True)
        assert 1 <= len(cands) <= 25, f'Invalid Top-25 length {{len(cands)}} for {{mol}}'
        tkeys = [okm.tautomer_metric_key(s) for s in cands]
        assert all(tkeys) and len(set(tkeys)) == len(tkeys), f'Duplicate tautomer keys in {{mol}}'
        assert all(Chem.MolFromSmiles(s) is not None for s in cands), f'Invalid RDKit SMILES in {{mol}}'
        final_rows.append(';'.join(cands))

    out_df = sub.copy()
    out_df['smiles'] = final_rows
    assert len(out_df) == len(sub) and out_df['molecule_id'].is_unique and out_df['smiles'].notna().all()

    tmp_csv = root / 'submission.v18_final.tmp.csv'
    out_df.to_csv(tmp_csv, index=False)
    shutil.copyfile(sub_p, root / 'submission_pre_v18_denovo.csv')
    os.replace(tmp_csv, sub_p)
    out_df.to_parquet(root / 'submission.parquet', index=False)
    print(
        f'[titan-v18 Lever C DeNovo + Final Audit] Done in {{time.time()-t0:.1f}}s | '
        f'dn_mode={{dn_gen.mode}} | triggered={{n_triggered}} | injected={{n_injected}} | rows={{len(out_df)}} (100% tautomer-dedup & Top-25 verified)',
        flush=True,
    )


_apply_v18_lever_c_denovo_and_finalize()
'''


def _run_offline_verification_gate(nb: dict[str, Any], meta: dict[str, Any]) -> None:
    """Strictly verify all v18 invariants, weights, modules, and Levers A/B/C with socket.connect blocked."""
    # 1. Verify kernel metadata invariants
    assert meta["enable_internet"] is False, "enable_internet MUST be False!"
    ds = set(meta["dataset_sources"])
    for req in REQUIRED_V18_DATASETS:
        assert req in ds, f"Missing required v18 dataset: {req}"
    assert not (ds & FORBIDDEN_DATASETS), f"Forbidden datasets present: {ds & FORBIDDEN_DATASETS}"

    # 2. Verify AST syntax of every code cell
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell.get("source", [])), filename=f"cell_{idx}")

    # 3. Block socket network calls for offline self-test
    orig_connect = socket.socket.connect
    orig_create = socket.create_connection

    def _blocked(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("OFFLINE_VIOLATION: network access forbidden during TITAN v18 verification!")

    socket.socket.connect = _blocked  # type: ignore[assignment]
    socket.create_connection = _blocked  # type: ignore[assignment]
    try:
        # Weights sanity (0-pop, 0 NaNs)
        cfg = load_v18_frontier_weights()
        assert cfg["preserve_base_slots"] == [2, 4, 6, 8, 10]
        assert cfg["preserve_base_top_k"] == 25

        # Synthetic offline test of Lever A (RRF union + tautomer dedup + lib_max>=0.90 lock)
        class _DummyOKM:
            tautomer_metric_key = staticmethod(tautomer_metric_key)
            validate_and_dedup_top25 = staticmethod(validate_and_dedup_top25)

        ns: dict[str, Any] = {}
        lever_a_src = "".join(nb["cells"][-3].get("source", []))
        exec(compile(lever_a_src.split("def _apply_v18_lever_a_dreams_union")[0], "lever_a_fn", "exec"), ns)
        dedup_res, cos_at = ns["_v18_rrf_union_dedup"](
            ["CC(=O)NC1=CC=C(O)C=C1", "CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"],
            [0.85, 0.40, 0.30],
            ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(=O)Nc1ccc(O)cc1"],  # tautomer dup of acetaminophen!
            _DummyOKM(),
            top_n=25,
        )
        tkeys_a = [tautomer_metric_key(s) for s in dedup_res]
        assert len(tkeys_a) == len(set(tkeys_a)) and len(dedup_res) <= 25
        assert "Cn1cnc2c1c(=O)n(C)c(=O)n2C" in dedup_res

        # Synthetic offline test of Lever B (UltraMS CPU fp32 checkpoint + tims_w=3.0 + stability + support_gated_rerank)
        import torch
        import torch.nn as nn

        class _MockUHead(nn.Module):
            def __init__(self):
                super().__init__()
                self.spec_proj = nn.Linear(128, 32)
                self.mol_proj = nn.Linear(128, 32)

        with tempfile.TemporaryDirectory() as td:
            u_path = Path(td) / "uhead.pt"
            mock_u = _MockUHead()
            torch.save({"state_dict": mock_u.state_dict(), "config": {"spec_dim": 128, "mol_dim": 128, "temperature": 2.0}}, u_path)
            u_scorer = UltraMSUHeadScorer(u_path, tims_w=3.0)
            assert u_scorer.is_ready and u_scorer.mode == "dual_tower_cpu_fp32"
            cands_b = ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1"]
            mzs = np.array([110.071, 138.066, 152.057, 195.088], dtype=np.float64)
            its = np.array([0.4, 0.9, 0.5, 1.0], dtype=np.float64)
            raw_u, z_u = u_scorer.score_candidates(cands_b, precursor_mz=195.088, ms2_mzs=mzs, ms2_intens=its, ion_mode=1, is_timstof=True)
            assert raw_u.shape == (4,) and z_u.shape == (4,)
            assert np.all(np.isfinite(raw_u)) and np.all(np.isfinite(z_u))

            # Subformula + Multi-CE Entropy + Stability + Frontier Weights
            m_m, m_i = merge_multi_ce_spectra([(mzs, its), (np.array([110.071, 138.066]), np.array([0.5, 1.0]))], 195.088)
            assert spectral_entropy(m_i) > 0.0
            ent = spectral_entropy_similarity(m_m, m_i, mzs, its)
            assert 0.0 <= ent <= 1.0 + 1e-9
            sf = [score_subformula_feasibility(s, 195.088, m_m, m_i, ion_mode=1, tol_ppm=12.0) for s in cands_b]
            stab = compute_rank_stability_features(np.column_stack([np.array([0.9, 0.6, 0.4, 0.1]), z_u, np.array([x["subform_score"] for x in sf])]))
            fdict = {
                "ultrams_uhead_z": z_u,
                "ultrams_uhead_raw": raw_u,
                "subform_score": np.array([x["subform_score"] for x in sf]),
                "neg_unexp_major": np.array([-x["unexplained_major"] for x in sf]),
                "spec_entropy_sim": np.full(4, ent),
                "stab_mrr": stab["stab_mrr"],
                "stab_top3_votes": stab["stab_top3_votes"],
            }
            deltas = score_v18_frontier_features(fdict, regime="rich_pos", weights_cfg=cfg)
            assert np.all(np.isfinite(deltas))
            # Strict Regime-1 lock test (`lib_max=0.95` keeps Rank 1 locked!)
            locked_r = support_gated_rerank(cands_b, np.array([0.0, 2.0, 1.0, -1.0]), lib_max=0.95, base_margin=0.05, r1_unexplained_major=0.8, top3_votes=stab["stab_top3_votes"])
            assert locked_r[0] == cands_b[0]

            # Synthetic offline test of Lever C (gate + <=12 ppm + rank3+/tail injection preserving Ranks 1-2)
            dn_path = Path(td) / "dnv1_best.pt"
            torch.save({"state_dict": {"dec.weight": torch.zeros((4, 4))}, "config": {"spec_dim": 128}}, dn_path)
            dn = Class3DeNovoGenerator(dn_path, device="cpu")
            assert dn.is_ready
            # Caffeine exact [M+H]+ = 195.087652 (0 ppm vs precursor) vs Phenol 94.0419 (> 12 ppm mismatch!)
            feas = filter_mass_feasible_smiles(
                ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Oc1ccccc1", "INVALID_SMILES"],
                precursor_mz=195.087652,
                adduct="[M+H]+",
                ms2_mzs=mzs,
                ms2_intens=its,
                ppm_tol=12.0,
                timstof_ppm_corr=0.0,
            )
            assert len(feas) == 1 and tautomer_metric_key(feas[0]["smiles"]) == tautomer_metric_key("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
            assert should_trigger_denovo(lib_max=0.62, r1_unexplained_major=0.75) is True
            assert should_trigger_denovo(lib_max=0.75, r1_unexplained_major=0.75) is False
            assert should_trigger_denovo(lib_max=0.62, r1_unexplained_major=0.45) is False
            existing = ["CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"]
            untouched = inject_denovo_rank3_tail(existing, [feas[0]["smiles"]], lib_max=0.80, r1_unexplained_major=0.80)
            assert untouched == validate_and_dedup_top25(existing, top_n=25, lock_rank1=True)
            inj = inject_denovo_rank3_tail(existing, [feas[0]["smiles"]], lib_max=0.55, r1_unexplained_major=0.80)
            assert inj[:2] == existing[:2] and feas[0]["smiles"] in inj[2:]
    finally:
        socket.socket.connect = orig_connect  # type: ignore[assignment]
        socket.create_connection = orig_create  # type: ignore[assignment]


def build_titan_v18_frontier() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_cells, nb_meta, tail_info = _extract_verified_0522_base()
    extlib_v18_src = tail_info[0]
    v17_ds = tail_info[1:]
    bkp_b64 = _extract_v17_dreams_bkp_b64()
    bundle = _build_embedded_v18_bundle()
    mount_helper = _render_mount_helper(bundle)

    header_md = _md_cell(
        "# CASMI26 TITAN v18 0.55+ FRONTIER\n"
        "- **Base**: Exact `0.522` Base (`fcell_26` 5 PubChem slots `[2, 4, 6, 8, 10]`, `K=25`, Py3.13 shim, zero popularity leakage).\n"
        "- **Lever A**: Guarded DreaMS 725k Block-Cosine Pool Union (`casmi26-align-weights-1011` + `casmi26-align-train-inputs-1014`, `lib_max < 0.90`, RRF `K=8, KC=5, W=0.6`, `tautomer_metric_key` dedup).\n"
        "- **Lever B**: UltraMS U-head CPU fp32 (`develuse/casmi26-ultrams-head-20261206`, `uhead.pt`, `tims_w=3.0` / `-1.5 ppm`) + `v18_frontier_weights.json` (27 zero-pop features) + Leave-One-Expert-Out rank stability + `support_gated_rerank`.\n"
        "- **Lever C**: Targeted Class-3 De Novo (`aideesis/casmi26-dn-model-v1`, `dnv1_best.pt`) triggered ONLY when `lib_max < 0.70` AND Rank-1 `unexplained_major > 0.50`, mass-feasible `<= 12 ppm`, injected at `rank3+` / tail.\n"
    )

    cells = [
        header_md,
        _code_cell(_build_cell1_preflight(mount_helper)),
        *base_cells,
        _code_cell(extlib_v18_src),
        _code_cell(_build_lever_a_cell(mount_helper, bkp_b64)),
        _code_cell(_build_lever_b_cell(mount_helper)),
        _code_cell(_build_lever_c_cell(mount_helper)),
    ]

    nb = {
        "cells": cells,
        "metadata": nb_meta,
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    # Build kernel-metadata.json cleanly from v17 template
    km = json.loads(V17_META.read_text(encoding="utf-8"))
    km["id"] = "redaelkrouchni2/casmi-titan-v18-055-frontier"
    km["title"] = "casmi-titan-v18-055-frontier"
    km["code_file"] = NB_OUT.name
    km["enable_internet"] = False
    merged_ds = [d for d in v17_ds if d not in FORBIDDEN_DATASETS]
    for req in REQUIRED_V18_DATASETS:
        if req not in merged_ds:
            merged_ds.append(req)
    km["dataset_sources"] = merged_ds
    META_OUT.write_text(json.dumps(km, indent=2) + "\n", encoding="utf-8")

    _run_offline_verification_gate(nb, km)
    print(
        f"[BUILD OK] {NB_OUT.relative_to(REPO)} ({len(cells)} cells, {NB_OUT.stat().st_size / 1e6:.2f} MB) | "
        f"datasets={len(merged_ds)} | offline_gate=PASS (socket.connect blocked, 0 NaNs)"
    )


if __name__ == "__main__":
    build_titan_v18_frontier()
