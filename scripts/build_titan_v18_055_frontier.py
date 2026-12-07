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
      (52 zero-pop features incl. DreaMS v7-E2E, ISDB v5.0, Contrastive Isomer Judge,
      <=2-bond cleavage EvidenceRank, M+2 halogen/sulfur isotope match, multi-adduct U-head,
      Analog N12 consensus, multi-tower VT neural, base engine agreement, multi-CE Spectral Parallax,
      ICEBERG/GLACIER/Analog consensus, subformula MDR/posterior, multi-CE reproducibility,
      and tie-safe Leave-One-Expert-Out rank stability) + `support_gated_rerank`.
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
    compute_family_rank_product,
    compute_formula_posterior,
    compute_isotope_m2_match,
    compute_multi_adduct_ppm_gauss,
    compute_rank_stability_features,
    compute_same_formula_isomer_consensus,
    deisotope_ms2_peaks,
    detect_isotope_m2_signature,
    extract_p2p_nl_obs,
    merge_multi_ce_spectra,
    merge_multi_ce_with_repro,
    score_adduct_chemical_prior,
    score_bond_cleavage_evidence,
    score_candidates_by_analogues_n12,
    score_candidates_core_tversky,
    score_contrastive_isomers,
    score_multi_ce_consistency,
    score_p2p_nl_diffs,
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
    synthesize_class3_mass_feasible_candidates,
)
from offline_kit.modules.ultrams_uhead import (
    UltraMSUHeadScorer,
    load_v18_frontier_weights,
    score_multi_adduct_ultrams,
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
OPTIONAL_V18_DATASETS = [
    "ahmedberatozer/casmi26-fiora-os-v1",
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

    # Also build upgraded ExtLib + MolNet cell preserving v17's logic while mounting v18 kit,
    # sampling distinct adducts first inside grp.head(4), expanding Analog N12 (top_k=12),
    # and enforcing tautomer_metric_key dedup on all rows
    s40 = "".join(nb17["cells"][40].get("source", []))
    s40_patched = (
        s40.replace("ok, okm = _v15_mount_offline_kit()", "ok, okm = _v18_mount_offline_kit()")
        .replace(
            "te = te.sort_values(['molecule_id', 'bpi'], ascending=[True, False], kind='mergesort')",
            "te = te.sort_values(['molecule_id', 'bpi'], ascending=[True, False], kind='mergesort')\n    te['_add_canon'] = [okm.normalize_adduct_name(str(x or '')) or str(x or '').strip() for x in te['adduct']]\n    te['_add_occ'] = te.groupby(['molecule_id', '_add_canon'], sort=False).cumcount()\n    te = te.sort_values(['molecule_id', '_add_occ', 'bpi'], ascending=[True, True, False], kind='mergesort')",
        )
        .replace("for _, row in grp.head(2).iterrows():", "for _, row in grp.head(4).iterrows():")
        .replace("top_k_analogues=5,", "top_k_analogues=12,")
        .replace("key=lambda x: (-x[0], -x[1]))[:5]", "key=lambda x: (-x[0], -x[1]))[:12]")
        .replace("max_analog_cands_per_query=150,", "max_analog_cands_per_query=200,")
        .replace(
            "mn_thr = float(w_cfg.get('molnet_min_mod_cos', 0.70))",
            "mn_thr = float(_ex_json.loads((ok.TABLES_DIR / 'v18_frontier_weights.json').read_text(encoding='utf-8')).get('molnet_min_mod_cos', 0.65))",
        )
        .replace(
            "n_r1_promo = n_r2_ins = n_already_r1 = 0",
            "n_r1_promo = n_r2_ins = n_already_r1 = 0\n    exact_r1_meta = {}",
        )
        .replace(
            "existing_ik.append(Chem.MolToInchiKey(ms)[:14] if ms is not None else '')",
            "existing_ik.append(okm.tautomer_metric_key(ms) or '' if ms is not None else '')",
        )
        .replace(
            "r_ik14_true = Chem.MolToInchiKey(m_ref)[:14]",
            "r_ik14_true = okm.tautomer_metric_key(m_ref) or Chem.MolToInchiKey(m_ref)[:14]",
        )
        .replace(
            "n_already_r1 += 1",
            "n_already_r1 += 1\n            if is_r1_tier:\n                exact_r1_meta[str(mid)] = float(max(0.90, cos_v))",
        )
        .replace(
            "new_rows.append(smis_str)",
            "new_rows.append(';'.join(okm.validate_and_dedup_top25(lst, top_n=25, lock_rank1=True)))",
        )
        .replace(
            "reordered = ([r_smi_canon] + filtered)[:25]",
            "reordered = okm.validate_and_dedup_top25([r_smi_canon] + filtered, top_n=25, lock_rank1=True)\n            exact_r1_meta[str(mid)] = float(max(0.90, cos_v))",
        )
        .replace(
            "reordered = ([filtered[0], r_smi_canon] + filtered[1:])[:25] if filtered else [r_smi_canon]",
            "reordered = okm.validate_and_dedup_top25(([filtered[0], r_smi_canon] + filtered[1:]) if filtered else [r_smi_canon], top_n=25, lock_rank1=True)",
        )
        .replace(
            "_ex_os.replace(tmp_p, sub_path)",
            "_ex_os.replace(tmp_p, sub_path)\n    (root / 'extlib_exact_meta.json').write_text(_ex_json.dumps(exact_r1_meta))",
        )
        .replace(
            "[titan-v16 extlib(",
            "[titan-v18 extlib(",
        )
    )
    assert (
        "_v18_mount_offline_kit" in s40_patched
        and "grp.head(4)" in s40_patched
        and "_add_occ" in s40_patched
        and "top_k_analogues=12" in s40_patched
        and "key=lambda x: (-x[0], -x[1]))[:12]" in s40_patched
        and "okm.tautomer_metric_key" in s40_patched
        and "okm.validate_and_dedup_top25" in s40_patched
        and "extlib_exact_meta.json" in s40_patched
    )

    km_v17 = json.loads(V17_META.read_text(encoding="utf-8"))
    nb_meta = nb17.get("metadata", {})
    return base_cells, nb_meta, [s40_patched] + list(km_v17.get("dataset_sources", []))


def _build_embedded_v18_bundle() -> dict[str, str]:
    """Bundle ALL v18 modules/*.py & tables/*.json so Kaggle overlay is 100% self-contained."""
    kit_dir = REPO / "offline_kit"
    rels: list[str] = ["__init__.py"]
    rels.extend(f"modules/{p.name}" for p in sorted((kit_dir / "modules").glob("*.py")))
    rels.extend(f"tables/{p.name}" for p in sorted((kit_dir / "tables").glob("*.json")))
    bundle: dict[str, str] = {}
    for rel in rels:
        p = kit_dir / rel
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
    """Overlay self-contained v18 modules & tables onto mounted `offline_kit` with SHA sync."""
    import base64 as _b64, gzip as _gz, hashlib as _hl, json as _js, shutil as _sh, sys as _sys
    from pathlib import Path as _P

    mount_root, _, _ = _v18_locate_offline_kit_root(input_root=input_root)
    dst_root = _P(work_dir) / 'offline_kit_v18'
    pkg_dst = dst_root / 'offline_kit'
    want_sha = _hl.sha256(_V18_OVERLAY_BUNDLE_B64.encode('utf-8')).hexdigest()
    sha_file = pkg_dst / '_v18_bundle.sha'
    cur_sha = sha_file.read_text(encoding='utf-8').strip() if sha_file.is_file() else ''
    if cur_sha != want_sha or not (pkg_dst / 'tables' / 'v18_frontier_weights.json').is_file():
        pkg_dst.mkdir(parents=True, exist_ok=True)
        if mount_root is not None:
            for sub in ('tables', 'modules', 'data'):
                sdir = mount_root / sub
                if sdir.is_dir() and (sub != 'data' or not (pkg_dst / 'data').is_dir()):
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
        sha_file.write_text(want_sha, encoding='utf-8')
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

    fi_hits = sorted(ir.rglob('fiora_score.py'), key=lambda p: len(str(p)))
    fi_state = sorted(ir.rglob('fiora_OS_v1.0.0_state.pt'), key=lambda p: len(str(p)))
    fiora_tag = f'FIORA({{fi_hits[0].parent.name}})' if (fi_hits and fi_state) else 'FIORA=absent'

    dev = 'cuda' if _v18_th.cuda.is_available() else 'cpu'
    _v18_gc.collect()
    print(
        f'[TITAN v18 PREFLIGHT PASS in {{_v18_time.time()-t0:.1f}}s] dev={{dev}} | rdkit={{rdkit_ready}} | '
        f'LeverA=DreaMS725k | LeverB=UltraMS({{uhead_hits[0].name}}) | LeverC=DeNovo({{dn_hits[0].name}}) | '
        f'{{fiora_tag}} | v18_weights({{n_f}}f,0-pop) READY!',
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


def _v18_rrf_union_dedup(cands, chain_cos, extra_smis, okm, top_n=25, lock_rank1=False):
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

    score_at = {{}}  # tkey -> (best_score, representative_smiles)
    cos_at = {{}}
    for smi, s, c_v in zip(cands, base_rrf, cos_arr):
        tk = okm.tautomer_metric_key(smi) or smi
        prev = score_at.get(tk)
        if prev is None or float(s) > prev[0]:
            score_at[tk] = (float(s), smi if prev is None else prev[1])
        if tk and (tk not in cos_at or float(c_v) > cos_at[tk]):
            cos_at[tk] = float(c_v)

    for p, smi in enumerate(extra_smis, 1):
        tk = okm.tautomer_metric_key(smi) or smi
        if tk not in score_at:
            score_at[tk] = (float(DREAMS_UNION_W / (DREAMS_UNION_KC + p)), smi)

    ranked_raw = [pair[1] for pair in sorted(score_at.values(), key=lambda x: -x[0])]
    if lock_rank1 and cands[0]:
        r1_tk = okm.tautomer_metric_key(cands[0]) or cands[0]
        ranked_raw = [cands[0]] + [s for s in ranked_raw if (okm.tautomer_metric_key(s) or s) != r1_tk]
    deduped = okm.validate_and_dedup_top25(ranked_raw, top_n=top_n, lock_rank1=bool(lock_rank1))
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
    exact_p = root / 'extlib_exact_meta.json'
    extlib_exact_meta = json.loads(exact_p.read_text()) if exact_p.is_file() else {{}}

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
    _ADD_ALIAS_DREAMS = {{
        '[M+FA-H]-': '[M+CH2O2-H]-',
        '[M+Hac-H]-': '[M+C2H4O2-H]-',
        '[M+H]1+': '[M+H]+',
        '[M-H]1-': '[M-H]-',
    }}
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

    if 'collision_energy_ev' in te.columns:
        ce_arr = pd.to_numeric(te['collision_energy_ev'].map(_ce0), errors='coerce').astype('float64').values
    else:
        ce_arr = _du_np.full(len(te), _du_np.nan, dtype=_du_np.float64)
    ce_t = torch.tensor(ce_arr[ok_idx], dtype=torch.float32).to(dev)
    _raw_adds = te['adduct'].astype(str).values[ok_idx]
    _mapped_adds = [
        _ADD_ALIAS_DREAMS.get(okm.normalize_adduct_name(a) or a, okm.normalize_adduct_name(a) or a)
        for a in _raw_adds
    ]
    ad_t = torch.tensor([ADDS.index(a) if a in ADDS else 18 for a in _mapped_adds], dtype=torch.long).to(dev)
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
    q_npeaks = [len(te.iloc[i]['ms2_mzs']) for i in ok_idx]
    has_inst_col = 'instrument_type' in te.columns
    qidx, neutm = {{}}, {{}}
    for j, m_id in enumerate(mol_ids):
        qidx.setdefault(m_id, []).append(j)
        inst_j = str(te.iloc[ok_idx[j]]['instrument_type']) if has_inst_col else 'timsTOF'
        drift_j = -1.5 if ('tims' in inst_j.lower() or 'bruker' in inst_j.lower()) else 0.0
        nm_v = okm.neutral_mass_from_adduct(
            float(te.iloc[ok_idx[j]]['precursor_mz']),
            str(te.iloc[ok_idx[j]]['adduct']),
            timstof_ppm_corr=drift_j,
        )
        neutm.setdefault(m_id, []).append(float(nm_v) if nm_v is not None and _du_np.isfinite(nm_v) else _du_np.nan)

    dreams_test_nbrs = {{}}
    u_mols = sorted(qidx.keys())
    if len(u_mols) >= 2:
        mol_z_rows = []
        for m in u_mols:
            js_m = [j for j in qidx[m] if q_npeaks[j] >= 2] or qidx[m]
            ws_m = _du_np.asarray([float(min(max(q_npeaks[j], 1), 32)) for j in js_m], dtype=_du_np.float32)
            ws_m /= max(float(ws_m.sum()), 1e-8)
            mol_z_rows.append(_du_np.sum(zn[js_m] * ws_m[:, None], axis=0))
        mol_z = _bnorm(_du_np.stack(mol_z_rows, axis=0))
        cos_mat = (mol_z @ mol_z.T) / float(NB)
        for ri, mi in enumerate(u_mols):
            row_c = cos_mat[ri]
            top_js = _du_np.argsort(-row_c, kind='mergesort')[:12]
            nbrs_i = []
            for rj in top_js:
                if int(rj) == ri:
                    continue
                cv = float(row_c[int(rj)])
                if cv >= 0.72:
                    nbrs_i.append((u_mols[int(rj)], cv, 1))
                if len(nbrs_i) >= 8:
                    break
            if nbrs_i:
                dreams_test_nbrs[mi] = nbrs_i

    pool_df = pd.read_parquet(str(pool_p))
    mv = _du_np.load(str(mv_p), mmap_mode='r')
    pmass = _du_np.load(str(pmass_p))
    smis = pool_df['smiles'].astype(str).values
    assert len(pool_df) == mv.shape[0] == len(pmass), 'DreaMS 725k pool arity mismatch!'
    lookup = {{}}
    ik_col = next((c for c in ('inchikey14', 'inchikey', 'ik14') if c in pool_df.columns), None)
    pool_ik14 = pool_df[ik_col].astype(str).str[:14].values if ik_col else None
    ik_lookup = {{}}
    pool_tkey_cache = {{}}
    for r_i, s in enumerate(smis):
        if s not in lookup:
            lookup[s] = r_i
        if pool_ik14 is not None:
            ik_v = str(pool_ik14[r_i])
            if len(ik_v) == 14 and ik_v not in ik_lookup:
                ik_lookup[ik_v] = r_i
    ord_m = _du_np.argsort(pmass)
    ms_m = pmass[ord_m]

    from rdkit import Chem as _du_Chem

    def _win(mol):
        best = {{}}
        for nm_v in neutm.get(mol, []):
            if not _du_np.isfinite(nm_v):
                continue
            a = int(_du_np.searchsorted(ms_m, nm_v * (1.0 - DREAMS_UNION_PPM * 1e-6)))
            b = int(_du_np.searchsorted(ms_m, nm_v * (1.0 + DREAMS_UNION_PPM * 1e-6)))
            if b <= a:
                continue
            if (b - a) > 4000:
                c_idx = int(_du_np.searchsorted(ms_m, nm_v))
                lo = max(a, c_idx - 2000)
                hi = min(b, lo + 4000)
                lo = max(a, hi - 4000)
                sl = ord_m[lo:hi]
            else:
                sl = ord_m[a:b]
            for r in sl:
                best[int(r)] = 1
        return list(best)

    n_locked = n_scored = n_changed = n_new_entered = 0
    dreams_sidecar = {{}}
    new_sub = sub.copy()
    for i in range(len(new_sub)):
        mol = str(new_sub.iloc[i]['molecule_id'])
        eff_lib = max(float(lib_meta.get(mol, 0.0)), float(extlib_exact_meta.get(mol, 0.0)))
        if eff_lib >= DREAMS_UNION_LIB_LOCK:
            n_locked += 1
            continue
        cands = [c.strip() for c in str(new_sub.iloc[i]['smiles']).split(';') if c.strip()]
        js = qidx.get(mol) or []
        if not cands or not js:
            continue
        rows_c = [lookup.get(s) for s in cands]
        win = _win(mol)
        if any(r is None for r in rows_c) and (win or ik_lookup):
            # Fast InChIKey14 match first; only fall back to mass-window tautomer_metric_key for unmatched cands
            for k, s_c in enumerate(cands):
                if rows_c[k] is None and ik_lookup:
                    m_sc = _du_Chem.MolFromSmiles(s_c)
                    if m_sc is not None:
                        try:
                            ik_sc = _du_Chem.MolToInchiKey(m_sc)[:14]
                            if ik_sc in ik_lookup:
                                rows_c[k] = ik_lookup[ik_sc]
                        except Exception:
                            pass
            if any(r is None for r in rows_c) and win:
                cand_masses = []
                for k, s_c in enumerate(cands):
                    if rows_c[k] is None:
                        m_sc = _du_Chem.MolFromSmiles(s_c)
                        if m_sc is not None:
                            from rdkit.Chem import Descriptors as _du_Desc
                            cand_masses.append(float(_du_Desc.ExactMolWt(m_sc)))
                win_tkeys = {{}}
                for r_w in win:
                    m_rw = float(pmass[int(r_w)])
                    if cand_masses and not any(abs(m_rw - cm) <= 0.02 for cm in cand_masses):
                        continue
                    tk_w = pool_tkey_cache.get(int(r_w))
                    if tk_w is None:
                        tk_w = okm.tautomer_metric_key(str(smis[r_w])) or ''
                        pool_tkey_cache[int(r_w)] = tk_w
                    if tk_w and tk_w not in win_tkeys:
                        win_tkeys[tk_w] = int(r_w)
                for k, s_c in enumerate(cands):
                    if rows_c[k] is None and win_tkeys:
                        tk_c = okm.tautomer_metric_key(s_c) or ''
                        if tk_c and tk_c in win_tkeys:
                            rows_c[k] = win_tkeys[tk_c]
        valid = [k for k, r in enumerate(rows_c) if r is not None]
        if not valid and not win:
            continue
        pool_rows = list(dict.fromkeys([rows_c[k] for k in valid] + win))
        js_use = [j for j in js if q_npeaks[j] >= 2] or js
        mv_norm = _bnorm(_du_np.asarray(mv[pool_rows], dtype=_du_np.float32))
        cos_max = _du_np.full(len(pool_rows), -9.0, dtype=_du_np.float64)
        cos_sum = _du_np.zeros(len(pool_rows), dtype=_du_np.float64)
        for j in js_use:
            c = (mv_norm @ zn[j] / NB).astype(_du_np.float64)
            cos_max = _du_np.maximum(cos_max, c)
            cos_sum += c
        if len(js_use) >= 2:
            cos_agg = 0.75 * cos_max + 0.25 * (cos_sum / float(len(js_use)))
        else:
            cos_agg = cos_max
        cosmap = {{int(r): float(s) for r, s in zip(pool_rows, cos_agg)}}
        chain_cos = [cosmap.get(int(rows_c[k]), -1.0) if rows_c[k] is not None else -1.0 for k in range(len(cands))]
        # Deduplicate extra pool hits by tautomer_metric_key up to DREAMS_UNION_TOPN distinct structures
        extra_r = []
        extra_smis = []
        seen_extra_tk = set()
        _mol_nms = [nm_v for nm_v in neutm.get(mol, []) if _du_np.isfinite(nm_v) and nm_v > 0.0]

        def _win_rank_score(r_idx):
            c_sc = float(cosmap.get(int(r_idx), -9.0))
            if not _mol_nms:
                return c_sc
            m_rw = float(pmass[int(r_idx)])
            best_g = max(
                float(_du_np.exp(-0.5 * (min(abs(m_rw - nm_v) / nm_v * 1e6, 30.0) / 3.5) ** 2))
                for nm_v in _mol_nms
            )
            return c_sc + 0.025 * best_g

        for r_w in sorted(win, key=lambda r: -_win_rank_score(r))[:120]:
            s_w = str(smis[r_w])
            tk_w = pool_tkey_cache.get(int(r_w))
            if tk_w is None:
                tk_w = okm.tautomer_metric_key(s_w) or ''
                pool_tkey_cache[int(r_w)] = tk_w
            if not tk_w or tk_w in seen_extra_tk:
                continue
            seen_extra_tk.add(tk_w)
            extra_r.append(int(r_w))
            extra_smis.append(s_w)
            if len(extra_r) >= DREAMS_UNION_TOPN:
                break
        out, cos_at = _v18_rrf_union_dedup(
            cands, chain_cos, extra_smis, okm, top_n=DREAMS_UNION_TOPN, lock_rank1=(eff_lib >= 0.82)
        )
        for smi_e, r_e in zip(extra_smis, extra_r):
            tk_e = pool_tkey_cache.get(int(r_e)) or okm.tautomer_metric_key(smi_e)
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
    (root / 'v18_dreams_test_nbrs.json').write_text(json.dumps(dreams_test_nbrs))
    tmp_p = root / 'submission.v18_dunion.tmp.csv'
    new_sub.to_csv(tmp_p, index=False)
    assert len(new_sub) == len(sub) and new_sub['smiles'].notna().all()
    shutil.copyfile(sub_p, root / 'submission_pre_v18_dreams_union.csv')
    os.replace(tmp_p, sub_p)
    print(
        f'[titan-v18 Lever A DreaMS-725k] Done in {{time.time()-t0:.1f}}s | '
        f'regime1_locked={{n_locked}} | scored={{n_scored}} | changed={{n_changed}} | '
        f'new_pool_entered={{n_new_entered}} | sidecar_mols={{len(dreams_sidecar)}} | dreams_nbrs={{len(dreams_test_nbrs)}}',
        flush=True,
    )


_apply_v18_lever_a_dreams_union()
'''


def _build_lever_b_cell(mount_helper_src: str) -> str:
    return f'''# TITAN v18 LEVER B: ULTRAMS U-HEAD (CPU FP32, tims_w=3.0) + 56-FEATURE ZERO-POP FUSION + LOEO STABILITY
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


def _v18_isdb_weighted_cosine(q_mz, q_it, r_mz, r_it, prec_mz, tol_da=0.015):
    import numpy as _inp

    if len(q_mz) == 0 or len(r_mz) == 0:
        return 0.0
    qm = _inp.asarray(q_mz, dtype=_inp.float64)
    qi = _inp.asarray(q_it, dtype=_inp.float64)
    rm = _inp.asarray(r_mz, dtype=_inp.float64)
    ri = _inp.asarray(r_it, dtype=_inp.float64)
    qv = (qm > 0) & (qi > 0) & (_inp.abs(qm - prec_mz) > 0.8)
    rv = (rm > 0) & (ri > 0) & (_inp.abs(rm - prec_mz) > 0.8)
    qm, qi = qm[qv], _inp.sqrt(qi[qv]) * _inp.power(qm[qv], 0.5)
    rm, ri = rm[rv], _inp.sqrt(ri[rv]) * _inp.power(rm[rv], 0.5)
    if len(qm) == 0 or len(rm) == 0:
        return 0.0
    nq = float(_inp.linalg.norm(qi))
    nr = float(_inp.linalg.norm(ri))
    if nq <= 1e-12 or nr <= 1e-12:
        return 0.0
    qi /= nq
    ri /= nr
    o = _inp.argsort(rm)
    rm, ri = rm[o], ri[o]
    dot = 0.0
    for mz_val, it_val in zip(qm, qi):
        lo = int(_inp.searchsorted(rm, mz_val - tol_da, side='left'))
        hi = int(_inp.searchsorted(rm, mz_val + tol_da, side='right'))
        if hi > lo:
            best_j = lo + int(_inp.argmax(ri[lo:hi]))
            dot += float(it_val) * float(ri[best_j])
    return float(min(1.0, max(0.0, dot)))


def _v18_try_load_d7_v7(in_root, dev):
    """Optionally load DreaMS v7-E2E backbone + dual encoder when both ckpts exist."""
    import math as _d7m
    import pickle as _d7p
    import types as _d7t
    import numpy as _d7n
    import torch as _d7th
    import torch.nn as _d7nn
    import torch.nn.functional as _d7F

    ckpt_hits = sorted(in_root.rglob('embedding_model.ckpt'), key=lambda p: ('casmi26-dreams-pretrained' not in str(p).lower(), len(str(p))))
    v7_hits = sorted(in_root.rglob('dreams_v7_e2e.pt'), key=lambda p: ('casmi26-dreams-v7-e2e' not in str(p).lower(), len(str(p))))
    if not ckpt_hits or not v7_hits:
        return None

    class _DummyO:
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)

    class _SafeU(_d7p.Unpickler):
        def find_class(self, module, name):
            if any(k in module for k in ('msml', 'dreams', 'pytorch_lightning', 'lightning')):
                return _DummyO
            return super().find_class(module, name)

    class _Fourier(_d7nn.Module):
        def __init__(self, shape):
            super().__init__()
            self.b = _d7nn.Parameter(_d7th.zeros(shape), requires_grad=False)

        def forward(self, x):
            z = 2.0 * _d7m.pi * (x @ self.b)
            return _d7th.cat((_d7th.cos(z), _d7th.sin(z)), dim=-1)

    class _MLP(_d7nn.Module):
        def __init__(self, sd, prefix):
            super().__init__()
            idxs = sorted({{int(k.split('.')[2]) for k in sd if k.startswith(prefix + '.ff.') and k.endswith('.weight')}})
            mx = max(idxs)
            seq = [_d7nn.Identity() for _ in range(mx + 2)]
            for idx in idxs:
                w = sd[f'{{prefix}}.ff.{{idx}}.weight']
                seq[idx] = _d7nn.Linear(w.shape[1], w.shape[0], bias=(f'{{prefix}}.ff.{{idx}}.bias' in sd))
                if idx + 1 < len(seq):
                    seq[idx + 1] = _d7nn.ReLU()
            self.ff = _d7nn.Sequential(*seq)

        def forward(self, x):
            return self.ff(x)

    class _MHA(_d7nn.Module):
        def __init__(self, d_model, n_heads, has_bias, d_graph=0):
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.scale = self.head_dim ** -0.5
            self.weights = _d7nn.Parameter(_d7th.empty(4 * d_model, d_model))
            self.biases = _d7nn.Parameter(_d7th.empty(4 * d_model)) if has_bias else None
            self.lin_graphormer = _d7nn.Linear(d_graph, n_heads, bias=False) if d_graph > 0 else None

        def forward(self, x, pad_mask=None, graph_dists=None):
            bs, n, d = x.shape
            qkv = _d7F.linear(x, self.weights[: 3 * d], self.biases[: 3 * d] if self.biases is not None else None)
            q, k, v = [t.view(bs, n, self.n_heads, self.head_dim).transpose(1, 2) for t in qkv.chunk(3, dim=-1)]
            sc = _d7th.matmul(q, k.transpose(-2, -1)) * self.scale
            if self.lin_graphormer is not None and graph_dists is not None:
                sc = sc + self.lin_graphormer(graph_dists).permute(0, 3, 1, 2)
            if pad_mask is not None:
                sc = sc.masked_fill(pad_mask[:, None, None, :], -1e9)
            attn = _d7th.softmax(sc, dim=-1)
            out = _d7th.matmul(attn, v).transpose(1, 2).reshape(bs, n, d)
            return _d7F.linear(out, self.weights[3 * d :], self.biases[3 * d :] if self.biases is not None else None)

    class _FF(_d7nn.Module):
        def __init__(self, d_model, ff_dim, has_bias):
            super().__init__()
            self.in_proj = _d7nn.Linear(d_model, ff_dim, bias=has_bias)
            self.out_proj = _d7nn.Linear(ff_dim, d_model, bias=has_bias)

        def forward(self, x):
            return self.out_proj(_d7F.relu(self.in_proj(x)))

    class _ScNorm(_d7nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = _d7nn.Parameter(_d7th.tensor(1.0))

        def forward(self, x):
            return x * (self.scale / _d7th.norm(x, dim=-1, keepdim=True).clamp(min=1e-5))

    class _Backbone(_d7nn.Module):
        def __init__(self, sd):
            super().__init__()
            self.max_mz = 1000.0
            self.fourier_enc = _Fourier(sd['fourier_enc.b'].shape)
            self.ff_fourier = _MLP(sd, 'ff_fourier')
            self.ff_peak = _MLP(sd, 'ff_peak')
            att_idx = sorted({{int(k.split('.')[2]) for k in sd if k.startswith('transformer_encoder.atts.') and k.endswith('.weights')}})
            self.n_layers = len(att_idx)
            self.d_model = sd['transformer_encoder.atts.0.weights'].shape[1]
            has_ab = 'transformer_encoder.atts.0.biases' in sd
            ff_dim = sd['transformer_encoder.ffs.0.in_proj.weight'].shape[0]
            has_fb = 'transformer_encoder.ffs.0.in_proj.bias' in sd
            gk = 'transformer_encoder.atts.0.lin_graphormer.weight'
            self.n_heads = sd[gk].shape[0] if gk in sd else 8
            dg = sd[gk].shape[1] if gk in sd else 0
            self.use_graphormer = dg > 0
            skeys = sorted({{int(k.split('.')[2]) for k in sd if k.startswith('transformer_encoder.scales.')}})
            self.pre_norm = len(skeys) == self.n_layers * 2 + 1
            use_scn = 'transformer_encoder.scales.0.scale' in sd
            self.atts = _d7nn.ModuleList([_MHA(self.d_model, self.n_heads, has_ab, dg) for _ in range(self.n_layers)])
            self.ffs = _d7nn.ModuleList([_FF(self.d_model, ff_dim, has_fb) for _ in range(self.n_layers)])
            self.scales = _d7nn.ModuleList([_ScNorm() if use_scn else _d7nn.LayerNorm(self.d_model) for _ in range(len(skeys))])
            mapped = {{k.replace('transformer_encoder.', ''): v for k, v in sd.items() if k != 'fourier_enc.Fourier frequencies'}}
            res_b = self.load_state_dict(mapped, strict=False)
            assert len(res_b.missing_keys) == 0, f'missing D7 keys: {{res_b.missing_keys}}'

        def forward(self, spec):
            pad_mask = spec[:, :, 0] == 0
            norm_spec = spec / _d7th.tensor([self.max_mz, 1.0], device=spec.device, dtype=spec.dtype)
            peak_embs = self.ff_peak(norm_spec)
            f_feats = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
            x = _d7th.cat([peak_embs, f_feats], dim=-1)
            g_dists = (f_feats.unsqueeze(2) - f_feats.unsqueeze(1)) if self.use_graphormer else None
            for i in range(self.n_layers):
                res = x
                xin = self.scales[2 * i](x) if self.pre_norm else x
                x = res + self.atts[i](xin, pad_mask, g_dists)
                if not self.pre_norm:
                    x = self.scales[2 * i](x)
                res = x
                xin = self.scales[2 * i + 1](x) if self.pre_norm else x
                x = res + self.ffs[i](xin)
                if not self.pre_norm:
                    x = self.scales[2 * i + 1](x)
            if self.pre_norm:
                x = self.scales[-1](x)
            return _d7F.normalize(x[:, 0, :], dim=-1)

    class _DualHead(_d7nn.Module):
        def __init__(self, in_dim=1024, mol_dim=4263, hidden_dim=1536, embed_dim=512):
            super().__init__()
            self.spec_in = _d7nn.Sequential(_d7nn.Linear(in_dim, hidden_dim), _d7nn.LayerNorm(hidden_dim), _d7nn.GELU(), _d7nn.Dropout(0.15))
            self.spec_res = _d7nn.Sequential(
                _d7nn.Linear(hidden_dim, hidden_dim), _d7nn.LayerNorm(hidden_dim), _d7nn.GELU(), _d7nn.Dropout(0.15),
                _d7nn.Linear(hidden_dim, hidden_dim), _d7nn.LayerNorm(hidden_dim),
            )
            self.fp_head = _d7nn.Linear(hidden_dim, 4096)
            self.spec_clip = _d7nn.Linear(hidden_dim, embed_dim)
            self.mol_enc = _d7nn.Sequential(
                _d7nn.Linear(mol_dim, 1024), _d7nn.LayerNorm(1024), _d7nn.GELU(), _d7nn.Dropout(0.15),
                _d7nn.Linear(1024, 512), _d7nn.LayerNorm(512), _d7nn.GELU(), _d7nn.Linear(512, embed_dim),
            )
            self.logit_scale = _d7nn.Parameter(_d7th.tensor(_d7m.log(1.0 / 0.07)))

        def encode_spec(self, x):
            h = self.spec_in(x)
            h = h + self.spec_res(h)
            return self.fp_head(h), _d7F.normalize(self.spec_clip(h), dim=-1)

        def encode_mol(self, m):
            return _d7F.normalize(self.mol_enc(m), dim=-1)

    pm = _d7t.ModuleType('_v18_d7_safe_pickle')
    pm.Unpickler = _SafeU
    pm.load = lambda f, **kw: _SafeU(f).load()
    pm.loads = _d7p.loads
    pm.UnpicklingError = _d7p.UnpicklingError
    try:
        raw_ck = _d7th.load(str(ckpt_hits[0]), map_location='cpu', weights_only=False, pickle_module=pm)
        raw_sd = raw_ck.get('state_dict', raw_ck) if isinstance(raw_ck, dict) else raw_ck
        sd = {{
            (k[9:] if k.startswith('backbone.') else (k[6:] if k.startswith('model.') else k)): v
            for k, v in raw_sd.items()
        }}
        backbone = _Backbone(sd)
        v7 = _d7th.load(str(v7_hits[0]), map_location='cpu', weights_only=False)
        backbone.load_state_dict(v7['backbone_unfrozen_sd'], strict=False)
        backbone = backbone.to(dev).eval()
        head = _DualHead().to(dev)
        head.load_state_dict(v7['head_sd'], strict=True)
        head.eval()
        raw_pi = v7['fp_bit_prior']
        pi_np = raw_pi.detach().cpu().numpy() if hasattr(raw_pi, 'detach') else _d7n.asarray(raw_pi)
        pi = _d7n.clip(pi_np.astype(_d7n.float64), 1e-4, 1.0 - 1e-4)
        return backbone, head, _d7n.log(pi), _d7n.log(1.0 - pi)
    except Exception:
        return None


def _v18_d7_preprocess_spec(prec_mz, mzs, intensities, max_peaks=64):
    import numpy as _d7n

    arr = _d7n.zeros((max_peaks + 1, 2), dtype=_d7n.float32)
    arr[0, 0] = min(float(prec_mz), 1000.0)
    arr[0, 1] = 1.1
    if mzs is None or len(mzs) == 0:
        return arr
    m = _d7n.asarray(mzs, dtype=_d7n.float32)
    it = _d7n.asarray(intensities, dtype=_d7n.float32)
    v = (m > 0) & (m <= 1000.0) & (it > 0)
    m, it = m[v], it[v]
    if len(m) == 0:
        return arr
    if len(m) > max_peaks:
        top = _d7n.argpartition(-it, max_peaks)[:max_peaks]
        m, it = m[top], it[top]
    o = _d7n.argsort(m)
    m, it = m[o], it[o]
    mx = float(it.max())
    if mx > 0:
        it = it / mx
    arr[1 : 1 + len(m), 0] = m
    arr[1 : 1 + len(m), 1] = it
    return arr


def _apply_v18_lever_b_ultrams_and_frontier_fusion(input_root='/kaggle/input', root_dir=None):
    import gc, json, os, shutil, time
    from pathlib import Path
    import numpy as _bnp
    import pandas as pd
    import torch
    from rdkit import Chem

    t0 = time.time()
    root = Path(str(root_dir if root_dir is not None else globals().get('ROOT', '/kaggle/working')))
    in_root = Path(str(input_root))
    ok, okm = _v18_mount_offline_kit(input_root=str(in_root), work_dir=str(root))
    from offline_kit.modules.ultrams_uhead import (
        UltraMSUHeadScorer,
        compute_mol_features,
        load_v18_frontier_weights,
        score_multi_adduct_ultrams,
        score_v18_frontier_features,
    )

    sub_p = root / 'submission.csv'
    assert sub_p.is_file(), 'FATAL: missing submission.csv before Lever B!'
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    v18_cfg = load_v18_frontier_weights(Path(ok.__file__).resolve().parent / 'tables' / 'v18_frontier_weights.json')

    meta_p = root / 'base_regime_meta.json'
    lib_meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {{}}
    extlib_exact_meta = json.loads((root / 'extlib_exact_meta.json').read_text()) if (root / 'extlib_exact_meta.json').is_file() else {{}}
    dreams_meta = json.loads((root / 'v18_dreams_scores.json').read_text()) if (root / 'v18_dreams_scores.json').is_file() else {{}}
    dreams_mn_meta = json.loads((root / 'v18_dreams_test_nbrs.json').read_text()) if (root / 'v18_dreams_test_nbrs.json').is_file() else {{}}
    ana_meta = json.loads((root / 'extlib_1m_analogues.json').read_text()) if (root / 'extlib_1m_analogues.json').is_file() else {{}}
    ana_cands_meta = json.loads((root / 'analog_cands.json').read_text()) if (root / 'analog_cands.json').is_file() else {{}}
    ice_out = json.loads((root / 'ice_work' / 'ice_out.json').read_text()) if (root / 'ice_work' / 'ice_out.json').is_file() else {{}}
    gl_out = json.loads((root / 'gl_work' / 'gl_out.json').read_text()) if (root / 'gl_work' / 'gl_out.json').is_file() else {{}}
    mn_meta = json.loads((root / 'test_molnet_edges.json').read_text()) if (root / 'test_molnet_edges.json').is_file() else {{}}
    n1c_p = root / 'n1c_edges.json'
    if n1c_p.is_file():
        try:
            n1c_raw = json.loads(n1c_p.read_text())
            if isinstance(n1c_raw, dict):
                for nm_k, nbs in n1c_raw.items():
                    if not isinstance(nbs, list):
                        continue
                    cur_l = list(mn_meta.get(str(nm_k), []))
                    cur_map = {{str(it[0]): tuple(it) for it in cur_l if isinstance(it, (list, tuple)) and len(it) >= 2}}
                    for nb_it in nbs:
                        if isinstance(nb_it, (list, tuple)) and len(nb_it) >= 2:
                            nb_id = str(nb_it[0])
                            nb_cos = float(nb_it[1])
                            nb_cnt = int(nb_it[2]) if len(nb_it) >= 3 else 4
                            if _bnp.isfinite(nb_cos) and nb_cos >= 0.65:
                                prev_nb = cur_map.get(nb_id)
                                if prev_nb is None or nb_cos > float(prev_nb[1]):
                                    cur_map[nb_id] = (nb_id, nb_cos, nb_cnt)
                    if cur_map:
                        mn_meta[str(nm_k)] = sorted(cur_map.values(), key=lambda x: -float(x[1]))[:10]
        except Exception:
            pass

    vt_map = {{}}
    vt_p = root / 'vt_lists.json'
    if vt_p.is_file():
        try:
            vt_raw = json.loads(vt_p.read_text())
            if isinstance(vt_raw, dict):
                for vm, ventry in vt_raw.items():
                    if not isinstance(ventry, dict):
                        continue
                    vm_s = str(vm)
                    vkeys = ventry.get('keys') or ventry.get('smiles') or []
                    s_mat = ventry.get('s')
                    nb_vec = ventry.get('nb')
                    t_keys = ventry.get('tower_keys')
                    t_fz = ventry.get('tower_fz')
                    fz_mu = ventry.get('fz_mean')
                    fz_sd = ventry.get('fz_sd')
                    n_vk = len(vkeys)
                    if n_vk > 0 and isinstance(s_mat, list) and len(s_mat) > 0:
                        try:
                            s_arr = _bnp.asarray([[float(x) if x is not None else _bnp.nan for x in row] if isinstance(row, list) else (float(row) if row is not None else _bnp.nan) for row in s_mat], dtype=_bnp.float64)
                            s_vec = None
                            if s_arr.ndim == 2 and s_arr.shape[0] == n_vk:
                                s_vec = _bnp.nan_to_num(_bnp.nanmean(s_arr, axis=1), nan=0.0)
                            elif s_arr.ndim == 2 and s_arr.shape[1] == n_vk:
                                s_vec = _bnp.nan_to_num(_bnp.nanmean(s_arr, axis=0), nan=0.0)
                            elif s_arr.ndim == 1 and len(s_arr) == n_vk:
                                s_vec = _bnp.nan_to_num(s_arr, nan=0.0)
                            if s_vec is not None:
                                nb_arr = None
                                if isinstance(nb_vec, list) and len(nb_vec) == n_vk:
                                    nb_arr = _bnp.nan_to_num(_bnp.asarray([float(x) if x is not None else 0.0 for x in nb_vec], dtype=_bnp.float64), nan=0.0)
                                for idx_v, (vk, vsc) in enumerate(zip(vkeys, s_vec)):
                                    if vk:
                                        val_v = float(vsc) + (0.20 * float(nb_arr[idx_v]) if nb_arr is not None else 0.0)
                                        vt_map[(vm_s, str(vk))] = val_v
                        except Exception:
                            pass
                    if isinstance(t_fz, list) and len(t_fz) > 0:
                        try:
                            fz_arr = _bnp.asarray([float(x) if x is not None else _bnp.nan for x in t_fz], dtype=_bnp.float64)
                            use_norm = (fz_mu is not None and fz_sd is not None and _bnp.isfinite(float(fz_mu)) and _bnp.isfinite(float(fz_sd)) and float(fz_sd) > 1e-6)
                            key_src = t_keys if isinstance(t_keys, list) and len(t_keys) == len(t_fz) else (vkeys if len(vkeys) == len(t_fz) else None)
                            if key_src is not None:
                                for tk_v, fz_v in zip(key_src, fz_arr):
                                    if tk_v and _bnp.isfinite(fz_v):
                                        k_pair = (vm_s, str(tk_v))
                                        fz_scaled = ((float(fz_v) - float(fz_mu)) / float(fz_sd)) if use_norm else (0.5 * float(fz_v))
                                        if k_pair in vt_map:
                                            vt_map[k_pair] = 0.65 * vt_map[k_pair] + 0.35 * fz_scaled
                                        else:
                                            vt_map[k_pair] = fz_scaled
                        except Exception:
                            pass
        except Exception:
            vt_map = {{}}

    neur_map = {{}}
    neur_cos_fp_map = {{}}
    neur_std_map = {{}}
    for _np_i, neur_p in enumerate((root / 'neural_candidate_features.parquet', root / 'outsider_neural_features.parquet')):
        if not neur_p.is_file():
            continue
        try:
            ndf = pd.read_parquet(str(neur_p))
            n_col = next((c for c in ('neural_score', 'score', 'vt_score', 'pred_score') if c in ndf.columns), None)
            k_col = next((c for c in ('metric_key', 'inchikey14', 'smiles') if c in ndf.columns), None)
            has_cos = 'neural_cos' in ndf.columns
            has_fp = 'neural_fp' in ndf.columns
            has_std = 'neural_std' in ndf.columns
            if 'molecule_id' in ndf.columns and n_col and k_col:
                for row_n in ndf.itertuples(index=False):
                    nm_v = str(getattr(row_n, 'molecule_id'))
                    nk_v = str(getattr(row_n, k_col))
                    ns_v = getattr(row_n, n_col)
                    if not nk_v or pd.isna(ns_v):
                        continue
                    f_ns = float(ns_v)
                    if not _bnp.isfinite(f_ns):
                        continue
                    k_pair = (nm_v, nk_v)
                    if _np_i == 0 or k_pair not in neur_map:
                        neur_map[k_pair] = f_ns
                    if has_cos or has_fp:
                        c_v = getattr(row_n, 'neural_cos', None) if has_cos else None
                        f_v = getattr(row_n, 'neural_fp', None) if has_fp else None
                        vals_cf = [float(x) for x in (c_v, f_v) if x is not None and pd.notna(x) and _bnp.isfinite(float(x))]
                        if vals_cf and (_np_i == 0 or k_pair not in neur_cos_fp_map):
                            neur_cos_fp_map[k_pair] = float(sum(vals_cf) / len(vals_cf))
                    if has_std:
                        s_v = getattr(row_n, 'neural_std', None)
                        if s_v is not None and pd.notna(s_v) and _bnp.isfinite(float(s_v)):
                            if _np_i == 0 or k_pair not in neur_std_map:
                                neur_std_map[k_pair] = -float(s_v)
        except Exception:
            pass

    ev_consensus = {{}}
    ev_agree_map = {{}}
    ev_p = root / 'frozen_candidate_evidence.parquet'
    if ev_p.is_file():
        try:
            ev_df = pd.read_parquet(str(ev_p))
            has_pc = 'pubchem_rank' in ev_df.columns
            has_pf = 'prefusion_rank' in ev_df.columns
            has_ice = 'ice' in ev_df.columns
            has_gl = 'gl' in ev_df.columns
            for row_e in ev_df.itertuples(index=False):
                em = str(getattr(row_e, 'molecule_id'))
                ek = str(getattr(row_e, 'metric_key'))
                es = str(getattr(row_e, 'smiles', '') or '')
                r1_raw = getattr(row_e, 'main_rank', None)
                r2_raw = getattr(row_e, 'engine2_rank', None)
                pc_raw = getattr(row_e, 'pubchem_rank', None) if has_pc else None
                pf_raw = getattr(row_e, 'prefusion_rank', None) if has_pf else None
                mr1 = int(r1_raw) if r1_raw is not None and _bnp.isfinite(float(r1_raw)) else 99
                mr2 = int(r2_raw) if r2_raw is not None and _bnp.isfinite(float(r2_raw)) else 99
                pc_r = int(pc_raw) if pc_raw is not None and _bnp.isfinite(float(pc_raw)) else 99
                pf_r = int(pf_raw) if pf_raw is not None and _bnp.isfinite(float(pf_raw)) else 99
                ev_consensus[(em, ek)] = bool((mr1 == 1 and mr2 == 1) or (mr1 == 1 and pc_r == 1))
                rr_vals = [1.0 / (float(r) + 2.0) for r in (mr1, pf_r, mr2, pc_r) if 1 <= r <= 50]
                if rr_vals:
                    ev_agree_map[(em, ek)] = float(sum(rr_vals) / len(rr_vals))
                if has_ice:
                    iv = getattr(row_e, 'ice', None)
                    if iv is not None and pd.notna(iv) and _bnp.isfinite(float(iv)):
                        im_d = ice_out.setdefault(em, {{}})
                        if isinstance(im_d, dict):
                            if ek and ek not in im_d:
                                im_d[ek] = float(iv)
                            if es and es not in im_d:
                                im_d[es] = float(iv)
                if has_gl:
                    gv = getattr(row_e, 'gl', None)
                    if gv is not None and pd.notna(gv) and _bnp.isfinite(float(gv)):
                        gm_d = gl_out.setdefault(em, {{}})
                        if isinstance(gm_d, dict):
                            if ek and ek not in gm_d:
                                gm_d[ek] = float(gv)
                            if es and es not in gm_d:
                                gm_d[es] = float(gv)
        except Exception:
            ev_consensus = {{}}
            ev_agree_map = {{}}

    pubchem_promoted = set()
    audit_p = root / 'pubchem_promotion_audit.csv'
    if audit_p.is_file():
        try:
            adf = pd.read_csv(audit_p)
            if 'molecule_id' in adf.columns and 'new_promote' in adf.columns:
                for am, np_flag in zip(adf['molecule_id'], adf['new_promote']):
                    if str(np_flag).strip().lower() in ('1', 'true', 'yes'):
                        pubchem_promoted.add(str(am))
        except Exception:
            pass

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

    # Group spectra per (molecule_id, ion_mode, canonical_adduct) so distinct adducts/polarities NEVER mix!
    q_adduct_groups = {{}}
    for row in te.itertuples(index=False):
        mid = str(getattr(row, 'molecule_id'))
        pmz = float(getattr(row, 'precursor_mz'))
        add_raw = str(getattr(row, 'adduct') or '').strip()
        add_canon = okm.normalize_adduct_name(add_raw) or add_raw
        raw_im = str(getattr(row, 'ionization_mode', '') or '').strip().lower() if hasattr(row, 'ionization_mode') else ''
        if add_canon.endswith('-') or '-' in add_canon[-2:]:
            ion_int = -1
        elif add_canon.endswith('+') or '+' in add_canon[-2:]:
            ion_int = 1
        elif 'neg' in raw_im or raw_im in ('-1', '-'):
            ion_int = -1
        else:
            ion_int = 1
        mzs = _bnp.asarray(getattr(row, 'ms2_mzs'), dtype=_bnp.float64)
        its = _bnp.asarray(getattr(row, 'ms2_normalized_intensities'), dtype=_bnp.float64)
        inst = str(getattr(row, 'instrument_type', 'timsTOF')) if hasattr(row, 'instrument_type') else 'timsTOF'
        if len(mzs) == 0 or len(its) == 0:
            continue
        bpi = float(getattr(row, 'base_peak_intensity', 1e4)) if hasattr(row, 'base_peak_intensity') else 1e4
        if not _bnp.isfinite(bpi) or bpi <= 0.0:
            bpi = 1e4
        spec_w = float(min(2.5, max(0.3, _bnp.log10(max(10.0, bpi)) / 4.0)))
        gmap = q_adduct_groups.setdefault(mid, {{}})
        gkey = (ion_int, add_canon)
        g = gmap.setdefault(
            gkey,
            {{
                'pmz_list': [],
                'add': add_canon or add_raw,
                'ion_mode': ion_int,
                'specs': [],
                'weights': [],
                'is_tims': ('tims' in inst.lower() or 'bruker' in inst.lower()),
                'quality': 0.0,
            }},
        )
        g['pmz_list'].append(pmz)
        g['specs'].append((mzs, its))
        g['weights'].append(spec_w)
        g['quality'] += spec_w * (float(min(len(mzs), 48)) + 0.1 * float(_bnp.sum(_bnp.clip(its, 0.0, None))))

    q_adduct_list = {{}}
    q_primary = {{}}
    q_observed_adducts = {{}}
    for mid, gmap in q_adduct_groups.items():
        ordered_keys = sorted(
            gmap.keys(),
            key=lambda k: (
                1 if k[1] in ('[M+H]+', '[M-H]-') and len(gmap[k]['specs']) >= 1 else 0,
                1 if gmap[k]['is_tims'] else 0,
                gmap[k]['quality'],
            ),
            reverse=True,
        )
        grp_recs = []
        for gk in ordered_keys[:3]:
            rec_g = dict(gmap[gk])
            rec_g['pmz'] = float(_bnp.median(_bnp.asarray(rec_g['pmz_list'], dtype=_bnp.float64)))
            grp_recs.append(rec_g)
        q_adduct_list[mid] = grp_recs
        q_primary[mid] = grp_recs[0]
        q_observed_adducts[mid] = [g['add'] for g in grp_recs]

    top_preds_by_mid = {{
        str(mid): [s.strip() for s in str(smis).split(';') if s.strip()][:3]
        for mid, smis in zip(sub['molecule_id'], sub['smiles'])
    }}
    conf_by_mid = {{
        str(mid): (
            1.0
            if max(float(lib_meta.get(str(mid), 0.0)), float(extlib_exact_meta.get(str(mid), 0.0))) >= 0.90
            else max(0.35, min(0.85, max(float(lib_meta.get(str(mid), 0.0)), float(extlib_exact_meta.get(str(mid), 0.0)))))
        )
        for mid in top_preds_by_mid
    }}

    # Cache parsed RDKit mols, InChIKey14, and tautomer_metric_key across low-lib queries
    all_rows_cands = {{}}
    mol_cache = {{}}
    ik14_cache = {{}}
    tk_cache = {{}}
    uniq_low_smis = set()
    for i in range(len(sub)):
        mid = str(sub.iloc[i]['molecule_id'])
        raw_cands = [c.strip() for c in str(sub.iloc[i]['smiles']).split(';') if c.strip()]
        cands = okm.validate_and_dedup_top25(raw_cands, top_n=25, lock_rank1=True)
        all_rows_cands[mid] = cands
        eff_lib = max(float(lib_meta.get(mid, 0.0)), float(extlib_exact_meta.get(mid, 0.0)))
        is_low = eff_lib < float(v18_cfg['lever_b_ultrams_uhead']['lib_max_lock'])
        for sm in cands:
            if is_low:
                uniq_low_smis.add(sm)
            if sm not in mol_cache:
                m_rd = Chem.MolFromSmiles(sm)
                mol_cache[sm] = m_rd
                if m_rd is not None:
                    try:
                        ik14_cache[sm] = Chem.MolToInchiKey(m_rd)[:14]
                    except Exception:
                        ik14_cache[sm] = ''
                    tk_cache[sm] = okm.tautomer_metric_key(m_rd) or ik14_cache[sm] or sm
                else:
                    tk_cache[sm] = okm.tautomer_metric_key(sm) or sm

    # Optional DreaMS v7-E2E inference (`d7_csi_z`, `d7_clip_z`)
    q_fp_logits, q_clip, smi_fp4096, smi_clip = {{}}, {{}}, {{}}, {{}}
    d7_log_pi = d7_log_1mpi = None
    dev_d7 = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d7_bundle = _v18_try_load_d7_v7(in_root, dev_d7)
    if d7_bundle is not None and uniq_low_smis:
        d7_bb, d7_hd, d7_log_pi, d7_l1mpi = d7_bundle
        d7_log_1mpi = d7_l1mpi
        spec_arrs, spec_mids = [], []
        for mid in all_rows_cands:
            eff_lib_d7 = max(float(lib_meta.get(mid, 0.0)), float(extlib_exact_meta.get(mid, 0.0)))
            if eff_lib_d7 >= float(v18_cfg['lever_b_ultrams_uhead']['lib_max_lock']):
                continue
            rec = q_primary.get(mid)
            if not rec:
                continue
            for qm_s, qi_s in rec['specs'][:4]:
                spec_arrs.append(_v18_d7_preprocess_spec(rec['pmz'], qm_s, qi_s))
                spec_mids.append(mid)
        if spec_arrs:
            sp_np = _bnp.stack(spec_arrs, axis=0)
            all_fp, all_cl = [], []
            with torch.no_grad():
                for b_i in range(0, len(sp_np), 64):
                    bt = torch.from_numpy(sp_np[b_i : b_i + 64]).to(dev_d7)
                    fp_l, cl_e = d7_hd.encode_spec(d7_bb(bt))
                    all_fp.append(fp_l.cpu().numpy())
                    all_cl.append(cl_e.cpu().numpy())
            fp_cat = _bnp.concatenate(all_fp, axis=0)
            cl_cat = _bnp.concatenate(all_cl, axis=0)
            acc_fp, acc_cl, cnt_d7 = {{}}, {{}}, {{}}
            for m_s, fv, cv in zip(spec_mids, fp_cat, cl_cat):
                acc_fp[m_s] = acc_fp.get(m_s, _bnp.zeros(4096, _bnp.float64)) + fv
                acc_cl[m_s] = acc_cl.get(m_s, _bnp.zeros(512, _bnp.float64)) + cv
                cnt_d7[m_s] = cnt_d7.get(m_s, 0) + 1
            for m_s, cnt_v in cnt_d7.items():
                q_fp_logits[m_s] = acc_fp[m_s] / float(cnt_v)
                vc = acc_cl[m_s] / float(cnt_v)
                q_clip[m_s] = vc / (_bnp.linalg.norm(vc) + 1e-12)

        uniq_list = sorted(uniq_low_smis)
        feats_d7 = _bnp.stack([compute_mol_features(mol_cache.get(sm) or sm, n_bits=4263) for sm in uniq_list], axis=0).astype(_bnp.float32)
        embs_d7 = []
        with torch.no_grad():
            for b_i in range(0, len(feats_d7), 512):
                embs_d7.append(d7_hd.encode_mol(torch.from_numpy(feats_d7[b_i : b_i + 512]).to(dev_d7)).cpu().numpy())
        emb_cat = _bnp.concatenate(embs_d7, axis=0) if embs_d7 else _bnp.zeros((0, 512), _bnp.float32)
        for idx_u, sm in enumerate(uniq_list):
            if mol_cache.get(sm) is not None:
                smi_fp4096[sm] = feats_d7[idx_u, :4096].astype(_bnp.float64)
                smi_clip[sm] = emb_cat[idx_u].astype(_bnp.float64)
        del d7_bb, d7_hd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Optional ISDB v5.0 natural-product spectral lookup
    isdb_lut = {{}}
    isdb_hits = sorted(in_root.rglob('isdb_spectra.parquet'), key=lambda p: len(str(p)))
    if isdb_hits and ik14_cache:
        try:
            import pyarrow.parquet as _pq

            ik_set = {{v for v in list(ik14_cache.values()) + list(tk_cache.values()) if v}}
            tbl = _pq.read_table(str(isdb_hits[0]), columns=['inchikey14', 'inchikey_file', 'polarity', 'mz', 'intensity']).to_pandas()
            tbl = tbl[tbl['inchikey14'].isin(ik_set) | tbl['inchikey_file'].isin(ik_set)]
            for r_is in tbl.itertuples(index=False):
                pol_is = str(getattr(r_is, 'polarity'))
                for k_ik in (str(getattr(r_is, 'inchikey14')), str(getattr(r_is, 'inchikey_file'))):
                    if k_ik in ik_set and (k_ik, pol_is) not in isdb_lut:
                        isdb_lut[(k_ik, pol_is)] = (getattr(r_is, 'mz'), getattr(r_is, 'intensity'))
            del tbl
        except Exception:
            isdb_lut = {{}}

    magma_eng = None
    magma_cache = {{}}
    frag_cache = {{}}
    try:
        magma_eng = okm.init_magma_engine(search_roots=(str(in_root), '/kaggle/input', '/tmp/casmi_tools'))
    except Exception:
        magma_eng = None

    # Optional FIORA OS v1.0.0 forward GNN MS/MS scoring (Phase 3.1: +0.0999 overall / +0.1127 [M-H]- ICE-blind!)
    fiora_out = {{}}
    fiora_cache_p = root / 'v18_fiora_scores.json'
    if fiora_cache_p.is_file():
        try:
            fiora_out = json.loads(fiora_cache_p.read_text(encoding='utf-8'))
        except Exception:
            fiora_out = {{}}
    else:
        fi_hits = sorted(in_root.rglob('fiora_score.py'), key=lambda p: len(str(p)))
        if fi_hits and all_rows_cands:
            try:
                fiora_cfg = v18_cfg.get('fiora_os_v1', {{}})
                fiora_lock = float(fiora_cfg.get('lib_max_lock', v18_cfg['lever_b_ultrams_uhead']['lib_max_lock']))
                fiora_budget = float(fiora_cfg.get('budget_s', 600.0))
                neg_mids, pos_mids, proxy_mids, f_cands_map = [], [], [], {{}}
                sup_neg = {{'[M-H]-', '[M]-'}}
                sup_pos = {{'[M+H]+', '[M]+'}}
                proxy_adds = {{'[M+NH4]+', '[M-H2O+H]+'}}
                for mid_f, c_list_f in all_rows_cands.items():
                    if len(c_list_f) < 2:
                        continue
                    eff_l_f = max(float(lib_meta.get(mid_f, 0.0)), float(extlib_exact_meta.get(mid_f, 0.0)))
                    if eff_l_f >= fiora_lock:
                        continue
                    adds_f = set(q_observed_adducts.get(mid_f, []))
                    if adds_f & sup_neg:
                        neg_mids.append(mid_f)
                        f_cands_map[mid_f] = c_list_f[:25]
                    elif adds_f & sup_pos:
                        pos_mids.append(mid_f)
                        f_cands_map[mid_f] = c_list_f[:25]
                    elif adds_f & proxy_adds:
                        proxy_mids.append(mid_f)
                        f_cands_map[mid_f] = c_list_f[:25]
                te_fiora = te
                if proxy_mids:
                    proxy_rows = []
                    proxy_set = set(proxy_mids)
                    for r_px in te[te['molecule_id'].isin(proxy_set)].itertuples(index=False):
                        add_px = okm.normalize_adduct_name(str(getattr(r_px, 'adduct') or '')) or str(getattr(r_px, 'adduct') or '')
                        if add_px not in proxy_adds:
                            continue
                        pmz_px = float(getattr(r_px, 'precursor_mz'))
                        m_neut = (pmz_px - 18.03382555) if add_px == '[M+NH4]+' else (pmz_px + 18.010565 - 1.00727647)
                        p_mh = m_neut + 1.00727647
                        cut_px = p_mh - 1.5
                        mzs_px = _bnp.asarray(getattr(r_px, 'ms2_mzs'), dtype=_bnp.float64)
                        its_px = _bnp.asarray(getattr(r_px, 'ms2_normalized_intensities'), dtype=_bnp.float64)
                        kp_px = (mzs_px > 0.0) & (mzs_px < cut_px) & (its_px > 0.0)
                        if _bnp.any(kp_px):
                            row_d = r_px._asdict()
                            row_d['adduct'] = '[M+H]+'
                            row_d['precursor_mz'] = float(p_mh)
                            row_d['ms2_mzs'] = mzs_px[kp_px].tolist()
                            row_d['ms2_normalized_intensities'] = its_px[kp_px].tolist()
                            if 'ionization_mode' in row_d:
                                row_d['ionization_mode'] = 'positive'
                            proxy_rows.append(row_d)
                    if proxy_rows:
                        te_fiora = pd.concat([te, pd.DataFrame(proxy_rows)], ignore_index=True)
                    else:
                        proxy_mids = []
                ordered_f_cands = {{m_k: f_cands_map[m_k] for m_k in (neg_mids + pos_mids + proxy_mids)}}
                if ordered_f_cands:
                    import sys as _f_sys
                    fi_dir = str(fi_hits[0].parent)
                    if fi_dir not in _f_sys.path:
                        _f_sys.path.insert(0, fi_dir)
                    import fiora_score as _fs
                    _f_dev = 'cuda' if torch.cuda.is_available() else 'cpu'
                    _fs.setup(device=_f_dev)
                    fiora_out = _fs.score_candidates(
                        te_fiora,
                        ordered_f_cands,
                        max_cands=25,
                        log_every=25,
                        deadline=time.time() + fiora_budget,
                        checkpoint_path=str(fiora_cache_p),
                    ) or {{}}
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
            except Exception as _fiora_err:
                print(f'[titan-v18 FIORA] skipped gracefully: {{_fiora_err}}', flush=True)
                fiora_out = {{}}

    def _v18_lookup_mol_raw_and_z(mol_id_s, raw_dict, cand_list):
        m_raw = raw_dict.get(mol_id_s)
        n_c = len(cand_list)
        if not isinstance(m_raw, dict) or not m_raw or n_c == 0:
            return _bnp.zeros(n_c, dtype=_bnp.float64), _bnp.zeros(n_c, dtype=_bnp.float64)
        tk_lut = {{}}
        for ks, vs in m_raw.items():
            if vs is None:
                continue
            try:
                fv = float(vs)
            except Exception:
                continue
            if not _bnp.isfinite(fv):
                continue
            tk_lut[ks] = fv
            tks = okm.tautomer_metric_key(ks)
            if tks and tks not in tk_lut:
                tk_lut[tks] = fv
        arr = _bnp.zeros(n_c, dtype=_bnp.float64)
        msk = _bnp.zeros(n_c, dtype=bool)
        for idx_c, sc in enumerate(cand_list):
            tks = okm.tautomer_metric_key(sc) or sc
            v_hit = tk_lut.get(sc, tk_lut.get(tks))
            if v_hit is not None:
                arr[idx_c] = float(v_hit)
                msk[idx_c] = True
        raw_out = _bnp.where(msk, _bnp.clip(arr, 0.0, 1.0), 0.0)
        z_out = (
            okm.compute_intra_query_features(arr, msk)['z']
            if int(_bnp.sum(msk)) >= 2 and float(_bnp.ptp(arr[msk])) > 1e-8
            else _bnp.zeros(n_c, dtype=_bnp.float64)
        )
        return raw_out, z_out

    def _v18_lookup_mol_scores(mol_id_s, raw_dict, cand_list):
        return _v18_lookup_mol_raw_and_z(mol_id_s, raw_dict, cand_list)[1]

    subform_gate = {{}}
    n_locked = n_scored = n_changed = n_r1_unlocked = 0
    new_sub = sub.copy()
    t_mg_start = time.time()
    MAGMA_TIME_BUDGET_S = 300.0

    for i in range(len(new_sub)):
        mol = str(new_sub.iloc[i]['molecule_id'])
        cands = all_rows_cands.get(mol, [])
        if not cands:
            continue

        rec = q_primary.get(mol)
        if rec is None or not rec['specs']:
            subform_gate[mol] = 0.0
            new_sub.at[i, 'smiles'] = ';'.join(cands)
            continue

        pmz = float(rec['pmz'])
        adduct_str = str(rec['add']).strip()
        ion_mode_int = int(rec['ion_mode'])
        ion_mode_str = 'neg' if ion_mode_int < 0 else 'pos'
        ppm_drift = -1.5 if rec['is_tims'] else 0.0
        pmz_cal = pmz * (1.0 + ppm_drift * 1e-6)
        merged_mz, merged_it, merged_repro = okm.merge_multi_ce_with_repro(
            rec['specs'],
            precursor_mz=pmz,
            max_peaks=48,
            timstof_ppm_corr=ppm_drift,
            deisotope=True,
            quality_weights=rec.get('weights'),
        )
        m2_strength = max((okm.detect_isotope_m2_signature(rm_s, ri_s) for rm_s, ri_s in rec['specs'][:4]), default=0.0)
        lib_max = max(float(lib_meta.get(mol, 0.0)), float(extlib_exact_meta.get(mol, 0.0)))

        sf_list = [
            okm.score_subformula_feasibility(
                mol_cache.get(s) or s,
                precursor_mz=pmz_cal,
                ms2_mzs=merged_mz,
                ms2_intens=merged_it,
                ion_mode=ion_mode_int,
                tol_ppm=12.0,
                adduct=adduct_str,
                repro_counts=merged_repro,
            )
            for s in cands
        ]
        r1_unexp = float(sf_list[0]['unexplained_major']) if sf_list else 0.0
        subform_gate[mol] = r1_unexp

        if lib_max >= float(v18_cfg['lever_b_ultrams_uhead']['lib_max_lock']):
            n_locked += 1
            new_sub.at[i, 'smiles'] = ';'.join(cands)
            continue

        n = len(cands)
        # 1. Multi-adduct UltraMS U-head orthogonal CPU fp32 score + secondary-adduct physics/cleavage
        adduct_specs_u = [(pmz_cal, merged_mz, merged_it, ion_mode_int, bool(rec['is_tims']), float(rec['quality']))]
        grp_list = q_adduct_list.get(mol, [])
        sec_sf_acc = _bnp.zeros(n, dtype=_bnp.float64)
        sec_sf_w = 0.0
        sec_fe_acc = _bnp.zeros(n, dtype=_bnp.float64)
        sec_fe_w = 0.0
        sec_pg_acc = _bnp.zeros(n, dtype=_bnp.float64)
        sec_pg_w = 0.0
        for g_sec in grp_list[1:3]:
            pmz_s = float(g_sec['pmz'])
            drift_s = -1.5 if g_sec['is_tims'] else 0.0
            smz_s, sit_s, srepro_s = okm.merge_multi_ce_with_repro(
                g_sec['specs'],
                precursor_mz=pmz_s,
                max_peaks=48,
                timstof_ppm_corr=drift_s,
                deisotope=True,
                quality_weights=g_sec.get('weights'),
            )
            if len(smz_s) > 0:
                pmz_s_cal = pmz_s * (1.0 + drift_s * 1e-6)
                adduct_specs_u.append((pmz_s_cal, smz_s, sit_s, int(g_sec['ion_mode']), bool(g_sec['is_tims']), float(g_sec['quality'])))
                if len(smz_s) >= 3:
                    w_sec = max(0.2, float(g_sec['quality'])) * (float(v18_cfg['tims_config']['tims_w']) if g_sec['is_tims'] else 1.0)
                    add_s_str = str(g_sec['add']).strip()
                    cur_sf = _bnp.asarray(
                        [
                            okm.score_subformula_feasibility(
                                mol_cache.get(s) or s,
                                precursor_mz=pmz_s_cal,
                                ms2_mzs=smz_s,
                                ms2_intens=sit_s,
                                ion_mode=int(g_sec['ion_mode']),
                                tol_ppm=12.0,
                                adduct=add_s_str,
                                repro_counts=srepro_s,
                            )['subform_score']
                            for s in cands
                        ],
                        dtype=_bnp.float64,
                    )
                    cur_fe = _bnp.asarray(
                        [
                            okm.score_bond_cleavage_evidence(
                                mol_cache.get(s) or s,
                                precursor_mz=pmz_s_cal,
                                ms2_mzs=smz_s,
                                ms2_intens=sit_s,
                                ion_mode=int(g_sec['ion_mode']),
                                adduct=add_s_str,
                                tol_ppm=12.0,
                            ).get('frag_ev_asym', 0.0)
                            for s in cands
                        ],
                        dtype=_bnp.float64,
                    )
                    cur_pg, _ = okm.compute_formula_posterior(
                        cands,
                        precursor_mz=pmz_s,
                        adduct=add_s_str,
                        subform_scores=cur_sf,
                        timstof_ppm_corr=drift_s,
                    )
                    sec_sf_acc += w_sec * cur_sf
                    sec_sf_w += w_sec
                    sec_fe_acc += w_sec * cur_fe
                    sec_fe_w += w_sec
                    sec_pg_acc += w_sec * cur_pg
                    sec_pg_w += w_sec
        sec_sf_scores = (sec_sf_acc / sec_sf_w) if sec_sf_w > 0.0 else None
        sec_fe_scores = (sec_fe_acc / sec_fe_w) if sec_fe_w > 0.0 else None
        sec_prec_gauss = (sec_pg_acc / sec_pg_w) if sec_pg_w > 0.0 else None

        u_raw, u_z, multi_add_u_z = score_multi_adduct_ultrams(u_scorer, cands, adduct_specs_u, timstof_ppm_corr=0.0)
        if len(adduct_specs_u) >= 2:
            has_sec_sf = sec_sf_scores is not None and float(_bnp.ptp(sec_sf_scores)) > 1e-8
            has_sec_fe = sec_fe_scores is not None and float(_bnp.ptp(sec_fe_scores)) > 1e-8
            if has_sec_sf and has_sec_fe:
                multi_adduct_z = _v18_zscore(0.55 * multi_add_u_z + 0.25 * _v18_zscore(sec_sf_scores) + 0.20 * _v18_zscore(sec_fe_scores))
            elif has_sec_sf:
                multi_adduct_z = _v18_zscore(0.65 * multi_add_u_z + 0.35 * _v18_zscore(sec_sf_scores))
            elif has_sec_fe:
                multi_adduct_z = _v18_zscore(0.75 * multi_add_u_z + 0.25 * _v18_zscore(sec_fe_scores))
            else:
                multi_adduct_z = multi_add_u_z
        else:
            multi_adduct_z = _bnp.zeros(n, dtype=_bnp.float64)

        # 2. Subformula feasibility + MDR cascade + multi-CE consistency + formula posterior
        sub_scores = _bnp.asarray([x['subform_score'] for x in sf_list], dtype=_bnp.float64)
        neg_unexp = _bnp.asarray([-x['unexplained_major'] for x in sf_list], dtype=_bnp.float64)
        sub_rel_cov = _bnp.asarray([x['subform_rel_cov'] for x in sf_list], dtype=_bnp.float64)
        sub_tight5 = _bnp.asarray([x['subform_tight_5ppm'] for x in sf_list], dtype=_bnp.float64)
        sub_mdr = _bnp.asarray([x['subform_mdr_score'] for x in sf_list], dtype=_bnp.float64)
        repro_cov = _bnp.asarray([x['multi_ce_repro_cov'] for x in sf_list], dtype=_bnp.float64)
        mce_cons = _bnp.asarray(
            [
                okm.score_multi_ce_consistency(
                    mol_cache.get(s) or s,
                    precursor_mz=pmz,
                    spectra=rec['specs'],
                    ion_mode=ion_mode_int,
                    tol_ppm=12.0,
                    adduct=adduct_str,
                    timstof_ppm_corr=ppm_drift,
                )
                for s in cands
            ],
            dtype=_bnp.float64,
        )

        adduct_mz_pairs = [
            (float(g_a['pmz']), str(g_a['add']).strip(), float(g_a['quality']), -1.5 if g_a['is_tims'] else 0.0)
            for g_a in grp_list
        ]
        multi_adduct_ppm_gauss = okm.compute_multi_adduct_ppm_gauss(cands, adduct_mz_pairs)

        ertl_np = _bnp.zeros(n, dtype=_bnp.float64)
        neg_sa = _bnp.zeros(n, dtype=_bnp.float64)
        esi_pol = _bnp.zeros(n, dtype=_bnp.float64)
        nl_comb = _bnp.zeros(n, dtype=_bnp.float64)
        add_chem = _bnp.zeros(n, dtype=_bnp.float64)
        obs_adds = q_observed_adducts.get(mol, [adduct_str])
        for k, smi in enumerate(cands):
            m_obj = mol_cache.get(smi)
            if m_obj is not None:
                np_v, sa_v = okm.ertl_np_and_sa(m_obj)
                ertl_np[k] = float(np_v)
                neg_sa[k] = -float(sa_v)
                esi_pol[k] = float(okm.ionizable_polarity_score(m_obj, ion_mode_str))
            try:
                add_chem[k] = float(okm.score_adduct_chemical_prior(m_obj or smi, obs_adds))
            except Exception:
                pass
            try:
                nl_comb[k] = float(
                    okm.score_neutral_loss_specificity(
                        m_obj or smi, pmz_cal, merged_mz, merged_it, timstof_ppm_corr=0.0
                    ).get('nl_combined', 0.0)
                )
            except Exception:
                pass
        p2p_obs = okm.extract_p2p_nl_obs(merged_mz, merged_it, top_n=20, tol_da=0.012)
        p2p_raw_vec = _bnp.asarray(
            [float(okm.score_p2p_nl_diffs(mol_cache.get(s) or s, p2p_obs)) for s in cands] if p2p_obs else [0.0] * n,
            dtype=_bnp.float64,
        )
        p2p_nl_z = _v18_zscore(p2p_raw_vec) if float(_bnp.ptp(p2p_raw_vec)) > 1e-8 else _bnp.zeros(n, dtype=_bnp.float64)
        p2p_nl_raw = _bnp.clip(_bnp.nan_to_num(p2p_raw_vec, nan=0.0), -3.0, 3.0)
        iso_m2 = okm.compute_isotope_m2_match(cands, m2_strength)

        # 2b. Topological <=2-bond Cleavage EvidenceRank + Ring RDA + Complementary Pairs / Entropy / Specificity
        frag_ev_asym = _bnp.zeros(n, dtype=_bnp.float64)
        frag_ev_comp_cov = _bnp.zeros(n, dtype=_bnp.float64)
        frag_ev_spec = _bnp.zeros(n, dtype=_bnp.float64)
        for k, smi in enumerate(cands):
            try:
                m_obj_f = mol_cache.get(smi) or smi
                ck_f = okm.tautomer_metric_key(m_obj_f) or smi
                fe_res = okm.score_bond_cleavage_evidence(
                    m_obj_f,
                    precursor_mz=pmz_cal,
                    ms2_mzs=merged_mz,
                    ms2_intens=merged_it,
                    ion_mode=ion_mode_int,
                    adduct=adduct_str,
                    tol_ppm=12.0,
                    frag_cache=frag_cache,
                    cache_key=ck_f,
                )
                frag_ev_asym[k] = float(fe_res.get('frag_ev_asym', 0.0))
                frag_ev_comp_cov[k] = float(fe_res.get('frag_ev_comp_cov', 0.0))
                frag_ev_spec[k] = float(fe_res.get('frag_ev_spec', 0.0))
            except Exception:
                pass
        frag_ev_z = _v18_zscore(frag_ev_asym) if float(_bnp.ptp(frag_ev_asym)) > 1e-8 else _bnp.zeros(n, dtype=_bnp.float64)
        frag_ev_spec_z = _v18_zscore(frag_ev_spec) if float(_bnp.ptp(frag_ev_spec)) > 1e-8 else _bnp.zeros(n, dtype=_bnp.float64)

        # 3. Lever A DreaMS-725k alignment lookup (masked so out-of-pool cands stay neutral 0.0) + Multi-Expert Formula Posterior
        d_map = dreams_meta.get(mol, {{}})
        d_raw = _bnp.asarray([float(d_map.get(okm.tautomer_metric_key(s) or '', -1.0)) for s in cands], dtype=_bnp.float64)
        d_msk = d_raw > -0.5
        dreams_z = (
            okm.compute_intra_query_features(d_raw, d_msk)['z']
            if int(_bnp.sum(d_msk)) >= 2 and float(_bnp.ptp(d_raw[d_msk])) > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )

        prec_gauss, form_post = okm.compute_formula_posterior(
            cands,
            precursor_mz=pmz,
            adduct=adduct_str,
            subform_scores=sub_scores,
            expert_priors=(0.45 * u_z + 0.30 * dreams_z + 0.25 * frag_ev_z),
            timstof_ppm_corr=ppm_drift,
        )
        if sec_prec_gauss is not None and len(sec_prec_gauss) == n:
            prec_gauss = 0.70 * prec_gauss + 0.30 * sec_prec_gauss

        # 4. DreaMS v7-E2E (`d7_csi_z`, `d7_clip_z`) with valid-SMILES mask
        d7_csi = _bnp.zeros(n, dtype=_bnp.float64)
        d7_cl = _bnp.zeros(n, dtype=_bnp.float64)
        d7_msk = _bnp.zeros(n, dtype=bool)
        if mol in q_fp_logits and d7_log_pi is not None and d7_log_1mpi is not None:
            p_q = 1.0 / (1.0 + _bnp.exp(-_bnp.clip(q_fp_logits[mol], -20.0, 20.0)))
            p_q = _bnp.clip(p_q, 1e-4, 1.0 - 1e-4)
            w1_d7 = _bnp.log(p_q) - d7_log_pi
            w0_d7 = _bnp.log(1.0 - p_q) - d7_log_1mpi
            cl_q = q_clip[mol]
            for k, smi in enumerate(cands):
                fp_s = smi_fp4096.get(smi)
                if fp_s is not None:
                    d7_csi[k] = float(_bnp.dot(fp_s, w1_d7) + _bnp.dot(1.0 - fp_s, w0_d7))
                    d7_cl[k] = float(_bnp.dot(smi_clip[smi], cl_q))
                    d7_msk[k] = True
        d7_csi_z = (
            okm.compute_intra_query_features(d7_csi, d7_msk)['z']
            if int(_bnp.sum(d7_msk)) >= 2 and float(_bnp.ptp(d7_csi[d7_msk])) > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )
        d7_clip_z = (
            okm.compute_intra_query_features(d7_cl, d7_msk)['z']
            if int(_bnp.sum(d7_msk)) >= 2 and float(_bnp.ptp(d7_cl[d7_msk])) > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )

        # 5. ISDB v5.0 (`isdb_cos_z`, `isdb_ent_sim`) with preprocessed drift-corrected query + sorted ref peaks
        isdb_cos = _bnp.zeros(n, dtype=_bnp.float64)
        isdb_ent = _bnp.zeros(n, dtype=_bnp.float64)
        if isdb_lut:
            isdb_q_prep = []
            for g_rec in q_adduct_groups.get(mol, {{}}).values():
                pol_g = 'neg' if g_rec['ion_mode'] < 0 else 'pos'
                drift_g = -1.5 if g_rec['is_tims'] else 0.0
                pmz_g = float(g_rec['pmz_list'][0])
                pmz_g_cal = pmz_g * (1.0 + drift_g * 1e-6)
                prep_specs = []
                for qm_g, qi_g in g_rec['specs'][:2]:
                    cm_g, ci_g = okm.preprocess_ms2_peaks(qm_g, qi_g, pmz_g, timstof_ppm_corr=drift_g, max_peaks=48)
                    if len(cm_g) > 0:
                        prep_specs.append((cm_g, ci_g))
                if prep_specs:
                    isdb_q_prep.append((pol_g, pmz_g_cal, prep_specs))
            isdb_ref_prep = {{}}
            for k, smi in enumerate(cands):
                ik_c = ik14_cache.get(smi, '')
                tk_c = tk_cache.get(smi, '')
                if not ik_c and not tk_c:
                    continue
                best_c = 0.0
                best_e = 0.0
                for pol_g, pmz_g_cal, prep_specs in isdb_q_prep:
                    ref_k = (ik_c, pol_g) if (ik_c and (ik_c, pol_g) in isdb_lut) else ((tk_c, pol_g) if tk_c else None)
                    ref = isdb_lut.get(ref_k) if ref_k else None
                    if ref is not None:
                        rp = isdb_ref_prep.get(ref_k)
                        if rp is None:
                            rm_p, ri_p = okm.preprocess_ms2_peaks(
                                ref[0], ref[1], pmz_g_cal, remove_precursor_da=0.0, timstof_ppm_corr=0.0, max_peaks=64
                            )
                            rp = (rm_p, ri_p)
                            isdb_ref_prep[ref_k] = rp
                        if len(rp[0]) > 0:
                            for cm_g, ci_g in prep_specs:
                                best_c = max(best_c, _v18_isdb_weighted_cosine(cm_g, ci_g, rp[0], rp[1], pmz_g_cal))
                                best_e = max(best_e, float(okm.spectral_entropy_similarity(cm_g, ci_g, rp[0], rp[1])))
                isdb_cos[k] = best_c
                isdb_ent[k] = best_e
        isdb_cos_z = _v18_zscore(isdb_cos) if float(_bnp.max(isdb_cos)) > 1e-8 else _bnp.zeros(n, dtype=_bnp.float64)

        # 6. Contrastive Isomer Judge (diagnostics: neutral losses + low-m/z product ions, zero double-shift)
        try:
            cis_raw = _bnp.asarray(
                okm.score_contrastive_isomers(
                    cands, pmz_cal, merged_mz, merged_it, top_n=min(12, n), timstof_ppm_corr=0.0, mol_cache=mol_cache
                ),
                dtype=_bnp.float64,
            )
        except Exception:
            cis_raw = _bnp.zeros(n, dtype=_bnp.float64)
        cis_mask = _bnp.abs(cis_raw) > 1e-6
        cis_z = okm.compute_intra_query_features(cis_raw, cis_mask, clip_z=2.5)['z'] if _bnp.any(cis_mask) else _bnp.zeros(n, dtype=_bnp.float64)

        # 7. ExtLib N12 analogues, unconditional asymmetric core Tversky, gated biochem derivatives, & Test MolNet + DreaMS Congener Network
        a_items = ana_meta.get(mol, [])
        if a_items:
            ana_vec, ana_cons_vec = okm.score_candidates_by_analogues_n12(cands, a_items, max_analogues=12)
            core_tv_vec = okm.score_candidates_core_tversky(cands, a_items, max_analogues=12)
        else:
            ana_vec = _bnp.zeros(n, dtype=_bnp.float64)
            ana_cons_vec = _bnp.zeros(n, dtype=_bnp.float64)
            core_tv_vec = _bnp.zeros(n, dtype=_bnp.float64)
        ana_stats = okm.compute_intra_query_features(ana_vec, ana_vec > 0.0) if float(_bnp.max(ana_vec)) > 1e-8 else None
        ana_n12_cons_z = (
            okm.compute_intra_query_features(ana_cons_vec, ana_cons_vec > 0.0)['z']
            if float(_bnp.max(ana_cons_vec)) > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )
        core_tversky_z = (
            okm.compute_intra_query_features(core_tv_vec, core_tv_vec > 0.0)['z']
            if int(_bnp.sum(core_tv_vec > 0.0)) >= 2 and float(_bnp.ptp(core_tv_vec[core_tv_vec > 0.0])) > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )

        bio_mcs = _bnp.zeros(n, dtype=_bnp.float64)
        bio_hit = _bnp.zeros(n, dtype=_bnp.float64)
        if a_items and len(merged_mz) >= 6:
            try:
                q_nm = okm.neutral_mass_from_adduct(pmz, adduct_str, timstof_ppm_corr=ppm_drift)
                bio_out = okm.score_candidates_by_biochem_derivatives(
                    cands,
                    a_items,
                    query_neutral_mass=q_nm,
                    min_analogue_cos=0.50,
                    min_analogue_peaks=4,
                    mol_cache=mol_cache,
                )
                bio_mcs = _bnp.asarray(bio_out.get('biochem_mcs_score', bio_mcs), dtype=_bnp.float64)
                bio_hit = _bnp.asarray(bio_out.get('biochem_hit', bio_hit), dtype=_bnp.float64)
            except Exception:
                pass

        mn_vec = _bnp.zeros(n, dtype=_bnp.float64)
        if mol in mn_meta and top_preds_by_mid:
            try:
                mn_vec = _bnp.asarray(
                    okm.propagate_network_consensus(mol, cands, mn_meta, top_preds_by_mid, conf_by_mid=conf_by_mid, kernel_power=2.0),
                    dtype=_bnp.float64,
                )
            except Exception:
                mn_vec = _bnp.zeros(n, dtype=_bnp.float64)

        dreams_mn_vec = _bnp.zeros(n, dtype=_bnp.float64)
        if mol in dreams_mn_meta and top_preds_by_mid:
            try:
                dreams_mn_vec = _bnp.asarray(
                    okm.propagate_network_consensus(mol, cands, dreams_mn_meta, top_preds_by_mid, conf_by_mid=conf_by_mid, kernel_power=2.0),
                    dtype=_bnp.float64,
                )
            except Exception:
                dreams_mn_vec = _bnp.zeros(n, dtype=_bnp.float64)
        dreams_molnet_z = (
            _v18_zscore(dreams_mn_vec)
            if float(_bnp.max(dreams_mn_vec)) > 1e-8 and float(_bnp.ptp(dreams_mn_vec)) > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )

        # 7b. Same-run ICEBERG, GLACIER, FIORA OS v1.0.0, and Analog LGB consensus
        ice_cos_z = _v18_lookup_mol_scores(mol, ice_out, cands)
        gl_cos_z = _v18_lookup_mol_scores(mol, gl_out, cands)
        fiora_raw_vec, fiora_cos_z = _v18_lookup_mol_raw_and_z(mol, fiora_out, cands)
        algb_raw = _bnp.zeros(n, dtype=_bnp.float64)
        algb_mask = _bnp.zeros(n, dtype=bool)
        ac_entry = ana_cands_meta.get(mol)
        if isinstance(ac_entry, dict) and isinstance(ac_entry.get('cands'), dict):
            ac_map = ac_entry['cands']
            for idx_c, sc in enumerate(cands):
                ik_s = ik14_cache.get(sc, '')
                tk_s = tk_cache.get(sc, okm.tautomer_metric_key(sc) or '')
                v_a = ac_map.get(ik_s, ac_map.get(tk_s))
                if v_a is not None:
                    try:
                        fv_a = float(v_a)
                        if _bnp.isfinite(fv_a):
                            algb_raw[idx_c] = fv_a
                            algb_mask[idx_c] = True
                    except Exception:
                        pass
        analog_lgb_z = (
            okm.compute_intra_query_features(algb_raw, algb_mask)['z']
            if int(_bnp.sum(algb_mask)) >= 2 and float(_bnp.ptp(algb_raw[algb_mask])) > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )

        # 7c. Multi-tower frozen neural consensus (vt_lists + neural_candidate_features + outsider_neural_features) & engine agreement
        vt_raw_vec = _bnp.zeros(n, dtype=_bnp.float64)
        vt_mask = _bnp.zeros(n, dtype=bool)
        ncf_raw_vec = _bnp.zeros(n, dtype=_bnp.float64)
        ncf_mask = _bnp.zeros(n, dtype=bool)
        nstd_raw_vec = _bnp.zeros(n, dtype=_bnp.float64)
        nstd_mask = _bnp.zeros(n, dtype=bool)
        ev_rr_vec = _bnp.zeros(n, dtype=_bnp.float64)
        ev_has = False
        for idx_c, sc in enumerate(cands):
            ik_s = ik14_cache.get(sc, '')
            tk_s = tk_cache.get(sc, okm.tautomer_metric_key(sc) or '')
            v_hit = None
            for cand_k in (tk_s, ik_s, sc):
                if cand_k and (mol, cand_k) in vt_map:
                    v_hit = vt_map[(mol, cand_k)]
                    break
            for cand_k in (tk_s, ik_s, sc):
                if cand_k and (mol, cand_k) in neur_map:
                    fn_v = float(neur_map[(mol, cand_k)])
                    v_hit = fn_v if v_hit is None else (0.60 * float(v_hit) + 0.40 * fn_v)
                    break
            if v_hit is not None and _bnp.isfinite(float(v_hit)):
                vt_raw_vec[idx_c] = float(v_hit)
                vt_mask[idx_c] = True
            for cand_k in (tk_s, ik_s, sc):
                if cand_k and (mol, cand_k) in neur_cos_fp_map:
                    ncf_raw_vec[idx_c] = float(neur_cos_fp_map[(mol, cand_k)])
                    ncf_mask[idx_c] = True
                    break
            for cand_k in (tk_s, ik_s, sc):
                if cand_k and (mol, cand_k) in neur_std_map:
                    nstd_raw_vec[idx_c] = float(neur_std_map[(mol, cand_k)])
                    nstd_mask[idx_c] = True
                    break
            for cand_k in (tk_s, ik_s, sc):
                if cand_k and (mol, cand_k) in ev_agree_map:
                    ev_rr_vec[idx_c] = float(ev_agree_map[(mol, cand_k)])
                    ev_has = True
                    break
        vt_neural_z = (
            okm.compute_intra_query_features(vt_raw_vec, vt_mask)['z']
            if int(_bnp.sum(vt_mask)) >= 2 and float(_bnp.ptp(vt_raw_vec[vt_mask])) > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )
        neural_cos_fp_z = (
            okm.compute_intra_query_features(ncf_raw_vec, ncf_mask)['z']
            if int(_bnp.sum(ncf_mask)) >= 2 and float(_bnp.ptp(ncf_raw_vec[ncf_mask])) > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )
        neg_neural_std_z = (
            okm.compute_intra_query_features(nstd_raw_vec, nstd_mask)['z']
            if int(_bnp.sum(nstd_mask)) >= 2 and float(_bnp.ptp(nstd_raw_vec[nstd_mask])) > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )
        _eng_parts = [
            (0.32, ice_cos_z),
            (0.28, gl_cos_z),
            (0.26, fiora_cos_z),
            (0.14, analog_lgb_z),
        ]
        _eng_act = [(w_e, v_e) for w_e, v_e in _eng_parts if float(_bnp.ptp(v_e)) > 1e-8]
        _eng_wsum = sum(w_e for w_e, _ in _eng_act)
        _eng_blend = (
            sum((w_e / _eng_wsum) * _bnp.tanh(v_e) for w_e, v_e in _eng_act)
            if _eng_wsum > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )
        eng_agree_raw = ev_rr_vec + 0.35 * _eng_blend
        base_engine_agree_z = (
            _v18_zscore(eng_agree_raw)
            if (ev_has or float(_bnp.ptp(eng_agree_raw)) > 1e-8) and float(_bnp.ptp(eng_agree_raw)) > 1e-8
            else _bnp.zeros(n, dtype=_bnp.float64)
        )

        # 8. Real multi-CE spectral entropy consistency + ISDB/FIORA entropy
        ent_sim = _bnp.zeros(n, dtype=_bnp.float64)
        if len(rec['specs']) >= 2 and len(merged_mz) > 0:
            r0_m, r0_i = rec['specs'][0]
            base_ent = float(okm.spectral_entropy_similarity(merged_mz, merged_it, r0_m, r0_i))
            ent_sim = _bnp.clip(base_ent * (0.4 + 0.6 * sub_scores), 0.0, 1.0)
        if float(_bnp.max(isdb_ent)) > 0.0:
            ent_sim = _bnp.maximum(ent_sim, isdb_ent)
        if float(_bnp.max(fiora_raw_vec)) > 0.0:
            ent_sim = _bnp.maximum(ent_sim, fiora_raw_vec)

        # 9. MAGMa fragment score (300s global budget, up to 15 candidates)
        mg_raw = _bnp.zeros(n, dtype=_bnp.float64)
        mg_top5_miss = _bnp.zeros(n, dtype=_bnp.float64)
        if magma_eng is not None and len(merged_mz) >= 2 and (time.time() - t_mg_start) < MAGMA_TIME_BUDGET_S:
            for k, smi in enumerate(cands[:15]):
                try:
                    m_rd = mol_cache.get(smi) or Chem.MolFromSmiles(smi)
                    if m_rd is None:
                        continue
                    res_m = okm.score_mol_magma_asymmetric(
                        magma_eng,
                        Chem.MolToMolBlock(m_rd),
                        ion_mode_int,
                        merged_mz,
                        merged_it,
                        pmz_cal,
                        frag_cache=magma_cache,
                        cache_key=okm.tautomer_metric_key(m_rd) or smi,
                    )
                    if isinstance(res_m, dict):
                        mg_raw[k] = float(res_m.get('asymmetric_score', 0.0))
                        mg_top5_miss[k] = float(res_m.get('top5_unexplained_frac', 0.0))
                except Exception:
                    pass
        mg_stats = okm.compute_intra_query_features(mg_raw, mg_raw > 0.0) if float(_bnp.max(mg_raw)) > 1e-8 else None

        # 10. Tanimoto consensus intra-query (base-anchored + multi-expert anchored)
        base_inv = 1.0 / (_bnp.arange(1, n + 1, dtype=_bnp.float64) + 2.0)
        try:
            _, tan_raw = okm.tanimoto_consensus_rerank(cands, base_inv, lock_rank1=False)
            tan_z = _v18_zscore(tan_raw)
        except Exception:
            tan_z = _bnp.zeros(n, dtype=_bnp.float64)
        try:
            expert_prior_tan = 0.35 * _v18_zscore(base_inv) + 0.25 * u_z + 0.15 * dreams_z + 0.15 * fiora_cos_z + 0.10 * _v18_zscore(sub_scores)
            _, tan_exp_raw = okm.tanimoto_consensus_rerank(cands, expert_prior_tan, lock_rank1=False)
            tan_expert_cons_z = _v18_zscore(tan_exp_raw)
        except Exception:
            tan_expert_cons_z = tan_z

        # 11. Leave-One-Expert-Out rank stability across active orthogonal experts
        expert_cols = [base_inv, u_z, sub_scores, dreams_z]
        if float(_bnp.ptp(frag_ev_z)) > 1e-6:
            expert_cols.append(frag_ev_z)
        if float(_bnp.ptp(frag_ev_spec_z)) > 1e-6:
            expert_cols.append(frag_ev_spec_z)
        if float(_bnp.ptp(frag_ev_comp_cov)) > 1e-6:
            expert_cols.append(_v18_zscore(frag_ev_comp_cov))
        if float(_bnp.ptp(d7_csi_z + d7_clip_z)) > 1e-6:
            expert_cols.append(0.7 * d7_csi_z + 0.3 * d7_clip_z)
        if float(_bnp.max(isdb_cos)) > 1e-6:
            expert_cols.append(isdb_cos_z)
        if float(_bnp.max(ana_vec)) > 1e-6:
            expert_cols.append(_v18_zscore(ana_vec))
        if float(_bnp.ptp(core_tversky_z)) > 1e-6:
            expert_cols.append(core_tversky_z)
        if float(_bnp.max(_bnp.abs(mg_raw))) > 1e-6:
            expert_cols.append(_v18_zscore(mg_raw))
        if float(_bnp.ptp(cis_raw)) > 1e-6:
            expert_cols.append(_bnp.clip(cis_raw, -3.0, 3.0))
        if float(_bnp.ptp(p2p_nl_z)) > 1e-6:
            expert_cols.append(p2p_nl_z)
        if float(_bnp.ptp(ice_cos_z)) > 1e-6:
            expert_cols.append(ice_cos_z)
        if float(_bnp.ptp(gl_cos_z)) > 1e-6:
            expert_cols.append(gl_cos_z)
        if float(_bnp.ptp(fiora_cos_z)) > 1e-6:
            expert_cols.append(fiora_cos_z)
        if float(_bnp.ptp(analog_lgb_z)) > 1e-6:
            expert_cols.append(analog_lgb_z)
        if float(_bnp.ptp(multi_adduct_z)) > 1e-6:
            expert_cols.append(multi_adduct_z)
        if float(_bnp.ptp(base_engine_agree_z)) > 1e-6:
            expert_cols.append(base_engine_agree_z)
        if float(_bnp.ptp(vt_neural_z)) > 1e-6:
            expert_cols.append(vt_neural_z)
        if float(_bnp.ptp(neural_cos_fp_z)) > 1e-6:
            expert_cols.append(neural_cos_fp_z)
        if float(_bnp.ptp(ana_n12_cons_z)) > 1e-6:
            expert_cols.append(ana_n12_cons_z)
        if float(_bnp.ptp(dreams_molnet_z)) > 1e-6:
            expert_cols.append(dreams_molnet_z)
        stab = okm.compute_rank_stability_features(_bnp.column_stack(expert_cols))

        # 11b. 5-Family Geometric Rank-Product Consensus (Base, Neural, In-Silico Frag, Spectral/Analog, Physics)
        fam_base = _v18_zscore(base_inv) + 0.5 * base_engine_agree_z
        fam_neur = 0.30 * u_z + 0.22 * dreams_z + 0.18 * (0.7 * d7_csi_z + 0.3 * d7_clip_z) + 0.15 * vt_neural_z + 0.15 * neural_cos_fp_z
        mag_z = _v18_zscore(mg_raw) if float(_bnp.max(_bnp.abs(mg_raw))) > 1e-6 else _bnp.zeros(n, dtype=_bnp.float64)
        _has_ice_f = float(_bnp.ptp(ice_cos_z)) > 1e-6
        _has_gl_f = float(_bnp.ptp(gl_cos_z)) > 1e-6
        _has_fio_f = float(_bnp.ptp(fiora_cos_z)) > 1e-6
        if _has_fio_f and not (_has_ice_f or _has_gl_f):
            # ICE/GL blind (e.g. [M-H]-): give FIORA OS v1.0.0 full forward-simulator weight
            fam_frag = 0.60 * fiora_cos_z + 0.15 * frag_ev_z + 0.13 * frag_ev_spec_z + 0.12 * mag_z
        elif _has_fio_f:
            fam_frag = 0.24 * ice_cos_z + 0.24 * gl_cos_z + 0.28 * fiora_cos_z + 0.09 * frag_ev_z + 0.08 * frag_ev_spec_z + 0.07 * mag_z
        else:
            fam_frag = 0.28 * ice_cos_z + 0.28 * gl_cos_z + 0.18 * frag_ev_z + 0.12 * frag_ev_spec_z + 0.14 * mag_z
        fam_spec = 0.30 * _v18_zscore(ana_vec) + 0.18 * ana_n12_cons_z + 0.14 * core_tversky_z + 0.18 * isdb_cos_z + 0.12 * _v18_zscore(mn_vec) + 0.08 * dreams_molnet_z
        fam_phys = 0.35 * _v18_zscore(sub_scores) + 0.22 * _v18_zscore(mce_cons) + 0.18 * cis_z + 0.13 * p2p_nl_z + 0.12 * _v18_zscore(multi_adduct_ppm_gauss)
        family_rank_prod_z = okm.compute_family_rank_product([fam_base, fam_neur, fam_frag, fam_spec, fam_phys])

        same_formula_isomer_z = okm.compute_same_formula_isomer_consensus(
            cands,
            [
                (0.30, fiora_cos_z),
                (0.22, ice_cos_z),
                (0.22, gl_cos_z),
                (0.12, frag_ev_spec_z),
                (0.06, cis_z),
                (0.04, p2p_nl_z),
                (0.04, mag_z),
            ],
            mol_cache=mol_cache,
        )

        regime = 'sparse' if len(merged_mz) < 6 else ('rich_neg' if ion_mode_int < 0 else 'rich_pos')
        feat_dict = {{
            'mg_new_z': mg_stats['z'] if mg_stats is not None else _bnp.zeros(n, dtype=_bnp.float64),
            'mg_new_prob': mg_stats['prob'] if mg_stats is not None else _bnp.clip(mg_raw, 0.0, 1.0),
            'mg_new_m1': mg_stats['margin_top1'] if mg_stats is not None else _bnp.zeros(n, dtype=_bnp.float64),
            'mg_new_rpct': mg_stats['rank_pct'] if mg_stats is not None else _bnp.zeros(n, dtype=_bnp.float64),
            'neg_top5_miss': -_bnp.nan_to_num(mg_top5_miss, nan=0.0),
            'ana_z': ana_stats['z'] if ana_stats is not None else _bnp.zeros(n, dtype=_bnp.float64),
            'ana_prob': ana_stats['prob'] if ana_stats is not None else _bnp.clip(ana_vec, 0.0, 1.0),
            'ana_m1': ana_stats['margin_top1'] if ana_stats is not None else _bnp.zeros(n, dtype=_bnp.float64),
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
            'd7_csi_z': d7_csi_z,
            'd7_clip_z': d7_clip_z,
            'isdb_cos_z': isdb_cos_z,
            'isdb_ent_sim': _bnp.nan_to_num(isdb_ent, nan=0.0),
            'cis_z': cis_z,
            'cis_raw': _bnp.clip(_bnp.nan_to_num(cis_raw, nan=0.0), -3.0, 3.0),
            'prec_ppm_gauss': _bnp.nan_to_num(prec_gauss, nan=0.0),
            'form_subform_post': _bnp.nan_to_num(form_post, nan=0.0),
            'subform_rel_cov': _bnp.nan_to_num(sub_rel_cov, nan=0.0),
            'subform_tight_5ppm': _bnp.nan_to_num(sub_tight5, nan=0.0),
            'subform_mdr_score': _bnp.nan_to_num(sub_mdr, nan=0.0),
            'multi_ce_repro_cov': _bnp.nan_to_num(repro_cov, nan=0.0),
            'stab_loeo_min_mrr': stab['stab_loeo_min_mrr'],
            'frag_ev_z': frag_ev_z,
            'frag_ev_asym': _bnp.nan_to_num(frag_ev_asym, nan=0.0),
            'ice_cos_z': ice_cos_z,
            'gl_cos_z': gl_cos_z,
            'analog_lgb_z': analog_lgb_z,
            'multi_adduct_z': multi_adduct_z,
            'adduct_chem_prior': _bnp.nan_to_num(add_chem, nan=0.0),
            'isotope_m2_match': _bnp.nan_to_num(iso_m2, nan=0.0),
            'vt_neural_z': vt_neural_z,
            'ana_n12_cons_z': ana_n12_cons_z,
            'base_engine_agree_z': base_engine_agree_z,
            'multi_ce_consistency': _bnp.nan_to_num(mce_cons, nan=0.0),
            'frag_ev_comp_cov': _bnp.nan_to_num(frag_ev_comp_cov, nan=0.0),
            'dreams_molnet_z': dreams_molnet_z,
            'multi_adduct_ppm_gauss': _bnp.nan_to_num(multi_adduct_ppm_gauss, nan=0.0),
            'tan_expert_cons_z': tan_expert_cons_z,
            'family_rank_prod_z': family_rank_prod_z,
            'fiora_cos_z': fiora_cos_z,
            'fiora_raw': _bnp.nan_to_num(fiora_raw_vec, nan=0.0),
            'p2p_nl_z': p2p_nl_z,
            'p2p_nl_raw': p2p_nl_raw,
            'frag_ev_spec_z': frag_ev_spec_z,
            'core_tversky_z': core_tversky_z,
            'neural_cos_fp_z': neural_cos_fp_z,
            'neg_neural_std_z': neg_neural_std_z,
            'same_formula_isomer_z': same_formula_isomer_z,
        }}
        combined_deltas = score_v18_frontier_features(feat_dict, regime=regime, weights_cfg=v18_cfg)
        assert _bnp.all(_bnp.isfinite(combined_deltas)), f'Non-finite Lever B delta for {{mol}}'

        r1_tk_pre = okm.tautomer_metric_key(cands[0]) or cands[0]
        has_ev_con = bool(
            ev_consensus.get((mol, r1_tk_pre), False) or ev_consensus.get((mol, ik14_cache.get(cands[0], '')), False)
        )
        is_pc_prom = mol in pubchem_promoted
        r1_mrr = float(stab['stab_mrr'][0])
        tail_mrr = float(_bnp.max(stab['stab_mrr'][1:])) if n >= 2 else 0.0
        if (not is_pc_prom) and has_ev_con and (r1_unexp <= 0.35):
            base_margin = 1.35
        elif (not is_pc_prom) and (r1_mrr > tail_mrr + 0.12) and (r1_unexp <= 0.35):
            base_margin = 1.25
        else:
            base_margin = float(base_inv[0] - base_inv[1]) if n >= 2 else 1.0

        reranked = okm.support_gated_rerank(
            cands,
            combined_deltas,
            lib_max=lib_max,
            base_margin=base_margin,
            r1_unexplained_major=r1_unexp,
            top3_votes=stab['stab_top3_votes'],
            max_shift=int(v18_cfg['lever_b_ultrams_uhead']['max_shift']),
            loeo_min_mrr=stab['stab_loeo_min_mrr'],
        )
        reranked = okm.validate_and_dedup_top25(reranked, top_n=25, lock_rank1=False)
        # Recompute post-rerank Rank-1 subformula gate so unlocked feasible R1s don't wastefully trigger Lever C
        unexp_by_tk = {{(okm.tautomer_metric_key(s) or s): float(sf_list[idx]['unexplained_major']) for idx, s in enumerate(cands)}}
        new_r1_tk = okm.tautomer_metric_key(reranked[0]) or reranked[0]
        subform_gate[mol] = float(unexp_by_tk.get(new_r1_tk, r1_unexp))

        n_scored += 1
        if reranked != cands:
            n_changed += 1
            if new_r1_tk != r1_tk_pre:
                n_r1_unlocked += 1
        new_sub.at[i, 'smiles'] = ';'.join(reranked)

    (root / 'v18_subform_gate.json').write_text(json.dumps(subform_gate))
    tmp_p = root / 'submission.v18_ultrams.tmp.csv'
    new_sub.to_csv(tmp_p, index=False)
    assert len(new_sub) == len(sub) and new_sub['smiles'].notna().all()
    shutil.copyfile(sub_p, root / 'submission_pre_v18_ultrams.csv')
    os.replace(tmp_p, sub_p)
    print(
        f'[titan-v18 Lever B UltraMS+FIORA+Stability] Done in {{time.time()-t0:.1f}}s | '
        f'uhead_mode={{u_scorer.mode}} | fiora={{len(fiora_out)}} | d7={{len(q_fp_logits)}} | isdb={{len(isdb_lut)}} | '
        f'locked={{n_locked}} | scored={{n_scored}} | changed={{n_changed}} | r1_unlocked={{n_r1_unlocked}}',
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
    from offline_kit.modules.denovo_class3 import (
        Class3DeNovoGenerator,
        inject_denovo_rank3_tail,
        should_trigger_denovo,
        synthesize_class3_mass_feasible_candidates,
    )
    from offline_kit.modules.ultrams_uhead import UltraMSUHeadScorer, load_v18_frontier_weights

    sub_p = root / 'submission.csv'
    assert sub_p.is_file(), 'FATAL: missing submission.csv before Lever C!'
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    v18_cfg = load_v18_frontier_weights(Path(ok.__file__).resolve().parent / 'tables' / 'v18_frontier_weights.json')
    lc_cfg = v18_cfg['lever_c_denovo_class3']

    meta_p = root / 'base_regime_meta.json'
    lib_meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {{}}
    extlib_exact_meta = json.loads((root / 'extlib_exact_meta.json').read_text()) if (root / 'extlib_exact_meta.json').is_file() else {{}}
    gate_meta = json.loads((root / 'v18_subform_gate.json').read_text()) if (root / 'v18_subform_gate.json').is_file() else {{}}
    dreams_meta_c = json.loads((root / 'v18_dreams_scores.json').read_text()) if (root / 'v18_dreams_scores.json').is_file() else {{}}
    ana_meta = json.loads((root / 'extlib_1m_analogues.json').read_text()) if (root / 'extlib_1m_analogues.json').is_file() else {{}}
    vt_lists = json.loads((root / 'vt_lists.json').read_text()) if (root / 'vt_lists.json').is_file() else {{}}
    mn_meta = json.loads((root / 'test_molnet_edges.json').read_text()) if (root / 'test_molnet_edges.json').is_file() else {{}}
    n1c_p_c = root / 'n1c_edges.json'
    if n1c_p_c.is_file():
        try:
            n1c_raw_c = json.loads(n1c_p_c.read_text())
            if isinstance(n1c_raw_c, dict):
                for nm_k, nbs in n1c_raw_c.items():
                    if isinstance(nbs, list):
                        mn_meta[str(nm_k)] = list(mn_meta.get(str(nm_k), [])) + list(nbs)
        except Exception:
            pass
    dreams_mn_meta = json.loads((root / 'v18_dreams_test_nbrs.json').read_text()) if (root / 'v18_dreams_test_nbrs.json').is_file() else {{}}
    analog_top_seeds = {{}}
    ana_audit_p = root / 'analog_audit.csv'
    if ana_audit_p.is_file():
        try:
            aadf = pd.read_csv(ana_audit_p, dtype=str)
            if 'molecule_id' in aadf.columns and 'top_smiles' in aadf.columns:
                for am_i, ts_i in zip(aadf['molecule_id'], aadf['top_smiles']):
                    if pd.notna(ts_i) and str(ts_i).strip():
                        analog_top_seeds[str(am_i)] = str(ts_i).strip()
        except Exception:
            pass
    r1_by_mid = {{str(m): str(sm).split(';')[0].strip() for m, sm in zip(sub['molecule_id'], sub['smiles']) if str(sm).strip()}}
    conf_by_mid = {{str(m): max(0.0, float(lib_meta.get(str(m), 0.0)), float(extlib_exact_meta.get(str(m), 0.0))) for m in sub['molecule_id']}}

    dn_hits = sorted(
        [p for p in in_root.rglob('dnv1_best*.pt') if p.name == 'dnv1_best.pt' or 'dn-model' in str(p).lower()],
        key=lambda p: ('dnv1_best.pt' != p.name, len(str(p))),
    )
    assert dn_hits, 'FATAL: missing aideesis/casmi26-dn-model-v1 dnv1_best.pt!'
    dev = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    dn_gen = Class3DeNovoGenerator(dn_hits[0], device=dev)

    uhead_hits = sorted(
        [p for p in in_root.rglob('uhead*.pt') if 'ultrams' in str(p).lower() or p.name == 'uhead.pt'],
        key=lambda p: ('uhead.pt' != p.name, len(str(p))),
    )
    u_scorer = UltraMSUHeadScorer(uhead_hits[0], tims_w=float(v18_cfg['tims_config']['tims_w'])) if uhead_hits else None

    test_hits = sorted(
        [p for p in in_root.rglob('test.parquet') if 'sample_submission' not in str(p)],
        key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))),
    )
    assert test_hits, 'FATAL: missing competition test.parquet!'
    te = pd.read_parquet(str(test_hits[0]))
    te['molecule_id'] = te['molecule_id'].astype(str)

    # Group spectra by (molecule_id, ion_mode, canonical_adduct) cleanly
    q_adduct_groups = {{}}
    for row in te.itertuples(index=False):
        mid = str(getattr(row, 'molecule_id'))
        add_raw = str(getattr(row, 'adduct') or '').strip()
        add_canon = okm.normalize_adduct_name(add_raw) or add_raw
        raw_im = str(getattr(row, 'ionization_mode', '') or '').strip().lower() if hasattr(row, 'ionization_mode') else ''
        if add_canon.endswith('-') or '-' in add_canon[-2:]:
            ion_int = -1
        elif add_canon.endswith('+') or '+' in add_canon[-2:]:
            ion_int = 1
        elif 'neg' in raw_im or raw_im in ('-1', '-'):
            ion_int = -1
        else:
            ion_int = 1
        mzs = _cnp.asarray(getattr(row, 'ms2_mzs'), dtype=_cnp.float64)
        its = _cnp.asarray(getattr(row, 'ms2_normalized_intensities'), dtype=_cnp.float64)
        inst = str(getattr(row, 'instrument_type', 'timsTOF')) if hasattr(row, 'instrument_type') else 'timsTOF'
        if len(mzs) == 0 or len(its) == 0:
            continue
        bpi = float(getattr(row, 'base_peak_intensity', 1e4)) if hasattr(row, 'base_peak_intensity') else 1e4
        if not _cnp.isfinite(bpi) or bpi <= 0.0:
            bpi = 1e4
        spec_w = float(min(2.5, max(0.3, _cnp.log10(max(10.0, bpi)) / 4.0)))
        gmap = q_adduct_groups.setdefault(mid, {{}})
        gkey = (ion_int, add_canon)
        g = gmap.setdefault(
            gkey,
            {{
                'pmz_list': [],
                'add': add_canon or add_raw,
                'ion_mode': ion_int,
                'specs': [],
                'weights': [],
                'is_tims': ('tims' in inst.lower() or 'bruker' in inst.lower()),
                'quality': 0.0,
            }},
        )
        g['pmz_list'].append(float(getattr(row, 'precursor_mz')))
        g['specs'].append((mzs, its))
        g['weights'].append(spec_w)
        g['quality'] += spec_w * (float(min(len(mzs), 48)) + 0.1 * float(_cnp.sum(_cnp.clip(its, 0.0, None))))

    q_specs = {{}}
    for mid, gmap in q_adduct_groups.items():
        best_k = max(
            gmap.keys(),
            key=lambda k: (1 if k[1] in ('[M+H]+', '[M-H]-') else 0, gmap[k]['quality']),
        )
        rec = dict(gmap[best_k])
        rec['pmz'] = float(_cnp.median(_cnp.asarray(rec['pmz_list'], dtype=_cnp.float64)))
        q_specs[mid] = rec

    pre_decoded = {{}}
    dn_dir = dn_hits[0].parent
    for cand_json in sorted(dn_dir.glob('*.json')):
        if cand_json.name in ('vocab.json', 'tokenizer.json', 'itos.json', 'dn_vocab.json', 'dataset-metadata.json'):
            continue
        try:
            obj = json.loads(cand_json.read_text(encoding='utf-8'))
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, list):
                        pre_decoded.setdefault(str(k), []).extend(str(x) for x in v)
        except Exception:
            pass
    for cand_jl in sorted(dn_dir.glob('*.jsonl')):
        try:
            for line in cand_jl.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                rec_jl = json.loads(line)
                mid_jl = str(rec_jl.get('molecule_id', ''))
                sm_jl = rec_jl.get('smiles') or rec_jl.get('candidates') or []
                if mid_jl:
                    if isinstance(sm_jl, str):
                        pre_decoded.setdefault(mid_jl, []).extend(x.strip() for x in sm_jl.split(';') if x.strip())
                    elif isinstance(sm_jl, list):
                        pre_decoded.setdefault(mid_jl, []).extend(str(x) for x in sm_jl)
        except Exception:
            pass
    for cand_tab in list(sorted(dn_dir.glob('*.parquet'))) + list(sorted(dn_dir.glob('*.csv'))):
        try:
            tdf = pd.read_parquet(str(cand_tab)) if cand_tab.suffix == '.parquet' else pd.read_csv(str(cand_tab), dtype=str)
            if 'molecule_id' in tdf.columns and 'smiles' in tdf.columns:
                for mid_t, sm_t in zip(tdf['molecule_id'], tdf['smiles']):
                    if pd.notna(sm_t):
                        pre_decoded.setdefault(str(mid_t), []).extend(x.strip() for x in str(sm_t).split(';') if x.strip())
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
        lib_max = max(float(lib_meta.get(mol, 0.0)), float(extlib_exact_meta.get(mol, 0.0)))
        r1_unexp = float(gate_meta.get(mol, 0.0))
        rec = q_specs.get(mol)
        if rec is not None and rec['specs'] and should_trigger_denovo(
            lib_max, r1_unexp, lib_thresh=float(lc_cfg['lib_max_gate']), unexp_thresh=float(lc_cfg['r1_unexplained_major_gate'])
        ):
            n_triggered += 1
            ion_int = int(rec['ion_mode'])
            ppm_drift = -1.5 if rec['is_tims'] else 0.0
            pmz_cal = float(rec['pmz']) * (1.0 + ppm_drift * 1e-6)
            m_mz, m_it, _ = okm.merge_multi_ce_with_repro(
                rec['specs'],
                precursor_mz=rec['pmz'],
                max_peaks=48,
                timstof_ppm_corr=ppm_drift,
                deisotope=True,
                quality_weights=rec.get('weights'),
            )
            ana_smis = []
            for a_item in ana_meta.get(mol, []):
                if isinstance(a_item, (list, tuple)) and len(a_item) >= 3:
                    ana_smis.append(str(a_item[2]))
                elif isinstance(a_item, dict) and 'smiles' in a_item:
                    ana_smis.append(str(a_item['smiles']))
            for mn_item in list(mn_meta.get(mol, [])) + list(dreams_mn_meta.get(mol, [])):
                if isinstance(mn_item, (list, tuple)) and len(mn_item) >= 2:
                    nbr_id = str(mn_item[0])
                    nbr_cos = float(mn_item[1])
                    if nbr_cos >= 0.70 and float(conf_by_mid.get(nbr_id, 0.0)) >= 0.80 and nbr_id in r1_by_mid:
                        ana_smis.append(r1_by_mid[nbr_id])
            vt_entry = vt_lists.get(mol)
            vt_smis = vt_entry.get('smiles', []) if isinstance(vt_entry, dict) else (vt_entry if isinstance(vt_entry, list) else [])
            ana_top = [analog_top_seeds[mol]] if mol in analog_top_seeds else []
            seeds_q = list(pre_decoded.get(mol, [])) + ana_top + [str(s) for s in vt_smis[:16] if str(s or '').strip()] + cands[:15]
            feasible = synthesize_class3_mass_feasible_candidates(
                precursor_mz=pmz_cal,
                adduct=rec['add'],
                ms2_mzs=m_mz,
                ms2_intens=m_it,
                seed_smiles=seeds_q,
                analogue_smiles=ana_smis,
                r1_unexplained_major=r1_unexp,
                generator=dn_gen,
                ion_mode=ion_int,
                ppm_tol=float(lc_cfg['mass_ppm_tol']),
                timstof_ppm_corr=0.0,
                max_candidates=16,
            )
            if feasible and len(feasible) >= 2:
                p2p_obs_c = okm.extract_p2p_nl_obs(m_mz, m_it, top_n=20, tol_da=0.012)
                d_map_c = dreams_meta_c.get(mol, {{}})
                if u_scorer is not None and u_scorer.is_ready:
                    _, u_z_c = u_scorer.score_candidates(
                        [x['smiles'] for x in feasible],
                        precursor_mz=pmz_cal,
                        ms2_mzs=m_mz,
                        ms2_intens=m_it,
                        ion_mode=ion_int,
                        is_timstof=bool(rec['is_tims']),
                        timstof_ppm_corr=0.0,
                    )
                else:
                    u_z_c = _cnp.zeros(len(feasible), dtype=_cnp.float64)
                for row_f, uz_v in zip(feasible, u_z_c):
                    acp_f = float(row_f.get('adduct_chem_prior', okm.score_adduct_chemical_prior(row_f['smiles'], [rec['add']])))
                    p2p_f = float(okm.score_p2p_nl_diffs(row_f['smiles'], p2p_obs_c)) if p2p_obs_c else 0.0
                    d_tk = okm.tautomer_metric_key(row_f['smiles']) or ''
                    d_v = max(0.0, float(d_map_c.get(d_tk, 0.0))) if isinstance(d_map_c, dict) else 0.0
                    row_f['_comb'] = (
                        0.75 * float(row_f['subform_score'])
                        + 0.35 * float(row_f.get('frag_ev_asym', 0.0))
                        + 0.15 * float(uz_v)
                        + 0.12 * d_v
                        + 0.10 * acp_f
                        + 0.08 * p2p_f
                        - 0.005 * float(row_f['ppm_error'])
                    )
                feasible.sort(key=lambda r: (-r['_comb'], r['ppm_error']))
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
    for opt in OPTIONAL_V18_DATASETS:
        assert opt in ds, f"Missing v18 FIORA dataset: {opt}"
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
        # Weights sanity (66 features, 0-pop, non-negative ertl_np_z, 0 NaNs)
        cfg = load_v18_frontier_weights()
        assert len(cfg["feature_names"]) == 66
        for new_f in (
            "frag_ev_z",
            "frag_ev_asym",
            "ice_cos_z",
            "gl_cos_z",
            "analog_lgb_z",
            "multi_adduct_z",
            "adduct_chem_prior",
            "isotope_m2_match",
            "vt_neural_z",
            "ana_n12_cons_z",
            "base_engine_agree_z",
            "multi_ce_consistency",
            "frag_ev_comp_cov",
            "dreams_molnet_z",
            "multi_adduct_ppm_gauss",
            "tan_expert_cons_z",
            "family_rank_prod_z",
            "fiora_cos_z",
            "fiora_raw",
            "p2p_nl_z",
            "p2p_nl_raw",
            "frag_ev_spec_z",
            "core_tversky_z",
            "neural_cos_fp_z",
            "neg_neural_std_z",
            "same_formula_isomer_z",
        ):
            assert new_f in cfg["feature_names"], f"Missing {new_f} in v18_frontier_weights.json"
        assert cfg["preserve_base_slots"] == [2, 4, 6, 8, 10]
        assert cfg["preserve_base_top_k"] == 25
        np_idx = cfg["feature_names"].index("ertl_np_z")
        for wk in ("weights_global", "weights_regime_sparse", "weights_regime_rich_pos", "weights_regime_rich_neg"):
            assert len(cfg[wk]) == 66
            assert float(cfg[wk][np_idx]) >= 0.0

        # Verify Cell 40 uses _v18_mount_offline_kit, adduct-diverse 4-spectrum scan, Analog N12 ([:12]), and extlib_exact_meta
        c40_src = "".join(nb["cells"][-4].get("source", []))
        assert "_v18_mount_offline_kit()" in c40_src and "grp.head(4)" in c40_src and "_add_occ" in c40_src and "top_k_analogues=12" in c40_src and ")[:12]" in c40_src and "extlib_exact_meta.json" in c40_src

        # Synthetic offline test of Lever A (RRF union + tautomer dedup + lib_max>=0.82 Rank-1 lock)
        class _DummyOKM:
            tautomer_metric_key = staticmethod(tautomer_metric_key)
            validate_and_dedup_top25 = staticmethod(validate_and_dedup_top25)

        ns: dict[str, Any] = {}
        lever_a_src = "".join(nb["cells"][-3].get("source", []))
        exec(compile(lever_a_src.split("def _apply_v18_lever_a_dreams_union")[0], "lever_a_fn", "exec"), ns)
        dedup_res, cos_at = ns["_v18_rrf_union_dedup"](
            ["CC(=O)NC1=CC=C(O)C=C1", "CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"],
            [0.85, 0.40, 0.30],
            ["Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(=O)Nc1ccc(O)cc1"],
            _DummyOKM(),
            top_n=25,
        )
        tkeys_a = [tautomer_metric_key(s) for s in dedup_res]
        assert len(tkeys_a) == len(set(tkeys_a)) and len(dedup_res) <= 25
        assert "Cn1cnc2c1c(=O)n(C)c(=O)n2C" in dedup_res
        locked_a, _ = ns["_v18_rrf_union_dedup"](
            ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1"],
            [0.10, 0.90],
            ["Cn1cnc2c1c(=O)n(C)c(=O)n2C"],
            _DummyOKM(),
            top_n=25,
            lock_rank1=True,
        )
        assert locked_a[0] == "CC(=O)Oc1ccccc1C(=O)O", f"Lever A lock_rank1=True moved Rank-1: {locked_a}"

        # Synthetic offline test of Phase 2 peak_diff_nl + EvidenceRank + deisotoping + M+2 + adduct prior
        p2p_obs = extract_p2p_nl_obs(np.array([449.108, 287.055, 153.018]), np.array([0.8, 1.0, 0.5]))
        assert "hexose" in p2p_obs, f"Expected hexose 162.0528 Da p2p diff: {p2p_obs}"
        s_hex = score_p2p_nl_diffs("O=c1c(O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", p2p_obs)
        s_no_hex = score_p2p_nl_diffs("O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", p2p_obs)
        assert s_hex > s_no_hex, f"peak_diff_nl must favor hexoside over aglycone: {s_hex} vs {s_no_hex}"

        fe_eb = score_bond_cleavage_evidence(
            "O=C(OCC)c1ccccc1",
            precursor_mz=151.0754,
            ms2_mzs=np.array([105.0335, 123.0441]),
            ms2_intens=np.array([1.0, 0.4]),
            ion_mode=1,
            adduct="[M+H]+",
        )
        fe_pt = score_bond_cleavage_evidence(
            "CC(=O)Oc1ccc(C)cc1",
            precursor_mz=151.0754,
            ms2_mzs=np.array([105.0335, 123.0441]),
            ms2_intens=np.array([1.0, 0.4]),
            ion_mode=1,
            adduct="[M+H]+",
        )
        assert fe_eb["frag_ev_asym"] > fe_pt["frag_ev_asym"], "EvidenceRank must separate ethyl benzoate vs p-tolyl acetate!"
        fe_nar = score_bond_cleavage_evidence(
            "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c12",
            precursor_mz=273.0757,
            ms2_mzs=np.array([153.0182, 119.0491]),
            ms2_intens=np.array([1.0, 0.7]),
            ion_mode=1,
            adduct="[M+H]+",
        )
        assert fe_nar["frag_ev_comp_pair"] > 0.0, f"Ring-RDA complementary pair should match on naringenin: {fe_nar}"
        dm_z, dm_i = deisotope_ms2_peaks(np.array([138.066, 139.069, 152.057]), np.array([1.0, 0.08, 0.5]))
        assert len(dm_z) == 2 and np.allclose(dm_z, [138.066, 152.057], atol=1e-4)
        m2_cl = detect_isotope_m2_signature(np.array([138.9945, 140.9916]), np.array([1.0, 0.32]))
        assert m2_cl > 0.50
        m2_vec = compute_isotope_m2_match(["O=C(O)c1ccc(Cl)cc1", "O=C(O)c1ccccc1"], m2_cl)
        assert m2_vec[0] > m2_vec[1]
        assert score_adduct_chemical_prior("O=C(OCC)c1ccccc1", ["[M+NH4]+"]) > 0.0

        # Synthetic offline test of Lever B (UltraMS CPU fp32 checkpoint + tims_w=3.0 + multi-adduct + stability + family_rank_prod + support_gated_rerank)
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
            raw_u, z_u, multi_u = score_multi_adduct_ultrams(
                u_scorer,
                cands_b,
                [
                    (195.088, mzs, its, 1, True, 1.0),
                    (217.070, np.array([110.071, 152.057]), np.array([0.6, 1.0]), 1, True, 0.5),
                ],
                timstof_ppm_corr=0.0,
            )
            assert raw_u.shape == (4,) and z_u.shape == (4,) and multi_u.shape == (4,)
            assert np.all(np.isfinite(raw_u)) and np.all(np.isfinite(z_u)) and np.all(np.isfinite(multi_u))

            # Subformula + Multi-CE repro + Formula posterior + CIS + EvidenceRank + Stability + Family Rank-Product + Frontier Weights
            m_m, m_i, m_r = merge_multi_ce_with_repro([(mzs, its), (np.array([110.071, 138.066]), np.array([0.5, 1.0]))], 195.088)
            assert spectral_entropy(m_i) > 0.0
            ent = spectral_entropy_similarity(m_m, m_i, mzs, its)
            assert 0.0 <= ent <= 1.0 + 1e-9
            sf = [score_subformula_feasibility(s, 195.088, m_m, m_i, ion_mode=1, tol_ppm=12.0, adduct="[M+H]+", repro_counts=m_r) for s in cands_b]
            fe_dicts = [score_bond_cleavage_evidence(s, 195.088, m_m, m_i, ion_mode=1, adduct="[M+H]+") for s in cands_b]
            fe_b = [x["frag_ev_asym"] for x in fe_dicts]
            fe_comp_b = [x["frag_ev_comp_cov"] for x in fe_dicts]
            fe_spec_b = [x["frag_ev_spec"] for x in fe_dicts]
            assert all(-0.5 <= float(v) <= 1.0 for v in fe_comp_b), f"Unexpected frag_ev_comp_cov: {fe_comp_b}"
            assert all(np.isfinite(float(v)) for v in fe_spec_b) and float(fe_spec_b[0]) > float(fe_spec_b[3])
            ma_gauss = compute_multi_adduct_ppm_gauss(cands_b, [(195.087652, "[M+H]+", 1.0, 0.0), (193.0731, "[M-H]-", 0.5, 0.0)])
            assert ma_gauss[0] > ma_gauss[3]
            prec_g, form_p = compute_formula_posterior(cands_b, 195.088, "[M+H]+", [x["subform_score"] for x in sf], expert_priors=z_u)
            cis_r = score_contrastive_isomers(cands_b, 195.088, m_m, m_i, timstof_ppm_corr=0.0)
            cis_cg = score_contrastive_isomers(
                [
                    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)c(C3OC(CO)C(O)C(O)C3O)c(O)c12",
                    "O=c1cc(-c2ccc(O)cc2)oc2cc(OC3OC(CO)C(O)C(O)C3O)cc(O)c12",
                ],
                433.1129,
                np.array([313.0706, 343.0812]),
                np.array([1.0, 0.6]),
                timstof_ppm_corr=0.0,
            )
            assert cis_cg[0] > cis_cg[1], f"Expected C-glycoside > O-glycoside on cross-ring cleavages: {cis_cg}"
            stab_det = compute_rank_stability_features(np.column_stack([np.array([0.9, 0.6, 0.4, 0.1]), np.zeros(4)]))
            assert stab_det["stab_top3_votes"][3] == 0.0 and stab_det["stab_top3_votes"][0] == 1.0
            stab_tied = compute_rank_stability_features(np.column_stack([np.array([0.9, 0.8, 0.1, 0.1, 0.1, 0.1]), np.array([0.8, 0.9, 0.0, 0.0, 0.0, 0.0])]))
            assert np.all(stab_tied["stab_top3_votes"][2:] == 0.0), "Tied block of >=4 must never get top3 votes!"
            _, ana_cons = score_candidates_by_analogues_n12(cands_b, [(0.88, 6, "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "REF1")], max_analogues=12)
            assert ana_cons[0] > ana_cons[3]
            core_tv_b = score_candidates_core_tversky(cands_b, [(0.88, 6, "Cn1c2nc[nH]c2c(=O)n(C)c1=O", "THEO")], max_analogues=12)
            assert core_tv_b[0] > core_tv_b[3], f"Core Tversky containment failed: {core_tv_b}"
            mce_v = [score_multi_ce_consistency(s, 195.088, [(mzs, its), (np.array([110.071, 138.066]), np.array([0.5, 1.0]))], ion_mode=1, tol_ppm=12.0, adduct="[M+H]+") for s in cands_b]
            assert mce_v[0] > mce_v[3]
            stab = compute_rank_stability_features(np.column_stack([np.array([0.9, 0.6, 0.4, 0.1]), z_u, np.array([x["subform_score"] for x in sf]), np.array(fe_b)]))
            fam_rp = compute_family_rank_product([np.array([0.9, 0.6, 0.4, 0.1]), z_u, np.array([x["subform_score"] for x in sf]), np.array(fe_b)])
            assert fam_rp.shape == (4,) and np.all(np.isfinite(fam_rp))
            sf_iso_z = compute_same_formula_isomer_consensus(
                ["O=C(OCC)c1ccccc1", "CC(=O)Oc1ccc(C)cc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"],
                [(0.7, np.array([1.5, -1.5, 0.2])), (0.3, np.array([1.0, -1.0, 0.5]))],
            )
            assert sf_iso_z[0] > sf_iso_z[1] and abs(float(sf_iso_z[2])) < 1e-9, f"Unique-formula candidate must get 0.0: {sf_iso_z}"
            fdict = {
                "ultrams_uhead_z": z_u,
                "ultrams_uhead_raw": raw_u,
                "multi_adduct_z": multi_u,
                "subform_score": np.array([x["subform_score"] for x in sf]),
                "neg_unexp_major": np.array([-x["unexplained_major"] for x in sf]),
                "subform_rel_cov": np.array([x["subform_rel_cov"] for x in sf]),
                "subform_tight_5ppm": np.array([x["subform_tight_5ppm"] for x in sf]),
                "subform_mdr_score": np.array([x["subform_mdr_score"] for x in sf]),
                "multi_ce_repro_cov": np.array([x["multi_ce_repro_cov"] for x in sf]),
                "frag_ev_asym": np.array(fe_b),
                "frag_ev_comp_cov": np.array(fe_comp_b, dtype=np.float64),
                "frag_ev_spec_z": np.array(fe_spec_b, dtype=np.float64),
                "core_tversky_z": core_tv_b,
                "neural_cos_fp_z": np.zeros(4, dtype=np.float64),
                "neg_neural_std_z": np.zeros(4, dtype=np.float64),
                "prec_ppm_gauss": prec_g,
                "multi_adduct_ppm_gauss": ma_gauss,
                "form_subform_post": form_p,
                "cis_raw": cis_r,
                "spec_entropy_sim": np.full(4, ent),
                "stab_mrr": stab["stab_mrr"],
                "stab_top3_votes": stab["stab_top3_votes"],
                "stab_loeo_min_mrr": stab["stab_loeo_min_mrr"],
                "adduct_chem_prior": np.array([score_adduct_chemical_prior(s, ["[M+H]+"]) for s in cands_b]),
                "isotope_m2_match": compute_isotope_m2_match(cands_b, m2_cl),
                "vt_neural_z": np.zeros(4, dtype=np.float64),
                "ana_n12_cons_z": ana_cons,
                "dreams_molnet_z": np.zeros(4, dtype=np.float64),
                "tan_expert_cons_z": np.zeros(4, dtype=np.float64),
                "base_engine_agree_z": np.zeros(4, dtype=np.float64),
                "multi_ce_consistency": np.array(mce_v, dtype=np.float64),
                "family_rank_prod_z": fam_rp,
                "fiora_cos_z": np.zeros(4, dtype=np.float64),
                "fiora_raw": np.zeros(4, dtype=np.float64),
                "p2p_nl_z": np.zeros(4, dtype=np.float64),
                "p2p_nl_raw": np.zeros(4, dtype=np.float64),
                "same_formula_isomer_z": np.zeros(4, dtype=np.float64),
            }
            deltas = score_v18_frontier_features(fdict, regime="rich_pos", weights_cfg=cfg)
            assert np.all(np.isfinite(deltas))
            locked_r = support_gated_rerank(
                cands_b, np.array([0.0, 2.0, 1.0, -1.0]), lib_max=0.95, base_margin=0.05, r1_unexplained_major=0.8,
                top3_votes=stab["stab_top3_votes"], loeo_min_mrr=stab["stab_loeo_min_mrr"],
            )
            assert locked_r[0] == cands_b[0]

            # Synthetic offline test of Lever C (gate + <=12 ppm + biochemical/regioisomer synthesis + rank3+/tail injection)
            dn_path = Path(td) / "dnv1_best.pt"
            torch.save({"state_dict": {"dec.weight": torch.zeros((4, 4))}, "config": {"spec_dim": 128}}, dn_path)
            dn = Class3DeNovoGenerator(dn_path, device="cpu")
            assert dn.is_ready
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
            # Biochemical synthesis: phenol (94.0419) -> anisole (108.0575, +CH2)
            synth = synthesize_class3_mass_feasible_candidates(
                precursor_mz=109.06479,
                adduct="[M+H]+",
                ms2_mzs=np.array([79.054, 94.041]),
                ms2_intens=np.array([0.5, 1.0]),
                analogue_smiles=["Oc1ccccc1"],
                r1_unexplained_major=0.80,
                ppm_tol=12.0,
                timstof_ppm_corr=0.0,
            )
            assert any(tautomer_metric_key(r["smiles"]) == tautomer_metric_key("COc1ccccc1") for r in synth)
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

    # Inject self-contained v18 overlay mount helper directly into Cell 40 above _apply_v16_extlib_1m_and_molnet
    marker_c40 = "def _apply_v16_extlib_1m_and_molnet():"
    assert marker_c40 in extlib_v18_src, "Missing _apply_v16_extlib_1m_and_molnet in Cell 40!"
    extlib_v18_src = extlib_v18_src.replace(marker_c40, mount_helper + "\n\n" + marker_c40, 1)

    header_md = _md_cell(
        "# CASMI26 TITAN v18 0.55+ FRONTIER\n"
        "- **Base**: Exact `0.522` Base (`fcell_26` 5 PubChem slots `[2, 4, 6, 8, 10]`, `K=25`, Py3.13 shim, zero popularity leakage).\n"
        "- **Lever A**: Guarded DreaMS 725k Block-Cosine Pool Union (`casmi26-align-weights-1011` + `casmi26-align-train-inputs-1014`, `lib_max < 0.90`, Rank-1 safe on `0.82 <= lib_max < 0.90`, centered mass window, RRF `K=8, KC=5, W=0.6`, `tautomer_metric_key` dedup).\n"
        "- **Lever B**: UltraMS U-head CPU fp32 (`develuse/casmi26-ultrams-head-20261206`, `uhead.pt`, `tims_w=3.0` / `-1.5 ppm`, multi-adduct) + **FIORA OS v1.0.0** (`ahmedberatozer/casmi26-fiora-os-v1`, `+0.1127` on `[M-H]-` ICE-blind) + `v18_frontier_weights.json` (65 zero-pop features incl. `fiora_cos_z`, Phase-2 `p2p_nl_z`, `frag_ev_spec_z`, `core_tversky_z`, `neural_cos_fp_z`, `neg_neural_std_z`, orthogonal 5-family `family_rank_prod_z`, DreaMS v7-E2E + test-vs-test MolNet `dreams_molnet_z`, ISDB v5.0, Contrastive Isomer Judge w/ C-glycoside, N-oxide & conjugate ions, <=2-bond + Ring-RDA cleavage EvidenceRank w/ `frag_ev_comp_cov`, `multi_adduct_ppm_gauss`, `tan_expert_cons_z`, M+2 halogen/sulfur isotope match, Analog N12 cosine-sq consensus, multi-tower VT + outsider neural consensus, base engine agreement, multi-CE Spectral Parallax consistency, ICEBERG/GLACIER/Analog consensus) + tie-safe Leave-One-Expert-Out rank stability + `support_gated_rerank`.\n"
        "- **Lever C**: Targeted Class-3 De Novo (`aideesis/casmi26-dn-model-v1`, `dnv1_best.pt` + 58 NP/biochemical transforms incl. 2-step conjugates, MolNet/DreaMS test-nbr seeds, & GEMS regioisomer synthesis ranked by EvidenceRank + UltraMS + p2p_nl + adduct prior) triggered ONLY when `lib_max < 0.70` AND Rank-1 `unexplained_major > 0.50`, mass-feasible `<= 12 ppm`, injected at `rank3+` / tail.\n"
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
    for req in REQUIRED_V18_DATASETS + OPTIONAL_V18_DATASETS:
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

