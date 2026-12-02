#!/usr/bin/env python3
"""Build kaggle/casmi-titan-v66ag-dreams-icegl/ notebook and metadata.

Architecture stacked cleanly on the 0.517 V66AG + Analog + vtpid + Formula-Consensus bedrock:
  1. Full V66AG 0.517 pipeline + Analog Channel + VT x Analog Agreement + Formula-Consensus Overlay
  2. Insert NLC (Neutral-Loss Consistency, Ranks 2-25) from exp375 before VT
  3. Upgrade Cell 33 (VT) to Quad-Neural (v2 + x1full + v80 + ours_v120) with exact 0.65 total neural weight
  4. Attach ahmedberatozer/casmi26-iceberg + ahmedberatozer/casmi26-glacier so Cell 36 (ICE+GL H1N1 [0.5, 0.5]) runs!
  5. Append final Orthogonal DreaMS 201M Foundation Model Class-2 Reranker (v5 275k or v4 fallback)
"""
from __future__ import annotations

import base64
import hashlib
import json
import lzma
import re
from pathlib import Path

ROOT = Path("/home/antigravity/REDA-android/enveda-casmi-2026-molecule-id-from")
KOZY_NB = Path("/tmp/ref_new/kozy517/casmi26-0-517-nlc-overlay-ice-gl.ipynb")
EXP375_NB = Path("/tmp/ref_new/exp375/casmi26-exp375-parent512-0516-h1n1.ipynb")
ORTHO_NB = ROOT / "kaggle/casmi-orthogonal-dreams-514/casmi_orthogonal_dreams.ipynb"
OUT_DIR = ROOT / "kaggle/casmi-titan-v66ag-dreams-icegl"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(KOZY_NB.read_text(encoding="utf-8"))
    exp375 = json.loads(EXP375_NB.read_text(encoding="utf-8"))
    ortho = json.loads(ORTHO_NB.read_text(encoding="utf-8"))

    # 1. Extract NLC cell (Cell 51) from exp375 (Ranks 2-25 only, NLC_RANK1=False)
    nlc_cell = json.loads(json.dumps(exp375["cells"][51]))
    nlc_src = "".join(nlc_cell["source"])
    assert "NLC_ON" in nlc_src and "_nlc_apply" in nlc_src, "Unexpected exp375 cell 51"
    nlc_cell["outputs"] = []
    nlc_cell["execution_count"] = None

    # 2. Extract our verified DreaMS 201M Class-2 Reranker cell (last cell of casmi_orthogonal_dreams.ipynb)
    dreams_cell = json.loads(json.dumps(ortho["cells"][-1]))
    dreams_src = "".join(dreams_cell["source"])
    assert "embedding_model.ckpt" in dreams_src and "dreams_fp_head.pt" in dreams_src, "Unexpected DreaMS cell"
    old_block = """            # Gentle orthogonal DreaMS boost (0.045 * z) on Ranks 2-25 + conservative R1 check only if dz[j] - dz[0] > 1.2
            _scored = [(1.0 / (4.0 + i + 1) + 0.045 * float(_dz[i]), i, _top25[i]) for i in range(len(_top25))]
            _scored.sort(key=lambda x: (-x[0], x[1]))
            _re = [x[2] for x in _scored]"""
    new_block = """            # Guarded orthogonal DreaMS 201M rerank: R2-25 gentle blend (0.05*z); R1 only swaps if strong challenger (R2/R3, dz-dz0 >= 1.25)
            _r1_cand = _top25[0]
            _best_r1_idx = 0
            if float(_lib_max.get(_mid, 0.0)) < 0.85:
                for _j in range(1, min(3, len(_top25))):
                    if float(_dz[_j]) - float(_dz[0]) >= 1.25 and float(_dz[_j]) > float(_dz[_best_r1_idx]):
                        _best_r1_idx = _j
            _tail_idxs = [i for i in range(len(_top25)) if i != _best_r1_idx]
            _tail_scored = [(1.0 / (4.0 + i + 1) + 0.05 * float(_dz[i]), i, _top25[i]) for i in _tail_idxs]
            _tail_scored.sort(key=lambda x: (-x[0], x[1]))
            _re = [_top25[_best_r1_idx]] + [x[2] for x in _tail_scored]"""
    assert old_block in dreams_src, "Could not find DreaMS scoring block to upgrade"
    dreams_src = dreams_src.replace(old_block, new_block, 1)
    old_write = "_sdf.to_csv(_sub_p, index=False)"
    new_write = (
        "_tmp_dr = _sub_p.with_name('submission.dreams.tmp.csv')\n"
        "        _sdf.to_csv(_tmp_dr, index=False)\n"
        "        assert _dpd.read_csv(_tmp_dr, dtype=str, keep_default_na=False).equals(_sdf), 'DreaMS CSV roundtrip failed'\n"
        "        import os as _dos; _dos.replace(_tmp_dr, _sub_p)"
    )
    assert old_write in dreams_src, "Could not find DreaMS CSV write line"
    dreams_src = dreams_src.replace(old_write, new_write, 1)
    dreams_cell["source"] = [line + "\n" for line in dreams_src.splitlines()]
    dreams_cell["outputs"] = []
    dreams_cell["execution_count"] = None

    # 3. Upgrade Cell 33 (VT) to Quad-Neural by adding ours_v120 while preserving 0.65 total neural weight
    cell33_src = "".join(nb["cells"][33]["source"])
    m = re.search(r"b85decode\('([^']+)'\)", cell33_src)
    assert m, "Could not locate b85 payload in Cell 33"
    vt_code = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8")

    old_vt_cfg = (
        "VT_CFG = {'BUDGET_S': 6000, 'NEURAL': ["
        "['casmi26-scorer-v2-model/**/final_model.pt', 0.125], "
        "['casmi-scorer-x1full/**/final_model.pt', 0.375], "
        "[os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.15]], "
        "'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, 'LP': 'vt_lp_e1.npy', 'PS': {'w': 1.0, 'minm': 4, 'gate': False}}"
    )
    new_vt_cfg = (
        "VT_CFG = {'BUDGET_S': 6000, 'NEURAL': ["
        "['casmi26-scorer-v2-model/**/final_model.pt', 0.10], "
        "['casmi-scorer-x1full/**/final_model.pt', 0.30], "
        "[os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.125], "
        "['casmi26-scorer-train-v120-bigboom/**/final_model.pt', 0.125]], "
        "'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, 'LP': 'vt_lp_e1.npy', 'PS': {'w': 1.0, 'minm': 4, 'gate': False}}"
    )
    assert old_vt_cfg in vt_code, "VT_CFG line mismatch in Cell 33"
    vt_code_upgraded = vt_code.replace(old_vt_cfg, new_vt_cfg, 1)
    # Compile-check upgraded VT cell
    compile(vt_code_upgraded, "<vt_cell_upgraded>", "exec")

    # Re-pack with lzma + b85encode + updated sha256 so total notebook stays < 1 MB
    vt_bytes = vt_code_upgraded.encode("utf-8")
    vt_sha = hashlib.sha256(vt_bytes).hexdigest()
    vt_b85 = base64.b85encode(lzma.compress(vt_bytes, preset=9)).decode("ascii")
    nb["cells"][33]["source"] = [
        "# Upstream V66AG code cell 31 upgraded with Quad-Neural ours_v120 (0.65 total neural weight).\n",
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n",
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{vt_b85}'))\n",
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{vt_sha}'\n",
        "exec(compile(_v66ag_body.decode('utf-8'), '<v66ag_vt_quad_v120>', 'exec'), globals())\n",
    ]
    nb["cells"][33]["outputs"] = []
    nb["cells"][33]["execution_count"] = None

    # 4. Update title markdown cell 0
    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN: V66AG 0.517 + Analog + NLC + Quad-Neural VT (v120) + Formula-Consensus + Working ICE+GL H1N1 + DreaMS 201M\n",
        "\n",
        "Full end-to-end offline pipeline combining:\n",
        "1. V66AG 0.517 bedrock + Analog Channel + `vtpid` + VT x Analog Agreement\n",
        "2. Neutral-Loss Consistency (`NLC`, Ranks 2-25) before VT\n",
        "3. Quad-Neural VT (`v2 + x1full + v80 + ours_v120` 120-epoch scorer)\n",
        "4. Formula-Consensus Shortlist Evidence Overlay\n",
        "5. Forward MS/MS Isomer Fusion (`ICEBERG + GLACIER H1N1`, `[0.5, 0.5]` — attached & active!)\n",
        "6. Orthogonal DreaMS 201M Foundation Model Class-2 Reranker (gated `library_max < 0.90`)\n",
    ]

    # 4b. Patch Cell 36 (ICE+GL) with Py3.13 wheel shim so cp312 rdkit wheel doesn't break ICEBERG/GLACIER on Py3.13
    ice_src = "".join(nb["cells"][36]["source"])
    ice_hook = "            _FW['site'] = os.path.exists(os.path.join(_FW_SITE, '.ice_site_ok'))"
    assert ice_hook in ice_src, "Could not locate _FW['site'] hook in Cell 36"
    py313_shim = """            # Py3.13 compatibility shim: install pure-Python ICE/GL wheels into _FW_SITE, skip cp312 rdkit wheel (RDKit 2026.03.3 is already installed)
            if _sys.version_info[:2] != (3, 12):
                import glob as _fw_glob, subprocess as _fw_sub
                _wsrc = sorted(_fw_glob.glob(os.path.join(_ice_pkg, 'wheels', '*.whl.ice')) + _fw_glob.glob(os.path.join(_ice_pkg, 'wheels', '*.whl')))
                _mark = os.path.join(_FW_SITE, '.ice_site_ok')
                _want = '\\n'.join(os.path.basename(w) for w in _wsrc)
                if _wsrc and not (os.path.exists(_mark) and open(_mark).read() == _want):
                    _wd = os.path.join(_FW_SITE, '.wheels_py313')
                    os.makedirs(_wd, exist_ok=True)
                    _whls = []
                    for _w in _wsrc:
                        _bn = os.path.basename(_w)[:-4] if _w.endswith('.ice') else os.path.basename(_w)
                        if 'cp312' in _bn.lower() and 'rdkit' in _bn.lower():
                            continue
                        _dst = os.path.join(_wd, _bn)
                        _fw_shutil.copyfile(_w, _dst)
                        _whls.append(_dst)
                    if _whls:
                        _rr = _fw_sub.run([_sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-compile', '--disable-pip-version-check', '--upgrade', '--target', _FW_SITE] + _whls, stdout=_fw_sub.PIPE, stderr=_fw_sub.STDOUT, text=True)
                        if _rr.returncode == 0:
                            _fw_shutil.rmtree(_wd, ignore_errors=True)
                            with open(_mark, 'w') as _mf:
                                _mf.write(_want)
                            print(f'[icegl2] Py3.13 wheel shim installed {len(_whls)} pure-Python wheels cleanly!', flush=True)
                        else:
                            print('[icegl2] Py3.13 wheel shim warning:', _rr.stdout[-400:], flush=True)
            _FW['site'] = os.path.exists(os.path.join(_FW_SITE, '.ice_site_ok'))"""
    ice_src = ice_src.replace(ice_hook, py313_shim, 1)
    nb["cells"][36]["source"] = [line + "\n" for line in ice_src.splitlines()]
    nb["cells"][36]["outputs"] = []
    nb["cells"][36]["execution_count"] = None

    # 5. Insert NLC right before Cell 33 (after Cell 32 Analog Channel, before VT), and append DreaMS after Cell 36 (ICE+GL)
    cells = nb["cells"]
    new_cells = cells[:33] + [nlc_cell] + cells[33:] + [dreams_cell]
    nb["cells"] = new_cells

    # Verify every single code cell compiles cleanly
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            # Skip IPython magics if any
            clean_lines = [l for l in src.splitlines() if not l.lstrip().startswith(("%", "!"))]
            compile("\n".join(clean_lines), f"<cell_{idx}>", "exec")

    out_nb = OUT_DIR / "casmi_titan_v66ag_dreams_icegl.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    size_kb = out_nb.stat().st_size / 1024.0
    print(f"Wrote {out_nb} ({len(nb['cells'])} cells, {size_kb:.1f} KB) — ALL cells compiled cleanly!")

    # 6. Write kernel-metadata.json (fixing missing iceberg + glacier + adding ours_v120 + DreaMS + WSP)
    meta = {
        "id": "redaelkrouchni2/casmi26-titan-v66ag-dreams-icegl",
        "title": "CASMI26 Titan V66AG DreaMS ICEGL",
        "code_file": "casmi_titan_v66ag_dreams_icegl.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": [
            "samartalwar/casmi-2026-spectral-library-massbankharmonized",
            "sanpier/casmi-spectrum-model-v1",
            "taeyangg4/casmi26-extlib-gnps-full",
            "dmitriigluzdov/casmi26-fold-safe-fpnet",
            "taeyangg4/casmi26-fr3to25-clean",
            "dmitriigluzdov/casmi26-natural-product-knowledge-table",
            "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
            "dmitriigluzdov/casmi26-pubchem-popularity-prior",
            "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
            "bgunshui/casmi26-scorer-v2-model",
            "ishankarnick/casmi-scorer-x1full",
            "ishankarnick/casmi26-vt0",
            "ishankarnick/casmi26-vtlp",
            "ishankarnick/casmi26-vtpid",
            "ahmedberatozer/casmi26-glacier",
            "ahmedberatozer/casmi26-iceberg",
            "sanpier/catalogue-experiment-saner",
            "metric/rdkit-2026-3-3-wheel",
            "redaelkrouchni2/casmi26-dreams-pretrained",
            "redaelkrouchni2/casmi26-dreams-fp-head-v4",
        ],
        "kernel_sources": [
            "popwenman/casmi26-scorer-train-v80",
            "redaelkrouchni2/casmi26-scorer-train-v120-bigboom",
        ],
        "competition_sources": [
            "enveda-CASMI26-molecule-id-mass-spectra",
        ],
        "model_sources": [
            "kingdamon/casmi26-wsp-spectrum-embedder/pyTorch/wsp-quad-scale-dual-encoder/1",
        ],
    }
    out_meta = OUT_DIR / "kernel-metadata.json"
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_meta}")


if __name__ == "__main__":
    main()
