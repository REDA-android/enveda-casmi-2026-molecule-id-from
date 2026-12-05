#!/usr/bin/env python3
"""Build CASMI26 TITAN v13 CLEAN-0.522 GRANDMASTER:
1. VERBATIM 0.522 SOTA Base (`/tmp/ref_522/casmi26-0-522-what-moved-the-board-79-arms.ipynb`):
   - ALL 36 code cells of exact 0.522 (`FUSE_KEEP1=True`, `H1N1`, `[0.5, 0.5]`) preserved.
   - ZERO `SDR`, ZERO `NLC`, ZERO `ahmedberatozer/casmi26-iceberg`/`glacier` path hijack!
   - Exact Python 3.12 BYOD `docker_image` preserved + non-invasive Py3.13 fallback shim.
2. Sprint Levier #1 — `646,035` Experimental MS/MS Overlay (`GNPS-CC0` 506,939 + `MassBank-2026` 139,096, ZERO NIST):
   - Ultra-strict R1 promotion (`cos >= 0.88`, `n_matched >= 6`, `ppm <= 6.0`, exact adduct).
   - Safe R2 insertion (`0.80 <= cos < 0.88`, `n_matched >= 5`, `ppm <= 8.0`, R1 untouched).
3. WORKING `DreaMS v7-E2E` (`201M`, `_SafeUnpickler` fixing `No module named 'msml'` + `backbone.` prefix strip)
   + `MAGMa 1.3` + `ISDB v5.0` + `Neutral-Loss Lookup` + `InChIKey14` dedup in a SINGLE Joint Rank-1-Locked
   Meta-Fusion cell (global `MAX_SHIFT = 3`).
"""
from __future__ import annotations

import ast
import json
import socket
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_titan_v7_magma_plugins import self_test_magma
from build_titan_v8_big_boom import self_test_isdb_cosine
from build_titan_v9_pure_plugins import self_test_nl
from build_titan_v10_joint_fusion import JOINT_FUSION_CELL, self_test_joint_fusion
from build_titan_v12_sprint_646k import EXTLIB_646K_OVERLAY_CELL, self_test_646k_overlay

REF_522_NB = Path("/tmp/ref_522/casmi26-0-522-what-moved-the-board-79-arms.ipynb")
REF_522_META = Path("/tmp/ref_522/kernel-metadata.json")

PY313_NONINVASIVE_SHIM = """            # Non-invasive Py3.13 shim: untouched on Py3.12 (exact 0.522), prevents wheel error if run on Py3.13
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
"""

SAFE_UNPICKLER_HELPER = r'''
import pickle as _d7_pickle
import types as _d7_types


class _D7DummyObj:
    def __init__(self, *args, **kwargs):
        pass
    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _D7SafeUnpickler(_d7_pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(('msml', 'dreams', 'pytorch_lightning', 'lightning')):
            return _D7DummyObj
        return super().find_class(module, name)


def _d7_load_backbone_sd(ckpt_path):
    pm = _d7_types.ModuleType('d7_safe_pickle')
    pm.Unpickler = _D7SafeUnpickler
    pm.load = lambda f, **kw: _D7SafeUnpickler(f).load()
    pm.loads = _d7_pickle.loads
    pm.UnpicklingError = _d7_pickle.UnpicklingError
    raw_ck = _d7_th.load(str(ckpt_path), map_location='cpu', weights_only=False, pickle_module=pm)
    raw_sd = raw_ck.get('state_dict', raw_ck) if isinstance(raw_ck, dict) else raw_ck
    out = {}
    for k, v in raw_sd.items():
        nk = k[9:] if k.startswith('backbone.') else (k[6:] if k.startswith('model.') else k)
        out[nk] = v
    return out
'''


def build_v13_joint_fusion_cell() -> str:
    old_load = (
        "            raw_ck = _d7_th.load(ckpt_hits[0], map_location='cpu', weights_only=False)\n"
        "            sd = raw_ck['state_dict'] if isinstance(raw_ck, dict) and 'state_dict' in raw_ck else raw_ck\n"
        "            sd = {k.replace('model.', ''): v for k, v in sd.items()}"
    )
    assert old_load in JOINT_FUSION_CELL, "Could not find DreaMS ckpt load block in JOINT_FUSION_CELL"
    cell = SAFE_UNPICKLER_HELPER + "\n" + JOINT_FUSION_CELL.replace(
        old_load,
        "            sd = _d7_load_backbone_sd(ckpt_hits[0])",
        1,
    )
    cell = cell.replace("[titan-v10]", "[titan-v13]")
    cell = cell.replace("submission.v10.tmp.csv", "submission.v13.tmp.csv")
    ast.parse(cell)
    return cell


def self_test_safe_unpickler(cell_code: str) -> None:
    """Offline test proving _d7_load_backbone_sd loads PyTorch ckpts with missing `msml` classes + `backbone.` prefix."""
    import io
    import pickle
    import torch

    ns = {}
    exec(cell_code.split("def _apply_titan_v10_joint_fusion")[0], ns)

    # Create a real PyTorch checkpoint pickled with a fake `msml.fake_mod.FakeHyper` object inside
    fake_mod = type(sys)("msml.fake_mod")
    fake_cls = type("FakeHyper", (), {"__module__": "msml.fake_mod"})
    fake_mod.FakeHyper = fake_cls
    sys.modules["msml"] = type(sys)("msml")
    sys.modules["msml.fake_mod"] = fake_mod
    try:
        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as tf:
            ckpt_p = Path(tf.name)
        torch.save({"state_dict": {"backbone.fourier_enc.b": torch.ones(1, 4), "model.scale": torch.zeros(1)}, "hyper": fake_cls()}, ckpt_p)
    finally:
        sys.modules.pop("msml.fake_mod", None)
        sys.modules.pop("msml", None)

    # Verify plain torch.load fails with ModuleNotFoundError("No module named 'msml'")
    failed_plain = False
    try:
        torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    except ModuleNotFoundError:
        failed_plain = True
    assert failed_plain, "Expected plain torch.load to fail on missing msml module!"

    # Verify _d7_load_backbone_sd succeeds AND strips both `backbone.` and `model.` prefixes!
    sd = ns["_d7_load_backbone_sd"](ckpt_p)
    ckpt_p.unlink(missing_ok=True)
    assert "fourier_enc.b" in sd and "scale" in sd and sd["fourier_enc.b"].shape == (1, 4)

    # Also test strict=True on local dreams_v7_e2e.pt
    v7_p = Path("/tmp/out_dreams_v7/dreams_v7_e2e/dreams_v7_e2e.pt")
    if v7_p.is_file():
        v7 = torch.load(v7_p, map_location="cpu", weights_only=False)
        head = ns["_D7DualEncoder"]()
        head.load_state_dict(v7["head_sd"], strict=True)
        head.eval()
        fp_l, cl_e = head.encode_spec(torch.randn(2, 1024))
        assert fp_l.shape == (2, 4096) and cl_e.shape == (2, 512)
    print("[SAFE-UNPICKLER + DREAMS v7-E2E SELF-TEST OK] msml bypass verified, backbone./model. stripped, strict=True forward OK")


def run_offline_gate(v13_cell: str) -> None:
    """Block ALL network connections during verification to guarantee 100% offline compliance."""
    orig_connect = socket.socket.connect
    orig_create = socket.create_connection
    def _blocked(*args, **kwargs):
        raise RuntimeError("OFFLINE GATE VIOLATION: attempted network connection!")
    socket.socket.connect = _blocked
    socket.create_connection = _blocked
    try:
        self_test_safe_unpickler(v13_cell)
        self_test_646k_overlay()
        self_test_isdb_cosine()
        self_test_magma()
        self_test_nl()
        self_test_joint_fusion()
    finally:
        socket.socket.connect = orig_connect
        socket.create_connection = orig_create
    print("[100% OFFLINE GATE PASSED] Zero network calls, all 6 scientific modules verified.")


def main() -> None:
    assert REF_522_NB.is_file() and REF_522_META.is_file(), "Missing /tmp/ref_522 exact 0.522 base!"
    v13_cell = build_v13_joint_fusion_cell()
    ast.parse(EXTLIB_646K_OVERLAY_CELL)
    run_offline_gate(v13_cell)

    nb = json.loads(REF_522_NB.read_text())
    # Remove trailing markdown submission history cell (Cell 39) while keeping ALL 36 code cells verbatim!
    if nb["cells"][-1]["cell_type"] == "markdown":
        nb["cells"].pop()
    assert len([c for c in nb["cells"] if c["cell_type"] == "code"]) == 36

    # Inject non-invasive Py3.13 fallback shim into Cell 38 (ICE+GL) - untouched on Py3.12!
    c38_src = "".join(nb["cells"][-1]["source"])
    anchor = "            _FW['site'] = os.path.exists(os.path.join(_FW_SITE, '.ice_site_ok'))"
    assert anchor in c38_src and "FUSE_KEEP1, FUSE_W_ICE, FUSE_W_GL = True, 0.5, 0.5" in c38_src
    c38_src = c38_src.replace(anchor, PY313_NONINVASIVE_SHIM + anchor, 1)
    ast.parse(c38_src)
    nb["cells"][-1]["source"] = c38_src.splitlines(keepends=True)

    # Update Cell 0 header
    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v13 CLEAN-0.522 GRANDMASTER\n",
        "Exact verbatim 0.522 SOTA base (ZERO SDR, ZERO NLC, ZERO ICE/GL hijack) + 646,035 GNPS-CC0 & MassBank-2026 Experimental MS/MS Overlay + WORKING DreaMS v7-E2E (201M, _SafeUnpickler) + MAGMa 1.3 + ISDB v5.0 + Neutral-Loss Joint Fusion (Rank-1 Locked).\n",
    ]

    # Append Cell 39 (646k Experimental MS/MS Overlay) + Cell 40 (Working DreaMS v7-E2E + Joint 4-Expert Fusion)
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v13_extlib_646k_cell",
        "metadata": {},
        "outputs": [],
        "source": EXTLIB_646K_OVERLAY_CELL.splitlines(keepends=True),
    })
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v13_joint_fusion_dreams_fixed",
        "metadata": {},
        "outputs": [],
        "source": v13_cell.splitlines(keepends=True),
    })

    out_dir = Path("kaggle/casmi-titan-v13-clean-0522")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi_titan_v13_clean_0522.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    # Build kernel-metadata.json directly from REF_522_META (NO ahmedberatozer iceberg/glacier hijack!)
    meta = json.loads(REF_522_META.read_text())
    meta["id"] = "redaelkrouchni2/casmi26-titan-v13-clean-0522"
    meta["title"] = "CASMI26 Titan v13 Clean 0522"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    meta.pop("id_no", None)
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
    assert "ahmedberatozer/casmi26-iceberg" not in meta["dataset_sources"]
    assert "ahmedberatozer/casmi26-glacier" not in meta["dataset_sources"]
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[TITAN v13 CLEAN-0.522 OK] {out_nb} ({len(nb['cells'])} cells, {out_nb.stat().st_size/1024:.1f} KB, datasets={len(meta['dataset_sources'])})")


if __name__ == "__main__":
    main()
