#!/usr/bin/env python3
"""Build TWO clean, isolated, Rank-1-safe A/B notebooks on top of the exact 0.521 base:

  1. `kaggle/casmi-titan-v6-stf-safe`:
     Exact 0.521 (`AS355`, `[0.65, 0.65]`, `NLC_ON=False`, `SDR`)
     + Formula-Posterior Listwise Set-Transformer in `fcell_34` (fork-deadlock-free)
     + ORIGINAL `fcell_43` (`S > 6.0 and pop >= 5.0`) KEPT 100% UNTOUCHED!

  2. `kaggle/casmi-titan-v6-dreams-safe`:
     Exact 0.521 (`AS355`, `[0.65, 0.65]`, `NLC_ON=False`, `SDR`)
     + Engine-2 `kyuoma45` multi-source `LGBMRanker` (`+0.01091` Class-2 CV)
     + `DreaMS v7-E2E` (`201M` 3-block unfrozen) `CSI:FingerID + CLIP` (Ranks 2-25 ONLY, Rank-1 LOCKED!)
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
from pathlib import Path

from build_titan_v3_apex_arbiter import patch_runner as patch_fcell34_runner
from build_titan_v3_apex_arbiter import patch_v17_patch as patch_fcell34_v17
from build_titan_v4_dreams_csi import DREAMS_V7_RERANK_CELL
from build_titan_v5_e2_lgbranker import patch_casmi_engine

SRC_NB = Path("kaggle/casmi-titan-v66ag-icegl-clean/casmi_titan_v66ag_icegl_clean.ipynb")
SRC_META = Path("kaggle/casmi-titan-v66ag-icegl-clean/kernel-metadata.json")
KOZY_NB = Path("/tmp/ref_520/kozy520/casmi26-lb-0-520-v66ag-nlc-overlay-ice-gl.ipynb")
EXP394_NB = Path("/tmp/ref_520/exp394/casmi26-exp394-0520-v66ag-sdr.ipynb")


def make_0521_base() -> tuple[dict, dict]:
    nb = json.loads(SRC_NB.read_text())
    kozy = json.loads(KOZY_NB.read_text())
    nb["cells"][34]["source"] = kozy["cells"][34]["source"]

    c33_src = "".join(nb["cells"][33]["source"]).replace("NLC_ON = True", "NLC_ON = False", 1)
    assert "NLC_ON = False" in c33_src
    nb["cells"][33]["source"] = c33_src.splitlines(keepends=True)

    c37_src = "".join(nb["cells"][37]["source"])
    assert "ICEGL_GL_POLICY = 'H1N1'" in c37_src and ".ice_site_ok" in c37_src
    c37_src = c37_src.replace("ICEGL_GL_POLICY = 'H1N1'", "ICEGL_GL_POLICY = 'AS355'", 1)
    c37_src = c37_src.replace("[0.5, 0.5], top_n=25, min_covered=2", "[0.65, 0.65], top_n=25, min_covered=2", 1)
    nb["cells"][37]["source"] = c37_src.splitlines(keepends=True)

    exp394 = json.loads(EXP394_NB.read_text())
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v6_sdr_cell",
        "metadata": {},
        "outputs": [],
        "source": "".join(exp394["cells"][38]["source"]).splitlines(keepends=True),
    })

    meta = json.loads(SRC_META.read_text())
    meta["kernel_sources"] = [k for k in meta.get("kernel_sources", []) if "v120" not in k]
    return nb, meta


def unpack_cell6(nb: dict):
    c6_src = "".join(nb["cells"][6]["source"])
    tree6 = ast.parse(c6_src)
    b85_str = next(n.args[0].value for n in ast.walk(tree6) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "b85decode")
    c6_body = lzma.decompress(base64.b85decode(b85_str)).decode("utf-8")
    m_b64 = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", c6_body)
    m_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", c6_body)
    frozen_nb = json.loads(base64.b64decode(m_b64.group(1)).decode("utf-8"))
    return c6_src, b85_str, c6_body, m_b64.group(1), m_sha.group(1), frozen_nb


def repack_cell6(nb: dict, c6_src: str, b85_str: str, c6_body: str, old_b64: str, old_sha: str, frozen_nb: dict) -> str:
    new_frozen_bytes = json.dumps(frozen_nb, separators=(",", ":")).encode("utf-8")
    new_frozen_sha = hashlib.sha256(new_frozen_bytes).hexdigest()
    new_frozen_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")
    c6_body_new = c6_body.replace(old_sha, new_frozen_sha).replace(old_b64, new_frozen_b64)
    c6_body_bytes = c6_body_new.encode("utf-8")
    new_c6_hash = hashlib.sha256(c6_body_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(c6_body_bytes, preset=6)).decode("ascii")
    m_old_c6_hash = re.search(r"== '([0-9a-f]{64})'", c6_src)
    c6_src_new = c6_src.replace(b85_str, new_b85).replace(m_old_c6_hash.group(1), new_c6_hash)
    verify_ns = {}
    exec(c6_src_new.split("exec(")[0], verify_ns)
    assert hashlib.sha256(verify_ns["_v66ag_body"]).hexdigest() == new_c6_hash
    nb["cells"][6]["source"] = c6_src_new.splitlines(keepends=True)
    return new_frozen_sha


def build_arm_a_stf_safe() -> None:
    nb, meta = make_0521_base()
    c6_src, b85_str, c6_body, old_b64, old_sha, frozen_nb = unpack_cell6(nb)

    # Patch ONLY fcell_34 (Set-Transformer), leaving fcell_43 (pop>=5.0 gate) 100% UNTOUCHED!
    f34_src = "".join(frozen_nb["cells"][34]["source"])
    tree34 = ast.parse(f34_src)
    v17_orig = core_orig = runner_orig = None
    for node in tree34.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "V17_PATCH":
                    v17_orig = ast.literal_eval(node.value)
                elif isinstance(t, ast.Name) and t.id == "CORE":
                    core_orig = ast.literal_eval(node.value)
                elif isinstance(t, ast.Name) and t.id == "RUNNER":
                    runner_orig = ast.literal_eval(node.value)
    v17_new = patch_fcell34_v17(v17_orig)
    runner_new = patch_fcell34_runner(runner_orig)
    ast.parse(core_orig + v17_new)
    f34_lines = f34_src.splitlines(keepends=True)
    for idx_l, line in enumerate(f34_lines):
        if line.startswith("V17_PATCH = "):
            f34_lines[idx_l] = f"V17_PATCH = {repr(v17_new)}\n"
        elif line.startswith("RUNNER = "):
            f34_lines[idx_l] = f"RUNNER = {repr(runner_new)}\n"
    f34_new = "".join(f34_lines)
    ast.parse(f34_new)
    frozen_nb["cells"][34]["source"] = f34_new.splitlines(keepends=True)

    sha = repack_cell6(nb, c6_src, b85_str, c6_body, old_b64, old_sha, frozen_nb)
    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v6-A: 0.521 Base + Fork-Safe Set-Transformer (Original pop>=5.0 fcell_43 Gate Intact!)\n",
        "Strict A/B isolation: Formula Posterior + Listwise Set-Transformer in fcell_34, ZERO changes to Rank-1 gate in fcell_43.\n",
    ]
    out_dir = Path("kaggle/casmi-titan-v6-stf-safe")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "casmi_titan_v6_stf_safe.ipynb").write_text(json.dumps(nb, indent=1))
    meta["id"] = "redaelkrouchni2/casmi26-titan-v6-stf-safe"
    meta["title"] = "CASMI26 Titan v6 STF Safe"
    meta["code_file"] = "casmi_titan_v6_stf_safe.ipynb"
    if "redaelkrouchni2/casmi26-apex-v3-settransformer-arbiter" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("redaelkrouchni2/casmi26-apex-v3-settransformer-arbiter")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[ARM A OK] {out_dir} (39 cells, FROZEN_SHA256={sha[:12]})")


def build_arm_b_dreams_e2_safe() -> None:
    nb, meta = make_0521_base()
    c6_src, b85_str, c6_body, old_b64, old_sha, frozen_nb = unpack_cell6(nb)

    # Upgrade Engine 2 (kyuoma45 + LGBMRanker) in fcell_32, keep fcell_34 & fcell_43 100% untouched!
    f32_src = "".join(frozen_nb["cells"][32]["source"])
    tree32 = ast.parse(f32_src)
    eng_files = None
    for node in tree32.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "ENG_FILES":
                    eng_files = ast.literal_eval(node.value)
    eng_files["casmi_engine.py"] = patch_casmi_engine(eng_files["casmi_engine.py"])
    f32_lines = f32_src.splitlines(keepends=True)
    for idx_l, line in enumerate(f32_lines):
        if line.startswith("ENG_FILES = "):
            f32_lines[idx_l] = f"ENG_FILES = {repr(eng_files)}\n"
            break
    frozen_nb["cells"][32]["source"] = "".join(f32_lines).splitlines(keepends=True)

    sha = repack_cell6(nb, c6_src, b85_str, c6_body, old_b64, old_sha, frozen_nb)

    # Append DreaMS v7-E2E CSI+CLIP Rank-1-Locked cell as Cell 39
    ast.parse(DREAMS_V7_RERANK_CELL)
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v6_dreams_v7_csi",
        "metadata": {},
        "outputs": [],
        "source": DREAMS_V7_RERANK_CELL.splitlines(keepends=True),
    })
    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v6-B: 0.521 Base + Engine-2 kyuoma45 LGBMRanker + DreaMS v7-E2E CSI+CLIP (Rank-1 Locked)\n",
        "Strict A/B isolation: original fcell_34 & fcell_43 untouched, Rank-1 strictly locked.\n",
    ]
    out_dir = Path("kaggle/casmi-titan-v6-dreams-safe")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "casmi_titan_v6_dreams_safe.ipynb").write_text(json.dumps(nb, indent=1))
    meta["id"] = "redaelkrouchni2/casmi26-titan-v6-dreams-safe"
    meta["title"] = "CASMI26 Titan v6 DreaMS Safe"
    meta["code_file"] = "casmi_titan_v6_dreams_safe.ipynb"
    for ds in ["kyuoma45/casmi26-o-e2rows", "redaelkrouchni2/casmi26-dreams-pretrained", "redaelkrouchni2/casmi26-dreams-v7-e2e-weights"]:
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[ARM B OK] {out_dir} (40 cells, FROZEN_SHA256={sha[:12]})")


def main() -> None:
    build_arm_a_stf_safe()
    build_arm_b_dreams_e2_safe()


if __name__ == "__main__":
    main()
