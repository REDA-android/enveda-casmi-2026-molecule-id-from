#!/usr/bin/env python3
"""One-time local builder materializing offline raw skill data into `offline_kit/data/`.

Avoids duplicating `extlib-646k` (`GNPS-CC0` 506,939 + `MassBank-2026` 139,096) and `ISDB v5.0`
already mounted as separate Kaggle datasets. Instead materializes:
  1. `offline_kit/data/formula_physics_lookup.parquet`: exact monoisotopic mass, RDBE validity,
     RDBE value, and intrinsic CHNOPS NP plausibility for every unique formula in the CASMI candidate tier.
  2. `offline_kit/data/mcule_intrinsic_priors.parquet`: 22,628 MassBank/NP structures pre-scored
     with graph-only `Ertl NP-Score`, `SA_Score`, and ESI+ / ESI- ionizable polarity, sorted by
     `exact_mass` for sub-millisecond `np.searchsorted` offline lookup.
  3. `offline_kit/data/manifest.json`: SHA-256 provenance manifest for all files in `offline_kit/`.
  4. `offline_kit/dataset-metadata.json`: ready-to-upload Kaggle Dataset descriptor.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from offline_kit import DATA_DIR, KIT_ROOT, TABLES_DIR
from offline_kit.modules.adduct_physics import formula_exact_mass, load_adduct_catalogue
from offline_kit.modules.intrinsic_chemistry import (
    ertl_np_and_sa,
    formula_rdbe_and_np_elem,
    ionizable_polarity_score,
)
from offline_kit.modules.neutral_loss import load_neutral_loss_atlas


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_formula_physics_table() -> Path:
    tf_path = REPO_ROOT / "data/external/np_panel/panel_tier_formulas.parquet"
    mc_path = REPO_ROOT / "data/external/np_panel/main_candidates.parquet"
    forms = set()
    if tf_path.is_file():
        forms.update(pd.read_parquet(tf_path, columns=["formula"])["formula"].dropna().astype(str).unique())
    if mc_path.is_file():
        forms.update(pd.read_parquet(mc_path, columns=["formula"])["formula"].dropna().astype(str).unique())
    forms.discard("")
    rows = []
    for f in sorted(forms):
        em = formula_exact_mass(f)
        rdbe_ok, rdbe_val, np_el = formula_rdbe_and_np_elem(f)
        rows.append((f, em if em is not None else np.nan, rdbe_ok, rdbe_val, np_el))
    out = pd.DataFrame(rows, columns=["formula", "exact_mass", "rdbe_valid", "rdbe", "np_elem"])
    out_path = DATA_DIR / "formula_physics_lookup.parquet"
    out.to_parquet(out_path, index=False)
    print(f"[DATA 1/2] Wrote {out_path} ({len(out):,} unique formulas, {out_path.stat().st_size/1024:.1f} KB)")
    return out_path


def build_mcule_intrinsic_priors() -> Path:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    src_path = Path("/tmp/sprint_libs/pool_mcule.parquet")
    assert src_path.is_file(), f"Missing {src_path}; run sprint library download first."
    df = pd.read_parquet(src_path)
    n = len(df)
    np_scores = np.zeros(n, dtype=np.float32)
    sa_scores = np.full(n, 5.0, dtype=np.float32)
    pol_pos = np.zeros(n, dtype=np.float32)
    pol_neg = np.zeros(n, dtype=np.float32)
    exact_m = np.full(n, np.nan, dtype=np.float64)
    keep = np.zeros(n, dtype=bool)

    for i, sm in enumerate(df["normalized_smiles"].astype(str)):
        m = Chem.MolFromSmiles(sm)
        if m is None:
            continue
        np_sc, sa_sc = ertl_np_and_sa(m)
        np_scores[i] = np_sc
        sa_scores[i] = sa_sc
        pol_pos[i] = ionizable_polarity_score(m, "positive")
        pol_neg[i] = ionizable_polarity_score(m, "negative")
        exact_m[i] = float(rdMolDescriptors.CalcExactMolWt(m))
        keep[i] = True

    out = df.loc[keep, ["inchikey14", "normalized_smiles", "molecular_formula", "source"]].copy()
    out["exact_mass"] = exact_m[keep]
    out["ertl_np"] = np_scores[keep]
    out["sa_score"] = sa_scores[keep]
    out["ion_pos"] = pol_pos[keep]
    out["ion_neg"] = pol_neg[keep]
    out = out.sort_values("exact_mass", kind="mergesort").reset_index(drop=True)
    out_path = DATA_DIR / "mcule_intrinsic_priors.parquet"
    out.to_parquet(out_path, index=False)
    print(f"[DATA 2/2] Wrote {out_path} ({len(out):,} structures sorted by exact_mass, {out_path.stat().st_size/1024:.1f} KB)")
    return out_path


def write_manifest_and_kaggle_meta() -> None:
    by_name, aliases = load_adduct_catalogue()
    atlas = load_neutral_loss_atlas()
    files_info = {}
    for p in sorted(KIT_ROOT.rglob("*")):
        if p.is_file() and "__pycache__" not in str(p) and p.name not in ("manifest.json", "dataset-metadata.json"):
            rel = str(p.relative_to(KIT_ROOT))
            files_info[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    manifest = {
        "kit_version": "1.0.0",
        "offline_compliant": True,
        "adducts_count": len(by_name),
        "adduct_aliases_count": len(aliases),
        "neutral_losses_count": len(atlas),
        "external_offline_datasets_not_duplicated": [
            "aryanawasthiteykik/casmi26-gnps-community-cc0",
            "navyadevadiga/casmi26-massbank-lib-own",
            "hemantkumarbk/isdb-np-insilico-msms-library",
            "redaelkrouchni2/casmi26-magma-13-offline",
            "redaelkrouchni2/casmi26-dreams-v7-e2e-weights",
        ],
        "files": files_info,
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    meta = {
        "title": "CASMI26 Offline Science Kit",
        "id": "redaelkrouchni2/casmi26-offline-science-kit",
        "licenses": [{"name": "apache-2.0"}],
    }
    (KIT_ROOT / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST OK] Tracked {len(files_info)} files + wrote offline_kit/dataset-metadata.json")


def main() -> None:
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    assert (TABLES_DIR / "adducts_49.json").is_file()
    assert (TABLES_DIR / "neutral_losses_atlas.json").is_file()
    assert (TABLES_DIR / "atomic_masses_iupac.json").is_file()
    build_formula_physics_table()
    build_mcule_intrinsic_priors()
    write_manifest_and_kaggle_meta()
    print(f"[DONE] Offline skill data built cleanly in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
