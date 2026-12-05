#!/usr/bin/env python3
"""Build strictly binary (ZERO popularity/citation counts) COCONUT 2.0 + LOTUS InChIKey14 lookup.

Output: `offline_kit/data/coconut_lotus_ik14.parquet`
Columns: `inchikey14` (str, 14 chars, sorted unique), `in_coconut` (bool), `in_lotus` (bool).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from offline_kit import DATA_DIR


def main() -> None:
    coco_full_p = Path("/tmp/v16_sources/coconut_full/coconut_structures.parquet")
    coco_p = Path("/tmp/v16_sources/coconut/coco_candidates.parquet")
    lotus_p = Path("/tmp/v16_sources/lotus/candidates_lotus.parquet")
    assert coco_full_p.is_file() and lotus_p.is_file(), "Missing full COCONUT/LOTUS downloaded parquets!"

    coco_set: set[str] = set()
    df_cf = pd.read_parquet(coco_full_p, columns=["key"])
    coco_set.update(str(x).strip()[:14] for x in df_cf["key"].dropna() if len(str(x).strip()) >= 14)
    if coco_p.is_file():
        df_cc = pd.read_parquet(coco_p, columns=["inchikey14"])
        coco_set.update(str(x).strip()[:14] for x in df_cc["inchikey14"].dropna() if len(str(x).strip()) >= 14)

    lotus_df = pd.read_parquet(lotus_p, columns=["inchikey14"])
    lotus_set = {str(x).strip()[:14] for x in lotus_df["inchikey14"].dropna() if len(str(x).strip()) >= 14}
    all_iks = sorted(coco_set | lotus_set)

    out_df = pd.DataFrame({
        "inchikey14": all_iks,
        "in_coconut": [ik in coco_set for ik in all_iks],
        "in_lotus": [ik in lotus_set for ik in all_iks],
    })
    assert list(out_df.columns) == ["inchikey14", "in_coconut", "in_lotus"]
    out_path = DATA_DIR / "coconut_lotus_ik14.parquet"
    out_df.to_parquet(out_path, index=False, compression="zstd")
    print(
        f"[COCONUT+LOTUS BINARY PRIOR OK] {out_path} ({out_path.stat().st_size/1e6:.2f} MB) | "
        f"total_unique_ik14={len(out_df):,} | COCONUT={len(coco_set):,} | LOTUS={len(lotus_set):,} | "
        f"overlap={len(coco_set & lotus_set):,} | ZERO popularity columns!"
    )


if __name__ == "__main__":
    main()
