#!/usr/bin/env python3
"""Build the ~400-query paired-CV probe set (test.parquet schema) from `train.parquet` enveda-180 spectra.

Rules (strict leakage control):
  * only molecules of `fold_identity == 0`, with enveda-180 timsTOF spectra;
  * ICEBERG/GLACIER (MassSpecGym `msg_all`) and DreaMS v7 (MassBank x mcule) must never have seen the molecule:
    drop every InChIKey14 present in MassSpecGym or in the MassBank library;
  * 'strong' queries = molecule also present in other public libs (those library spectra stay visible, as for real
    Class-1 test molecules); 'weak' queries = enveda-180 only (no other library spectrum, like Class 2/3);
  * the query molecule's own enveda-180 spectra are the *queries*, so they must be removed from every library
    the pipeline mounts: the exclusion list is written to `exclude_ik14.json`.
Outputs in --out: probe_test.parquet (test schema), truth.parquet (molecule_id -> inchikey14, stratum), exclude_ik14.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parent.parent
STRUCT = REPO / "data/external/np_panel/casmi26-identity-disjoint-validation-folds/structures.parquet"
TEST_COLS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct",
             "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_orig", "collision_energy_ev",
             "collision_energy_orig_units"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/tmp/comp/train.parquet")
    ap.add_argument("--msg", default="/tmp/v16_sources/massspecgym/MassSpecGym.tsv")
    ap.add_argument("--massbank", default="/tmp/sprint_libs/spectra.parquet")
    ap.add_argument("--out", default="/tmp/cv_probe")
    ap.add_argument("--n_strong", type=int, default=160)
    ap.add_argument("--n_weak", type=int, default=240)
    ap.add_argument("--seed", type=int, default=20261206)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    st = pd.read_parquet(STRUCT, columns=["inchikey14", "fold_identity", "n_enveda_spectra", "libs", "n_pos"])
    msg = set(pd.read_csv(a.msg, sep="\t", usecols=["inchikey"]).inchikey.str[:14])
    mb = set(pd.read_parquet(a.massbank, columns=["inchikey"]).inchikey.astype(str).str[:14])
    f = st[(st.fold_identity == 0) & (st.n_enveda_spectra > 0) & ~st.inchikey14.isin(msg) & ~st.inchikey14.isin(mb)]
    only_env = f.libs.astype(str) == "enveda-180"
    rng = np.random.default_rng(a.seed)
    strong = f[~only_env]
    weak = f[only_env & (f.n_pos > 0)]          # ESI+ available so ICEBERG/GLACIER can score it
    pick_s = strong.iloc[rng.choice(len(strong), size=min(a.n_strong, len(strong)), replace=False)]
    pick_w = weak.iloc[rng.choice(len(weak), size=a.n_weak, replace=False)]
    sel = pd.concat([pick_s.assign(stratum="strong"), pick_w.assign(stratum="weak")], ignore_index=True)
    ik_set = sel.inchikey14.tolist()
    print(f"selected {len(sel)} molecules ({(sel.stratum == 'strong').sum()} strong-type, {(sel.stratum == 'weak').sum()} weak-type)")

    dset = ds.dataset(a.train, format="parquet")
    tbl = dset.to_table(
        filter=(ds.field("inchikey14").isin(ik_set)) & (ds.field("ingest_lib") == "enveda-180"),
        columns=["inchikey14", "ingest_lib", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct",
                 "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_orig", "collision_energy_ev",
                 "collision_energy_orig_units"],
    ).to_pandas()
    assert len(tbl) > 0, "no enveda-180 spectra found for the selected molecules"
    tbl = tbl.sort_values(["inchikey14", "base_peak_intensity"], ascending=[True, False], kind="mergesort")
    tbl = tbl.groupby("inchikey14", sort=False).head(16).reset_index(drop=True)      # test has 1-16 spectra/molecule
    ids = {ik: f"q_{i:05d}" for i, ik in enumerate(sorted(tbl.inchikey14.unique()))}
    tbl["molecule_id"] = tbl.inchikey14.map(ids)
    tbl["spectrum_id"] = [f"sq_{i:06d}" for i in range(len(tbl))]
    probe = tbl[TEST_COLS]
    probe.to_parquet(out / "probe_test.parquet", index=False)
    truth = sel[sel.inchikey14.isin(ids)].assign(molecule_id=lambda d: d.inchikey14.map(ids))[["molecule_id", "inchikey14", "stratum"]]
    truth.to_parquet(out / "truth.parquet", index=False)
    (out / "exclude_ik14.json").write_text(json.dumps(sorted(ids)))
    print(f"probe_test.parquet: {len(probe)} spectra / {probe.molecule_id.nunique()} molecules | strata:",
          truth.stratum.value_counts().to_dict(), "| ESI+ share:", round(float((probe.ionization_mode == 'positive').mean()), 3))


if __name__ == "__main__":
    main()
