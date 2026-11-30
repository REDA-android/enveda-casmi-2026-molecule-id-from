"""Inspect CASMI Parquet files without loading the full table into memory."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="Path to train.parquet or test.parquet")
    parser.add_argument("--batch-size", type=int, default=50_000)
    args = parser.parse_args()

    parquet = pq.ParquetFile(args.parquet)
    schema = parquet.schema_arrow
    print(f"File: {args.parquet}")
    print(f"Rows (metadata): {parquet.metadata.num_rows:,}")
    print(f"Row groups: {parquet.metadata.num_row_groups:,}")
    print("Schema:")
    for field in schema:
        print(f"  {field.name}: {field.type}")

    available = set(schema.names)
    count_columns = [c for c in ("molecule_id", "spectrum_id", "smiles") if c in available]
    category_columns = [c for c in ("adduct", "ionization_mode", "instrument_type") if c in available]
    columns = list(dict.fromkeys(count_columns + category_columns))
    if not columns:
        return

    molecule_ids: set[str] = set()
    spectrum_count = 0
    structures: set[str] = set()
    categories: dict[str, Counter[str]] = {name: Counter() for name in category_columns}

    for batch in parquet.iter_batches(batch_size=args.batch_size, columns=columns):
        spectrum_count += batch.num_rows
        data = batch.to_pydict()
        if "molecule_id" in data:
            molecule_ids.update(x for x in data["molecule_id"] if x is not None)
        if "smiles" in data:
            structures.update(x for x in data["smiles"] if x is not None)
        for name in category_columns:
            categories[name].update(str(x) for x in data[name] if x is not None)

    print(f"Rows scanned: {spectrum_count:,}")
    if "molecule_id" in available:
        print(f"Unique molecule_id: {len(molecule_ids):,}")
    if "smiles" in available:
        print(f"Unique SMILES strings: {len(structures):,}")
    for name, counts in categories.items():
        print(f"{name} values: {dict(counts.most_common(20))}")


if __name__ == "__main__":
    main()
