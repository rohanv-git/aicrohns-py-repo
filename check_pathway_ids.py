"""
check_pathway_ids.py  (READ-ONLY diagnostic)

Checks whether the integer 'pathway' column in the saved GSEA results is a
stable pathway ID, or just the row position within each cell type's res2d.

Reports, for SI and Colon:
  (1) how many integer IDs map to more than one pathway_name across cell types
  (2) a few example conflicts
  (3) whether res2d rows are sorted by NES or FDR (per cell type, in saved order)

Usage:
    python check_pathway_ids.py [base_dir]

base_dir defaults to ~/Documents/AI Project - Python. The GSEA pickles live in
<base_dir>/checkpoints (SI) and <base_dir>/checkpoints/colon (Colon); the
<base_dir>/results folder only holds P3-P5 outputs.
Nothing is written.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path("~/Documents/AI Project - Python").expanduser()
TARGETS = {
    "Small intestine": BASE / "checkpoints" / "P2_gsea_results.pkl",
    "Colon": BASE / "checkpoints" / "colon" / "P2_gsea_results.pkl",
}
N_EXAMPLES = 5


def load(path):
    obj = pd.read_pickle(path)
    return obj["gsea_df"] if isinstance(obj, dict) else obj


def is_sorted(vals, key):
    """Return (non_decreasing, non_increasing) for a 1-D array, ignoring NaN."""
    v = np.asarray(vals, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return True, True
    d = np.diff(v if key is None else key(v))
    return bool((d >= 0).all()), bool((d <= 0).all())


def sort_report(df):
    """Per cell type, test the saved row order (ordered by 'pathway' = res2d position)."""
    rows = []
    for ct, g in df.sort_values(["cell_type", "pathway"], kind="stable").groupby("cell_type"):
        fdr_asc, fdr_desc = is_sorted(g["fdr"], None)
        nes_asc, nes_desc = is_sorted(g["nes"], None)
        abs_asc, abs_desc = is_sorted(g["nes"], np.abs)
        rows.append(dict(cell_type=ct, n=len(g),
                         fdr_asc=fdr_asc, nes_desc=nes_desc, abs_nes_desc=abs_desc,
                         nes_asc=nes_asc, fdr_desc=fdr_desc))
    r = pd.DataFrame(rows)
    n = len(r)
    print(f"  (3) Sort order of saved rows, per cell type ({n} cell types):")
    for col, label in [("fdr_asc", "FDR ascending"), ("nes_desc", "NES descending"),
                       ("abs_nes_desc", "|NES| descending"), ("nes_asc", "NES ascending"),
                       ("fdr_desc", "FDR descending")]:
        print(f"      {label:<18}: {int(r[col].sum())}/{n} cell types")
    if not (r[["fdr_asc", "nes_desc", "abs_nes_desc"]].any(axis=None)):
        print("      -> not sorted by FDR or NES in saved order")


def analyze(name, path):
    print("=" * 78)
    print(f"{name}: {path}")
    print("=" * 78)
    if not path.exists():
        print("  MISSING - skipping\n")
        return
    df = load(path)
    print(f"  rows={len(df):,}  cell_types={df['cell_type'].nunique()}  "
          f"int IDs={df['pathway'].nunique()}  unique pathway_names={df['pathway_name'].nunique()}")

    # (1) integer ID -> number of distinct names
    names_per_id = df.groupby("pathway")["pathway_name"].nunique()
    conflicts = names_per_id[names_per_id > 1]
    print(f"\n  (1) Integer IDs mapping to >1 pathway_name: {len(conflicts)} / {len(names_per_id)} "
          f"({len(conflicts) / max(len(names_per_id), 1):.1%})")
    if len(conflicts):
        print(f"      distinct names per ID: min={conflicts.min()} median={int(conflicts.median())} max={conflicts.max()}")

    # reverse: how many names get >1 integer ID
    ids_per_name = df.groupby("pathway_name")["pathway"].nunique()
    multi = ids_per_name[ids_per_name > 1]
    print(f"      Reverse: pathway_names with >1 integer ID: {len(multi)} / {len(ids_per_name)} "
          f"({len(multi) / max(len(ids_per_name), 1):.1%})")

    # (2) examples
    print(f"\n  (2) Example conflicts (first {N_EXAMPLES} IDs):")
    for pid in conflicts.index[:N_EXAMPLES]:
        sub = df[df["pathway"] == pid]
        by_name = sub.groupby("pathway_name")["cell_type"].apply(list)
        print(f"      ID {pid}: {len(by_name)} different pathways")
        for pn, cts in list(by_name.items())[:3]:
            shown = ", ".join(cts[:2]) + (f" (+{len(cts) - 2} more)" if len(cts) > 2 else "")
            print(f"          {pn}  <- {shown}")

    # pathways_lookup staleness: lookup[i] only reflects the first cell type
    print()
    sort_report(df)
    print()


for name, path in TARGETS.items():
    analyze(name, path)
