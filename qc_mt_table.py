"""
Step 0 QC table: cells with pct_counts_mt > 20, by tissue, disease status and donor.

No 20% filter is applied in the main analysis (the data appear capped at 50%
upstream); this table documents how many cells a 20% cutoff would remove.
Reads obs only, read-only. Writes results/qc/mt_over20_by_tissue_disease_donor.csv.
"""

from pathlib import Path

import anndata as ad
import h5py
import pandas as pd

DATA_PATH = Path.home() / "Documents" / "aicrohns-data" / "Cleaned_raw_annotated_object_LK.v2.h5ad"
OUT = Path(__file__).resolve().parent / "results" / "qc" / "mt_over20_by_tissue_disease_donor.csv"
MT_CUTOFF = 20

with h5py.File(DATA_PATH, "r") as f:
    obs = ad.io.read_elem(f["obs"])
obs = obs[obs["disease__ontology_label"].isin(["Crohn's disease", "normal"])].copy()
obs["over"] = obs["pct_counts_mt"] > MT_CUTOFF
keys = ["tissue", "disease__ontology_label"]


def summarise(g, level):
    t = g["over"].agg(cells="size", cells_mt_gt_20="sum").reset_index()
    t["pct_mt_gt_20"] = (100 * t["cells_mt_gt_20"] / t["cells"]).round(2)
    t.insert(0, "level", level)
    return t


rows = pd.concat([
    summarise(obs.groupby(["tissue"], observed=True), "tissue"),
    summarise(obs.groupby(keys, observed=True), "tissue x disease"),
    summarise(obs.groupby(keys + ["donor_id", "procedure"], observed=True), "tissue x disease x donor"),
], ignore_index=True)
rows = rows.rename(columns={"disease__ontology_label": "disease"})
rows = rows[["level", "tissue", "disease", "donor_id", "procedure",
             "cells", "cells_mt_gt_20", "pct_mt_gt_20"]]
OUT.parent.mkdir(parents=True, exist_ok=True)
rows.to_csv(OUT, index=False)
print(f"Wrote {OUT} ({len(rows)} rows); max pct_counts_mt in data = {obs['pct_counts_mt'].max():.2f}")
print(rows[rows.level != "tissue x disease x donor"].to_string(index=False))
