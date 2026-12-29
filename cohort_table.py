"""
Cohort and analysis-flow tables (reviewer issue #4).

Reads only the cell metadata (obs) of the verified data file, the DE summaries and the
GSEA checkpoints in this repo, plus (read-only) a few small v1 output files to explain the
old counts. Writes to results/cohort/.

Outputs
  donors.csv                  one row per donor x tissue: disease, procedure(s), pathology
                              code(s) as stored in obs['status'] (H/N/I/F, NOT interpreted),
                              epithelial/immune fraction cells, cells, in both tissues
  cohort_summary.csv          donors and cells by tissue x disease x procedure x status
  analysis_flow.csv           cells / donors / cell types kept at each step, per tissue
  status_codes.csv            the status codes exactly as they appear, with counts
  old_counts_explained.csv    68/61 vs 65/60, and the Figure 3C count of 19 (from v1 files)
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import gsea_utils
import pseudobulk_de as pbde

REPO = Path(__file__).resolve().parent
DATA_PATH = Path.home() / "Documents" / "aicrohns-data" / "Cleaned_raw_annotated_object_LK.v2.h5ad"
V1 = Path.home() / "Documents" / "AI Project - Python"          # read-only
OUT = REPO / "results" / "cohort"
TISSUE_GROUPS = {"si": ["small intestine"], "colon": ["colon", "ascending colon"]}
log = logging.getLogger("cohort")


def _csv(df, name):
    p = (OUT / name).resolve()
    assert p.is_relative_to(REPO)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    log.info("Wrote %s (%d rows)", p.relative_to(REPO), len(df))


def main():
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import anndata as ad
    obs = ad.read_h5ad(DATA_PATH, backed="r").obs.copy()
    for c in ["donor_id", "tissue", "procedure", "status", "fraction", "annotation2v2",
              pbde.DISEASE_COL]:
        obs[c] = obs[c].astype(str)
    obs["tissue_group"] = np.where(obs["tissue"] == "small intestine", "si", "colon")
    obs["disease"] = obs[pbde.DISEASE_COL].map(pbde.LEVELS).fillna(obs[pbde.DISEASE_COL])

    _csv(obs["status"].value_counts().rename_axis("status_code").reset_index(name="cells")
         .assign(meaning="not interpreted here (as stored in obs['status'])"), "status_codes.csv")

    # Donor x tissue table
    si_donors = set(obs.loc[obs["tissue_group"] == "si", "donor_id"])
    co_donors = set(obs.loc[obs["tissue_group"] == "colon", "donor_id"])
    rows = []
    for (d, tg), g in obs.groupby(["donor_id", "tissue_group"]):
        rows.append({
            "donor_id": d, "tissue_group": tg, "tissues": ";".join(sorted(g["tissue"].unique())),
            "disease": ";".join(sorted(g["disease"].unique())),
            "procedures": ";".join(sorted(g["procedure"].unique())),
            "status_codes": ";".join(sorted(g["status"].unique())),
            "cells": len(g),
            **{f"cells_{p}": int((g["procedure"] == p).sum()) for p in ("biopsy", "resection")},
            **{f"cells_status_{s}": int((g["status"] == s).sum()) for s in sorted(obs["status"].unique())},
            "cells_fraction_epi": int((g["fraction"] == "epi").sum()),
            "cells_fraction_imu": int((g["fraction"] == "imu").sum()),
            "n_biosamples": g["biosample_id"].nunique(),
            "in_both_tissues": d in si_donors and d in co_donors,
        })
    donors = pd.DataFrame(rows).sort_values(["tissue_group", "disease", "donor_id"])
    _csv(donors, "donors.csv")

    summ = (obs.groupby(["tissue_group", "tissue", "disease", "procedure", "status"])
            .agg(donors=("donor_id", "nunique"), cells=("donor_id", "size")).reset_index())
    _csv(summ, "cohort_summary.csv")

    # Analysis flow per tissue
    flow = []

    def add(tg, step, o, cts=None, note=""):
        flow.append({"tissue_group": tg, "step": step, "cells": len(o),
                     "donors": o["donor_id"].nunique(),
                     "donors_CD": o.loc[o["disease"] == "CD", "donor_id"].nunique(),
                     "donors_normal": o.loc[o["disease"] == "normal", "donor_id"].nunique(),
                     "cell_types": o["annotation2v2"].nunique() if cts is None else cts,
                     "note": note})

    add("all", "0 source object", obs)
    for tg, tissues in TISSUE_GROUPS.items():
        cfg = pbde.TISSUE_CONFIG[tg]
        o = obs[obs["tissue"].isin(tissues)]
        add(tg, "1 tissue filter", o, note=" + ".join(tissues))
        o = o[o["disease"].isin(["CD", "normal"])]
        add(tg, "2 Crohn's disease + normal", o)
        if cfg["resolve_procedures"]:
            keep, recs = pbde.resolve_multi_procedure_donors(o)
            o = o[keep]
            add(tg, "3 one procedure per donor", o,
                note="; ".join(f"donor {r['donor_id']}: kept {r['kept_procedure']}, dropped "
                               f"{r['dropped_cells']} {r['dropped_procedures']} cells" for r in recs))
        n = o.groupby(["annotation2v2", "donor_id"]).size()
        ok = n[n >= pbde.MIN_CELLS].reset_index()[["annotation2v2", "donor_id"]]
        o10 = o.merge(ok, on=["annotation2v2", "donor_id"])
        add(tg, f"4 donor x cell type groups with >= {pbde.MIN_CELLS} cells", o10)
        de = pd.read_csv(REPO / cfg["summary_csv"])
        kept = set(de.loc[de["status"] == "kept", "cell_type"])
        oDE = o10[o10["annotation2v2"].isin(kept)]
        add(tg, f"5 cell types modelled in DE (>= {cfg['min_donors']} donors per group)", oDE,
            note=f"{len(de)} cell types considered, {len(kept)} kept")
        g = pd.read_pickle(REPO / cfg["checkpoint_dir"] / "P2_gsea_results.pkl")["gsea_df"]
        sig = gsea_utils.significant(g, 0.25, gsea_utils.NES_THRESHOLD)
        sct = set(sig["cell_type"])
        add(tg, "6 cell types with >= 1 significant pathway (SVD columns)",
            oDE[oDE["annotation2v2"].isin(sct)], note=f"{sig['pathway'].nunique()} pathways")
    _csv(pd.DataFrame(flow), "analysis_flow.csv")

    # Old counts (v1 files, read-only)
    exp = []
    try:
        for tg, sub in (("si", ""), ("colon", "colon/")):
            full = pd.read_pickle(V1 / "checkpoints" / sub / "P2_gsea_results.pkl")["gsea_df"]
            filt = pd.read_pickle(V1 / "checkpoints" / sub / "P2_gsea_results_filtered.pkl")
            exp.append({"item": f"{tg}: cell types tested in v1 GSEA", "value": full["cell_type"].nunique(),
                        "explanation": f"{len(full)} tests = {full['cell_type'].nunique()} cell types x "
                                       f"{len(full) // full['cell_type'].nunique()} gene sets"})
            exp.append({"item": f"{tg}: cell types with >= 1 significant enrichment in v1",
                        "value": filt["cell_type"].nunique(),
                        "explanation": "v1 SVD/P3 used only cell types with a significant enrichment; "
                                       "those without one dropped out, giving 65 (SI) / 60 (colon)"})
        recs = json.load(open(V1 / "results_v1" / "P4_results" / "drug_patient_recommendations_improved.json"))
        filt = pd.read_pickle(V1 / "checkpoints" / "P2_gsea_results_filtered.pkl")
        name = dict(zip(filt["pathway"], filt["pathway_name"]))
        r = pd.DataFrame([(p, x["pathway"], name.get(x["pathway"])) for p, xs in recs.items() for x in xs],
                         columns=["patient", "pathway_id", "pathway_name"])
        top = r["pathway_name"].value_counts()
        t = r[r["pathway_name"] == top.index[0]]
        dup = t.groupby("patient")["pathway_id"].apply(lambda s: sorted(set(s)))
        dup = dup[dup.apply(len) > 1]
        exp.append({"item": f"Figure 3C: {top.index[0]} frequency", "value": int(top.iloc[0]),
                    "explanation": f"counted over all top-20 rows of {len(recs)} patients; it is in "
                                   f"{t['patient'].nunique()} patients, and {len(dup)} of them "
                                   f"({', '.join(dup.index)}) have two different v1 pathway IDs "
                                   f"({', '.join(map(str, dup.iloc[0]))}) that the v1 ID->name map labels "
                                   "with the same name (row-index IDs, reviewer issue #8)"})
        exp.append({"item": "v1 pathway IDs vs names", "value": filt["pathway"].nunique(),
                    "explanation": f"{filt['pathway'].nunique()} v1 IDs map to {filt['pathway_name'].nunique()} "
                                   "distinct names in the filtered v1 GSEA table"})
    except FileNotFoundError as e:
        exp.append({"item": "v1 files", "value": np.nan, "explanation": f"not found: {e}"})
    exp.append({"item": "v1 colon definition", "value": np.nan,
                "explanation": "v1 colon used organ == 'colon' only; the revision includes ascending colon "
                               "(one extra CD donor, 178961)"})
    _csv(pd.DataFrame(exp), "old_counts_explained.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
