"""
Run the pseudobulk CD-vs-normal DE (reviewer issue #2) on its own, without
drug2cell scoring or GSEA.

Writes the same checkpoint SI_GSEA.py / Colon_GSEA.py read in Step 4, so a
finished run here is picked up by the GSEA scripts.

Examples (run from the repo root):
  python3 run_pseudobulk_de.py --tissue si
  python3 run_pseudobulk_de.py --tissue colon
  python3 run_pseudobulk_de.py --tissue si --cell-types "B cells" "Tissue fibroblast" \
      --out-dir checkpoints/test_2celltypes/si
  # sensitivity: drop cells with pct_counts_mt > 20
  python3 run_pseudobulk_de.py --tissue si --mt-max 20 --out-dir checkpoints/sensitivity_mt20/si \
      --summary-csv results/de/sensitivity_mt20/SI_pseudobulk_de_celltype_summary.csv
"""

import argparse
import logging
import os
import pickle
import time
from pathlib import Path

import anndata as ad

import pseudobulk_de as pbde

DATA_PATH = Path.home() / "Documents" / "aicrohns-data" / "Cleaned_raw_annotated_object_LK.v2.h5ad"
REPO = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tissue", required=True, choices=sorted(pbde.TISSUE_CONFIG))
    p.add_argument("--cell-types", nargs="+", default=None, help="subset of annotation2v2 labels")
    p.add_argument("--mt-max", type=float, default=None,
                   help="drop cells with pct_counts_mt above this (default: no filter)")
    p.add_argument("--out-dir", default=None, help="checkpoint dir (default: the GSEA script's)")
    p.add_argument("--summary-csv", default=None, help="summary CSV path (default: results/de/...)")
    p.add_argument("--n-cpus", type=int, default=4)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("run_pseudobulk_de")
    cfg = pbde.TISSUE_CONFIG[args.tissue]
    out_dir = REPO / (args.out_dir or cfg["checkpoint_dir"])
    summary_csv = REPO / (args.summary_csv or cfg["summary_csv"])
    for path in (out_dir, summary_csv):
        if not path.resolve().is_relative_to(REPO):
            raise SystemExit(f"Outputs must stay inside the repo: {path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    full = ad.read_h5ad(DATA_PATH, backed="r")  # read-only
    obs = full.obs
    mask = obs["tissue"].isin(cfg["tissues"]) & obs[pbde.DISEASE_COL].isin(
        [pbde.CD_LABEL, pbde.NORMAL_LABEL])
    log.info("Tissue %s, CD + normal: %d cells", cfg["tissues"], int(mask.sum()))
    if args.mt_max is not None:
        over = mask & (obs["pct_counts_mt"] > args.mt_max)
        log.warning("Sensitivity filter: removing %d cells with pct_counts_mt > %g",
                    int(over.sum()), args.mt_max)
        mask &= ~over
    adata = full[mask.values].to_memory()
    full.file.close()
    log.info("Loaded %s in %.0fs", adata.shape, time.time() - t0)

    de = pbde.run_pseudobulk_de(
        adata, cell_types=args.cell_types, tissue_label=cfg["label"],
        n_cpus=args.n_cpus, **cfg,
    )
    de["run_info"] = {"tissue": args.tissue, "mt_max": args.mt_max,
                      "cell_types": args.cell_types, "n_cells_loaded": int(adata.n_obs)}
    de["summary"].insert(1, "mt_max", args.mt_max if args.mt_max is not None else "none (data cap 50)")

    ckpt = out_dir / pbde.DE_CHECKPOINT_NAME
    with open(ckpt, "wb") as f:
        pickle.dump(de, f)
    de["summary"].to_csv(summary_csv, index=False)
    s = de["summary"]
    log.info("Done in %.0fs: %d/%d cell types kept, %d flagged fragile. Checkpoint %s, summary %s",
             time.time() - t0, (s.status == "kept").sum(), len(s), s.flag_fragile.sum(),
             os.path.relpath(ckpt, REPO), os.path.relpath(summary_csv, REPO))


if __name__ == "__main__":
    main()
