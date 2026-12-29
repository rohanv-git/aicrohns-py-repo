"""
Pseudobulk differential expression: Crohn's disease vs normal, within each
annotation2v2 cell type (reviewer issue #2).

Shared by SI_GSEA.py, Colon_GSEA.py and run_pseudobulk_de.py.

Per cell type:
  1. Sum raw integer counts per donor (cells of that cell type only).
  2. Drop donor/cell-type groups with fewer than MIN_CELLS cells.
  3. Require at least `min_donors` donors in each disease group.
  4. Low-count gene filter: keep genes with >= MIN_GENE_COUNT counts in at least
     as many donors as the smaller disease group.
  5. Fit PyDESeq2 with `normal` as the reference level, then take the Wald test
     for disease (CD vs normal).
  6. Rank genes for GSEA by the signed Wald statistic (positive = higher in CD).

A cell type is skipped, with the reason logged, if it fails a donor threshold,
if its design matrix is not full rank (e.g. procedure has one level, or is
confounded with disease), if it leaves no residual degrees of freedom, or if
PyDESeq2 raises.

Every cell type (kept or dropped) is flagged as fragile if any
disease x procedure combination has fewer than FRAGILE_MIN_DONORS donors.
"""

import logging
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp

log = logging.getLogger("pseudobulk_de")

DISEASE_COL = "disease__ontology_label"
PROCEDURE_COL = "procedure"
CD_LABEL = "Crohn's disease"
NORMAL_LABEL = "normal"
# Short level names used inside the model formula (no apostrophes/spaces).
LEVELS = {CD_LABEL: "CD", NORMAL_LABEL: "normal"}
PROCEDURES = ("biopsy", "resection")

MIN_CELLS = 10            # min cells per donor/cell-type group
MIN_GENE_COUNT = 10       # low-count filter: counts per donor ...
FRAGILE_MIN_DONORS = 2    # flag if any disease x procedure cell has fewer donors
RANKING_METHOD = "pseudobulk_deseq2_wald_CD_vs_normal_v2_lowcount"

# Per-tissue settings. Used by the GSEA scripts and by run_pseudobulk_de.py so
# both always fit the same models.
TISSUE_CONFIG = {
    "si": dict(
        tissues=["small intestine"],
        label="small intestine",
        min_donors=3,
        covariates=("procedure",),       # ~ procedure + disease
        resolve_procedures=True,         # one donor has biopsy + resection
        exploratory=False,
        checkpoint_dir="checkpoints",
        summary_csv="results/de/SI_pseudobulk_de_celltype_summary.csv",
    ),
    "colon": dict(
        tissues=["colon", "ascending colon"],
        label="colon + ascending colon",
        min_donors=2,
        covariates=(),                   # ~ disease (only 2 normal donors)
        resolve_procedures=False,
        exploratory=True,
        checkpoint_dir="checkpoints/colon",
        summary_csv="results/de/Colon_pseudobulk_de_celltype_summary.csv",
    ),
}
DE_CHECKPOINT_NAME = "P2_pseudobulk_de.pkl"


def get_raw_counts(adata):
    """Return the raw integer count matrix (cells x genes), aligned to adata.var.

    In the cleaned object, X is log-transformed and the integer counts live in
    adata.raw.X. Fails loudly if no integer count matrix can be found.
    """
    if adata.raw is not None:
        if not np.array_equal(adata.raw.var_names, adata.var_names):
            raise ValueError("adata.raw.var_names differ from adata.var_names")
        M = adata.raw.X
        source = "adata.raw.X"
    else:
        M = adata.X
        source = "adata.X"
    vals = M.data if sp.issparse(M) else np.asarray(M).ravel()
    sample = vals[: min(vals.size, 5_000_000)]
    if sample.size and (np.any(sample < 0) or np.any(sample != np.round(sample))):
        raise ValueError(
            f"{source} does not contain raw integer counts; refusing to run DESeq2."
        )
    log.info("Using raw counts from %s", source)
    return sp.csr_matrix(M) if not sp.isspmatrix_csr(M) else M


def resolve_multi_procedure_donors(obs, donor_col="donor_id", procedure_col=PROCEDURE_COL):
    """For donors sampled with more than one procedure, keep only the procedure
    with the most cells (across the whole tissue subset).

    Returns (keep_mask: np.ndarray[bool], records: list[dict]).
    """
    counts = obs.groupby([donor_col, procedure_col], observed=True).size()
    keep = np.ones(len(obs), dtype=bool)
    records = []
    for donor, per_proc in counts.groupby(level=0, observed=True):
        per_proc = per_proc.droplevel(0)
        if len(per_proc) < 2:
            continue
        kept = per_proc.idxmax()
        dropped = [p for p in per_proc.index if p != kept]
        mask = (obs[donor_col].values == donor) & obs[procedure_col].isin(dropped).values
        keep &= ~mask
        rec = {
            "donor_id": donor,
            "kept_procedure": kept,
            "kept_cells": int(per_proc[kept]),
            "dropped_procedures": ";".join(map(str, dropped)),
            "dropped_cells": int(per_proc[dropped].sum()),
        }
        records.append(rec)
        log.warning(
            "Donor %s has %d procedures; keeping '%s' (%d cells), dropping %s (%d cells)",
            donor, len(per_proc), kept, rec["kept_cells"], dropped, rec["dropped_cells"],
        )
    return keep, records


def _pseudobulk(counts, obs, donor_col, meta_cols):
    """Sum counts per donor. Returns (summed donors x genes, meta_df, n_cells per donor)."""
    donors = obs[donor_col].astype(str).values
    uniq, inv = np.unique(donors, return_inverse=True)
    indicator = sp.csr_matrix(
        (np.ones(len(donors)), (inv, np.arange(len(donors)))), shape=(len(uniq), len(donors))
    )
    summed = np.asarray((indicator @ counts).todense())
    n_cells = pd.Series(np.bincount(inv), index=uniq)
    grouped = obs[list(meta_cols)].astype(str).assign(_d=donors).groupby("_d")
    n_vals = grouped.nunique()
    for c in meta_cols:
        multi = n_vals[c] > 1
        if multi.any():
            raise ValueError(f"Donors with >1 value of {c}: {list(n_vals.index[multi])}")
    meta = grouped.first().loc[uniq]
    return summed, meta, n_cells


def _fragility(meta, rec):
    """Donor counts for every disease x procedure combination; flag if any < 2."""
    low = []
    for d_label, d_short in LEVELS.items():
        for proc in PROCEDURES:
            n = int(((meta[DISEASE_COL] == d_label) & (meta[PROCEDURE_COL] == proc)).sum())
            rec[f"donors_{d_short}_{proc}"] = n
            if n < FRAGILE_MIN_DONORS:
                low.append(f"{d_short}/{proc}={n}")
    rec["flag_fragile"] = bool(low)
    rec["flag_reason"] = (
        f"disease x procedure with <{FRAGILE_MIN_DONORS} donors: " + ", ".join(low) if low else ""
    )


def celltype_pseudobulk(counts, obs, cell_type, *, covariates=(), donor_col="donor_id",
                        celltype_col="annotation2v2"):
    """Sum raw counts per donor for one cell type (no labels used, no filtering).

    Returns (summed donors x genes, meta_df, n_cells per donor), or None if no cells.
    """
    ct_mask = (obs[celltype_col].astype(str) == cell_type).values
    if not ct_mask.any():
        return None
    meta_cols = list(dict.fromkeys([DISEASE_COL, PROCEDURE_COL, *covariates]))
    return _pseudobulk(counts[ct_mask], obs.loc[ct_mask], donor_col, meta_cols)


def run_celltype_de(counts, obs, cell_type, *, min_donors, covariates=(),
                    donor_col="donor_id", celltype_col="annotation2v2",
                    gene_names=None, n_cpus=4):
    """Fit one cell type. Returns (results_df or None, record dict)."""
    pb = celltype_pseudobulk(counts, obs, cell_type, covariates=covariates,
                             donor_col=donor_col, celltype_col=celltype_col)
    return fit_celltype_pseudobulk(pb, cell_type, min_donors=min_donors,
                                   covariates=covariates, gene_names=gene_names, n_cpus=n_cpus)


def fit_celltype_pseudobulk(pb, cell_type, *, min_donors, covariates=(),
                            gene_names=None, n_cpus=4):
    """Fit one cell type from its per-donor pseudobulk (output of celltype_pseudobulk,
    possibly subset to some donors). Returns (results_df or None, record dict).

    rec["donors_used"] lists the donors that entered the model (cross-validation
    leak checks rely on it).
    """
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    from pydeseq2.default_inference import DefaultInference

    design = "~ " + " + ".join(list(covariates) + ["disease"])
    rec = {"cell_type": cell_type, "design": design, "min_donors_per_group": min_donors}

    def done(status, reason, res=None):
        rec["status"], rec["reason"] = status, reason
        (log.info if status == "kept" else log.warning)("%-30s %s: %s", cell_type, status, reason)
        return res, rec

    if pb is None or int(pb[2].sum()) == 0:
        rec["n_cells"] = 0
        rec["n_donors_CD_any"] = rec["n_donors_normal_any"] = 0
        rec["donors_used"] = ""
        return done("dropped", "no cells")

    summed, meta, n_cells = pb
    rec["n_cells"] = int(n_cells.sum())
    rec["n_donors_CD_any"] = int((meta[DISEASE_COL] == CD_LABEL).sum())
    rec["n_donors_normal_any"] = int((meta[DISEASE_COL] == NORMAL_LABEL).sum())

    small = n_cells < MIN_CELLS
    rec["n_donor_groups_lt_min_cells"] = int(small.sum())
    rec["dropped_donors_lt_min_cells"] = ";".join(n_cells.index[small])
    summed, meta, n_cells = summed[~small.values], meta.loc[~small.values], n_cells[~small]

    meta = meta.copy()
    meta["disease"] = meta[DISEASE_COL].map(LEVELS)
    n_cd = int((meta["disease"] == "CD").sum())
    n_nm = int((meta["disease"] == "normal").sum())
    rec["n_donors_CD"], rec["n_donors_normal"] = n_cd, n_nm
    rec["donors_used"] = ";".join(map(str, meta.index))
    rec["median_cells_per_donor"] = float(n_cells.median()) if len(n_cells) else 0.0
    _fragility(meta, rec)

    if n_cd < min_donors or n_nm < min_donors:
        return done(
            "dropped",
            f"too few donors with >={MIN_CELLS} cells: CD={n_cd}, normal={n_nm} "
            f"(need >={min_donors} each)",
        )

    # Estimability: covariates with >1 level, full-rank design, positive residual df.
    single = [c for c in covariates if meta[c].nunique() < 2]
    if single:
        return done("dropped", f"model not estimable: covariate {single} has one level "
                               "among kept donors")
    X = pd.get_dummies(meta[list(covariates) + ["disease"]], drop_first=True).astype(float)
    X.insert(0, "Intercept", 1.0)
    rank = np.linalg.matrix_rank(X.values)
    if rank < X.shape[1]:
        return done("dropped", f"model not estimable: design not full rank "
                               f"(rank {rank} < {X.shape[1]} columns)")
    if len(meta) - rank < 1:
        return done("dropped", "model not estimable: no residual degrees of freedom")

    # Low-count gene filter: >= MIN_GENE_COUNT counts in >= min(n_CD, n_normal) donors.
    genes = np.asarray(gene_names if gene_names is not None else range(summed.shape[1])).astype(str)
    n_min_group = min(n_cd, n_nm)
    keep_gene = (summed >= MIN_GENE_COUNT).sum(axis=0) >= n_min_group
    rec["n_genes_total"] = int(summed.shape[1])
    rec["n_genes_nonzero"] = int((summed.sum(axis=0) > 0).sum())
    rec["lowcount_rule"] = f">={MIN_GENE_COUNT} counts in >={n_min_group} donors"
    rec["n_genes_after_lowcount"] = int(keep_gene.sum())
    log.info("%-30s genes: %d total, %d nonzero -> %d after low-count filter (%s)",
             cell_type, rec["n_genes_total"], rec["n_genes_nonzero"],
             rec["n_genes_after_lowcount"], rec["lowcount_rule"])
    if keep_gene.sum() == 0:
        return done("dropped", "no genes pass the low-count filter")

    counts_df = pd.DataFrame(
        summed[:, keep_gene].astype(np.int64), index=meta.index, columns=genes[keep_gene]
    )
    meta_model = meta[list(covariates) + ["disease"]].astype("category")
    meta_model["disease"] = meta_model["disease"].cat.set_categories(["normal", "CD"])

    try:
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        inference = DefaultInference(n_cpus=n_cpus)
        dds = DeseqDataSet(
            counts=counts_df, metadata=meta_model, design=design,
            refit_cooks=True, inference=inference, quiet=True,
        )
        dds.deseq2()
        stats = DeseqStats(dds, contrast=["disease", "CD", "normal"],
                           inference=inference, quiet=True)
        stats.summary()
        res = stats.results_df.copy()
      fit_warnings = sorted({str(w.message).split(".")[0] for w in caught
                             if issubclass(w.category, UserWarning)})
      rec["fit_warnings"] = "; ".join(fit_warnings)
      for w in fit_warnings:
          log.warning("%-30s PyDESeq2 warning: %s", cell_type, w)
    except Exception as e:  # noqa: BLE001 - any fit failure means skip + log
        return done("dropped", f"model failed: {type(e).__name__}: {e}")

    n_finite = int(np.isfinite(res["stat"]).sum())
    if n_finite == 0:
        return done("dropped", "model failed: no finite Wald statistics")
    rec["n_genes_ranked"] = n_finite
    rec["n_tied_wald"] = int(res["stat"].dropna().duplicated(keep=False).sum())
    rec["n_padj_lt_0.05"] = int((res["padj"] < 0.05).sum())
    rec["n_padj_lt_0.05_up_in_CD"] = int(((res["padj"] < 0.05) & (res["stat"] > 0)).sum())
    return done("kept", f"fit OK; {n_finite} genes ranked", res)


def run_pseudobulk_de(adata, *, min_donors, covariates=(), cell_types=None,
                      resolve_procedures=False, tissue_label="", exploratory=False,
                      donor_col="donor_id", celltype_col="annotation2v2", n_cpus=4,
                      **_ignored):
    """Run CD-vs-normal pseudobulk DE for every cell type.

    Extra keys (e.g. from TISSUE_CONFIG) are ignored, so callers can pass
    **TISSUE_CONFIG[key].

    Returns dict with keys:
      results     {cell_type: DESeq2 results_df} for kept cell types
      rankings    {cell_type: pd.Series signed Wald stat, sorted descending}
      summary     DataFrame, one row per cell type (kept or dropped + why)
      procedure_resolution  list of dicts (donors with >1 procedure)
      ranking_method
    """
    obs = adata.obs
    disease_ok = obs[DISEASE_COL].isin([CD_LABEL, NORMAL_LABEL]).values
    keep = disease_ok.copy()
    proc_records = []
    if resolve_procedures:
        sub_keep, proc_records = resolve_multi_procedure_donors(
            obs.loc[disease_ok], donor_col=donor_col
        )
        keep[np.flatnonzero(disease_ok)[~sub_keep]] = False

    counts = get_raw_counts(adata)[keep]
    obs = obs.loc[keep]
    if cell_types is None:
        cell_types = sorted(obs[celltype_col].astype(str).unique())

    results, rankings, records = {}, {}, []
    for i, ct in enumerate(cell_types, 1):
        log.info("[%d/%d] %s", i, len(cell_types), ct)
        res, rec = run_celltype_de(
            counts, obs, ct, min_donors=min_donors, covariates=covariates,
            donor_col=donor_col, celltype_col=celltype_col,
            gene_names=adata.var_names, n_cpus=n_cpus,
        )
        rec["tissue"] = tissue_label
        rec["exploratory"] = exploratory
        records.append(rec)
        if res is not None:
            results[ct] = res
            rankings[ct] = res["stat"].dropna().sort_values(ascending=False)

    lead = ["tissue", "cell_type", "status", "reason", "exploratory",
            "flag_fragile", "flag_reason",
            "donors_CD_biopsy", "donors_CD_resection",
            "donors_normal_biopsy", "donors_normal_resection",
            "design", "min_donors_per_group", "n_cells",
            "n_donors_CD_any", "n_donors_normal_any", "n_donors_CD", "n_donors_normal",
            "n_donor_groups_lt_min_cells",
            "n_genes_total", "n_genes_nonzero", "lowcount_rule", "n_genes_after_lowcount",
            "n_genes_ranked"]
    summary = pd.DataFrame(records)
    summary = summary[[c for c in lead if c in summary] + [c for c in summary if c not in lead]]
    return {
        "results": results,
        "rankings": rankings,
        "summary": summary,
        "procedure_resolution": proc_records,
        "ranking_method": RANKING_METHOD,
    }
