"""
Patient-specific pathway scores, small intestine (reviewer comment 7). EXPLORATORY.

For each donor and each of the 31 SI cell types kept in the main pseudobulk DE:
  1. The donor's own pseudobulk (raw counts summed over its cells of that type; donor/cell
     type groups with < 10 cells skipped; donor 197414 biopsy cells only). Genes: the same
     low-count filter as the DE (>= 10 counts in >= min(n_CD, n_normal) donors).
     Normalised to log2(CPM + 1), CPM over the donor's full library for that cell type.
  2. ssGSEA (gseapy) enrichment score (ES) for every gene set in KEGG 2021, Hallmark 2020
     and Reactome 2022 whose overlap with the cell type's genes is 15-500. ES is used, not
     gseapy's NES, because gseapy's NES rescales by the range over all samples in a run.
  3. Per cell type and pathway, ES ~ disease + procedure (OLS). For each donor d the model is
     refit WITHOUT d (so a normal donor is never part of its own reference), and
         score_d = (ES_d - [intercept + b_procedure * procedure_d]) / residual SD
     i.e. the signed distance from the procedure-matched normal mean, in residual-SD units.
     If procedure has one level, or cannot be separated from disease, the model falls
     back to ES ~ disease and the score is flagged.
  4. Every score records how many normal donors (biopsy / resection) it relies on.
     No p-values; no drug claims.

Checks:
  - Split-half: each donor's cells in each cell type are split at random into halves, both
    halves are scored as above (each half-set scored separately), and a donor's two halves
    are compared with each other vs with other donors' halves. 10 seeds.
  - Scores vs number of cells and vs library size (Spearman across donors).
  - Each Crohn's donor's top 20 pathways vs the population-only top 20.

Usage:
  python3 patient_pathway_scores.py --cell-types "B cells"   # test on one cell type
  python3 patient_pathway_scores.py                          # all 31 cell types
"""

import argparse
import logging
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import gsea_utils
import pseudobulk_de as pbde

REPO = Path(__file__).resolve().parent
DATA_PATH = Path.home() / "Documents" / "aicrohns-data" / "Cleaned_raw_annotated_object_LK.v2.h5ad"
CFG = pbde.TISSUE_CONFIG["si"]
CT_COL, DONOR_COL = "annotation2v2", "donor_id"
DE_SUMMARY = REPO / CFG["summary_csv"]
POP_SIG = REPO / "results" / "gsea" / "SI_gsea_significant_fdr025.csv"
EXPECTED_RESOLUTION = {"197414": "biopsy"}
CKPT = REPO / "checkpoints" / "patient_scores" / "si"
OUT = REPO / "results" / "patient_scores" / "si"
FIG = REPO / "figures" / "patient_scores"

SPLIT_SEEDS = list(range(10))
TOP_K = 20
SSGSEA_THREADS = 8
EXAMPLE_DONOR = "117351"

log = logging.getLogger("patient_scores")


def _inside(path):
    path = Path(path).resolve()
    if not path.is_relative_to(REPO):
        raise RuntimeError(f"Refusing to write outside the repo: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _csv(df, path):
    p = _inside(path)
    df.to_csv(p, index=False)
    log.info("Wrote %s (%d rows)", p.relative_to(REPO), len(df))


def _safe(ct):
    return re.sub(r"[^A-Za-z0-9]+", "_", ct).strip("_")


# ----------------------------------------------------------------------------
# 1. Pseudobulk inputs (full + split halves), cached per cell type
# ----------------------------------------------------------------------------
def _sum_by(group_codes, n_groups, M):
    ind = sp.csr_matrix((np.ones(len(group_codes)), (group_codes, np.arange(len(group_codes)))),
                        shape=(n_groups, len(group_codes)))
    out = ind @ M
    return np.asarray(out.todense()) if sp.issparse(out) else np.asarray(out)


EXCLUDE_DONORS = ()   # set from --exclude-donors; "" when empty
CACHE_SUFFIX = ""     # keeps excluded-donor runs in their own cache, main results untouched


def build_inputs(cell_types):
    todo = [ct for ct in cell_types
            if not (CKPT / "inputs" / f"{_safe(ct)}{CACHE_SUFFIX}.pkl").exists()]
    if not todo:
        return
    import anndata as ad
    log.info("Reading %s (backed, read-only) for %d cell types", DATA_PATH, len(todo))
    full = ad.read_h5ad(DATA_PATH, backed="r")
    obs = full.obs
    mask = (obs["tissue"].isin(CFG["tissues"])
            & obs[pbde.DISEASE_COL].isin([pbde.CD_LABEL, pbde.NORMAL_LABEL])
            & obs[CT_COL].astype(str).isin(todo))
    adata = full[mask.values].to_memory()
    # Procedure resolution on ALL SI cells of the donor (as in the DE), not just these types.
    si_obs = obs[obs["tissue"].isin(CFG["tissues"])
                 & obs[pbde.DISEASE_COL].isin([pbde.CD_LABEL, pbde.NORMAL_LABEL])]
    _, recs = pbde.resolve_multi_procedure_donors(si_obs, donor_col=DONOR_COL)
    got = {str(r["donor_id"]): r["kept_procedure"] for r in recs}
    if got != EXPECTED_RESOLUTION:
        raise RuntimeError(f"Procedure resolution {got} != expected {EXPECTED_RESOLUTION}")
    keep = np.ones(adata.n_obs, dtype=bool)
    for r in recs:
        drop = set(r["dropped_procedures"].split(";"))
        keep &= ~((adata.obs[DONOR_COL].astype(str).values == str(r["donor_id"]))
                  & adata.obs[pbde.PROCEDURE_COL].astype(str).isin(drop).values)
    counts = pbde.get_raw_counts(adata)[keep]
    cobs = adata.obs.loc[keep].copy()
    genes_all = np.asarray(adata.var_names).astype(str)
    del adata, full
    cobs[DONOR_COL] = cobs[DONOR_COL].astype(str)
    if EXCLUDE_DONORS:
        drop_cells = cobs[DONOR_COL].isin(EXCLUDE_DONORS).values
        log.info("Excluding donors %s: %d cells dropped", ";".join(EXCLUDE_DONORS), int(drop_cells.sum()))
        counts, cobs = counts[~drop_cells], cobs.loc[~drop_cells]

    for ct in todo:
        m = (cobs[CT_COL].astype(str) == ct).values
        C = counts[m]
        o = cobs.loc[m]
        donors_all, codes = np.unique(o[DONOR_COL].values, return_inverse=True)
        n_cells = np.bincount(codes, minlength=len(donors_all))
        ok = n_cells >= pbde.MIN_CELLS
        donors = donors_all[ok]
        meta = (o.groupby(DONOR_COL, observed=True)
                .agg(disease=(pbde.DISEASE_COL, "first"), procedure=(pbde.PROCEDURE_COL, "first"))
                .loc[donors])
        meta["disease"] = meta["disease"].astype(str).map(pbde.LEVELS)
        meta["procedure"] = meta["procedure"].astype(str)
        meta["n_cells"] = n_cells[ok]
        summed = _sum_by(codes, len(donors_all), C)[ok]
        n_cd, n_nm = int((meta["disease"] == "CD").sum()), int((meta["disease"] == "normal").sum())
        gene_keep = (summed >= pbde.MIN_GENE_COUNT).sum(0) >= min(n_cd, n_nm)
        meta["library_size"] = summed.sum(1)
        rec = dict(cell_type=ct, donors=list(donors), meta=meta, genes=genes_all[gene_keep],
                   full=summed[:, gene_keep].astype(np.float64),
                   lowcount_rule=f">={pbde.MIN_GENE_COUNT} counts in >={min(n_cd, n_nm)} donors",
                   halves={})
        # Split halves: within each donor (>= MIN_CELLS cells), random half of its cells.
        sel = np.flatnonzero(ok[codes])
        dcode = np.searchsorted(donors, o[DONOR_COL].values[sel])
        Csel = C[sel]
        for seed in SPLIT_SEEDS:
            rng = np.random.default_rng(seed)
            half = np.empty(len(sel), dtype=int)
            for j in range(len(donors)):
                idx = np.flatnonzero(dcode == j)
                perm = rng.permutation(idx)
                half[perm[: len(idx) // 2]] = 0
                half[perm[len(idx) // 2:]] = 1
            g = dcode * 2 + half
            S = _sum_by(g, 2 * len(donors), Csel)
            hn = np.bincount(g, minlength=2 * len(donors))
            rec["halves"][seed] = dict(
                A=S[0::2][:, gene_keep].astype(np.float64), B=S[1::2][:, gene_keep].astype(np.float64),
                libA=S[0::2].sum(1), libB=S[1::2].sum(1), nA=hn[0::2], nB=hn[1::2])
        p = _inside(CKPT / "inputs" / f"{_safe(ct)}{CACHE_SUFFIX}.pkl")
        with open(p, "wb") as f:
            pickle.dump(rec, f)
        log.info("%-28s donors=%d (CD %d, normal %d), genes=%d (%s)", ct, len(donors), n_cd, n_nm,
                 int(gene_keep.sum()), rec["lowcount_rule"])


def load_input(ct):
    with open(CKPT / "inputs" / f"{_safe(ct)}{CACHE_SUFFIX}.pkl", "rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------
# 2. ssGSEA
# ----------------------------------------------------------------------------
def log2cpm(X, lib):
    return np.log2(X / lib[:, None] * 1e6 + 1.0)


def ssgsea_es(expr, genes, names, gene_sets):
    """expr: samples x genes (log2 CPM). Returns DataFrame samples x pathways of ES."""
    import gseapy as gp
    df = pd.DataFrame(expr.T, index=genes, columns=names)
    res = gp.ssgsea(data=df, gene_sets=gene_sets, min_size=gsea_utils.GSEA_MIN_SIZE,
                    max_size=gsea_utils.GSEA_MAX_SIZE, sample_norm_method="rank",
                    outdir=None, no_plot=True, threads=SSGSEA_THREADS, verbose=False).res2d
    res["ES"] = res["ES"].astype(float)
    return res.pivot(index="Name", columns="Term", values="ES").reindex(names)


def score_inputs(rec, gene_sets):
    """ES for full pseudobulks and every split half, one ssGSEA run per cell type."""
    p = CKPT / "es" / f"{_safe(rec['cell_type'])}{CACHE_SUFFIX}.pkl"
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    d, meta = rec["donors"], rec["meta"]
    blocks, names = [log2cpm(rec["full"], meta["library_size"].values)], [f"{x}|full" for x in d]
    for seed, h in rec["halves"].items():
        blocks += [log2cpm(h["A"], h["libA"]), log2cpm(h["B"], h["libB"])]
        names += [f"{x}|s{seed}A" for x in d] + [f"{x}|s{seed}B" for x in d]
    t = time.time()
    es = ssgsea_es(np.vstack(blocks), rec["genes"], names, gene_sets)
    log.info("%-28s ssGSEA: %d samples x %d gene sets in %.0fs", rec["cell_type"], len(names),
             es.shape[1], time.time() - t)
    out = {"full": es.loc[[f"{x}|full" for x in d]].set_axis(d)}
    for seed in rec["halves"]:
        out[(seed, "A")] = es.loc[[f"{x}|s{seed}A" for x in d]].set_axis(d)
        out[(seed, "B")] = es.loc[[f"{x}|s{seed}B" for x in d]].set_axis(d)
    _inside(p)
    with open(p, "wb") as f:
        pickle.dump(out, f)
    return out


# ----------------------------------------------------------------------------
# 3. Leave-one-out, procedure-adjusted scores
# ----------------------------------------------------------------------------
def celltype_design(meta):
    """Decide the model for this cell type from all its donors."""
    cd = (meta["disease"] == "CD").astype(float).values
    res = (meta["procedure"] == "resection").astype(float).values
    if len(np.unique(res)) < 2:
        return "~ disease", "procedure has one level in this cell type"
    X = np.column_stack([np.ones(len(cd)), cd, res])
    if np.linalg.matrix_rank(X) < 3:
        return "~ disease", "procedure cannot be separated from disease (confounded)"
    return "~ disease + procedure", ""


def loo_scores(es, meta):
    """es: donors x pathways. Returns dict of DataFrames / per-donor info."""
    donors = list(es.index)
    cd = (meta.loc[donors, "disease"] == "CD").astype(float).values
    res = (meta.loc[donors, "procedure"] == "resection").astype(float).values
    nm = meta.loc[donors, "disease"].values == "normal"
    design, flag = celltype_design(meta.loc[donors])
    Y = es.values
    Z = np.full(Y.shape, np.nan)
    info = []
    for i, d in enumerate(donors):
        o = np.arange(len(donors)) != i
        use_proc = design == "~ disease + procedure"
        X = np.column_stack([np.ones(o.sum()), cd[o]] + ([res[o]] if use_proc else []))
        fallback = ""
        if use_proc and np.linalg.matrix_rank(X) < 3:
            X, use_proc, fallback = X[:, :2], False, "procedure not separable without this donor"
        rank = np.linalg.matrix_rank(X)
        df_res = int(o.sum() - rank)
        n_norm = int(nm[o].sum())
        row = {DONOR_COL: d, "design_used": "~ disease + procedure" if use_proc else "~ disease",
               "fallback_reason": fallback, "n_normal_used": n_norm,
               "n_normal_biopsy_used": int((nm[o] & (res[o] == 0)).sum()),
               "n_normal_resection_used": int((nm[o] & (res[o] == 1)).sum()),
               "residual_df": df_res}
        if rank < X.shape[1] or df_res < 1 or n_norm < 2:
            row["not_scored_reason"] = f"rank={rank}, residual_df={df_res}, normals={n_norm}"
            info.append(row)
            continue
        Yo = Y[o]
        ok = np.isfinite(Yo).all(0)
        beta, *_ = np.linalg.lstsq(X, np.nan_to_num(Yo), rcond=None)
        resid = Yo - X @ beta
        sd = np.sqrt((resid ** 2).sum(0) / df_res)
        expected = beta[0] + (beta[2] * res[i] if use_proc else 0.0)
        z = (Y[i] - expected) / sd
        z[~ok | ~(sd > 0)] = np.nan
        Z[i] = z
        row["not_scored_reason"] = ""
        info.append(row)
    return (pd.DataFrame(Z, index=donors, columns=es.columns), pd.DataFrame(info),
            design, flag)


# ----------------------------------------------------------------------------
# Split-half reproducibility
# ----------------------------------------------------------------------------
def split_half(zA, zB, meta, ct, seed):
    """Per donor: corr(own halves) vs corr(own half A, other donors' half B)."""
    common = zA.columns[zA.notna().all(axis=0) & zB.notna().all(axis=0)]
    donors = [d for d in zA.index if zA.loc[d, common].notna().all() and zB.loc[d, common].notna().all()]
    if len(common) < 10 or len(donors) < 3:
        return []
    A = zA.loc[donors, common].values
    B = zB.loc[donors, common].values
    A = (A - A.mean(1, keepdims=True)) / A.std(1, keepdims=True)
    B = (B - B.mean(1, keepdims=True)) / B.std(1, keepdims=True)
    R = A @ B.T / A.shape[1]                     # R[i, j] = corr(A_i, B_j)
    dis = meta.loc[donors, "disease"].values
    rows = []
    for i, d in enumerate(donors):
        others = np.arange(len(donors)) != i
        same = others & (dis == dis[i])
        r_other = np.concatenate([R[i, others], R[others, i]])   # both directions
        r_same = np.concatenate([R[i, same], R[same, i]])
        rows.append({"seed": seed, "cell_type": ct, DONOR_COL: d, "disease": dis[i],
                     "n_pathways": len(common), "n_donors": len(donors),
                     "r_self": R[i, i], "r_other_mean": r_other.mean(),
                     "r_other_max": r_other.max(),
                     "r_same_disease_other_mean": r_same.mean() if same.any() else np.nan,
                     "self_beats_all_others": bool(R[i, i] > r_other.max()),
                     "self_rank_among_B": int((R[i] > R[i, i]).sum() + 1)})
    return rows


# ----------------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------------
def population_top(n=TOP_K):
    sig = pd.read_csv(POP_SIG)
    pop, _, _ = gsea_utils.top_pathways(sig, sig, n=sig["pathway"].nunique())
    return pop, list(pop["pathway"].head(n))


def heatmap(scores, meta_d, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    w = scores.pivot_table(index=DONOR_COL, columns=["cell_type", "pathway"], values="score")
    # Columns: the 40 (cell type, pathway) scores that vary most across donors (no labels used).
    var = w.var(axis=0, skipna=True)[w.notna().sum(axis=0) >= 0.8 * len(w)]
    cols = var.sort_values(ascending=False).index[:40]
    order = meta_d.sort_values(["disease", "procedure", DONOR_COL]).index
    W = w.reindex(index=[d for d in order if d in w.index], columns=cols)
    lim = float(np.nanpercentile(np.abs(W.values), 99))
    fig, ax = plt.subplots(figsize=(16, 9))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#BBBBBB")
    im = ax.imshow(np.ma.masked_invalid(W.values), cmap=cmap, aspect="auto",
                   norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim))
    ax.set_yticks(range(len(W)))
    ax.set_yticklabels([f"{d} ({meta_d.loc[d, 'disease']}, {meta_d.loc[d, 'procedure']})"
                        for d in W.index], fontsize=7)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{c[:18]} | {p[:45]}" for c, p in cols], rotation=90, fontsize=6)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label("score: (ES - procedure-matched normal mean) / residual SD\n"
                 f"colour limit = 99th percentile of |score| ({lim:.1f}); values beyond are clipped")
    ax.set_title("EXPLORATORY patient-specific pathway scores, small intestine "
                 "(leave-one-out normal reference)\nColumns: 40 cell type x pathway scores with "
                 "the highest variance across donors. Grey = not tested/scored", fontsize=9)
    fig.tight_layout()
    fig.savefig(_inside(path), dpi=200, bbox_inches="tight")
    plt.close(fig)


def example_page(scores, info, meta_d, top_up, top_dn, donor, path):
    import matplotlib.pyplot as plt
    s = scores[scores[DONOR_COL] == donor]
    if s.empty:
        log.warning("Example donor %s has no scores", donor)
        return
    fig = plt.figure(figsize=(8.5, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.5, 3, 1.6], hspace=0.45, wspace=0.9)
    ax0 = fig.add_subplot(gs[0, :]); ax0.axis("off")
    m = meta_d.loc[donor]
    ax0.text(0, 1, f"Donor {donor}: {m['disease']}, {m['procedure']} - small intestine\n"
             "EXPLORATORY illustration. Scores are distances from the procedure-matched normal "
             "mean in residual-SD units\n(reference refit without this donor). Not p-values; "
             "no drug or treatment claims.", va="top", fontsize=8.5)
    for j, (tab, title, col) in enumerate([(top_up, "Top 20 up vs normal", "#B2182B"),
                                           (top_dn, "Top 20 down vs normal", "#2166AC")]):
        ax = fig.add_subplot(gs[1, j])
        t = tab[tab[DONOR_COL] == donor].sort_values("rank")
        lab = [f"{c[:16]} | {p.split('_', 1)[-1][:34]} (n={n})"
               for c, p, n in zip(t["cell_type"], t["pathway"], t["n_normal_used"])]
        ax.barh(range(len(t)), t["score"], color=col)
        ax.set_yticks(range(len(t))); ax.set_yticklabels(lab, fontsize=5.5); ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("score (SD units)", fontsize=7); ax.set_title(title, fontsize=8)
        ax.tick_params(axis="x", labelsize=6)
    ax = fig.add_subplot(gs[2, :])
    per = (s.groupby("cell_type").agg(n_pathways=("score", "size"),
                                      frac_abs_gt2=("score", lambda x: float((x.abs() > 2).mean())),
                                      n_cells=("n_cells", "first"),
                                      n_normal_used=("n_normal_used", "first"))
           .sort_values("frac_abs_gt2", ascending=False))
    ax.bar(range(len(per)), per["frac_abs_gt2"], color="#777777")
    ax.set_xticks(range(len(per)))
    ax.set_xticklabels([f"{c[:20]} ({int(n)} cells)" for c, n in zip(per.index, per["n_cells"])],
                       rotation=90, fontsize=5.5)
    ax.set_ylabel("fraction of pathways\nwith |score| > 2", fontsize=7)
    ax.set_title("Per cell type: how much of this donor's profile departs from normal "
                 "(n = normal donors in reference)", fontsize=8)
    ax.tick_params(axis="y", labelsize=6)
    fig.savefig(_inside(path), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cell-types", nargs="*")
    ap.add_argument("--tag", default=None, help="output subfolder (default: all, or 'test')")
    ap.add_argument("--exclude-donors", nargs="*", default=[],
                    help="donor_ids to leave out entirely (sensitivity runs; needs --tag)")
    args = ap.parse_args()
    global EXCLUDE_DONORS, CACHE_SUFFIX
    if args.exclude_donors:
        if not args.tag:
            raise SystemExit("--exclude-donors needs --tag so the main results are not overwritten")
        EXCLUDE_DONORS = tuple(sorted(str(d) for d in args.exclude_donors))
        CACHE_SUFFIX = "__no_" + "_".join(EXCLUDE_DONORS)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("gsea_utils").setLevel(logging.WARNING)

    de = pd.read_csv(DE_SUMMARY)
    kept = sorted(de.loc[de["status"] == "kept", "cell_type"])
    cts = args.cell_types or kept
    bad = [c for c in cts if c not in kept]
    if bad:
        raise SystemExit(f"Not kept in the main SI DE: {bad}")
    out = OUT / (args.tag or ("test" if args.cell_types else "all"))

    build_inputs(cts)
    gene_sets, _ = gsea_utils.load_gene_sets()
    de_idx = de.set_index("cell_type")

    rows, infos, design_rows, sh_rows, input_checks = [], [], [], [], []
    for ct in cts:
        rec = load_input(ct)
        meta = rec["meta"]
        input_checks.append({
            "cell_type": ct, "n_donors": len(rec["donors"]),
            "n_donors_de": int(de_idx.loc[ct, "n_donors_CD"] + de_idx.loc[ct, "n_donors_normal"]),
            "n_genes": len(rec["genes"]), "n_genes_de": int(de_idx.loc[ct, "n_genes_after_lowcount"]),
            "lowcount_rule": rec["lowcount_rule"], "lowcount_rule_de": de_idx.loc[ct, "lowcount_rule"]})
        es = score_inputs(rec, gene_sets)
        Z, info, design, flag = loo_scores(es["full"], meta)
        info["cell_type"] = ct
        infos.append(info)
        design_rows.append({"cell_type": ct, "design": design, "procedure_flag": flag,
                            "n_donors": len(meta),
                            **{f"donors_{d}_{p}": int(((meta["disease"] == d) & (meta["procedure"] == p)).sum())
                               for d in ("CD", "normal") for p in ("biopsy", "resection")},
                            "n_pathways_scored": int(Z.notna().any(axis=0).sum())})
        long = Z.stack().rename("score").reset_index()
        long.columns = [DONOR_COL, "pathway", "score"]
        long = long.merge(es["full"].stack().rename("es").reset_index()
                          .set_axis([DONOR_COL, "pathway", "es"], axis=1), on=[DONOR_COL, "pathway"])
        long["cell_type"] = ct
        long = long.merge(info.drop(columns="cell_type"), on=DONOR_COL).merge(
            meta[["disease", "procedure", "n_cells", "library_size"]], left_on=DONOR_COL, right_index=True)
        long["procedure_flag"] = flag
        rows.append(long)
        for seed in SPLIT_SEEDS:
            zA, *_ = loo_scores(es[(seed, "A")], meta)
            zB, *_ = loo_scores(es[(seed, "B")], meta)
            sh_rows += split_half(zA, zB, meta, ct, seed)

    scores = pd.concat(rows, ignore_index=True)
    scores = scores[[DONOR_COL, "disease", "procedure", "cell_type", "pathway", "score", "es",
                     "n_normal_used", "n_normal_biopsy_used", "n_normal_resection_used",
                     "residual_df", "design_used", "fallback_reason", "procedure_flag",
                     "n_cells", "library_size"]]
    meta_d = scores.groupby(DONOR_COL)[["disease", "procedure"]].first()
    ic = pd.DataFrame(input_checks)
    ic["donors_match_de"] = ic["n_donors"] == ic["n_donors_de"]
    ic["genes_match_de"] = ic["n_genes"] == ic["n_genes_de"]
    _csv(ic, out / "input_checks_vs_main_de.csv")
    _csv(pd.DataFrame(design_rows), out / "celltype_design_and_procedure_flags.csv")
    _csv(pd.concat(infos, ignore_index=True), out / "score_reference_donors.csv")
    p = _inside(out / "patient_pathway_scores.csv.gz")
    scores.to_csv(p, index=False, compression="gzip")
    log.info("Wrote %s (%d rows)", p.relative_to(REPO), len(scores))

    # Split-half
    sh = pd.DataFrame(sh_rows)
    _csv(sh, out / "split_half_per_donor.csv")
    if len(sh):
        by_ct = (sh.groupby(["cell_type", "seed"])
                 .agg(n_donors=(DONOR_COL, "size"), n_pathways=("n_pathways", "first"),
                      mean_r_self=("r_self", "mean"), mean_r_other=("r_other_mean", "mean"),
                      mean_r_same_disease_other=("r_same_disease_other_mean", "mean"),
                      frac_self_beats_all=("self_beats_all_others", "mean"))
                 .reset_index())
        by_ct["chance_self_beats_all"] = 1.0 / (2 * by_ct["n_donors"] - 1)
        _csv(by_ct, out / "split_half_by_celltype_seed.csv")
        summ = (by_ct.groupby("cell_type")
                .agg(n_donors=("n_donors", "first"), mean_r_self=("mean_r_self", "mean"),
                     mean_r_other=("mean_r_other", "mean"),
                     mean_r_same_disease_other=("mean_r_same_disease_other", "mean"),
                     frac_self_beats_all=("frac_self_beats_all", "mean"),
                     frac_self_beats_all_min_seed=("frac_self_beats_all", "min"),
                     chance=("chance_self_beats_all", "first"))
                .reset_index().sort_values("frac_self_beats_all", ascending=False))
        _csv(summ, out / "split_half_summary.csv")

    # Scores vs cell count / library size
    dep = []
    for (ct, pw), g in scores.dropna(subset=["score"]).groupby(["cell_type", "pathway"]):
        if len(g) < 5:
            continue
        r_n = g["score"].corr(np.log10(g["n_cells"]), method="spearman")
        r_l = g["score"].corr(np.log10(g["library_size"]), method="spearman")
        gc = g[g["disease"] == "CD"]
        r_n_cd = gc["score"].corr(np.log10(gc["n_cells"]), method="spearman") if len(gc) >= 5 else np.nan
        dep.append({"cell_type": ct, "pathway": pw, "n_donors": len(g), "rho_n_cells": r_n,
                    "rho_library_size": r_l, "rho_n_cells_CD_only": r_n_cd})
    dep = pd.DataFrame(dep)
    _csv(dep, out / "score_vs_cellcount_depth_per_pathway.csv")
    dep_s = (dep.groupby("cell_type")
             .agg(n_pathways=("pathway", "size"), n_donors=("n_donors", "max"),
                  median_abs_rho_n_cells=("rho_n_cells", lambda x: x.abs().median()),
                  frac_abs_rho_n_cells_gt_0_5=("rho_n_cells", lambda x: (x.abs() > 0.5).mean()),
                  median_abs_rho_library=("rho_library_size", lambda x: x.abs().median()),
                  frac_abs_rho_library_gt_0_5=("rho_library_size", lambda x: (x.abs() > 0.5).mean()),
                  median_abs_rho_n_cells_CD_only=("rho_n_cells_CD_only", lambda x: x.abs().median()))
             .reset_index())
    _csv(dep_s, out / "score_vs_cellcount_depth_summary.csv")

    # Top 20 up / down per donor (cell type x pathway scores)
    s = scores.dropna(subset=["score"])
    up = (s.sort_values("score", ascending=False).groupby(DONOR_COL).head(TOP_K).copy())
    up["rank"] = up.groupby(DONOR_COL).cumcount() + 1
    dn = (s.sort_values("score", ascending=True).groupby(DONOR_COL).head(TOP_K).copy())
    dn["rank"] = dn.groupby(DONOR_COL).cumcount() + 1
    _csv(up.assign(direction="up"), out / "top20_up_per_donor.csv")
    _csv(dn.assign(direction="down"), out / "top20_down_per_donor.csv")

    # Crohn's donors' top 20 (distinct pathways, by |score| in their strongest cell type)
    # vs population-only top 20 (pathways ranked by # cell types significant, then mean |NES|).
    pop, pop_top = population_top()
    _csv(pop, out / "population_only_pathway_ranking.csv")
    comp = []
    for d, g in s[s["disease"] == "CD"].groupby(DONOR_COL):
        best = (g.assign(a=g["score"].abs()).sort_values("a", ascending=False)
                .drop_duplicates("pathway").head(TOP_K))
        ov = set(best["pathway"]) & set(pop_top)
        comp.append({DONOR_COL: d, "procedure": meta_d.loc[d, "procedure"],
                     "n_overlap_with_population_top20": len(ov),
                     "jaccard": len(ov) / len(set(best["pathway"]) | set(pop_top)),
                     "overlapping_pathways": ";".join(sorted(ov))})
    comp = pd.DataFrame(comp)
    _csv(comp, out / "crohns_top20_vs_population_top20.csv")

    heatmap(scores, meta_d, FIG / f"{out.name}_patient_pathway_score_heatmap.png")
    example_page(scores, pd.concat(infos), meta_d, up, dn, EXAMPLE_DONOR,
                 FIG / f"{out.name}_donor_{EXAMPLE_DONOR}_example.png")
    log.info("Done: %d cell types, %d donors, %d scores (%d not scored)", len(cts),
             scores[DONOR_COL].nunique(), int(scores["score"].notna().sum()),
             int(scores["score"].isna().sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
