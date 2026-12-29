"""
GSEA helpers shared by SI_GSEA.py and Colon_GSEA.py (reviewer issue #6).

- Gene sets: KEGG_2021_Human, MSigDB_Hallmark_2020, Reactome_2022, loaded
  without the hidden Enrichr-side size filter, so all removals are logged here.
- Size filter: gseapy keeps a gene set only if its overlap with the ranked
  genes is within [GSEA_MIN_SIZE, GSEA_MAX_SIZE]. We compute the same overlap
  ourselves and log, per cell type, how many sets are removed and why.
- Prerank with GSEA_PERMUTATIONS permutations and a fixed seed.
- Significance at two FDR levels (0.25 and 0.05), both with |NES| > NES_THRESHOLD.
- Top-30 heatmap: pathways ranked by number of cell types where significant,
  ties broken by mean |NES| (over those cell types); cells show signed NES.
"""

import logging

import numpy as np
import pandas as pd

log = logging.getLogger("gsea_utils")

LIBRARIES = [("KEGG_2021_Human", "KEGG"),
             ("MSigDB_Hallmark_2020", "Hallmark"),
             ("Reactome_2022", "Reactome")]
GSEA_MIN_SIZE = 15        # gseapy default, now explicit
GSEA_MAX_SIZE = 500       # gseapy default, now explicit
GSEA_PERMUTATIONS = 1000
GSEA_SEED = 42
NES_THRESHOLD = 1.5
FDR_LEVELS = {"fdr025": 0.25, "fdr005": 0.05}


def load_gene_sets():
    """Return ({prefixed_name: genes}, library summary DataFrame)."""
    import gseapy as gp
    gene_sets, rows = {}, []
    for name, prefix in LIBRARIES:
        lib = gp.get_library(name=name, organism="Human", min_size=0, max_size=10**9)
        sizes = pd.Series({k: len(set(v)) for k, v in lib.items()})
        rows.append({"library": name, "n_sets": len(lib),
                     "n_sets_lt_min_genes": int((sizes < GSEA_MIN_SIZE).sum()),
                     "n_sets_gt_max_genes": int((sizes > GSEA_MAX_SIZE).sum())})
        for k, v in lib.items():
            gene_sets[f"{prefix}_{k}"] = v
        log.info("Loaded %s: %d sets (%d have <%d genes, %d have >%d genes before overlap)",
                 name, len(lib), rows[-1]["n_sets_lt_min_genes"], GSEA_MIN_SIZE,
                 rows[-1]["n_sets_gt_max_genes"], GSEA_MAX_SIZE)
    return gene_sets, pd.DataFrame(rows)


def size_filter(ranked_genes, gene_sets, cell_type=""):
    """Replicate gseapy's size filter. Returns (counts dict, removed DataFrame)."""
    universe = set(ranked_genes)
    overlap = pd.Series({k: len(set(v) & universe) for k, v in gene_sets.items()})
    lt = overlap < GSEA_MIN_SIZE
    gt = overlap > GSEA_MAX_SIZE
    counts = {
        "cell_type": cell_type,
        "n_ranked_genes": len(universe),
        "n_gene_sets": len(overlap),
        "n_removed_overlap_lt_min": int(lt.sum()),
        "n_removed_overlap_gt_max": int(gt.sum()),
        "n_tested_expected": int((~lt & ~gt).sum()),
    }
    removed = pd.DataFrame({
        "cell_type": cell_type,
        "term": overlap.index[lt | gt],
        "overlap_with_ranked_genes": overlap[lt | gt].values,
        "set_size": [len(set(gene_sets[k])) for k in overlap.index[lt | gt]],
        "reason": np.where(lt[lt | gt], f"overlap < min_size={GSEA_MIN_SIZE}",
                           f"overlap > max_size={GSEA_MAX_SIZE}"),
    })
    log.info("%-30s size filter: %d sets -> removed %d (overlap <%d) + %d (overlap >%d) "
             "-> %d tested; ranked genes=%d", cell_type, counts["n_gene_sets"],
             counts["n_removed_overlap_lt_min"], GSEA_MIN_SIZE,
             counts["n_removed_overlap_gt_max"], GSEA_MAX_SIZE,
             counts["n_tested_expected"], counts["n_ranked_genes"])
    return counts, removed


def run_gsea(rankings, gene_sets, threads=4, extra_cols=None):
    """Prerank GSEA for each cell type's ranking.

    Returns (gsea_df, pathway_lookup, size_filter_df, removed_df).
    """
    import gseapy as gp
    extra_cols = extra_cols or {}
    results, lookup, size_rows, removed_all = [], {}, [], []
    for i, (ct, ranking) in enumerate(rankings.items(), 1):
        log.info("[%d/%d] GSEA %s", i, len(rankings), ct)
        counts, removed = size_filter(ranking.index, gene_sets, ct)
        removed_all.append(removed)
        try:
            res = gp.prerank(
                rnk=ranking, gene_sets=gene_sets,
                min_size=GSEA_MIN_SIZE, max_size=GSEA_MAX_SIZE,
                permutation_num=GSEA_PERMUTATIONS, seed=GSEA_SEED,
                threads=threads, outdir=None, no_plot=True, verbose=False,
            ).res2d
        except Exception as e:  # noqa: BLE001
            log.warning("GSEA failed for %s: %s", ct, e)
            counts["status"] = f"failed: {e}"
            size_rows.append(counts)
            continue
        counts["n_tested_gseapy"] = len(res)
        counts["status"] = "ok"
        if len(res) != counts["n_tested_expected"]:
            log.warning("%s: gseapy tested %d sets, size filter predicted %d",
                        ct, len(res), counts["n_tested_expected"])
        size_rows.append(counts)
        for _, row in res.iterrows():
            term = row["Term"]
            source = term.split("_")[0] if "_" in str(term) else "Unknown"
            results.append({
                "cell_type": ct, "pathway": term, "pathway_name": term,
                "pathway_source": source,
                "nes": float(row["NES"]), "pval": float(row["NOM p-val"]),
                "fdr": float(row["FDR q-val"]), "leading_edge": row.get("Lead_genes", ""),
                **extra_cols,
            })
            if term not in lookup:
                lookup[term] = {"name": term, "source": source, "genes": gene_sets.get(term, [])}
    return (pd.DataFrame(results), lookup, pd.DataFrame(size_rows),
            pd.concat(removed_all, ignore_index=True) if removed_all else pd.DataFrame())


def significant(gsea_df, fdr, nes=NES_THRESHOLD):
    if len(gsea_df) == 0:
        return gsea_df.copy()
    return gsea_df[(gsea_df["fdr"] < fdr) & (gsea_df["nes"].abs() > nes)].copy()


def top_pathways(gsea_df, sig_df, n=30):
    """Rank pathways by # cell types significant, ties by mean |NES| over those.

    Returns (ranking table, signed-NES matrix pathways x cell types, significance mask).
    """
    if len(sig_df) == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    rank = (sig_df.assign(abs_nes=sig_df["nes"].abs())
            .groupby("pathway")
            .agg(n_celltypes_significant=("cell_type", "nunique"),
                 mean_abs_nes_significant=("abs_nes", "mean"),
                 n_up=("nes", lambda s: int((s > 0).sum())),
                 n_down=("nes", lambda s: int((s < 0).sum())))
            .sort_values(["n_celltypes_significant", "mean_abs_nes_significant"],
                         ascending=[False, False])
            .head(n))
    rank.insert(0, "rank", range(1, len(rank) + 1))
    cts = sorted(gsea_df["cell_type"].unique())
    nes = (gsea_df[gsea_df["pathway"].isin(rank.index)]
           .pivot_table(index="pathway", columns="cell_type", values="nes")
           .reindex(index=rank.index, columns=cts))
    sig = (sig_df[sig_df["pathway"].isin(rank.index)]
           .assign(s=True).pivot_table(index="pathway", columns="cell_type", values="s",
                                       aggfunc="any")
           .reindex(index=rank.index, columns=cts).fillna(False).astype(bool))
    return rank.reset_index(), nes, sig


def plot_top_heatmap(nes, sig, rank, out_path, title, fdr):
    """Signed-NES heatmap; '*' marks significant cells; grey = not tested."""
    import matplotlib.pyplot as plt
    if nes.empty:
        log.warning("No significant pathways; skipping heatmap %s", out_path)
        return
    lim = max(2.0, float(np.nanmax(np.abs(nes.values))))
    fig_w = max(8, 0.35 * nes.shape[1] + 7)
    fig_h = max(6, 0.32 * nes.shape[0] + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#DDDDDD")
    im = ax.imshow(np.ma.masked_invalid(nes.values), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i, j in zip(*np.where(sig.values)):
        ax.text(j, i, "*", ha="center", va="center", fontsize=9, color="black")
    labels = [f"{p[:60]}  ({int(n)})" for p, n in
              zip(rank["pathway"], rank["n_celltypes_significant"])]
    ax.set_yticks(range(nes.shape[0]))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xticks(range(nes.shape[1]))
    ax.set_xticklabels([c[:28] for c in nes.columns], rotation=90, fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("NES (signed; + = up in CD)")
    ax.set_title(f"{title}\nTop {len(rank)} pathways by # cell types significant "
                 f"(FDR<{fdr}, |NES|>{NES_THRESHOLD}); ties by mean |NES|. "
                 "* significant; grey = not tested", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved heatmap %s", out_path)
