"""
Revised Figures 1, 3 and 4 (Figure 2 is made by pathway_svd.py). Wording describes
pathway prioritisation and disease classification only.

Figure 1  cohort, QC distributions (source-dataset QC, nothing re-filtered here), DE cell
          types kept/dropped, GSEA significant enrichments per cell type (FDR 0.25 and 0.05)
Figure 3  small-intestine held-out (out-of-fold, donor-grouped) evaluation: donor-level
          metrics with bootstrap 95% CIs for model A, model B and the baselines across 3 fold
          seeds; held-out donor scores by disease; how often each pathway is in a Crohn's
          donor's held-out top 20 (each donor counted once); activity vs held-out score
Figure 4  held-out model-A score matrix (pathways x donors) on its real range; top-20 status
          drawn separately as dots; grey = pathway not selected in that donor's training fold.
          Colon has no held-out scores (2 normal donors), so it is not shown.

Usage: python3 revision_figures.py [--seed 42]
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import gsea_utils
import pseudobulk_de as pbde

REPO = Path(__file__).resolve().parent
DATA_PATH = Path.home() / "Documents" / "aicrohns-data" / "Cleaned_raw_annotated_object_LK.v2.h5ad"
FIG = REPO / "figures" / "revision"
EVAL = REPO / "results" / "eval" / "si"
SEEDS = [42, 43, 44]
MODEL_LABELS = {"A_rows_rf": "A: donor x pathway rows (RF)", "B_donor_rf": "B: one row per donor (RF)",
                "baseline_proportions": "baseline: cell-type proportions",
                "baseline_procedure": "baseline: biopsy/resection",
                "baseline_majority": "baseline: majority class"}
SHORT_LABELS = {"A_rows_rf": "A", "B_donor_rf": "B", "baseline_proportions": "proportions",
                "baseline_procedure": "procedure", "baseline_majority": "majority"}
log = logging.getLogger("figures")


def _save(fig, name):
    p = (FIG / name).resolve()
    assert p.is_relative_to(REPO)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=250, bbox_inches="tight")
    log.info("Saved %s", p.relative_to(REPO))


def figure1():
    import anndata as ad
    import matplotlib.pyplot as plt
    obs = ad.read_h5ad(DATA_PATH, backed="r").obs
    obs = obs[["tissue", "procedure", "donor_id", pbde.DISEASE_COL, "total_counts",
               "pct_counts_mt", "doublet_score"]].copy()
    for c in ["tissue", "procedure", "donor_id", pbde.DISEASE_COL]:
        obs[c] = obs[c].astype(str)
    obs["disease"] = obs[pbde.DISEASE_COL].map(pbde.LEVELS)
    obs["tissue_group"] = np.where(obs["tissue"] == "small intestine", "Small intestine",
                                   "Colon + asc. colon")
    col = {"CD": "#B2182B", "normal": "#2166AC"}
    fig, ax = plt.subplots(3, 3, figsize=(20, 16))

    a = ax[0, 0]
    t = obs.groupby(["tissue_group", "disease"]).size().unstack(fill_value=0)
    t.plot.bar(ax=a, color=[col[c] for c in t.columns], rot=0)
    a.set_ylabel("cells"); a.set_title("A) Cells by tissue and disease")
    for p in a.patches:
        a.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                   ha="center", va="bottom", fontsize=7)
    a = ax[0, 1]
    t = (obs.groupby(["tissue_group", "disease", "procedure"])["donor_id"].nunique()
         .unstack(["disease", "procedure"], fill_value=0))
    t.plot.bar(ax=a, rot=0, color=["#B2182B", "#E7A0A0", "#2166AC", "#9EC3E6"][:t.shape[1]])
    a.set_ylabel("donors (a donor can appear under both procedures)")
    a.set_title("B) Donors by tissue, disease and procedure")
    a.legend(fontsize=7, title="disease, procedure", title_fontsize=7)
    a = ax[0, 2]
    for d in ("CD", "normal"):
        a.hist(np.log10(obs.loc[obs["disease"] == d, "total_counts"]), bins=80, alpha=0.5,
               color=col[d], label=d, density=True)
    a.set_xlabel("log10 UMI counts per cell"); a.set_ylabel("density")
    a.set_title("C) UMI counts per cell (source-dataset QC; no new filter)"); a.legend()
    a = ax[1, 0]
    for d in ("CD", "normal"):
        a.hist(obs.loc[obs["disease"] == d, "pct_counts_mt"], bins=100, alpha=0.5, color=col[d],
               label=d, density=True)
    a.axvline(20, color="k", ls="--", lw=1, label="20% (reference, not applied)")
    a.axvline(obs["pct_counts_mt"].max(), color="grey", ls=":", lw=1,
              label=f"max {obs['pct_counts_mt'].max():.1f}% (source cap < 50%)")
    a.set_xlabel("% mitochondrial counts"); a.set_ylabel("density")
    a.set_title("D) Mitochondrial fraction (source cutoff < 50%; no new filter)"); a.legend(fontsize=7)
    a = ax[1, 1]
    for d in ("CD", "normal"):
        a.hist(obs.loc[obs["disease"] == d, "doublet_score"].dropna(), bins=80, alpha=0.5,
               color=col[d], label=d, density=True)
    a.set_xlabel("doublet score (as provided)"); a.set_ylabel("density")
    a.set_title("E) Doublet score (as provided; no new filter)"); a.legend()
    a = ax[1, 2]
    per = obs.groupby(["tissue_group", "donor_id", "disease"]).size().rename("cells").reset_index()
    per = per.sort_values(["tissue_group", "cells"])
    xs = np.arange(len(per))
    a.bar(xs, per["cells"], color=[col[d] for d in per["disease"]])
    a.set_xticks(xs); a.set_xticklabels([f"{d} ({'SI' if t.startswith('Small') else 'C'})"
                                         for d, t in zip(per["donor_id"], per["tissue_group"])],
                                        rotation=90, fontsize=5)
    a.set_ylabel("cells"); a.set_title("F) Cells per donor and tissue (red CD, blue normal)")

    for j, (tg, lab) in enumerate([("si", "Small intestine"), ("colon", "Colon + asc. colon (exploratory)")]):
        cfg = pbde.TISSUE_CONFIG[tg]
        de = pd.read_csv(REPO / cfg["summary_csv"])
        g = pd.read_pickle(REPO / cfg["checkpoint_dir"] / "P2_gsea_results.pkl")["gsea_df"]
        s25 = gsea_utils.significant(g, 0.25)
        s05 = gsea_utils.significant(g, 0.05)
        a = ax[2, j]
        cts = sorted(de.loc[de["status"] == "kept", "cell_type"])
        up = s25[s25["nes"] > 0].groupby("cell_type").size().reindex(cts, fill_value=0)
        dn = s25[s25["nes"] < 0].groupby("cell_type").size().reindex(cts, fill_value=0)
        st = s05.groupby("cell_type").size().reindex(cts, fill_value=0)
        y = np.arange(len(cts))
        a.barh(y, up, color="#B2182B", label="FDR<0.25, NES>0")
        a.barh(y, -dn, color="#2166AC", label="FDR<0.25, NES<0")
        a.scatter(st, y, marker="|", color="k", s=40, label="FDR<0.05 (total)")
        a.set_yticks(y); a.set_yticklabels(cts, fontsize=6); a.axvline(0, color="k", lw=0.5)
        a.set_xlabel("significant enrichments (|NES| > 1.5)")
        n_drop = int((de["status"] != "kept").sum())
        a.set_title(f"{'GH'[j]}) {lab}: {len(cts)} of {len(de)} cell types modelled "
                    f"({n_drop} too few donors)", fontsize=9)
        a.legend(fontsize=6)
    a = ax[2, 2]; a.axis("off")
    a.text(0, 1, "Notes\n- QC panels show the source dataset's own QC; this study applied no\n"
           "  further cell filter (the 20% line is a reference only).\n"
           "- DE: pseudobulk PyDESeq2, CD vs normal within each annotation2v2 cell type;\n"
           "  SI ~ procedure + disease (>= 3 donors per group), colon ~ disease\n"
           "  (>= 2 donors per group, exploratory).\n"
           "- Counts of positive/negative NES describe enrichment direction only.",
           va="top", fontsize=9)
    fig.suptitle("Figure 1 | Cohort, source QC, cell types modelled and GSEA results", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    _save(fig, "Figure1_Cohort_QC_GSEA.png")
    plt.close(fig)


def figure3(seed):
    import matplotlib.pyplot as plt
    m = pd.concat([pd.read_csv(EVAL / f"seed{s}" / "heldout_donor_metrics.csv") for s in SEEDS])
    preds = pd.read_csv(EVAL / f"seed{seed}" / "heldout_donor_predictions.csv")
    top = pd.read_csv(EVAL / f"seed{seed}" / "heldout_top20_flag.csv")
    rows = pd.read_csv(EVAL / f"seed{seed}" / "heldout_donor_pathway_scores.csv")
    fig, ax = plt.subplots(2, 2, figsize=(18, 13))
    a = ax[0, 0]
    models = list(MODEL_LABELS)
    metrics = [("auroc", "AUROC"), ("pr_auc", "PR AUC"), ("balanced_accuracy", "balanced acc. (0.5)")]
    w = 0.8 / len(SEEDS)
    for i, (k, lab) in enumerate(metrics):
        for si, s in enumerate(SEEDS):
            mm = m[m["seed"] == s].set_index("model").reindex(models)
            x = np.arange(len(models)) + i * (len(models) + 1)
            xx = x + (si - 1) * w
            a.errorbar(xx, mm[k], yerr=[mm[k] - mm[f"{k}_ci_low"], mm[f"{k}_ci_high"] - mm[k]],
                       fmt="o", ms=4, capsize=2, color=["#333333", "#777777", "#AAAAAA"][si],
                       label=f"fold seed {s}" if i == 0 else None)
        a.text(np.mean(x), 1.07, lab, ha="center", fontsize=9)
    a.set_xticks(np.concatenate([np.arange(len(models)) + i * (len(models) + 1) for i in range(3)]))
    a.set_xticklabels([SHORT_LABELS[x] for x in models] * 3, rotation=90, fontsize=7)
    prev = preds["y"].mean()
    a.axhline(0.5, color="k", ls=":", lw=0.8); a.axhline(prev, color="#B2182B", ls=":", lw=0.8)
    a.set_ylim(0, 1.12)
    a.set_title(f"A) Held-out donor-level metrics, 9-fold donor-grouped CV, n = {len(preds)} donors "
                f"({int(preds['y'].sum())} CD, {int((1 - preds['y']).sum())} normal)\n"
                f"points = estimate, bars = 95% donor bootstrap CI; dotted: 0.5 and CD prevalence "
                f"({prev:.2f}, PR AUC of a random score)", fontsize=9)
    a.legend(fontsize=7, loc="lower left")
    a = ax[0, 1]
    for d, c in ((1, "#B2182B"), (0, "#2166AC")):
        v = preds.loc[preds["y"] == d, "A_rows_rf"]
        a.scatter(np.full(len(v), d) + np.random.default_rng(0).uniform(-0.08, 0.08, len(v)), v,
                  color=c, s=30)
    a.axhline(0.5, color="k", ls="--", lw=0.8, label="cutoff 0.5")
    a.set_xticks([0, 1]); a.set_xticklabels(["normal", "Crohn's disease"])
    a.set_ylabel("held-out donor score, model A (mean over pathway rows)")
    a.set_title(f"B) Held-out donor scores (seed {seed}), on their actual range", fontsize=9)
    a.legend(fontsize=7)
    a = ax[1, 0]
    cd_top = top[top["disease"] == "Crohn's disease"]
    n_cd = cd_top["donor_id"].nunique()
    freq = cd_top.drop_duplicates(["donor_id", "pathway"])["pathway"].value_counts().head(15)
    a.barh(range(len(freq)), freq.values, color="#555555")
    a.set_yticks(range(len(freq))); a.set_yticklabels([p[:60] for p in freq.index], fontsize=7)
    a.invert_yaxis(); a.set_xlim(0, n_cd); a.axvline(n_cd, color="k", ls=":", lw=0.8)
    a.set_xlabel(f"Crohn's donors with the pathway in their held-out top 20 (max {n_cd})")
    a.set_title(f"C) Pathways most often in a Crohn's donor's held-out top 20 (seed {seed}); "
                "each donor counted once", fontsize=9)
    a = ax[1, 1]
    r = rows.sample(min(len(rows), 30000), random_state=0)
    a.scatter(r["donor_pathway_activity"], r["score"], s=2, alpha=0.3,
              c=np.where(r["disease"] == "Crohn's disease", "#B2182B", "#2166AC"))
    a.set_xlabel("donor_pathway_activity = sum_c NES_c x proportion_c (signed)")
    a.set_ylabel("held-out row score, model A")
    a.set_title("D) Signed pathway activity vs held-out score (random 30,000 rows; red CD, blue normal)",
                fontsize=9)
    fig.suptitle("Figure 3 | Small intestine: held-out evaluation of the CD-vs-normal classifier "
                 "(disease classification, not treatment response). Colon: not evaluated "
                 "(2 normal donors).", fontsize=12)
    fig.tight_layout()
    _save(fig, "Figure3_HeldOut_Evaluation.png")
    plt.close(fig)


def figure4(seed):
    import matplotlib.pyplot as plt
    rows = pd.read_csv(EVAL / f"seed{seed}" / "heldout_donor_pathway_scores.csv")
    cd = rows[rows["disease"] == "Crohn's disease"]
    top = cd[cd["rank_within_donor"] <= 20]
    paths = top.drop_duplicates(["donor_id", "pathway"])["pathway"].value_counts().head(15).index
    donors = sorted(rows["donor_id"].astype(str).unique(),
                    key=lambda d: (rows.loc[rows["donor_id"].astype(str) == d, "disease"].iloc[0], d))
    rows["donor_id"] = rows["donor_id"].astype(str)
    S = rows.pivot(index="pathway", columns="donor_id", values="score").reindex(index=paths, columns=donors)
    T = (rows.assign(t=rows["rank_within_donor"] <= 20)
         .pivot(index="pathway", columns="donor_id", values="t").reindex(index=paths, columns=donors))
    lo, hi = float(np.nanmin(S.values)), float(np.nanmax(S.values))
    fig, ax = plt.subplots(figsize=(16, 8))
    cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("#BBBBBB")
    im = ax.imshow(np.ma.masked_invalid(S.values), aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
    yy, xx = np.where(T.fillna(False).values.astype(bool))
    ax.scatter(xx, yy, s=18, facecolors="none", edgecolors="white", linewidths=1.2)
    dis = {d: rows.loc[rows["donor_id"] == d, "disease"].iloc[0] for d in donors}
    ax.set_xticks(range(len(donors)))
    ax.set_xticklabels([f"{d} ({'CD' if dis[d].startswith('Crohn') else 'N'})" for d in donors],
                       rotation=90, fontsize=7)
    ax.set_yticks(range(len(paths))); ax.set_yticklabels([p[:70] for p in paths], fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label(f"held-out model-A row score (range {lo:.3f}-{hi:.3f})")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", mec="white", mew=1.2,
                              label="white circle = in this donor's held-out top 20"),
                       Line2D([], [], marker="s", ls="", mfc="#BBBBBB", mec="#BBBBBB",
                              label="grey = not selected in that donor's training fold")],
              loc="upper left", bbox_to_anchor=(0, -0.25), fontsize=8, facecolor="#444444",
              labelcolor="white")
    ax.set_title(f"Figure 4 | Small intestine held-out donor x pathway scores (fold seed {seed}). "
                 "Rows: 15 pathways most often in a Crohn's donor's held-out top 20.\n"
                 "Colour = actual score on its observed range; circles = top-20 status (separate); "
                 "grey = pathway not selected in that donor's training fold. Colon: no held-out "
                 "scores.", fontsize=9)
    fig.tight_layout()
    _save(fig, "Figure4_HeldOut_Score_Matrix.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    figure1()
    figure3(args.seed)
    figure4(args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
