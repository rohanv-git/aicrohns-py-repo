"""
Pathway SVD on the signed-NES matrix (reviewer issue #9). SI and colon separately.

Matrix M (pathways x cell types), keyed by pathway NAME (the gene-set term; issue #8):
  rows     every pathway significant (|NES| > 1.5, FDR < 0.25) in >= 1 cell type
  columns  every cell type with >= 1 significant pathway
  entry    signed NES if significant in that cell type
           0 if tested but not significant
           0 if not tested (gene set outside the 15-500 overlap limits in that cell type)
This is the same matrix the SVD step and the cross-validation (cv_eval.py) use.

SVD: M = U S Vt (uncentred; no PCA anywhere).
  embedding of pathway p = U[p, :20] * S[:20]
  explained share of component k = S_k^2 / sum(S^2), from the singular values of M itself
  loadings = Vt (component x cell type)
Figure 2 panels: matrix composition, explained share, Vt loadings, pathways on SVD
components 1 and 2 (labelled as SVD, not PCA), and a UMAP of the 20-d embeddings
(labelled as UMAP; a visualisation only, not a validation).

Usage: python3 pathway_svd.py
"""

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import gsea_utils

REPO = Path(__file__).resolve().parent
TISSUES = {
    "si": dict(label="Small intestine", gsea=REPO / "checkpoints" / "P2_gsea_results.pkl"),
    "colon": dict(label="Colon + ascending colon (exploratory)",
                  gsea=REPO / "checkpoints" / "colon" / "P2_gsea_results.pkl"),
}
N_COMPONENTS = 20
N_LOADINGS_SHOWN = 10
FDR, NES = 0.25, gsea_utils.NES_THRESHOLD
OUT = REPO / "results" / "svd"
FIG = REPO / "figures" / "revision"
log = logging.getLogger("pathway_svd")


def _w(path):
    path = Path(path).resolve()
    if not path.is_relative_to(REPO):
        raise RuntimeError(f"Refusing to write outside the repo: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def build(tissue):
    d = pd.read_pickle(TISSUES[tissue]["gsea"])
    g = d["gsea_df"]
    assert not g.duplicated(["cell_type", "pathway"]).any(), "duplicate (cell type, pathway)"
    assert (g["pathway"] == g["pathway_name"]).all(), "pathway key is not the pathway name"
    sig = gsea_utils.significant(g, FDR, NES)
    pathways = sorted(sig["pathway"].unique())
    cts = sorted(sig["cell_type"].unique())
    tested = (g[g["pathway"].isin(pathways) & g["cell_type"].isin(cts)]
              .pivot(index="pathway", columns="cell_type", values="nes")
              .reindex(index=pathways, columns=cts))
    signif = (sig.pivot(index="pathway", columns="cell_type", values="nes")
              .reindex(index=pathways, columns=cts))
    M = signif.fillna(0.0)
    n = M.size
    comp = pd.DataFrame([{
        "tissue": tissue, "n_pathways": len(pathways), "n_cell_types": len(cts),
        "n_cell_types_tested": g["cell_type"].nunique(), "n_entries": n,
        "significant_up": int((signif > 0).sum().sum()),
        "significant_down": int((signif < 0).sum().sum()),
        "tested_not_significant_filled_0": int((tested.notna() & signif.isna()).sum().sum()),
        "not_tested_filled_0": int(tested.isna().sum().sum()),
    }])
    for c in ["significant_up", "significant_down", "tested_not_significant_filled_0",
              "not_tested_filled_0"]:
        comp[f"pct_{c}"] = 100 * comp[c] / n

    U, S, Vt = np.linalg.svd(M.values, full_matrices=False)
    share = S ** 2 / (S ** 2).sum()
    k = min(N_COMPONENTS, len(S))
    emb = np.zeros((len(pathways), N_COMPONENTS))
    emb[:, :k] = U[:, :k] * S[:k]
    ev = pd.DataFrame({"component": np.arange(1, len(S) + 1), "singular_value": S,
                       "explained_share": share, "cumulative_share": np.cumsum(share)})
    for t in (0.8, 0.9, 0.95):
        comp[f"components_to_{int(t * 100)}pct"] = int(np.searchsorted(np.cumsum(share), t) + 1)
    comp["share_in_first_20"] = float(share[:N_COMPONENTS].sum())
    comp["n_embedding_components_nonzero"] = k  # = min(20, rank); colon has 19 cell types
    load = pd.DataFrame(Vt, index=[f"SVD{i}" for i in range(1, len(S) + 1)], columns=cts)
    embdf = pd.DataFrame(emb, index=pathways, columns=[f"emb_{i}" for i in range(1, N_COMPONENTS + 1)])
    embdf.insert(0, "pathway_source", [p.split("_", 1)[0] for p in pathways])
    embdf["embedding_norm"] = np.linalg.norm(emb, axis=1)
    return dict(M=M, comp=comp, ev=ev, load=load, emb=embdf, cts=cts, pathways=pathways)


def figure(res):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    import umap
    fig, axes = plt.subplots(2, 5, figsize=(30, 12),
                             gridspec_kw={"width_ratios": [0.7, 1.2, 2.2, 1.2, 1.2]})
    src_col = {"KEGG": "#1b9e77", "Hallmark": "#d95f02", "Reactome": "#7570b3"}
    for row, (tissue, r) in enumerate(res.items()):
        lab = TISSUES[tissue]["label"]
        c = r["comp"].iloc[0]
        ax = axes[row, 0]
        parts = [("significant, NES > 0", c["pct_significant_up"], "#B2182B"),
                 ("significant, NES < 0", c["pct_significant_down"], "#2166AC"),
                 ("tested, not significant (= 0)", c["pct_tested_not_significant_filled_0"], "#CCCCCC"),
                 ("not tested (= 0)", c["pct_not_tested_filled_0"], "#888888")]
        bottom = 0
        for name, v, col in parts:
            ax.bar(0, v, bottom=bottom, color=col, label=f"{name}: {v:.1f}%")
            bottom += v
        ax.set_xticks([]); ax.set_ylim(0, 100); ax.set_ylabel("% of matrix entries")
        ax.set_title(f"{'AB'[row]}1) {lab}\nmatrix {int(c['n_pathways'])} pathways x "
                     f"{int(c['n_cell_types'])} cell types", fontsize=9)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.02))

        ax = axes[row, 1]
        ev = r["ev"].head(30)
        ax.bar(ev["component"], ev["explained_share"], color="#666666", label="per component")
        ax.plot(ev["component"], ev["cumulative_share"], "o-", color="k", ms=3, label="cumulative")
        for t, ls in [(0.8, ":"), (0.9, "--"), (0.95, "-.")]:
            ax.axhline(t, color="#B2182B", ls=ls, lw=0.8)
        ax.set_xlabel("SVD component"); ax.set_ylabel("share of sum of squares (S_k^2 / sum S^2)")
        ax.set_title(f"{'AB'[row]}2) Explained share from singular values of the matrix\n"
                     f"80% at {c['components_to_80pct']}, 90% at {c['components_to_90pct']}, "
                     f"95% at {c['components_to_95pct']} components", fontsize=9)
        ax.legend(fontsize=7)

        ax = axes[row, 2]
        L = r["load"].iloc[:N_LOADINGS_SHOWN]
        lim = float(np.abs(L.values).max())
        im = ax.imshow(L.values, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim))
        ax.set_yticks(range(len(L))); ax.set_yticklabels(L.index, fontsize=7)
        ax.set_xticks(range(L.shape[1])); ax.set_xticklabels([x[:24] for x in L.columns],
                                                             rotation=90, fontsize=6)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01).set_label("Vt loading", fontsize=7)
        ax.set_title(f"{'AB'[row]}3) Vt loadings (cell types) for the first {len(L)} components",
                     fontsize=9)

        E = r["emb"]
        cols = [src_col.get(s, "k") for s in E["pathway_source"]]
        ax = axes[row, 3]
        ax.scatter(E["emb_1"], E["emb_2"], c=cols, s=6, alpha=0.7)
        ax.set_xlabel("SVD component 1 (U*S)"); ax.set_ylabel("SVD component 2 (U*S)")
        ax.set_title(f"{'AB'[row]}4) Pathways on SVD components 1-2\n(uncentred SVD, not PCA)",
                     fontsize=9)
        ax = axes[row, 4]
        xy = umap.UMAP(n_components=2, random_state=42).fit_transform(
            E[[f"emb_{i}" for i in range(1, N_COMPONENTS + 1)]].values)
        ax.scatter(xy[:, 0], xy[:, 1], c=cols, s=6, alpha=0.7)
        ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
        ax.set_title(f"{'AB'[row]}5) UMAP of the {int(c['n_embedding_components_nonzero'])}-component "
                     f"SVD embeddings\n(visualisation only; "
                     "random_state=42)", fontsize=9)
        for s, col in src_col.items():
            ax.scatter([], [], c=col, s=12, label=s)
        ax.legend(fontsize=7, title="library", title_fontsize=7)
    fig.suptitle("Figure 2 | Pathway SVD on the signed-NES matrix (pathway x cell type), keyed by "
                 "pathway name. Untested and non-significant entries are 0.", fontsize=12)
    fig.tight_layout()
    p = _w(FIG / "Figure2_SVD.png")
    fig.savefig(p, dpi=250, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", p.relative_to(REPO))


def main():
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    res = {t: build(t) for t in TISSUES}
    for t, r in res.items():
        r["comp"].to_csv(_w(OUT / f"{t}_svd_matrix_composition.csv"), index=False)
        r["ev"].to_csv(_w(OUT / f"{t}_svd_explained_share.csv"), index=False)
        r["load"].reset_index(names="component").to_csv(_w(OUT / f"{t}_svd_vt_loadings.csv"),
                                                        index=False)
        r["emb"].reset_index(names="pathway").to_csv(_w(OUT / f"{t}_svd_pathway_embeddings.csv"),
                                                     index=False)
        with open(_w(REPO / "checkpoints" / "svd" / f"{t}_svd.pkl"), "wb") as f:
            pickle.dump(r, f)
        log.info("%s: %s", t, r["comp"].iloc[0].to_dict())
    figure(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
