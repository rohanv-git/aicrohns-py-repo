"""
Sensitivity check: compare the main small-intestine DE with the run that
removes cells with pct_counts_mt > 20.

Per cell type: testable in each run, donors per group, genes shared, and the
Pearson / Spearman correlation of gene-level Wald statistics.
Writes results/de/sensitivity_mt20/SI_wald_correlation_vs_main.csv.
"""

import pickle
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO = Path(__file__).resolve().parent
MAIN = REPO / "checkpoints" / "P2_pseudobulk_de.pkl"
SENS = REPO / "checkpoints" / "sensitivity_mt20" / "si" / "P2_pseudobulk_de.pkl"
OUT = REPO / "results" / "de" / "sensitivity_mt20" / "SI_wald_correlation_vs_main.csv"

main, sens = (pickle.load(open(p, "rb")) for p in (MAIN, SENS))
ms = main["summary"].set_index("cell_type")
ss = sens["summary"].set_index("cell_type")

rows = []
for ct in ms.index.union(ss.index):
    r = {"cell_type": ct,
         "status_main": ms.status.get(ct, "absent"), "status_mt20": ss.status.get(ct, "absent"),
         "reason_mt20": ss.reason.get(ct, "no cells after filter") if ss.status.get(ct) != "kept" else "",
         "flag_fragile_main": ms.flag_fragile.get(ct), "flag_fragile_mt20": ss.flag_fragile.get(ct),
         "n_cells_main": ms.n_cells.get(ct), "n_cells_mt20": ss.n_cells.get(ct),
         "donors_CD_main": ms.n_donors_CD.get(ct), "donors_normal_main": ms.n_donors_normal.get(ct),
         "donors_CD_mt20": ss.n_donors_CD.get(ct), "donors_normal_mt20": ss.n_donors_normal.get(ct)}
    if ct in main["results"] and ct in sens["results"]:
        a = main["results"][ct]["stat"].dropna()
        b = sens["results"][ct]["stat"].dropna()
        common = a.index.intersection(b.index)
        r["n_genes_main"], r["n_genes_mt20"], r["n_genes_shared"] = len(a), len(b), len(common)
        if len(common) > 2:
            r["pearson_wald"] = round(pearsonr(a[common], b[common])[0], 4)
            r["spearman_wald"] = round(spearmanr(a[common], b[common])[0], 4)
        pa, pb = main["results"][ct]["padj"], sens["results"][ct]["padj"]
        r["n_padj_lt_0.05_main"] = int((pa < 0.05).sum())
        r["n_padj_lt_0.05_mt20"] = int((pb < 0.05).sum())
    rows.append(r)

df = pd.DataFrame(rows).sort_values(["status_main", "cell_type"], ascending=[False, True])
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)
both = df.dropna(subset=["pearson_wald"]) if "pearson_wald" in df else df.iloc[:0]
print(f"Testable: main {int((df.status_main == 'kept').sum())}, mt<=20 {int((df.status_mt20 == 'kept').sum())}, "
      f"both {len(both)}")
if len(both):
    print("Pearson of Wald stats across cell types: median %.3f, min %.3f (%s)" % (
        both.pearson_wald.median(), both.pearson_wald.min(),
        both.loc[both.pearson_wald.idxmin(), "cell_type"]))
print(f"Wrote {OUT}")
