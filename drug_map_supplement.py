"""
Readable supplement version of the pathway -> drug table, plus a mechanism-vs-direction
comparison. Reads results/drug_map/pathway_drug_table.csv only; nothing is refetched,
no model or result is changed.

Supplement selection rule (applied literally):
  A pathway x drug pair is kept if EITHER
    (a) the drug has a ChEMBL drug_indication for Crohn Disease, Ulcerative Colitis or
        Inflammatory Bowel Diseases, OR
    (b) the drug is among that pathway's 5 highest ChEMBL max_phase drugs
        (ties broken alphabetically by drug name, so the choice is reproducible).
  One row per pathway x drug; the two tissues become columns, because the gene-level
  mapping is identical in both and only the significance/direction differs.

"incidental housekeeping match" flag:
  incidental_single_gene_match = TRUE when the drug's mechanism matches EXACTLY ONE gene
  of the pathway AND the pathway has >= 50 genes, i.e. the whole pathway-drug link rests
  on <= 2% of the gene set. This is what makes SRMS in Metabolism Of Polyamines (1/58)
  and PTGS2 in the Hallmark sets (1/200) visible. Flagged rows are KEPT, not removed.

Mechanism-vs-direction rule (item 3):
  mechanism_sign  = -1 for action types that reduce target activity
                      (inhibitor, antagonist, blocker, negative modulator,
                       negative allosteric modulator, inverse agonist, disrupting agent)
                  = +1 for action types that raise it
                      (agonist, partial agonist, activator, positive modulator,
                       positive allosteric modulator, releasing agent, opener)
                  =  0 otherwise (binding agent, modulator, stabiliser, substrate, other...)
  data_sign       = +1 if the pathway is up in Crohn's in every significant cell type
                    of that tissue, -1 if down in every one, 0 if mixed.
  opposes  : mechanism_sign * data_sign == -1
  matches  : mechanism_sign * data_sign == +1
  mixed/undetermined : either sign is 0.
  NOTE: this compares a drug's effect on ONE member gene with the direction of the whole
  pathway score. It is not a claim that the drug moves the pathway.
"""
import pandas as pd

SRC = "results/drug_map/pathway_drug_table.csv"
OUT_SUP = "results/drug_map/pathway_drug_table_supplement.csv"
OUT_DIR = "results/drug_map/mechanism_vs_direction.csv"
TOP_N_BY_PHASE = 5
MIN_SET_FOR_INCIDENTAL = 50

DOWN = {"inhibitor", "antagonist", "other (blocker)", "other (negative modulator)",
        "other (negative allosteric modulator)", "other (inverse agonist)",
        "other (disrupting agent)"}
UP = {"agonist", "other (partial agonist)", "other (activator)",
      "other (positive modulator)", "other (positive allosteric modulator)",
      "other (releasing agent)", "other (opener)"}


def mech_sign(x):
    return -1 if x in DOWN else (1 if x in UP else 0)


def data_sign(x):
    if isinstance(x, str) and x.startswith("up"):
        return 1
    if isinstance(x, str) and x.startswith("down"):
        return -1
    return 0


def main():
    d = pd.read_csv(SRC)
    d["is_IBD"] = d.used_in_IBD_chembl_indication.notna() & (
        d.used_in_IBD_chembl_indication.astype(str).str.strip() != "")
    d["n_match_genes"] = d.drug_target_gene_in_pathway.fillna("").apply(
        lambda s: len([g for g in str(s).split(";") if g.strip()]))
    d["incidental_single_gene_match"] = (
        (d.n_match_genes == 1) & (d.n_genes_in_gene_set >= MIN_SET_FOR_INCIDENTAL))

    # ---- item 3: mechanism vs direction, on the tissue-level rows ----
    d["mechanism_sign"] = d.mechanism_class.apply(mech_sign)
    d["data_direction_sign"] = d.direction_in_my_data.apply(data_sign)
    prod = d.mechanism_sign * d.data_direction_sign
    d["mechanism_vs_data"] = prod.map({-1: "opposes", 1: "matches"}).fillna(
        "mixed or undetermined")
    d.loc[d.mechanism_sign == 0, "mechanism_vs_data"] = "undetermined mechanism"
    d.loc[(d.mechanism_sign != 0) & (d.data_direction_sign == 0),
          "mechanism_vs_data"] = "mixed across cell types"
    cmp_cols = ["pathway", "tissue", "drug_or_compound", "database_id",
                "drug_target_gene_in_pathway", "mechanism_class", "mechanism_of_action",
                "drug_max_phase", "used_in_IBD_chembl_indication", "mechanism_sign",
                "direction_in_my_data", "data_direction_sign", "mechanism_vs_data",
                "n_celltypes_significant", "n_up_in_CD", "n_down_in_CD",
                "incidental_single_gene_match"]
    d[d.is_IBD][cmp_cols].sort_values(
        ["mechanism_vs_data", "pathway", "drug_or_compound"]).to_csv(OUT_DIR, index=False)

    # ---- item 2: supplement table, one row per pathway x drug ----
    keep_phase = (d.sort_values(["drug_max_phase", "drug_or_compound"],
                                ascending=[False, True])
                   .groupby(["pathway", "drug_or_compound"], as_index=False).first()
                   .sort_values(["pathway", "drug_max_phase", "drug_or_compound"],
                                ascending=[True, False, True])
                   .groupby("pathway").head(TOP_N_BY_PHASE)
                   .set_index(["pathway", "drug_or_compound"]).index)
    pair = d.set_index(["pathway", "drug_or_compound"]).index
    sel = d[d.is_IBD.values | pair.isin(keep_phase)].copy()
    sel["why_included"] = sel.apply(
        lambda r: ";".join(
            (["ChEMBL IBD indication"] if r.is_IBD else [])
            + (["top-5 max phase for this pathway"]
               if (r.pathway, r.drug_or_compound) in set(keep_phase) else [])), axis=1)

    wide = []
    base = ["pathway", "gene_set_library", "n_genes_in_gene_set", "database",
            "database_release_date", "database_id", "drug_or_compound",
            "drug_target_gene_in_pathway", "mechanism_class", "mechanism_of_action",
            "drug_max_phase", "used_in_IBD_chembl_indication", "n_match_genes",
            "incidental_single_gene_match", "why_included"]
    for (p, drug), g in sel.groupby(["pathway", "drug_or_compound"], sort=False):
        row = {c: g.iloc[0][c] for c in base}
        for tis, tag in [("small intestine", "SI"), ("colon + ascending colon", "colon")]:
            t = g[g.tissue == tis]
            row[f"significant_{tag}"] = bool(len(t)) and bool(t.iloc[0].significant_in_this_tissue)
            row[f"n_celltypes_{tag}"] = int(t.iloc[0].n_celltypes_significant) if len(t) else 0
            row[f"direction_{tag}"] = t.iloc[0].direction_in_my_data if len(t) else ""
            row[f"mechanism_vs_data_{tag}"] = t.iloc[0].mechanism_vs_data if len(t) else ""
        wide.append(row)
    sup = pd.DataFrame(wide).sort_values(
        ["pathway", "used_in_IBD_chembl_indication", "drug_max_phase", "drug_or_compound"],
        ascending=[True, True, False, True])
    sup.to_csv(OUT_SUP, index=False)

    covered = set(sup.pathway)
    missing = sorted(set(d.pathway) - covered)
    print(f"Wrote {OUT_SUP}")
    print(f"ROWS: {len(sup)}   pathways with >=1 row: {len(covered)} of {d.pathway.nunique()}")
    print(f"pathways with NO row: {len(missing)}")
    for m in missing:
        print("   ", m)
    print(f"\nrows flagged incidental_single_gene_match: "
          f"{int(sup.incidental_single_gene_match.sum())} of {len(sup)}")
    print(sup.why_included.value_counts().to_string())
    print(f"\nWrote {OUT_DIR}")


if __name__ == "__main__":
    main()
