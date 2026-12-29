# Revision summary: final numbers, reviewer comments, source files

Branch `revision`. Data: `~/Documents/aicrohns-data/Cleaned_raw_annotated_object_LK.v2.h5ad`
(read-only; 347,017 cells x 33,551 genes; integer counts in `.raw.X`).
All paths below are relative to the repo root. Figures are in `figures/revision/` and
`figures/patient_scores/`. `figures/` is gitignored, so the PNGs are not committed; rerun the scripts to make them.

---

## Skipped, uncertain or needing a decision (read first)

1. **References (comments 10, 11) are not fixed.** `cite_tool.py fetch` was run only to produce
   `references_check.txt`. Nothing in the manuscript or the reference list was changed. The
   reference 12 (izy235) and GREM1/Acharjee (izaf021) points still need a manual check.
2. **Comment 1 (claims vs task) is only partly answered.**
   - The evaluated task is CD vs normal *disease classification* of held-out donors. It is not
     treatment response.
   - The code makes no drug or treatment claims, but the manuscript text still needs rewording.
     No manuscript edits were made.
3. **Recommended items 1–2:** I did not map these to specific analyses. Check them against the reviewer letter.
4. **Pathology status codes H/N/I/F are listed as stored and not interpreted.** As an observation
   only: H appears in normal donors only, and F/N/I in CD donors only
   (`results/cohort/cohort_summary.csv`).
5. **Model A (the main analysis) is weak on normal donors.**
   - At the 0.5 cutoff it classifies only 2–3 of 9 normal donors correctly.
   - Model B (the check) beats A on every metric.
   - 23 of model A's 24 features are pathway-level and identical for every donor. Only
     `donor_pathway_activity` varies by donor, so A's donor signal comes almost entirely from that one feature.
6. **Held-out row scores saturate near 1.0** (Figure 4). A CD donor's held-out top 20 is chosen from
   near-ties: the median score of a top-20 pathway's lowest member is 0.988. In 1 of 27 donors
   (seed 42) the 20th place is tied.
7. **Metrics are SI only and small:** 27 donors, so the bootstrap CIs are wide (e.g. model B AUROC CI
   0.71–1.00 across seeds). Colon (2 normal donors) is descriptive only, with no performance numbers.
8. **Colon DE is fragile.** All 19 kept colon cell types have exactly 2 normal donors (`flag_fragile` = True).
9. **Patient-specific scores (comment 7) are exploratory.**
   - Reproducibility varies by cell type (split-half below).
   - Some cell types track depth: in CCR7hi CD4 T, Enterocyte-mito-hi and Tissue fibroblast,
     |ρ| with library size is > 0.5 for 38–46% of pathways.
   - Normal donor 111891 has 10 B cells (the minimum) and scores around −10 SD across most B-cell
     pathways, which looks like a low-depth artefact. The ≥10-cell rule was kept as specified.
     A higher minimum is a possible decision for you.
   - Tissue fibroblast has **no normal biopsy donors**. Its biopsy reference rests on the procedure
     effect estimated from CD donors. For donor 197414 the script fell back to `~ disease`.
   - 67 of 641 donor × cell-type score sets rely on ≤ 3 normal donors.
10. **20% mito cutoff:** it was not applied to the main analysis, which uses the source's < 50% cap. It is a sensitivity check only.
11. **Bug fix during the run:** a pandas `.any(0)` call crashed the first patient-score test.
    Three calls were changed to `axis=0` before any results were produced.
    - `pathway_svd.py`: the colon UMAP title said "20-d" but colon has 19 components. Fixed.
    - `revision_figures.py`: fixed baseline tick labels and the invisible Figure 4 legend marker. Fixed.

---

## Comment 2: differential expression method

Pseudobulk PyDESeq2 0.7.0, CD vs normal (normal = reference) within each annotation2v2 cell type.
Raw counts are summed per donor × cell type, and groups with < 10 cells are dropped.
- Gene filter: keep genes with ≥ 10 counts in ≥ min(n_CD, n_normal) donors.
- Genes are ranked for GSEA by the signed Wald statistic.

| | SI (`~ procedure + disease`, ≥ 3 donors/group) | Colon + asc. colon (`~ disease`, ≥ 2/group, exploratory) |
|---|---|---|
| Cell types considered | 68 | 61 |
| Kept / dropped | 31 / 37 | 19 / 42 |
| Kept and flagged fragile | 7 | 19 (all) |
| Genes padj < 0.05, summed over cell types | 3,262 | 1,489 |

- Donor 197414 has both procedures. Its biopsy (14,126 cells) was kept and its resection (7,860 cells) dropped.
- 20 SI cell types received PyDESeq2's "dispersion trend curve fitting did not converge" warning.
  They are listed in the `fit_warnings` column.

Sources: `results/de/SI_pseudobulk_de_celltype_summary.csv`,
`results/de/Colon_pseudobulk_de_celltype_summary.csv`, `pseudobulk_de.py`.

## Minor 1: QC inherited vs applied; 20% mito threshold

- **Cells over 20% mito:** SI 107,669 / 284,542 (37.8%), colon 18,610 / 55,065 (33.8%), ascending colon 4,077 / 7,410 (55.0%).
- **Maximum pct_counts_mt is 49.99**, consistent with the source's < 50% cut. This study applied no new cell filter, and the 20% line on the plot is a reference only.
- **Sensitivity (SI DE with > 20% mito cells removed):**
  - 30 of the 31 cell types stay testable. Telocyte drops to 2 normal donors.
  - Wald statistics vs the main run, Pearson r: median 0.962, range 0.639–0.999. The lowest are Tuft 0.64, Enteroendocrine 0.71 and Enterocyte-mito-hi 0.78.

Sources: `results/qc/mt_over20_by_tissue_disease_donor.csv`,
`results/de/sensitivity_mt20/SI_wald_correlation_vs_main.csv`, `compare_de_runs.py`;
Figure 1 panels C–E.

## Comment 6: GSEA counts and permutations

gseapy 1.1.11 prerank: 1000 permutations, seed 42, gene-set sizes 15–500. Libraries: KEGG 2021 (320 sets), MSigDB Hallmark 2020 (50) and Reactome 2022 (1,818); 2,188 in total.

| | SI | Colon |
|---|---|---|
| Cell types | 31 | 19 |
| Tests | 29,840 | 16,331 |
| Median sets removed (overlap < 15 / > 500) | 1,149 / 10 | 1,349 / 5 |
| Median sets tested per cell type | 1,029 | 834 |
| Significant at FDR < 0.25 (pathways) | 5,313 (1,151) | 3,949 (916) |
| Significant at FDR < 0.05 (pathways) | 3,232 (837) | 2,763 (656) |

The new Top 30 ranks pathways by the number of cell types where significant, with ties broken by mean |NES|, and shows signed NES:
- SI is led by ribosome/translation pathways, mostly down in CD.
- Colon is led by phagosome/antigen presentation (up), then ribosome.

Sources: `results/gsea/{SI,Colon}_gene_set_size_filter.csv`, `..._gene_set_libraries.csv`,
`..._gsea_significant_fdr025.csv`, `..._fdr005.csv`, `..._top30_pathways_fdr025.csv`.

## Comment 8: pathway IDs

v1 pathway IDs were row positions. Everything is now keyed by pathway name.
- In v1, 273 IDs map to 726 names.
- Sources: commits e4f7782 and ce85370; `results/cohort/old_counts_explained.csv`.

## Comments 3 and 5: leakage, evaluation and feature definitions (SI only)

**Design:**
- 9-fold stratified CV over donors: 27 SI donors (18 CD, 9 normal), with 2 CD + 1 normal per test fold.
- Repeated with fold seeds 42, 43 and 44.
- DE, GSEA, pathway selection (|NES| > 1.5 and FDR < 0.25), SVD (20 components), scaling and model fit are all redone on training donors only in every fold.
- 19 leak and row checks per fold (27 folds) all passed.
- Per fold: 28–31 cell types kept and 1,085–1,154 pathways selected.

**Labels:** annotation2v2 is used for both the proportions and NES. Label check: 68 annotation2v2 labels vs 32 old labels, with 24 shared.
- 8 labels are only in the old annotation: Activated T cells, Endothelial cells, Fibroblasts-C1R-hi, Fibroblasts-COL-hi, Myeloid cells, Pericyte, T cells-AREG-hi, T cells-IL7R-hi.

**Final features (model A, per donor d and pathway p; C(p) = cell types where p is significant in the training fold):**
- `emb_1..emb_20`: U_p·S from the SVD of the training-fold signed-NES matrix (0 = not significant).
- `embedding_norm`: ‖emb_p‖. This was misnamed `cosine_similarity` in v1.
- `mean_nes`: mean over c in C(p) of NES_c(p), signed.
- `mean_fdr`: mean over c in C(p) of FDR_c(p).
- `donor_pathway_activity`: Σ over c in C(p) of NES_c(p) × prop_d(c). It is now signed; in v1 it used |NES| and proportions from the old `annotation`.
- Removed: `population_signature` (an exact copy of mean_nes) and `relative_activity` (|mean_nes|).

**Models:**
- Model A: RF on donor × pathway rows; donor score = mean row probability.
- Model B: RF with one row per donor (activity for each selected pathway).
- Baselines: majority class, LR on proportions, LR on biopsy/resection.

Held-out donor metrics, mean over 3 seeds [min–max]; fixed 0.5 cutoff, 2,000 donor bootstraps per seed:

| Model | AUROC | PR AUC | Balanced acc. | Brier |
|---|---|---|---|---|
| A: rows RF (main) | 0.757 [0.735–0.778] | 0.866 [0.850–0.881] | 0.630 [0.583–0.667] | 0.200 |
| B: donor RF (check) | 0.889 [0.870–0.914] | 0.945 [0.937–0.954] | 0.769 [0.694–0.806] | 0.142 |
| Proportions only | 0.669 [0.657–0.676] | 0.772 | 0.676 | 0.253 |
| Biopsy/resection only | 0.478 [0.460–0.503] | 0.654 | 0.639 | 0.248 |
| Majority class | 0.500 | 0.667 | 0.500 | 0.222 |

- Seed 42 bootstrap 95% CI for AUROC: A 0.57–0.94, B 0.79–1.00, proportions 0.44–0.88.
- Seed 42 confusion matrices (TN/FP/FN/TP): A 2/7/1/17, B 6/3/1/17.
- Per-seed CIs and confusion matrices are in `heldout_donor_metrics_all_seeds.csv`.

Sources: `results/eval/si/heldout_donor_metrics_across_seeds.csv`,
`results/eval/si/heldout_donor_metrics_all_seeds.csv`, `results/eval/si/seed*/` (folds, checks,
predictions, the full held-out donor × pathway score matrix, top-20 flag, population-only ranking
by fold), `results/eval/si/label_check_annotation_vs_annotation2v2.csv`,
`results/eval/si/check_refactored_de_vs_main.csv`, `cv_eval.py`; Figure 3.

## Comment 7: patient specificity

**Figure 4 (held-out):** scores are shown on their observed range (0.007–1.000) with viridis. Top-20 status is a separate marker, and grey marks pathways not selected in that donor's training fold.
- In the CV, each CD donor's held-out top 20 overlaps the population-only top 20 by 0 pathways (all 18 CD donors, seed 42).
- Sources: `results/eval/si/seed42/heldout_donor_pathway_score_matrix.csv`, `heldout_top20_flag.csv`, `top20_vs_population_overlap.csv`.

**New exploratory per-donor scores** (`patient_pathway_scores.py`, SI only):
- **Method:**
  - ssGSEA ES on each donor's log2-CPM pseudobulk per cell type: 31 cell types, ≥ 10 cells, the DE gene filter, gene sets of 15–500.
  - Score = (ES − procedure-matched normal mean) / residual SD from `ES ~ disease + procedure`.
  - The fit leaves the scored donor out, and the sign is kept.
- **Size:** 627,675 scores (27 donors × 31 cell types), with 0 left unscored.
  - Donors and genes match the main DE for all 31 cell types.
  - Normal donors per score: median 6, range 2–9.
- **Split-half** (10 seeds; does a donor's half match its other half better than any other donor's half? chance ≈ 2–4%):
  - Across cell types, the median share of donors whose halves match each other best is 61% (range 23–100%).
  - It is above 50% in 21 of 31 cell types.
  - Best: Enterocyte-ANPEP-hi 99.6% (r_self 0.87 vs r_other 0.16), Stem-like OLFM4-hi 95%, Goblet 93%.
  - Worst: Tuft 23%, Enteroendocrine 30%, Tfh 33%.
- **Depth:** median |Spearman ρ| of score vs library size per cell type is 0.15–0.47, and vs cell count 0.10–0.39.
- **CD donor top 20 vs population-only top 20:**
  - Median overlap is 0 of 20; 12 of 18 donors have none.
  - Two donors overlap heavily on translation/ribosome pathways: 161862 (9) and 197414 (11).
- **Donor 117351** is shown as an illustrative example only, with no p-values and no treatment claims.

Sources (`results/patient_scores/si/all/`):
- `patient_pathway_scores.csv.gz`, `top20_up_per_donor.csv`, `top20_down_per_donor.csv`
- `split_half_summary.csv`, `split_half_by_celltype_seed.csv`, `split_half_per_donor.csv`
- `score_vs_cellcount_depth_summary.csv`, `score_reference_donors.csv`
- `celltype_design_and_procedure_flags.csv`, `crohns_top20_vs_population_top20.csv`
- `input_checks_vs_main_de.csv`

Figures: `figures/patient_scores/all_*`.

## Comment 9: SVD

- **Matrix:** signed-NES pathway × cell type, keyed by pathway name. Significant entries hold NES. Tested-but-not-significant entries and untested entries are both set to 0.
- **Method:** explained share = S²/ΣS² from the singular values; this is an uncentred SVD, not PCA. Vt loadings are reported by cell type.

| | SI (1,151 × 31) | Colon (916 × 19) |
|---|---|---|
| Significant, NES > 0 / < 0 | 9.2% / 5.7% | 19.4% / 3.3% |
| Tested, not significant (= 0) | 60.3% | 46.3% |
| Not tested (= 0) | 24.9% | 31.0% |
| Components to 80 / 90 / 95% | 11 / 17 / 22 | 5 / 9 / 13 |
| Share in first 20 components | 93.5% | 100% (rank 19) |

Sources: `results/svd/{si,colon}_svd_matrix_composition.csv`, `..._explained_share.csv`,
`..._vt_loadings.csv`, `..._pathway_embeddings.csv`, `pathway_svd.py`. Figure 2 labels the SVD 1–2 panel as SVD, not PCA, and the UMAP panel as UMAP.

## Comment 4: cohort accounting

**SI:** 27 donors (18 CD: 7 biopsy, 11 resection after resolving 197414; 9 normal: 6 biopsy, 3 resection).

**Colon + ascending colon:** 9 donors.
- 7 CD: 5 biopsy, 2 resection. Ascending colon is only donor 178961 (CD biopsy).
- 2 normal: 110763 and 113916, both resections.

**Donors in both tissues:** 105446, 110763, 117351, 161862, 178961.

**Analysis flow, SI** (cells / cell types):
- 284,542 / 68
- One procedure per donor: 276,682 / 68
- Groups with ≥ 10 cells: 275,286 / 65
- Modelled in DE: 238,999 / 31
- With ≥ 1 significant pathway: 31

**Analysis flow, colon:**
- 62,475 / 61
- Groups with ≥ 10 cells: 61,845 / 58
- Modelled in DE: 35,915 / 19
- With ≥ 1 significant pathway: 19

**Old counts, from the v1 code and outputs:**
- **68 / 61** are the cell types tested in v1 GSEA: 68 × 1,516 = 103,088 tests for SI and 61 × 1,516 = 92,476 for colon.
- **65 / 60** are the cell types with ≥ 1 significant v1 enrichment, which became the v1 SVD columns.
- **Figure 3C = 19:**
  - KEGG_Proteasome is in the top 20 of 16 of 18 patients.
  - Patients 100397, 105387 and 105569 each have two v1 row-index IDs (114 and 156) mapped to that one name.
  - `value_counts` counted rows, giving 16 + 3 = 19.
- **v1 colon** used `organ == 'colon'` only. The revision adds ascending colon (donor 178961).

Sources: `results/cohort/donors.csv`, `cohort_summary.csv`, `analysis_flow.csv`,
`status_codes.csv`, `old_counts_explained.csv`, `cohort_table.py`. Figure 1 panels A, B, F, G, H.

## Figures

| Figure | File | Contents |
|---|---|---|
| 1 | `figures/revision/Figure1_Cohort_QC_GSEA.png` | cohort, source QC (no new filter), DE kept/dropped, significant enrichments per cell type |
| 2 | `figures/revision/Figure2_SVD.png` | matrix composition, explained share, Vt loadings, SVD 1–2, UMAP (SI and colon) |
| 3 | `figures/revision/Figure3_HeldOut_Evaluation.png` | held-out metrics (3 seeds) vs baselines, donor scores, top-20 frequency (each donor once), activity vs score |
| 4 | `figures/revision/Figure4_HeldOut_Score_Matrix.png` | held-out donor × pathway scores on real range, top-20 marked separately |

Scripts: `revision_figures.py --seed 42`, `pathway_svd.py`, `patient_pathway_scores.py`.

## Commits

| Commit | Contents |
|---|---|
| 956b42e | #2 DE |
| d9fdda8 | #6 GSEA |
| 32620dd | DE summaries and sensitivity |
| cbb205c | #3 and #7 |
| a2ec200 | #9 |
| 32c033f | #4 |
| d670826 | Figures 1, 3, 4 |
