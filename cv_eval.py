"""
Donor-grouped cross-validation of the small-intestine pathway model (reviewer issue #3).

The pathway features come from a CD-vs-normal comparison, so held-out donors must
not enter DE, GSEA, pathway selection, SVD, scaling or training. Every one of those
steps is refit inside each training fold here:

  1. Pseudobulk DE (PyDESeq2, ~ procedure + disease) on training donors only.
  2. GSEA (gseapy prerank, 1000 permutations, seed 42) on those rankings.
  3. Pathway selection: |NES| > 1.5 and FDR < 0.25 (as SI_GSEA.py / SI_Patient_Path_Emb.py).
  4. SVD of the pathway x cell-type signed-NES matrix (20 components).
  5. Features for training and held-out donors. A held-out donor contributes only its
     own annotation2v2 cell-type proportions (no labels).
  6. StandardScaler + random forest fitted on training rows only.
  7. Held-out donors are scored; a donor's score is the mean probability over its rows.

Per-donor pseudobulk sums and cell-type proportions use no labels, so they are
computed once for all donors.

Models (same folds):
  A  patient x pathway rows, random forest, donor score = mean row probability (main)
  B  one row per donor, features = donor_pathway_activity for each selected pathway (check)
  baseline_majority     training-fold CD prevalence for every held-out donor
  baseline_proportions  logistic regression on annotation2v2 cell-type proportions
  baseline_procedure    logistic regression on biopsy/resection only

Model A features, per (donor d, pathway p), with NES_c(p) the signed NES of p in cell
type c, over the cell types C(p) where p is significant in the training fold:
  emb_1..emb_20           U_p * S, SVD of the pathway x cell type signed-NES matrix
                          (0 where not significant)          [same for every donor]
  embedding_norm          ||emb_p||   (was misnamed "cosine_similarity")  [same for every donor]
  mean_nes                mean_{c in C(p)} NES_c(p)  (signed)         [same for every donor]
  mean_fdr                mean_{c in C(p)} FDR_c(p)                   [same for every donor]
  donor_pathway_activity  sum_{c in C(p)} NES_c(p) * prop_d(c)  (signed; was |NES|, and
                          proportions came from 'annotation' instead of annotation2v2)
Removed: population_signature (exact copy of mean_nes), relative_activity (|mean_nes|).

Usage:
  python3 cv_eval.py prepare                 # build inputs + check refactored DE == main DE
  python3 cv_eval.py run --seed 42 --folds 0 # one test fold
  python3 cv_eval.py run --seed 42           # all 9 folds (resumes from checkpoints)
  python3 cv_eval.py aggregate --seeds 42 43 44
"""

import argparse
import hashlib
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import gsea_utils
import pseudobulk_de as pbde

REPO = Path(__file__).resolve().parent
DATA_PATH = Path.home() / "Documents" / "aicrohns-data" / "Cleaned_raw_annotated_object_LK.v2.h5ad"
CFG = pbde.TISSUE_CONFIG["si"]
CT_COL = "annotation2v2"
DONOR_COL = "donor_id"
CKPT = REPO / "checkpoints" / "cv" / "si"
OUT = REPO / "results" / "eval" / "si"
EXPECTED_RESOLUTION = {"197414": "biopsy"}   # donor with both procedures: biopsy cells only

N_FOLDS = 9
N_COMPONENTS = 20                 # SI_Patient_Path_Emb.py
FDR_SELECT = 0.25                 # SI_GSEA.py / SI_Patient_Path_Emb.py
NES_SELECT = gsea_utils.NES_THRESHOLD
RF_PARAMS = dict(n_estimators=500, max_depth=None, min_samples_split=5, min_samples_leaf=2,
                 max_features="sqrt", random_state=42, n_jobs=-1, class_weight="balanced")
CUTOFF = 0.5
N_BOOT = 2000
BOOT_SEED = 0
TOP_K = 20
DE_N_CPUS = 4
GSEA_THREADS = 4                  # same as SI_GSEA.py

EMB_COLS = [f"emb_{i}" for i in range(1, N_COMPONENTS + 1)]
FEATURES_A = EMB_COLS + ["embedding_norm", "mean_nes", "mean_fdr", "donor_pathway_activity"]
MODELS = ["A_rows_rf", "B_donor_rf", "baseline_majority", "baseline_proportions",
          "baseline_procedure"]

log = logging.getLogger("cv_eval")


def _inside_repo(path):
    path = Path(path).resolve()
    if not path.is_relative_to(REPO):
        raise RuntimeError(f"Refusing to write outside the repo: {path}")
    return path


def _dump(obj, path):
    path = _inside_repo(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    tmp.replace(path)


def _csv(df, path):
    path = _inside_repo(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log.info("Wrote %s (%d rows)", path.relative_to(REPO), len(df))


# ----------------------------------------------------------------------------
# Inputs (label-free, computed once for all donors)
# ----------------------------------------------------------------------------
def prepare_inputs():
    path = CKPT / "inputs.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    import anndata as ad
    log.info("Reading %s (backed, read-only)", DATA_PATH)
    full = ad.read_h5ad(DATA_PATH, backed="r")
    obs = full.obs
    mask = obs["tissue"].isin(CFG["tissues"]) & obs[pbde.DISEASE_COL].isin(
        [pbde.CD_LABEL, pbde.NORMAL_LABEL])
    adata = full[mask.values].to_memory()
    log.info("Small intestine, CD + normal: %d cells", adata.n_obs)

    keep, recs = pbde.resolve_multi_procedure_donors(adata.obs, donor_col=DONOR_COL)
    got = {str(r["donor_id"]): r["kept_procedure"] for r in recs}
    if got != EXPECTED_RESOLUTION:
        raise RuntimeError(f"Procedure resolution {got} != expected {EXPECTED_RESOLUTION}")
    counts = pbde.get_raw_counts(adata)[keep]
    obs = adata.obs.loc[keep].copy()
    gene_names = np.asarray(adata.var_names).astype(str)
    old_annotation = set(adata.obs["annotation"].astype(str))
    del adata, full

    obs[DONOR_COL] = obs[DONOR_COL].astype(str)
    cell_types = sorted(obs[CT_COL].astype(str).unique())
    pseudobulk = {}
    for ct in cell_types:
        pseudobulk[ct] = pbde.celltype_pseudobulk(counts, obs, ct, covariates=CFG["covariates"],
                                                  donor_col=DONOR_COL, celltype_col=CT_COL)
    donors = (obs.groupby(DONOR_COL, observed=True)
              .agg(disease=(pbde.DISEASE_COL, "first"), procedure=(pbde.PROCEDURE_COL, "first"),
                   n_procedures=(pbde.PROCEDURE_COL, "nunique"), n_cells=(CT_COL, "size")))
    assert (donors["n_procedures"] == 1).all()
    donors = donors.drop(columns="n_procedures").reset_index()
    donors["y"] = (donors["disease"].astype(str) == pbde.CD_LABEL).astype(int)
    donors["is_resection"] = (donors["procedure"].astype(str) == "resection").astype(int)
    props = pd.crosstab(obs[DONOR_COL], obs[CT_COL].astype(str), normalize="index")
    props = props.reindex(index=donors[DONOR_COL], columns=cell_types).fillna(0.0)
    assert np.allclose(props.sum(1), 1.0)

    labels = pd.DataFrame({"label": sorted(set(cell_types) | old_annotation)})
    labels["in_annotation2v2"] = labels["label"].isin(cell_types)
    labels["in_old_annotation"] = labels["label"].isin(old_annotation)
    inputs = dict(pseudobulk=pseudobulk, donors=donors, props=props, gene_names=gene_names,
                  cell_types=cell_types, procedure_resolution=recs, label_table=labels)
    _dump(inputs, path)
    return inputs


def subset_pb(pb, donors):
    if pb is None:
        return None
    summed, meta, n_cells = pb
    m = meta.index.isin(list(donors))
    if not m.any():
        return None
    return summed[m], meta.loc[m], n_cells[m]


def fit_de(inputs, train_donors):
    summary, rankings = [], {}
    for ct in inputs["cell_types"]:
        pb = subset_pb(inputs["pseudobulk"][ct], train_donors)
        res, rec = pbde.fit_celltype_pseudobulk(
            pb, ct, min_donors=CFG["min_donors"], covariates=CFG["covariates"],
            gene_names=inputs["gene_names"], n_cpus=DE_N_CPUS)
        summary.append(rec)
        if res is not None:
            rankings[ct] = res["stat"].dropna().sort_values(ascending=False)
    return pd.DataFrame(summary), rankings


def check_refactor(inputs):
    """Refactored DE on all donors must reproduce the main DE checkpoint."""
    with open(REPO / "checkpoints" / pbde.DE_CHECKPOINT_NAME, "rb") as f:
        main = pickle.load(f)
    summary, rankings = fit_de(inputs, inputs["donors"][DONOR_COL])
    rows = []
    for _, r in summary.iterrows():
        ct = r["cell_type"]
        m = main["summary"].set_index("cell_type").loc[ct]
        row = {"cell_type": ct, "status_main": m["status"], "status_refactor": r["status"],
               "reason_match": m["reason"] == r["reason"]}
        if ct in rankings and ct in main["rankings"]:
            a, b = main["rankings"][ct], rankings[ct]
            row["same_genes"] = set(a.index) == set(b.index)
            row["max_abs_diff_wald"] = float((a - b.reindex(a.index)).abs().max())
        rows.append(row)
    df = pd.DataFrame(rows)
    _csv(df, OUT / "check_refactored_de_vs_main.csv")
    ok = ((df["status_main"] == df["status_refactor"]).all() and df["reason_match"].all()
          and df["same_genes"].dropna().all() and (df["max_abs_diff_wald"].dropna() < 1e-8).all())
    log.info("Refactored DE == main DE: %s (%d cell types, %d kept, max |diff Wald| = %.2e)",
             ok, len(df), int((df["status_refactor"] == "kept").sum()),
             df["max_abs_diff_wald"].max())
    return ok


# ----------------------------------------------------------------------------
# Folds
# ----------------------------------------------------------------------------
def make_folds(donors, seed):
    from sklearn.model_selection import StratifiedKFold
    d = donors.sort_values(DONOR_COL).reset_index(drop=True)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    fold = np.empty(len(d), dtype=int)
    for k, (_, te) in enumerate(skf.split(d[DONOR_COL], d["y"])):
        fold[te] = k
    return d.assign(fold=fold, seed=seed)[[DONOR_COL, "seed", "fold", "disease", "procedure",
                                            "y", "n_cells"]]


def fold_de_gsea(inputs, train_donors, gene_sets):
    """DE + GSEA on training donors, cached by the training-donor set."""
    train_donors = sorted(map(str, train_donors))
    key = hashlib.sha1(";".join(train_donors).encode()).hexdigest()[:12]
    cdir = CKPT / "de_gsea" / key
    de_path, gsea_path = cdir / "de.pkl", cdir / "gsea.pkl"
    if de_path.exists():
        with open(de_path, "rb") as f:
            de = pickle.load(f)
    else:
        t = time.time()
        summary, rankings = fit_de(inputs, train_donors)
        de = dict(train_donors=train_donors, summary=summary, rankings=rankings,
                  seconds=time.time() - t)
        _dump(de, de_path)
    assert de["train_donors"] == train_donors, "DE cache does not match training donors"
    if gsea_path.exists():
        with open(gsea_path, "rb") as f:
            gs = pickle.load(f)
    else:
        t = time.time()
        gsea_df, _, size_df, _ = gsea_utils.run_gsea(de["rankings"], gene_sets,
                                                     threads=GSEA_THREADS)
        gs = dict(train_donors=train_donors, gsea=gsea_df, size_filter=size_df,
                  input_cell_types=sorted(de["rankings"]), seconds=time.time() - t,
                  settings=dict(permutations=gsea_utils.GSEA_PERMUTATIONS,
                                seed=gsea_utils.GSEA_SEED, min_size=gsea_utils.GSEA_MIN_SIZE,
                                max_size=gsea_utils.GSEA_MAX_SIZE))
        _dump(gs, gsea_path)
    assert gs["train_donors"] == train_donors, "GSEA cache does not match training donors"
    return key, de, gs


def pathway_features(gsea_df):
    """Selection + SVD from one fold's GSEA. Returns dict of pathway-level pieces."""
    sig = gsea_utils.significant(gsea_df, FDR_SELECT, NES_SELECT)
    pathways = sorted(sig["pathway"].unique())
    cts = sorted(sig["cell_type"].unique())
    M = (sig.pivot(index="pathway", columns="cell_type", values="nes")
         .reindex(index=pathways, columns=cts).fillna(0.0))
    U, S, _ = np.linalg.svd(M.values, full_matrices=False)
    k = min(N_COMPONENTS, len(S))
    emb = np.zeros((len(pathways), N_COMPONENTS))
    emb[:, :k] = U[:, :k] * S[:k]
    g = sig.groupby("pathway")
    pw = pd.DataFrame(emb, index=pathways, columns=EMB_COLS)
    pw["embedding_norm"] = np.linalg.norm(emb, axis=1)
    pw["mean_nes"] = g["nes"].mean().reindex(pathways)
    pw["mean_fdr"] = g["fdr"].mean().reindex(pathways)
    return dict(sig=sig, pathways=pathways, cell_types=cts, M=M, pw=pw)


def donor_activity(props, donors, pf):
    """donors x pathways: sum_c NES_c(p) * prop_d(c) (signed)."""
    missing = [c for c in pf["cell_types"] if c not in props.columns]
    if missing:
        raise RuntimeError(f"NES cell types missing from proportions: {missing}")
    P = props.loc[list(donors), pf["cell_types"]].values
    return pd.DataFrame(P @ pf["M"].values.T, index=list(donors), columns=pf["pathways"])


def rows_A(act, pf):
    n_d, n_p = act.shape
    donor = np.repeat(act.index.values, n_p)
    pathway = np.tile(act.columns.values, n_d)
    X = pd.DataFrame(np.tile(pf["pw"].loc[act.columns, FEATURES_A[:-1]].values, (n_d, 1)),
                     columns=FEATURES_A[:-1])
    X["donor_pathway_activity"] = act.values.ravel()
    return X[FEATURES_A], donor, pathway


def run_one_fold(inputs, folds, k, gene_sets):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    donors = inputs["donors"].set_index(DONOR_COL)
    test = sorted(folds.loc[folds["fold"] == k, DONOR_COL])
    train = sorted(folds.loc[folds["fold"] != k, DONOR_COL])
    test_set, train_set = set(test), set(train)
    t0 = time.time()
    key, de, gs = fold_de_gsea(inputs, train, gene_sets)
    pf = pathway_features(gs["gsea"])
    props = inputs["props"]

    act_tr, act_te = donor_activity(props, train, pf), donor_activity(props, test, pf)
    Xtr, d_tr, p_tr = rows_A(act_tr, pf)
    Xte, d_te, p_te = rows_A(act_te, pf)
    ytr = donors.loc[d_tr, "y"].values

    # Model A: rows
    scaler = StandardScaler().fit(Xtr.values)
    rf = RandomForestClassifier(**RF_PARAMS).fit(scaler.transform(Xtr.values), ytr)
    row_score = rf.predict_proba(scaler.transform(Xte.values))[:, 1]
    rows = pd.DataFrame({DONOR_COL: d_te, "pathway": p_te, "score": row_score,
                         "donor_pathway_activity": Xte["donor_pathway_activity"].values})
    score_A = rows.groupby(DONOR_COL)["score"].mean()

    # Model B: one row per donor
    sB = StandardScaler().fit(act_tr.values)
    rfB = RandomForestClassifier(**RF_PARAMS).fit(sB.transform(act_tr.values),
                                                  donors.loc[train, "y"].values)
    score_B = pd.Series(rfB.predict_proba(sB.transform(act_te.values))[:, 1], index=test)

    # Baselines
    y_train = donors.loc[train, "y"].values
    score_major = pd.Series(y_train.mean(), index=test)
    sP = StandardScaler().fit(props.loc[train].values)
    lrP = LogisticRegression(class_weight="balanced", max_iter=10000).fit(
        sP.transform(props.loc[train].values), y_train)
    score_prop = pd.Series(lrP.predict_proba(sP.transform(props.loc[test].values))[:, 1],
                           index=test)
    lrR = LogisticRegression(class_weight="balanced", max_iter=10000).fit(
        donors.loc[train, ["is_resection"]].values, y_train)
    score_proc = pd.Series(lrR.predict_proba(donors.loc[test, ["is_resection"]].values)[:, 1],
                           index=test)

    # Population-only ranking (training-fold GSEA; same for every donor)
    pop, _, _ = gsea_utils.top_pathways(gs["gsea"], pf["sig"], n=len(pf["pathways"]))
    pop = pop.rename(columns={"rank": "population_rank"})

    # Leak and row checks
    de_donors = set()
    for s in de["summary"]["donors_used"].dropna():
        de_donors |= set(filter(None, str(s).split(";")))
    kept_cts = set(de["summary"].loc[de["summary"]["status"] == "kept", "cell_type"])
    checks = {
        "de_donors_disjoint_from_test": not (de_donors & test_set),
        "de_donors_subset_of_train": de_donors <= train_set,
        "de_cache_train_donors_match": de["train_donors"] == train,
        "gsea_inputs_are_fold_de_rankings": set(gs["input_cell_types"]) == kept_cts
                                            and set(gs["gsea"]["cell_type"]) <= kept_cts,
        "gsea_cache_train_donors_match": gs["train_donors"] == train,
        "selection_from_fold_gsea": pf["pathways"] == sorted(gsea_utils.significant(
            gs["gsea"], FDR_SELECT, NES_SELECT)["pathway"].unique()),
        "svd_cell_types_from_fold_de": set(pf["cell_types"]) <= kept_cts,
        "svd_matrix_shape_ok": pf["M"].shape == (len(pf["pathways"]), len(pf["cell_types"])),
        "nes_labels_all_in_proportions": set(pf["cell_types"]) <= set(props.columns),
        "scaler_fit_on_train_rows_only": scaler.n_samples_seen_ == len(Xtr)
                                         and np.allclose(scaler.mean_, Xtr.values.mean(0)),
        "train_rows_no_test_donor": not (set(d_tr) & test_set) and set(d_tr) == train_set,
        "rf_fit_on_train_rows": rf.n_features_in_ == len(FEATURES_A)
                                and len(ytr) == len(Xtr),
        "model_B_scaler_train_only": sB.n_samples_seen_ == len(train),
        "baselines_fit_train_only": sP.n_samples_seen_ == len(train),
        "train_rows_complete": len(Xtr) == len(train) * len(pf["pathways"]),
        "test_rows_complete": len(Xte) == len(test) * len(pf["pathways"]),
        "test_donors_all_scored": set(score_A.index) == test_set
                                  and (rows.groupby(DONOR_COL).size() == len(pf["pathways"])).all(),
        "no_nan_features": bool(np.isfinite(Xtr.values).all() and np.isfinite(Xte.values).all()),
        "no_nan_scores": bool(np.isfinite(row_score).all()),
    }
    const_cols = [c for c in FEATURES_A if np.ptp(Xtr[c].values) == 0]
    info = {
        "fold": k, "train_key": key, "n_train_donors": len(train), "n_test_donors": len(test),
        "test_donors": ";".join(test),
        "test_CD": int(donors.loc[test, "y"].sum()),
        "test_normal": int(len(test) - donors.loc[test, "y"].sum()),
        "n_celltypes_kept_de": len(kept_cts),
        "n_celltypes_with_selected_pathways": len(pf["cell_types"]),
        "n_pathways_selected": len(pf["pathways"]),
        "n_train_rows": len(Xtr), "n_test_rows": len(Xte),
        "constant_feature_cols_in_train": ";".join(const_cols),
        "de_seconds": round(de["seconds"], 1), "gsea_seconds": round(gs["seconds"], 1),
        "fold_seconds": round(time.time() - t0, 1),
        "celltypes_kept_de": ";".join(sorted(kept_cts)),
    }
    preds = pd.DataFrame({DONOR_COL: test, "fold": k,
                          "y": donors.loc[test, "y"].values,
                          "A_rows_rf": score_A.reindex(test).values,
                          "B_donor_rf": score_B.reindex(test).values,
                          "baseline_majority": score_major.values,
                          "baseline_proportions": score_prop.values,
                          "baseline_procedure": score_proc.values})
    rows["fold"] = k
    pop["fold"] = k
    return dict(info=info, checks=checks, preds=preds, rows=rows, population=pop)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def _metrics(y, s):
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                                 brier_score_loss, confusion_matrix, roc_auc_score)
    pred = (s >= CUTOFF).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"pr_auc": average_precision_score(y, s), "auroc": roc_auc_score(y, s),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "brier": brier_score_loss(y, s), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def metrics_table(preds):
    y = preds["y"].values
    rng = np.random.default_rng(BOOT_SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
             for _ in range(N_BOOT)]
    out = []
    for m in MODELS:
        s = preds[m].values
        point = _metrics(y, s)
        bs = pd.DataFrame([_metrics(y[i], s[i]) for i in boots])
        row = {"model": m, "n_donors": len(y), "n_CD": int(y.sum()), "n_normal": int((1 - y).sum()),
               "cutoff": CUTOFF}
        for k in ["pr_auc", "auroc", "balanced_accuracy", "brier"]:
            row[k] = point[k]
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = np.percentile(bs[k], [2.5, 97.5])
        row.update({k: int(point[k]) for k in ["tn", "fp", "fn", "tp"]})
        out.append(row)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------
def cmd_prepare(_args):
    inputs = prepare_inputs()
    d = inputs["donors"]
    log.info("Donors: %d (CD %d, normal %d); procedure resolution: %s", len(d), d["y"].sum(),
             (1 - d["y"]).sum(), inputs["procedure_resolution"])
    lab = inputs["label_table"]
    _csv(lab, OUT / "label_check_annotation_vs_annotation2v2.csv")
    log.info("annotation2v2: %d labels; old 'annotation': %d; shared: %d",
             lab["in_annotation2v2"].sum(), lab["in_old_annotation"].sum(),
             (lab["in_annotation2v2"] & lab["in_old_annotation"]).sum())
    if not check_refactor(inputs):
        log.error("Refactored DE does not reproduce the main DE; stopping.")
        return 1
    return 0


def cmd_run(args):
    inputs = prepare_inputs()
    gene_sets, _ = gsea_utils.load_gene_sets()
    folds = make_folds(inputs["donors"], args.seed)
    sdir, odir = CKPT / f"seed{args.seed}", OUT / f"seed{args.seed}"
    _csv(folds, odir / "folds.csv")
    todo = args.folds if args.folds is not None else list(range(N_FOLDS))
    results = {}
    for k in range(N_FOLDS):
        path = sdir / f"fold{k}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                results[k] = pickle.load(f)
            continue
        if k not in todo:
            continue
        log.info("=== seed %d fold %d/%d ===", args.seed, k + 1, N_FOLDS)
        r = run_one_fold(inputs, folds, k, gene_sets)
        failed = [c for c, ok in r["checks"].items() if not ok]
        _dump(r, path)
        log.info("fold %d: %s", k, r["info"])
        if failed:
            log.error("fold %d FAILED checks: %s", k, failed)
            return 1
        results[k] = r
    write_seed_outputs(args.seed, folds, results)
    bad = [k for k, r in results.items() if not all(r["checks"].values())]
    return 1 if bad else 0


def write_seed_outputs(seed, folds, results):
    odir = OUT / f"seed{seed}"
    ks = sorted(results)
    checks = pd.DataFrame([{"fold": k, **results[k]["checks"]} for k in ks])
    _csv(checks, odir / "fold_leak_and_row_checks.csv")
    _csv(pd.DataFrame([results[k]["info"] for k in ks]), odir / "fold_summary.csv")
    meta = folds.set_index(DONOR_COL)[["disease", "procedure"]]
    preds = pd.concat([results[k]["preds"] for k in ks], ignore_index=True)
    preds = preds.join(meta, on=DONOR_COL)
    _csv(preds, odir / "heldout_donor_predictions.csv")

    rows = pd.concat([results[k]["rows"] for k in ks], ignore_index=True).join(meta, on=DONOR_COL)
    rows["rank_within_donor"] = rows.groupby(DONOR_COL)["score"].rank(ascending=False,
                                                                       method="first").astype(int)
    rows = rows.sort_values([DONOR_COL, "rank_within_donor"])
    rows.insert(0, "seed", seed)
    _csv(rows, odir / "heldout_donor_pathway_scores.csv")
    _csv(rows.pivot(index=DONOR_COL, columns="pathway", values="score").reset_index(),
         odir / "heldout_donor_pathway_score_matrix.csv")
    top = rows[rows["rank_within_donor"] <= TOP_K].copy()
    _csv(top, odir / f"heldout_top{TOP_K}_flag.csv")

    pop = pd.concat([results[k]["population"] for k in ks], ignore_index=True)
    _csv(pop, odir / "population_only_pathway_ranking_by_fold.csv")
    comp = []
    for d, g in top.groupby(DONOR_COL):
        k = int(g["fold"].iloc[0])
        ptop = set(pop[(pop["fold"] == k) & (pop["population_rank"] <= TOP_K)]["pathway"])
        mine = set(g["pathway"])
        comp.append({DONOR_COL: d, "fold": k, "n_overlap_top20": len(mine & ptop),
                     "jaccard_top20": len(mine & ptop) / len(mine | ptop)})
    _csv(pd.DataFrame(comp).join(meta, on=DONOR_COL), odir / "top20_vs_population_overlap.csv")

    if len(ks) == N_FOLDS:
        assert sorted(preds[DONOR_COL]) == sorted(folds[DONOR_COL]), "each donor held out once"
        m = metrics_table(preds)
        m.insert(0, "seed", seed)
        _csv(m, odir / "heldout_donor_metrics.csv")


def cmd_aggregate(args):
    tabs = [pd.read_csv(OUT / f"seed{s}" / "heldout_donor_metrics.csv") for s in args.seeds]
    allm = pd.concat(tabs, ignore_index=True)
    _csv(allm, OUT / "heldout_donor_metrics_all_seeds.csv")
    cols = ["pr_auc", "auroc", "balanced_accuracy", "brier"]
    summ = allm.groupby("model")[cols].agg(["mean", "min", "max"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    _csv(summ.reset_index(), OUT / "heldout_donor_metrics_across_seeds.csv")
    # Full-data population ranking (descriptive only; uses all donors)
    sig = pd.read_csv(REPO / "results" / "gsea" / "SI_gsea_significant_fdr025.csv")
    pop, _, _ = gsea_utils.top_pathways(sig, sig, n=sig["pathway"].nunique())
    _csv(pop, OUT / "population_only_pathway_ranking_full_data_descriptive.csv")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--folds", type=int, nargs="*")
    a = sub.add_parser("aggregate")
    a.add_argument("--seeds", type=int, nargs="+", required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        stream=sys.stdout)
    for name in ("pseudobulk_de", "gsea_utils"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return {"prepare": cmd_prepare, "run": cmd_run, "aggregate": cmd_aggregate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
