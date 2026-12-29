"""
Pathway -> drug mapping table for the revision (descriptive only; no model is touched).

Database: ChEMBL REST API (https://www.ebi.ac.uk/chembl/api/data). The version and
release date are read from the API's own status endpoint at fetch time and written
into every row, so the table states exactly which release it came from.

Gene sets: the SAME Enrichr libraries used for the GSEA (gsea_utils.LIBRARIES), so a
pathway's membership here is identical to the membership that produced the NES values.

Rule used to call a drug a "drug for pathway P" (applied literally, no curation):
  A drug D maps to pathway P if and only if
    (a) D has a row in the ChEMBL `mechanism` table with molecular_mechanism = 1 and
        direct_interaction = 1 (ChEMBL's own flags for a defined molecular mechanism on
        the drug's direct target), AND
    (b) that row's target maps, via the ChEMBL `target` endpoint, to at least one HUMAN
        component with a GENE_SYMBOL synonym, AND
    (c) at least one of those gene symbols is a member of P's gene set.
  Nothing else is used: no text matching on pathway or drug names, no literature,
  no inference about what a pathway "does". Pathways with no drug under this rule are
  kept as a row with empty drug fields and reason = "no ChEMBL mechanism target in gene set".

"already used in IBD" is taken only from ChEMBL's own `drug_indication` table
(mesh_heading in: Crohn Disease / Colitis, Ulcerative / Inflammatory Bowel Diseases).
It means "ChEMBL records a studied or approved indication", not a treatment
recommendation, and max_phase_for_ind is reported alongside.

Usage:
  python3 drug_map.py fetch     # cache ChEMBL tables under checkpoints/drug_map/
  python3 drug_map.py build     # write results/drug_map/pathway_drug_table.csv
"""
import json
import logging
import ssl
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

import gsea_utils

REPO = Path(__file__).resolve().parent
CKPT = REPO / "checkpoints" / "drug_map"
OUT = REPO / "results" / "drug_map"
API = "https://www.ebi.ac.uk/chembl/api/data"
UA = "aicrohns-revision/1.0"            # generic; no personal data is sent
SLEEP = 0.2
IBD_MESH = ["Crohn Disease", "Colitis, Ulcerative", "Inflammatory Bowel Diseases"]
EXTRA_PATHWAYS = ["KEGG_Proteasome",
                  "Reactome_Metabolism Of Polyamines R-HSA-351202",
                  "Hallmark_TNF-alpha Signaling via NF-kB"]
TISSUES = {"SI": "small intestine", "Colon": "colon + ascending colon"}
log = logging.getLogger("drug_map")


def _get(path, **params):
    url = f"{API}/{path}?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        ctx = ssl.create_default_context(cafile=__import__("certifi").where())
    except Exception:
        ctx = None
    with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
        return json.loads(r.read().decode())


def _pages(path, key, **params):
    out, offset = [], 0
    while True:
        d = _get(path, limit=1000, offset=offset, **params)
        out += d[key]
        total = d["page_meta"]["total_count"]
        log.info("%s: %d/%s", path, len(out), total)
        if len(out) >= total or not d[key]:
            return out
        offset += 1000
        time.sleep(SLEEP)


def _chunks(xs, n):
    xs = sorted(xs)
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def fetch():
    CKPT.mkdir(parents=True, exist_ok=True)
    status = _get("status.json")
    (CKPT / "status.json").write_text(json.dumps(status, indent=1))
    log.info("ChEMBL %s released %s", status["chembl_db_version"], status["chembl_release_date"])

    mech = _pages("mechanism.json", "mechanisms")
    (CKPT / "mechanism.json").write_text(json.dumps(mech))

    tids = {m["target_chembl_id"] for m in mech if m.get("target_chembl_id")}
    targets = []
    for c in _chunks(tids, 50):
        targets += _get("target.json", target_chembl_id__in=",".join(c), limit=1000)["targets"]
        log.info("targets %d/%d", len(targets), len(tids))
        time.sleep(SLEEP)
    (CKPT / "target.json").write_text(json.dumps(targets))

    mids = {m["molecule_chembl_id"] for m in mech if m.get("molecule_chembl_id")}
    mols = []
    for c in _chunks(mids, 50):
        mols += _get("molecule.json", molecule_chembl_id__in=",".join(c), limit=1000,
                     only="molecule_chembl_id,pref_name,max_phase")["molecules"]
        log.info("molecules %d/%d", len(mols), len(mids))
        time.sleep(SLEEP)
    (CKPT / "molecule.json").write_text(json.dumps(mols))

    ind = []
    for term in IBD_MESH:
        ind += _pages("drug_indication.json", "drug_indications", mesh_heading=term)
    (CKPT / "drug_indication.json").write_text(json.dumps(ind))
    log.info("Cached: %d mechanisms, %d targets, %d molecules, %d IBD indications",
             len(mech), len(targets), len(mols), len(ind))


def _load(name):
    p = CKPT / name
    if not p.exists():
        raise SystemExit(f"Missing {p}; run: python3 drug_map.py fetch")
    return json.loads(p.read_text())


def drug_target_genes():
    """ChEMBL molecule -> (gene symbols, mechanism rows), under rule (a) and (b)."""
    mech = [m for m in _load("mechanism.json")
            if m.get("molecular_mechanism") == 1 and m.get("direct_interaction") == 1]
    genes = {}
    for t in _load("target.json"):
        if t.get("organism") != "Homo sapiens":
            continue
        g = {s["component_synonym"] for c in t.get("target_components", [])
             for s in c.get("target_component_synonyms", []) if s["syn_type"] == "GENE_SYMBOL"}
        if g:
            genes[t["target_chembl_id"]] = sorted(g)
    rows = []
    for m in mech:
        for g in genes.get(m.get("target_chembl_id"), []):
            rows.append({"molecule_chembl_id": m["molecule_chembl_id"], "gene": g,
                         "action_type": m.get("action_type") or "UNKNOWN",
                         "mechanism_of_action": m.get("mechanism_of_action"),
                         "target_chembl_id": m["target_chembl_id"]})
    return pd.DataFrame(rows).drop_duplicates(), len(mech)


def significance_table():
    """pathway x tissue -> cell types and direction, from the final GSEA results."""
    out = {}
    for tag, label in TISSUES.items():
        d = pd.read_csv(REPO / "results" / "gsea" / f"{tag}_gsea_significant_fdr025.csv")
        d = d[(d["fdr"] < 0.25) & (d["nes"].abs() > 1.5)]
        for p, g in d.groupby("pathway_name"):
            up = sorted(g.loc[g["nes"] > 0, "cell_type"])
            dn = sorted(g.loc[g["nes"] < 0, "cell_type"])
            out[(p, tag)] = {
                "tissue": label, "n_celltypes_significant": g["cell_type"].nunique(),
                "n_up_in_CD": len(up), "n_down_in_CD": len(dn),
                "direction_in_my_data": ("up in Crohn's" if up and not dn else
                                         "down in Crohn's" if dn and not up else
                                         f"mixed ({len(up)} up, {len(dn)} down)"),
                "cell_types_up_in_CD": "; ".join(up), "cell_types_down_in_CD": "; ".join(dn)}
    return out


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    status = _load("status.json")
    db = f"ChEMBL (REST API) {status['chembl_db_version']}"
    rel = status["chembl_release_date"]

    pathways = {}
    for tag in TISSUES:
        top = pd.read_csv(REPO / "results" / "gsea" / f"{tag}_top30_pathways_fdr025.csv")
        for p in top["pathway"]:
            pathways.setdefault(p, set()).add(tag)
        for p in EXTRA_PATHWAYS:
            pathways.setdefault(p, set()).add(tag)
    log.info("%d distinct pathways (SI top 30 + colon top 30 + %d named)",
             len(pathways), len(EXTRA_PATHWAYS))

    gene_sets, libs = gsea_utils.load_gene_sets()
    missing = [p for p in pathways if p not in gene_sets]
    if missing:
        raise SystemExit(f"Not in the GSEA gene-set libraries: {missing}")

    dt, n_mech = drug_target_genes()
    names = {m["molecule_chembl_id"]: (m.get("pref_name") or "")
             for m in _load("molecule.json")}
    phase = {m["molecule_chembl_id"]: m.get("max_phase") for m in _load("molecule.json")}
    ibd = {}
    for i in _load("drug_indication.json"):
        k = i["molecule_chembl_id"]
        ibd.setdefault(k, []).append(f"{i['mesh_heading']} (max phase {i.get('max_phase_for_ind')})")

    sig = significance_table()
    by_gene = dt.groupby("gene")
    known = set(dt["gene"])
    rows = []
    for p, tags in sorted(pathways.items()):
        members = set(gene_sets[p])
        hits = sorted(members & known)
        sub = pd.concat([by_gene.get_group(g) for g in hits]) if hits else dt.iloc[:0]
        for tag in sorted(tags):
            s = sig.get((p, tag))
            base = {"pathway": p, "gene_set_library": p.split("_", 1)[0],
                    "n_genes_in_gene_set": len(members), "tissue": TISSUES[tag],
                    "significant_in_this_tissue": s is not None,
                    **(s or {"tissue": TISSUES[tag], "n_celltypes_significant": 0,
                             "n_up_in_CD": 0, "n_down_in_CD": 0,
                             "direction_in_my_data": "not significant in this tissue",
                             "cell_types_up_in_CD": "", "cell_types_down_in_CD": ""}),
                    "database": db, "database_release_date": rel}
            if sub.empty:
                rows.append({**base, "drug_or_compound": "", "database_id": "",
                             "drug_target_gene_in_pathway": "", "all_target_genes_of_this_mechanism": "",
                             "mechanism_class": "", "mechanism_of_action": "", "drug_max_phase": "",
                             "used_in_IBD_chembl_indication": "", "no_match_reason":
                             "no ChEMBL mechanism target in gene set"})
                continue
            for (mid, act, moa), g in sub.groupby(["molecule_chembl_id", "action_type",
                                                   "mechanism_of_action"], dropna=False):
                mech_class = {"INHIBITOR": "inhibitor", "AGONIST": "agonist",
                              "ANTAGONIST": "antagonist"}.get(act, f"other ({act.lower()})")
                rows.append({
                    **base,
                    "drug_or_compound": names.get(mid) or "(no ChEMBL preferred name)",
                    "database_id": mid,
                    "drug_target_gene_in_pathway": "; ".join(sorted(set(g["gene"]))),
                    "all_target_genes_of_this_mechanism":
                        "; ".join(sorted(set(dt.loc[dt["molecule_chembl_id"] == mid, "gene"]))),
                    "mechanism_class": mech_class,
                    "mechanism_of_action": moa or "",
                    "drug_max_phase": phase.get(mid),
                    "used_in_IBD_chembl_indication": "; ".join(sorted(ibd.get(mid, []))),
                    "no_match_reason": ""})
    df = pd.DataFrame(rows).sort_values(["pathway", "tissue", "drug_or_compound"])
    cols = ["pathway", "gene_set_library", "n_genes_in_gene_set", "database", "database_release_date",
            "database_id", "drug_or_compound", "drug_target_gene_in_pathway",
            "all_target_genes_of_this_mechanism", "mechanism_class", "mechanism_of_action",
            "drug_max_phase", "used_in_IBD_chembl_indication", "tissue",
            "significant_in_this_tissue", "n_celltypes_significant", "direction_in_my_data",
            "n_up_in_CD", "n_down_in_CD", "cell_types_up_in_CD", "cell_types_down_in_CD",
            "no_match_reason"]
    df = df[cols]
    df.to_csv(OUT / "pathway_drug_table.csv", index=False)
    log.info("Wrote %s (%d rows)", OUT / "pathway_drug_table.csv", len(df))

    nomatch = sorted(df.loc[df["no_match_reason"] != "", "pathway"].unique())
    pd.DataFrame({"pathway": nomatch,
                  "reason": "no ChEMBL mechanism target in gene set"}).to_csv(
        OUT / "pathways_with_no_drug_match.csv", index=False)
    libs.to_csv(OUT / "gene_set_libraries_used.csv", index=False)
    pd.DataFrame([{"chembl_version": status["chembl_db_version"], "release_date": rel,
                   "mechanism_rows_used": n_mech,
                   "drug_gene_pairs": len(dt),
                   "distinct_drugs": dt["molecule_chembl_id"].nunique(),
                   "distinct_target_genes": dt["gene"].nunique(),
                   "pathways": len(pathways), "pathways_with_no_drug": len(nomatch),
                   "table_rows": len(df)}]).to_csv(OUT / "drug_map_provenance.csv", index=False)
    print(df.head(25).to_string(index=False))
    print(f"\nTOTAL ROWS: {len(df)}")
    print(f"pathways with no drug under the rule: {len(nomatch)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        fetch()
    elif cmd == "build":
        build()
    else:
        raise SystemExit("usage: python3 drug_map.py fetch|build")
