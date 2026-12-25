#!/usr/bin/env python3
"""
Survey NCBI for the viral species available to the expanded taxonomy.

For every family in FAMILIES the script
  1. lists the family's RefSeq complete genomes (one or a few per species),
  2. resolves each record to its species, genus, family and order,
  3. asks how many complete genomes NCBI holds for that species and keeps
     up to --candidates of them as candidate isolates.

Nothing is downloaded but metadata. The outputs are
  data/survey/species_survey.csv   one row per species
  data/survey/candidates.jsonl     one row per candidate genome record

Uses the NCBI Datasets v2 REST API, which needs no account and no e-mail.
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.ncbi.nlm.nih.gov/datasets/v2"

# Families holding human or veterinary pathogens. The second field records the
# genome organisation: segmented genomes are stored by NCBI as one record per
# segment and need grouping by isolate before they can be used.
FAMILIES = [
    # positive-sense single-stranded RNA
    ("Coronaviridae", False), ("Flaviviridae", False), ("Picornaviridae", False),
    ("Togaviridae", False), ("Matonaviridae", False), ("Caliciviridae", False),
    ("Astroviridae", False), ("Hepeviridae", False), ("Arteriviridae", False),
    # negative-sense single-stranded RNA, non-segmented
    ("Filoviridae", False), ("Paramyxoviridae", False), ("Pneumoviridae", False),
    ("Rhabdoviridae", False), ("Bornaviridae", False),
    # reverse-transcribing
    ("Retroviridae", False), ("Hepadnaviridae", False),
    # double-stranded DNA
    ("Orthoherpesviridae", False), ("Adenoviridae", False), ("Papillomaviridae", False),
    ("Polyomaviridae", False), ("Poxviridae", False), ("Asfarviridae", False),
    # single-stranded DNA
    ("Parvoviridae", False), ("Anelloviridae", False), ("Circoviridae", False),
    # segmented RNA
    ("Orthomyxoviridae", True), ("Arenaviridae", True), ("Hantaviridae", True),
    ("Nairoviridae", True), ("Peribunyaviridae", True), ("Phenuiviridae", True),
    ("Sedoreoviridae", True), ("Spinareoviridae", True),
]

# Species with too many records for a plain query (the server returns an
# error). Their candidates are assembled from narrower queries instead: named
# sub-groups of the species, and for SARS-CoV-2 a set of Pango lineages spread
# over the pandemic so that the isolates are not all from one wave.
LARGE_SPECIES = {
    3418604: [  # Betacoronavirus pandemicum: SARS-CoV, SARS-CoV-2 and related bat viruses
        ("694009", {}),
        *[("2697049", {"filter.pangolin_classification": lineage})
          for lineage in ("A", "B", "B.1", "B.1.1.7", "B.1.351", "P.1", "B.1.617.2", "AY.4",
                          "BA.1", "BA.2", "BA.5", "BQ.1", "XBB.1.5", "EG.5", "JN.1", "KP.3")],
    ],
}

RANKS = ("realm", "kingdom", "phylum", "class", "order", "family", "genus", "species")


def get(path, retries=4, pause=0.35, **params):
    """GET one API page as JSON. Returns None when the server keeps failing,
    which it does for taxa with millions of records."""
    url = API + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                time.sleep(pause)
                return json.load(resp)
        except urllib.error.HTTPError as err:
            if err.code == 429:
                time.sleep(5 * (attempt + 1))
            elif err.code >= 500:
                time.sleep(2 * (attempt + 1))
            else:
                return None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(3 * (attempt + 1))
    return None


def paged(path, max_records, **params):
    """Yield up to max_records reports, following page tokens."""
    seen, token = 0, None
    while seen < max_records:
        page_params = dict(params)
        page_params["page_size"] = min(1000, max_records - seen)
        if token:
            page_params["page_token"] = token
        page = get(path, **page_params)
        if page is None:
            yield None
            return
        reports = page.get("reports", [])
        for report in reports:
            yield report
        seen += len(reports)
        token = page.get("next_page_token")
        if not token or not reports:
            return


def classify(tax_ids):
    """Map each tax id to its ranked lineage, 50 ids per request."""
    out = {}
    tax_ids = sorted(set(tax_ids))
    for i in range(0, len(tax_ids), 50):
        chunk = tax_ids[i:i + 50]
        page = get("/taxonomy/taxon/" + ",".join(map(str, chunk)) + "/dataset_report",
                   page_size=len(chunk))
        if page is None:
            continue
        for report in page.get("reports", []):
            tax = report.get("taxonomy", {})
            cls = tax.get("classification", {})
            lineage = {rank: cls.get(rank, {}).get("name", "") for rank in RANKS}
            lineage_ids = {rank + "_id": cls.get(rank, {}).get("id", "") for rank in RANKS}
            out[tax.get("tax_id")] = {**lineage, **lineage_ids,
                                      "moltype": tax.get("genomic_moltype", "")}
    return out


def slim(report):
    """The fields of a genome record that selection and provenance need."""
    isolate = report.get("isolate", {})
    return {
        "accession": report.get("accession"),
        "length": report.get("length"),
        "segment": report.get("segment", ""),
        "isolate": isolate.get("name", ""),
        "collection_date": isolate.get("collection_date", ""),
        "country": report.get("location", {}).get("geographic_location", ""),
        "host": report.get("host", {}).get("organism_name", ""),
        "host_tax_id": report.get("host", {}).get("tax_id", ""),
        "source": report.get("source_database", ""),
        "sequence_hash": report.get("nucleotide", {}).get("sequence_hash", ""),
        "release_date": report.get("release_date", "")[:10],
        "organism": report.get("virus", {}).get("organism_name", ""),
        "organism_tax_id": report.get("virus", {}).get("tax_id", ""),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out_dir", default="data/survey")
    parser.add_argument("--candidates", type=int, default=200,
                        help="candidate genome records kept per species")
    parser.add_argument("--families", nargs="*", default=None,
                        help="restrict to these families (default: all)")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    families = [f for f in FAMILIES if not args.families or f[0] in args.families]
    survey_rows = []
    cand_path = os.path.join(args.out_dir, "candidates.jsonl")
    with open(cand_path, "w") as cand_file:
        for family, segmented in families:
            # 1. RefSeq records of the family: the species list and reference lengths.
            refseq = []
            failed = False
            for report in paged(f"/virus/taxon/{urllib.parse.quote(family)}/dataset_report", 20000,
                                **{"filter.refseq_only": "true", "filter.complete_only": "true"}):
                if report is None:
                    failed = True
                    break
                refseq.append(slim(report))
            if failed or not refseq:
                print(f"[{family}] RefSeq listing failed or empty", flush=True)
                continue

            # 2. Organism tax id -> ranked lineage, then group by species.
            lineages = classify([r["organism_tax_id"] for r in refseq])
            species = {}
            for record in refseq:
                lin = lineages.get(record["organism_tax_id"])
                if not lin or not lin["species_id"]:
                    continue
                entry = species.setdefault(lin["species_id"], {"lineage": lin, "refseq": []})
                entry["refseq"].append(record)
            print(f"[{family}] {len(refseq)} RefSeq records, {len(species)} species", flush=True)

            # 3. Complete genomes available per species.
            for species_id, entry in sorted(species.items()):
                lin = entry["lineage"]
                first = get(f"/virus/taxon/{species_id}/dataset_report",
                            **{"filter.complete_only": "true", "page_size": args.candidates})
                if first is None and int(species_id) in LARGE_SPECIES:
                    total, records, status = 0, [], "ok_subqueries"
                    for taxon, extra in LARGE_SPECIES[int(species_id)]:
                        page = get(f"/virus/taxon/{taxon}/dataset_report", retries=3,
                                   **{"filter.complete_only": "true", "page_size": 25, **extra})
                        if page is None:
                            print(f"  sub-query failed: {taxon} {extra}", flush=True)
                            continue
                        total += page.get("total_count", 0)
                        records.extend(slim(r) for r in page.get("reports", []))
                    if not records:
                        total, status = -1, "query_failed"
                elif first is None:
                    total, records, status = -1, [], "query_failed"
                else:
                    total = first.get("total_count", 0)
                    records = [slim(r) for r in first.get("reports", [])]
                    status = "ok"
                ref_lengths = sorted(r["length"] for r in entry["refseq"] if r["length"])
                survey_rows.append({
                    **{rank: lin[rank] for rank in RANKS},
                    "species_tax_id": species_id,
                    "moltype": lin["moltype"],
                    "segmented_family": int(segmented),
                    "refseq_records": len(entry["refseq"]),
                    "refseq_segments": len({r["segment"] for r in entry["refseq"] if r["segment"]}),
                    "refseq_length_min": ref_lengths[0] if ref_lengths else "",
                    "refseq_length_max": ref_lengths[-1] if ref_lengths else "",
                    "refseq_accessions": ";".join(r["accession"] for r in entry["refseq"]),
                    "complete_genomes": total,
                    "candidates_fetched": len(records),
                    "human_host_candidates": sum(1 for r in records if r["host_tax_id"] == 9606),
                    "status": status,
                })
                for record in records:
                    record.update({"species_tax_id": species_id, "species": lin["species"],
                                   "genus": lin["genus"], "family": lin["family"],
                                   "order": lin["order"]})
                    cand_file.write(json.dumps(record) + "\n")
                cand_file.flush()

            # Rewrite the survey after every family so a crash loses nothing.
            with open(os.path.join(args.out_dir, "species_survey.csv"), "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(survey_rows[0].keys()))
                writer.writeheader()
                writer.writerows(survey_rows)

    print(f"done: {len(survey_rows)} species over {len(families)} families", flush=True)


if __name__ == "__main__":
    sys.exit(main())
