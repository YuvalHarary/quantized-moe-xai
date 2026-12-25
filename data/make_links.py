#!/usr/bin/env python3
"""
Links to the data of the study (data/links/).

The repository stores no sequence data. This script turns the manifests of data/manifests/ into lists of links, one row
per record, so that every genome, sequencing run and background sequence can be opened or downloaded directly:

  genomes.csv        the 2,246 genomes of the main dataset (234 species), with fold
  genomes_full.csv   the 4,103 genomes of the larger dataset (453 species), with fold
  sra_runs.csv       the 44 public Illumina runs listed by data/fetch_sra.py; column `used` marks the 41 of the paper
  background.csv     the human chromosomes and bacterial genomes of data/build_background.py
  annotation.csv     the six genomes whose gene annotation data/fetch_annotation.py fetches
  README.md          what each list holds, with the short lists as clickable links

    python data/make_links.py

Needs only the manifests; nothing is downloaded. The links are built from the accessions: the record page at NCBI, the
FASTA record through NCBI E-utilities (the request that data/build_genome_set.py sends), the run page at the Sequence
Read Archive and at the European Nucleotide Archive, and the BioProject page.
"""

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFESTS = os.path.join(HERE, "manifests")
OUT = os.path.join(HERE, "links")

RECORD = "https://www.ncbi.nlm.nih.gov/nuccore/{}"
FASTA = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id={}&rettype=fasta&retmode=text"
FEATURES = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id={}&rettype=ft&retmode=text"
SRA_RUN = "https://www.ncbi.nlm.nih.gov/sra/{}"
ENA_RUN = "https://www.ebi.ac.uk/ena/browser/view/{}"
BIOPROJECT = "https://www.ncbi.nlm.nih.gov/bioproject/{}"
UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/{}.fa.gz"
USED_STRATEGIES = {"WGS", "RNA-Seq", "AMPLICON", "Targeted-Capture", "OTHER"}   # STRATEGIES of src/real_reads.py


def rows_of(name):
    with open(os.path.join(MANIFESTS, name), newline="") as handle:
        return list(csv.DictReader(handle))


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def genomes(manifest, out):
    write(out, ["accession", "species", "family", "genome_type", "fold", "length", "record", "fasta"],
          [[r["accession"], r["species"], r["family"], r["moltype"], r["fold"], r["length"],
            RECORD.format(r["accession"]), FASTA.format(r["accession"])] for r in rows_of(manifest)])


def main():
    os.makedirs(OUT, exist_ok=True)
    genomes("genome_manifest.csv", "genomes.csv")
    genomes("genome_manifest_full.csv", "genomes_full.csv")

    # src/real_reads.py leaves out the runs whose library does not sequence the genome as it is (3 of the 44)
    write("sra_runs.csv", ["run", "species", "family", "bioproject", "strategy", "used", "instrument", "run_page",
                           "ena_page", "bioproject_page"],
          [[r["run"], r["species"], r["family"], r["bioproject"], r["strategy"],
            "yes" if r["strategy"] in USED_STRATEGIES else "no", r["model"], SRA_RUN.format(r["run"]),
            ENA_RUN.format(r["run"]), BIOPROJECT.format(r["bioproject"])] for r in rows_of("sra_runs.csv")])

    sources = source_list()
    write("background.csv", ["name", "kind", "split", "source", "download"],
          [[name, kind, split, source, (UCSC if kind == "human" else FASTA).format(source)]
           for name, kind, split, source, _ in sources])

    write("annotation.csv", ["accession", "record", "feature_table"],
          [[a, RECORD.format(a), FEATURES.format(a)] for a in annotation_list()])
    index(sources)


OTHER = [
    ("NCBI Virus, from which the genomes were selected", "https://www.ncbi.nlm.nih.gov/labs/virus/"),
    ("NCBI taxonomy dump (`nodes.dmp`, `names.dmp`) for the Kraken2 databases",
     "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz"),
    ("Kraken2", "https://github.com/DerrickWood/kraken2"),
    ("ART read simulator", "https://www.niehs.nih.gov/research/resources/software/biostatistics/art"),
    ("SRA Toolkit", "https://github.com/ncbi/sra-tools"),
]


def index(sources):
    """data/links/README.md: what each list holds, and the short lists as clickable links."""
    main_set, full_set, runs = rows_of("genome_manifest.csv"), rows_of("genome_manifest_full.csv"), rows_of("sra_runs.csv")
    used = [r for r in runs if r["strategy"] in USED_STRATEGIES]
    lines = [
        "# Links to the data",
        "",
        "The repository stores no sequence data, only where each record is. These lists are written by",
        "`python data/make_links.py` from the manifests in `data/manifests/`; the fetch scripts in `data/` download the",
        "same records (see \"What is not in the repository\" in the top-level README).",
        "",
        "| File | Rows | What it links to |",
        "|---|---|---|",
        f"| [genomes.csv](genomes.csv) | {len(main_set):,} | Genomes of the main dataset ({len({r['species'] for r in main_set})} species), "
        "with their fold: record page at NCBI and FASTA download |",
        f"| [genomes_full.csv](genomes_full.csv) | {len(full_set):,} | Genomes of the larger dataset "
        f"({len({r['species'] for r in full_set})} species), same columns |",
        f"| [sra_runs.csv](sra_runs.csv) | {len(runs)} | Public Illumina runs: run page at the Sequence Read Archive and at the "
        f"European Nucleotide Archive, BioProject page; `used` marks the {len(used)} runs of the paper |",
        f"| [background.csv](background.csv) | {len(sources)} | Human chromosomes (UCSC, hg38) and bacterial genomes (NCBI) "
        "for the reject class |",
        "| [annotation.csv](annotation.csv) | 6 | Genomes whose gene annotation is drawn in the genome maps |",
        "",
        "A FASTA link returns one record as text; `python data/build_genome_set.py fetch` requests the same records in",
        "batches. NCBI asks automated clients to stay below three requests per second without an API key.",
        "",
        "## Public sequencing runs",
        "",
        "| Run | Species | BioProject | Library | Used |",
        "|---|---|---|---|---|",
    ]
    for r in runs:
        lines.append(f"| [{r['run']}]({SRA_RUN.format(r['run'])}) | {r['species']} | "
                     f"[{r['bioproject']}]({BIOPROJECT.format(r['bioproject'])}) | {r['strategy']} | "
                     f"{'yes' if r['strategy'] in USED_STRATEGIES else 'no'} |")
    lines += ["", "## Background sequences", "", "| Sequence | Kind | Split | Download |", "|---|---|---|---|"]
    for name, kind, split, source, _ in sources:
        lines.append(f"| {name} | {kind} | {split} | [{source}]({(UCSC if kind == 'human' else FASTA).format(source)}) |")
    lines += ["", "## Annotated genomes", ""]
    lines += [f"- [{a}]({RECORD.format(a)})" for a in annotation_list()]
    lines += ["", "## Other sources and tools", ""]
    lines += [f"- [{name}]({url})" for name, url in OTHER]
    with open(os.path.join(OUT, "README.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("README.md written")


def literal_after(path, name):
    """The list assigned to `name` in a script, read without importing the script (it imports torch-side modules)."""
    import ast
    with open(path) as handle:
        tree = ast.parse(handle.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def source_list():
    return literal_after(os.path.join(HERE, "build_background.py"), "SOURCES")


def annotation_list():
    return literal_after(os.path.join(HERE, "fetch_annotation.py"), "DEFAULT")


if __name__ == "__main__":
    main()
