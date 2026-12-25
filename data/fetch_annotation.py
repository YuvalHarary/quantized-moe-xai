#!/usr/bin/env python3
"""
Gene annotations of the test genomes used for the genome maps (src/genome_map.py).

Downloads the NCBI feature table of each accession to data/annotation/<accession>.ft.
The tables are public NCBI records and are not kept in the repository. Uses the
NCBI E-utilities, which need no account and no e-mail.

    python data/fetch_annotation.py                       # the six genomes of the paper
    python data/fetch_annotation.py NC_035889.1 U69588.1  # any others
"""

import os
import sys
import time
import urllib.parse
import urllib.request

# HIV-1, SARS-CoV-2, Zika virus, human papillomavirus 16, Zaire ebolavirus, measles virus: test genomes of fold 0.
DEFAULT = ["U69588.1", "OQ297701.1", "NC_035889.1", "PV051166.1", "MT583339.1", "PZ894901.1"]
URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"


def main():
    accessions = sys.argv[1:] or DEFAULT
    os.makedirs("data/annotation", exist_ok=True)
    for accession in accessions:
        path = os.path.join("data/annotation", accession + ".ft")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        query = urllib.parse.urlencode({"db": "nuccore", "id": accession, "rettype": "ft", "retmode": "text"})
        with urllib.request.urlopen(URL + query, timeout=60) as response, open(path, "wb") as out:
            out.write(response.read())
        print("fetched", path)
        time.sleep(0.4)                                   # stay below the rate NCBI allows without a key


if __name__ == "__main__":
    main()
