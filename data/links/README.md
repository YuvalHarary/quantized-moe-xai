# Links to the data

The repository stores no sequence data, only where each record is. These lists are written by
`python data/make_links.py` from the manifests in `data/manifests/`; the fetch scripts in `data/` download the
same records (see "What is not in the repository" in the top-level README).

| File | Rows | What it links to |
|---|---|---|
| [genomes.csv](genomes.csv) | 2,246 | Genomes of the main dataset (234 species), with their fold: record page at NCBI and FASTA download |
| [genomes_full.csv](genomes_full.csv) | 4,103 | Genomes of the larger dataset (453 species), same columns |
| [sra_runs.csv](sra_runs.csv) | 44 | Public Illumina runs: run page at the Sequence Read Archive and at the European Nucleotide Archive, BioProject page; `used` marks the 41 runs of the paper |
| [background.csv](background.csv) | 17 | Human chromosomes (UCSC, hg38) and bacterial genomes (NCBI) for the reject class |
| [annotation.csv](annotation.csv) | 6 | Genomes whose gene annotation is drawn in the genome maps |

A FASTA link returns one record as text; `python data/build_genome_set.py fetch` requests the same records in
batches. NCBI asks automated clients to stay below three requests per second without an API key.

## Public sequencing runs

| Run | Species | BioProject | Library | Used |
|---|---|---|---|---|
| [ERR14952030](https://www.ncbi.nlm.nih.gov/sra/ERR14952030) | Mastadenovirus adami | [PRJEB89261](https://www.ncbi.nlm.nih.gov/bioproject/PRJEB89261) | WGS | yes |
| [ERR14952025](https://www.ncbi.nlm.nih.gov/sra/ERR14952025) | Mastadenovirus blackbeardi | [PRJEB89261](https://www.ncbi.nlm.nih.gov/bioproject/PRJEB89261) | WGS | yes |
| [SRR10402294](https://www.ncbi.nlm.nih.gov/sra/SRR10402294) | Mastadenovirus blackbeardi | [PRJNA587860](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA587860) | WGS | yes |
| [ERR14952000](https://www.ncbi.nlm.nih.gov/sra/ERR14952000) | Mastadenovirus caesari | [PRJEB89261](https://www.ncbi.nlm.nih.gov/bioproject/PRJEB89261) | WGS | yes |
| [SRR26968987](https://www.ncbi.nlm.nih.gov/sra/SRR26968987) | Mastadenovirus caesari | [PRJNA1046048](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1046048) | WGS | yes |
| [SRR1570805](https://www.ncbi.nlm.nih.gov/sra/SRR1570805) | Mamastrovirus hominis | [PRJNA257543](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA257543) | RNA-Seq | yes |
| [ERR16747858](https://www.ncbi.nlm.nih.gov/sra/ERR16747858) | Norovirus norwalkense | [PRJEB108856](https://www.ncbi.nlm.nih.gov/bioproject/PRJEB108856) | AMPLICON | yes |
| [SRR42305442](https://www.ncbi.nlm.nih.gov/sra/SRR42305442) | Norovirus norwalkense | [PRJNA1577281](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1577281) | Targeted-Capture | yes |
| [SRR4159599](https://www.ncbi.nlm.nih.gov/sra/SRR4159599) | Sapovirus sapporoense | [PRJNA341810](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA341810) | AMPLICON | yes |
| [SRR7167619](https://www.ncbi.nlm.nih.gov/sra/SRR7167619) | Orthoebolavirus bundibugyoense | [PRJNA231221](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA231221) | WGS | yes |
| [SRR17429276](https://www.ncbi.nlm.nih.gov/sra/SRR17429276) | Orthoebolavirus sudanense | [PRJNA231221](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA231221) | WGS | yes |
| [SRR30752807](https://www.ncbi.nlm.nih.gov/sra/SRR30752807) | Orthoebolavirus sudanense | [PRJNA1163425](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1163425) | Targeted-Capture | yes |
| [SRR41170011](https://www.ncbi.nlm.nih.gov/sra/SRR41170011) | Orthoflavivirus denguei | [PRJNA973096](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA973096) | WGS | yes |
| [SRR40488097](https://www.ncbi.nlm.nih.gov/sra/SRR40488097) | Orthoflavivirus denguei | [PRJNA1519079](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1519079) | WGS | yes |
| [SRR40629915](https://www.ncbi.nlm.nih.gov/sra/SRR40629915) | Orthoflavivirus zikaense | [PRJNA1398359](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1398359) | AMPLICON | yes |
| [SRR39628756](https://www.ncbi.nlm.nih.gov/sra/SRR39628756) | Orthoflavivirus zikaense | [PRJNA1374194](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1374194) | RNA-Seq | yes |
| [SRR36117009](https://www.ncbi.nlm.nih.gov/sra/SRR36117009) | Orthohepadnavirus hominoidei | [PRJNA1364201](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1364201) | AMPLICON | yes |
| [ERR14114011](https://www.ncbi.nlm.nih.gov/sra/ERR14114011) | Cytomegalovirus humanbeta5 | [PRJEB84051](https://www.ncbi.nlm.nih.gov/bioproject/PRJEB84051) | WGS | yes |
| [ERR14661179](https://www.ncbi.nlm.nih.gov/sra/ERR14661179) | Cytomegalovirus humanbeta5 | [PRJEB85447](https://www.ncbi.nlm.nih.gov/bioproject/PRJEB85447) | RNA-Seq | yes |
| [SRR39681487](https://www.ncbi.nlm.nih.gov/sra/SRR39681487) | Lymphocryptovirus humangamma4 | [PRJNA1496631](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1496631) | WGS | yes |
| [SRR29731751](https://www.ncbi.nlm.nih.gov/sra/SRR29731751) | Rhadinovirus humangamma8 | [PRJNA1132903](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1132903) | WGS | yes |
| [SRR8385615](https://www.ncbi.nlm.nih.gov/sra/SRR8385615) | Rhadinovirus humangamma8 | [PRJNA510939](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA510939) | FAIRE-seq | no |
| [SRR13710312](https://www.ncbi.nlm.nih.gov/sra/SRR13710312) | Orthorubulavirus hominis | [PRJNA701861](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA701861) | WGS | yes |
| [SRR30714440](https://www.ncbi.nlm.nih.gov/sra/SRR30714440) | Orthorubulavirus laryngotracheitidis | [PRJNA1144955](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1144955) | RNA-Seq | yes |
| [SRR24819246](https://www.ncbi.nlm.nih.gov/sra/SRR24819246) | Erythroparvovirus primate1 | [PRJNA979336](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA979336) | OTHER | yes |
| [SRR27135485](https://www.ncbi.nlm.nih.gov/sra/SRR27135485) | Erythroparvovirus primate1 | [PRJNA1048868](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1048868) | WGS | yes |
| [SRR40573518](https://www.ncbi.nlm.nih.gov/sra/SRR40573518) | Enterovirus alphacoxsackie | [PRJNA1525794](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1525794) | WGS | yes |
| [SRR30936296](https://www.ncbi.nlm.nih.gov/sra/SRR30936296) | Enterovirus alphacoxsackie | [PRJNA1066851](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1066851) | AMPLICON | yes |
| [SRR33209277](https://www.ncbi.nlm.nih.gov/sra/SRR33209277) | Enterovirus betacoxsackie | [PRJNA1251823](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1251823) | RNA-Seq | yes |
| [SRR34863401](https://www.ncbi.nlm.nih.gov/sra/SRR34863401) | Enterovirus betacoxsackie | [PRJNA1301549](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1301549) | RNA-Seq | yes |
| [SRR34962868](https://www.ncbi.nlm.nih.gov/sra/SRR34962868) | Metapneumovirus hominis | [PRJNA1304962](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1304962) | WGS | yes |
| [SRR36992303](https://www.ncbi.nlm.nih.gov/sra/SRR36992303) | Metapneumovirus hominis | [PRJNA1413375](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1413375) | AMPLICON | yes |
| [SRR10342365](https://www.ncbi.nlm.nih.gov/sra/SRR10342365) | Molluscipoxvirus molluscum | [PRJNA579182](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA579182) | WGS | yes |
| [SRR12569148](https://www.ncbi.nlm.nih.gov/sra/SRR12569148) | Molluscipoxvirus molluscum | [PRJNA660887](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA660887) | WGS | yes |
| [SRR41793788](https://www.ncbi.nlm.nih.gov/sra/SRR41793788) | Orthopoxvirus monkeypox | [PRJNA868697](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA868697) | AMPLICON | yes |
| [ERR18090991](https://www.ncbi.nlm.nih.gov/sra/ERR18090991) | Orthopoxvirus monkeypox | [PRJNA900277](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA900277) | OTHER | yes |
| [SRR32706017](https://www.ncbi.nlm.nih.gov/sra/SRR32706017) | Deltaretrovirus priTlym1 | [PRJNA1236037](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1236037) | ChIP-Seq | no |
| [SRR40778436](https://www.ncbi.nlm.nih.gov/sra/SRR40778436) | Lentivirus humimdef1 | [PRJNA1532950](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1532950) | AMPLICON | yes |
| [SRR41859281](https://www.ncbi.nlm.nih.gov/sra/SRR41859281) | Lentivirus humimdef1 | [PRJNA1564618](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1564618) | Bisulfite-Seq | no |
| [SRR5629650](https://www.ncbi.nlm.nih.gov/sra/SRR5629650) | Lentivirus humimdef2 | [PRJNA387132](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA387132) | AMPLICON | yes |
| [SRR35276950](https://www.ncbi.nlm.nih.gov/sra/SRR35276950) | Lentivirus humimdef2 | [PRJNA1320943](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1320943) | AMPLICON | yes |
| [SRR37344619](https://www.ncbi.nlm.nih.gov/sra/SRR37344619) | Alphavirus chikungunya | [PRJNA1427418](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1427418) | AMPLICON | yes |
| [SRR42305444](https://www.ncbi.nlm.nih.gov/sra/SRR42305444) | Alphavirus chikungunya | [PRJNA1577281](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1577281) | Targeted-Capture | yes |
| [SRR8690441](https://www.ncbi.nlm.nih.gov/sra/SRR8690441) | Alphavirus mayaro | [PRJNA525867](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA525867) | WGS | yes |

## Background sequences

| Sequence | Kind | Split | Download |
|---|---|---|---|
| human chr1 | human | train | [chr1](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr1.fa.gz) |
| human chr8 | human | train | [chr8](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr8.fa.gz) |
| human chr15 | human | train | [chr15](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr15.fa.gz) |
| human chr19 | human | test | [chr19](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr19.fa.gz) |
| human chr21 | human | test | [chr21](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr21.fa.gz) |
| Escherichia coli K-12 | bacteria | train | [NC_000913.3](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000913.3&rettype=fasta&retmode=text) |
| Staphylococcus aureus NCTC 8325 | bacteria | train | [NC_007795.1](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_007795.1&rettype=fasta&retmode=text) |
| Pseudomonas aeruginosa PAO1 | bacteria | train | [NC_002516.2](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_002516.2&rettype=fasta&retmode=text) |
| Bacillus subtilis 168 | bacteria | train | [NC_000964.3](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000964.3&rettype=fasta&retmode=text) |
| Mycobacterium tuberculosis H37Rv | bacteria | train | [NC_000962.3](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000962.3&rettype=fasta&retmode=text) |
| Bacteroides thetaiotaomicron VPI-5482 | bacteria | train | [NC_004663.1](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_004663.1&rettype=fasta&retmode=text) |
| Streptococcus pneumoniae TIGR4 | bacteria | train | [NC_003028.3](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_003028.3&rettype=fasta&retmode=text) |
| Campylobacter jejuni NCTC 11168 | bacteria | train | [NC_002163.1](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_002163.1&rettype=fasta&retmode=text) |
| Klebsiella pneumoniae HS11286 | bacteria | test | [NC_016845.1](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_016845.1&rettype=fasta&retmode=text) |
| Listeria monocytogenes EGD-e | bacteria | test | [NC_003210.1](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_003210.1&rettype=fasta&retmode=text) |
| Acinetobacter baumannii ACICU | bacteria | test | [NC_010611.1](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_010611.1&rettype=fasta&retmode=text) |
| Clostridioides difficile 630 | bacteria | test | [NC_009089.1](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_009089.1&rettype=fasta&retmode=text) |

## Annotated genomes

- [U69588.1](https://www.ncbi.nlm.nih.gov/nuccore/U69588.1)
- [OQ297701.1](https://www.ncbi.nlm.nih.gov/nuccore/OQ297701.1)
- [NC_035889.1](https://www.ncbi.nlm.nih.gov/nuccore/NC_035889.1)
- [PV051166.1](https://www.ncbi.nlm.nih.gov/nuccore/PV051166.1)
- [MT583339.1](https://www.ncbi.nlm.nih.gov/nuccore/MT583339.1)
- [PZ894901.1](https://www.ncbi.nlm.nih.gov/nuccore/PZ894901.1)

## Other sources and tools

- [NCBI Virus, from which the genomes were selected](https://www.ncbi.nlm.nih.gov/labs/virus/)
- [NCBI taxonomy dump (`nodes.dmp`, `names.dmp`) for the Kraken2 databases](https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz)
- [Kraken2](https://github.com/DerrickWood/kraken2)
- [ART read simulator](https://www.niehs.nih.gov/research/resources/software/biostatistics/art)
- [SRA Toolkit](https://github.com/ncbi/sra-tools)
