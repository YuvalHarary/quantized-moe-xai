# Explainable Quantized Mixture-of-Experts Classification of Viral Sequencing Reads for a Silicon-Proven RISC-V Edge Processor

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)
![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-orange.svg)

**Yuval Harary, Yehuda Kra, Adam Teman, Leonid Yavits**  
EnICS Labs, Faculty of Engineering, Bar-Ilan University

Official code, dataset manifests, and result tables of the paper
([manuscript](paper/main.pdf), [supplement](paper/supplement.pdf)): everything
needed to replicate the study. The chip is not needed; it enters the study
through one measured number, the energy per clock cycle.

## Overview

The paper asks what shrinking a classifier for an edge chip does to its
**explanations**, and what classifying and explaining cost on the chip.

The classifier assigns a viral sequencing read to a genome type, a family, and
one of 234 species. It is a tree of 30 small networks (a hierarchical mixture
of experts), trained at 32, 8, 4, 2, and 1 bit. Every decision is explained by
Shapley values over the 5-mers of the read, computed on the quantized network
itself, and the energy of a read is computed for the Sansa test chip, a
16 nm system-on-chip with two HAMSA-DI RISC-V cores.

**Contents:** [Main findings](#main-findings) ·
[Replicating the study](#replicating-the-study-without-the-chip) ·
[Repository layout](#repository-layout) ·
[Reproducing the results](#reproducing-the-results) ·
[Result files](#where-each-result-of-the-paper-comes-from) ·
[License](#license)

![The classifier as an edge node on the Sansa chip](docs/system.png)

## Main findings

The main model is the tree of 64 x 32 hidden units at 4 bit: 2 million
weights, 1 MB.

| Question | Finding |
|---|---|
| Does quantization change the explanation? | For the main model at 4 bit, no more than retraining does: the agreement between a 4-bit and a 32-bit network is within 0.02 of the agreement between two 32-bit trainings (0.39), on two folds, with 128 or more permutations (seven models per precision at 32 and 4 bit, three at the other precisions). Against a baseline matched in precision the 4-bit networks agree 0.010 (fold 0) and 0.013 (fold 1) less, inside the tolerance on both folds but only just on fold 1 (lower limit -0.019; -0.0204 with one model left out). At 1 bit the network relies on other evidence (0.28, a difference of -0.10). Predicted species and public sequencing reads are in Table S2 of the supplement. |
| On how many networks does a decision rest? | About 5 of the 30 down to 4 bit, 13 at 1 bit. Hard gating always evaluates 3. |
| What does a read cost on the chip? | 1.4 µJ at about 300 MHz (1.7 µJ at 850 MHz) for the main model, which classifies 97.9% of simulated specimens (five folds). The energy is computed from operation counts, a cycle cost per operation and the energy per cycle measured in silicon. When one cycle cost is halved or doubled, the 1.4 µJ ranges from 0.9 to 2.5 µJ (Table S21). For test genomes without a close relative in training (containment below 0.5, 26% of the specimens) the main model classifies 94.9% of the specimens (Table S20). There are two design points: the on-chip tree (a 2-bit root of 64 x 32 units, linear 4-bit family networks and linear 2-bit species networks; 89 kB within the 96 kB data memory of the second core, 32 kB SRAM and 64 kB eDRAM), which classifies 96.1% of the specimens at 0.54 µJ per read with all 4,000 reads of a specimen voting, as for the main model (95.7% from 1,000 reads; about 11,200 cycles, 27,000 reads per second at 300 MHz; an explanation with 128 permutations costs 1.8 mJ; the best tree of each fold separately averages 86 kB, 96.0% and 0.47 µJ, Table S23), and the 1 MB main model, evaluated for the same core with a data memory that holds its weights. In the design of the paper the second core, which holds the weights, classifies, and the first core explains selected reads. Single networks of the same specimen accuracy need 8 to 14 times the energy per read, but they are more accurate per read and need fewer reads: per specimen the saving is 7 and 9 times at 95% accuracy and 4 and 5 times at 97% (two networks, mean accuracy curve of two folds; 6.5 to 10 times at 95% on the single folds), and none at 97% on fold 1, where the tree reaches only 97.06% (Table S15, Fig. S6). |
| What does an explanation cost? | For the main model, 0.32 mJ with 8 permutations, 1.3 mJ with 32 and 5.0 mJ with 128 (for the on-chip tree: 0.11, 0.44 and 1.8 mJ, as much as 200, 820 and 3,300 of its classified reads) (agreement with the 512-permutation explanation at 4 bit: 0.76 and 0.91 with 8 and 32): as much as 220, 890 and 3,600 classified reads (2,100 to 5,700 for 128 permutations when one cycle cost is halved or doubled), so selected reads can be explained, not every read. The agreement results of the paper use 512 permutations (20 mJ, about 14,200 classifications). |
| How would the chip act in a pipeline? | Modeled as an edge node: passing on the 5% least confident simulated specimens leaves 99.6% accuracy (main model) on the 95% settled locally, whose reads need not leave the device. With the same threshold on the public sequencing runs with abundant virus, the main model retains 17 of 27, all correct, and forwards 10 (Section 9.1). |
| Narrow at 4 bit, or wide at 1 bit? | Narrow at 4 bit: at equal storage the 4-bit main model is at least as accurate as the 1-bit 256 x 64 tree at 0.43 times its energy, and its explanations stay within the tolerance of the retraining baseline (first row), which those of the explained 1-bit models do not (the 1-bit 256 x 64 tree itself was not explained). |

Energy is computed from exact operation counts, an assumed cycle cost for each
operation (`COST` in `src/energy_model.py`), and the energy per cycle measured
in silicon for the core: 48.3 pJ, read at about 300 MHz, and 57 pJ at 850 MHz
([Kra et al., IEEE TCAS-I 2024](https://doi.org/10.1109/TCSI.2023.3323425)).

| One read, four networks | Agreement along the precision ladder |
|---|---|
| ![Worked example](docs/example.png) | ![Agreement](docs/agreement.png) |

![Accuracy against energy per read](docs/tradeoff.png)

## Replicating the study without the chip

Everything except the silicon can be reproduced. The chip enters the study only
through one measured number, the energy per clock cycle, which is a constant in
`src/energy_model.py`; the classifier itself runs on any GPU.

| Level | You need | You get |
|---|---|---|
| 1. Recompute the analyses | Python 3.12 and `numpy`; nothing to download | The paper's energy and cycle counts, the cost of an explanation, the differences from the retraining baseline, single networks against the tree, paired tree sizes and cross-network deletion, from the result tables in `results/` (seconds) |
| 2. Retrain one tree and explain it | Level 1, the dataset (steps below; 3.4 GB of encoded reads) and a GPU with about 16 GB | A 32-bit and a 4-bit tree with per-read records, Shapley attributions and the agreement between the two precisions: `bash scripts/replicate_main_model.sh` |
| 3. Everything else | Level 2 for every precision, fold and seed; Kraken2, ART and the SRA toolkit | The remaining numbers of the paper (see "Where each result of the paper comes from") |

Level 1, from a fresh clone and without a GPU:

```bash
pip install numpy
python src/energy_model.py                                      # cycles and energy per read of every tree
python src/explain_cost.py                                      # energy of an explanation under each gating regime
python src/agreement_table.py                                   # rows of Table 5: difference from the retraining baseline, with intervals
python src/flat_summary.py --out results/flat_summary.csv       # single networks against the tree: energy per specimen
python src/tree_size_paired.py --out results/tree_size_paired.csv # 4-bit against 1-bit trees, fold by fold
python src/cross_deletion_table.py                              # Table S3
python src/compose_budgets.py --out results/compose_budgets.csv # Table S8: best tree within a memory budget
python src/compose_budgets.py --min_bits 4 --budgets 96,192 --out results/compose_budgets_min4.csv # Section 8.1: the same without networks below 4 bit
python src/onchip_explain_cost.py --out results/onchip_explain_cost.csv # Section 8.1, Table 6: cost of an explanation for the tree within 96 kB
python src/cost_sensitivity.py --out results/cost_sensitivity.csv # Table S21: energy, cost of an explanation and energy ratios when each cycle cost is halved or doubled
python src/cost_sensitivity_all.py --out results/cost_sensitivity_all.csv # Table S21: all cycle costs scaled together
python src/logsoftmax_cost.py --out results/logsoftmax_cost.csv   # Section S12: the cost of an explanation without and with the log-probability step (10 cycles per class in the energy model)
python src/onchip_tree_folds.py                                   # Table S23: the on-chip tree (one composition on every fold) and the best tree within 96 kB of each fold; its memory with constants, working memory and vote counters
python src/recost_compose.py --check                              # the cycles stored in results/compose/ against the cycle costs of src/energy_model.py (without --check: rewrite them after a cost has changed)
python src/real_runs_forwarding.py --out results/real_runs_forwarding.csv # Section 9.1, Section S12: the forwarding rule applied to the public runs (4-bit main model and on-chip tree)
```

These scripts reproduce the committed tables in `results/` (`energy_model.csv`,
`explain_cost.csv`, ...), up to the last digits of a floating-point value. The energy per cycle and the cycle cost of each
operation are constants at the top of `src/energy_model.py`;
`src/cost_sensitivity.py` halves and doubles each of them in turn and
reproduces the sensitivity analysis of the paper (the energy ratios of the two
widest single networks to the tree stay between 6.9 and 17.2, no ratio changes
by more than a factor of 1.3, and the saving of 1 bit over 4 bit ranges from 0.9
to 3.2). The per-read records and the trained networks are not in git (see below),
so the analyses that start from them need Level 2. The throughput and latency columns of
`energy_model.csv`, `dual_core.csv` and `compose/` are at the `CLOCK_HZ` of 1 GHz in `src/energy_model.py`; the
paper states them at 300 and 850 MHz (the clock divided by the cycles per read). The energy per cycle is 48.32 pJ at
300 MHz, the `PJ_PER_CYCLE` of the scripts; the 57 pJ per cycle at 850 MHz (18% more energy per read) and the idle
power of 9 mW are taken from the chip paper and enter no script.

Level 2 with the defaults trains two seeds at 32 and 4 bit on fold 0 and
explains 8 reads per species with 512 permutations; `PERMS=32` makes the
explanation 16 times cheaper, and `STEPS=200 EVAL_EVERY=100 PERMS=8 READS=1`
checks in a few minutes that the whole chain runs. Everything is written to
`replication/` (not tracked), so the tables of the paper in `results/` are never
overwritten. With two seeds the intervals are wide: the paper uses seven per
precision.

## Repository layout

```
data/        Building the dataset: NCBI survey, genome selection, read simulation,
             background reads, public sequencing runs, host labels
data/manifests/  What was built: every genome accession with its fold, every specimen
data/links/      Where the data is: a link to every genome, sequencing run and background sequence
src/         Model, training, evaluation, attribution and all analyses
tests/       Checks of the quantizers, the stacked trainer and the integer-only inference
scripts/     Batch jobs as they were run on the authors' two GPU servers, and helper scripts
results/     Result tables and records, one folder per experiment
paper/       The manuscript (main.pdf), its supplement, and the figure scripts
docs/        Images shown on this page
```

### Source files

| File | Purpose |
|---|---|
| `src/quant.py`, `src/tree.py` | Quantized networks (learned step size at 2 to 8 bit, sign at 1 bit) and the taxonomy tree |
| `src/stacked.py`, `src/train_tree.py` | Training: all 30 networks of a tree as one stacked network |
| `src/evaluate_tree.py`, `src/analyse_eval.py` | Per-read records under every gating regime; gating, abstention, per-species tables |
| `src/explain.py`, `src/analyse_attribution.py` | Shapley attribution (of the true or of the predicted species); faithfulness, agreement between networks, base composition |
| `src/agreement_pairs.py`, `src/agreement_models.py`, `src/agreement_table.py`, `src/matched_baseline.py` | Agreement against the retraining baseline: intervals over reads, then over models and species; the rows of the table; the difference from a baseline matched to the precision (`results/matched_baseline.csv`, three models) |
| `src/cross_deletion.py`, `src/cross_deletion_table.py` | Whether one network's explanation holds in another |
| `src/real_explain.py`, `src/ptq.py` | Attribution on public sequencing reads; quantization of a trained 32-bit tree without retraining |
| `src/path_clarity.py` | On how many networks a decision rests under soft gating |
| `src/simulate_error_pairs.py`, `src/robustness_simulator.py` | Stability under the errors of the read simulator: each test read with and without ART's errors, at the rate of the HiSeq 2500 profile (0.2%) and scaled to 1% and 5% |
| `src/robustness.py`, `src/cheap_explain.py` | Removal of 5-mers until the decision changes (and an earlier error test with uniform substitutions); inexpensive attributions |
| `src/agreement_core.py`, `src/agreement_jackknife.py`, `src/agreement_strata.py` | The bootstrap of `src/agreement_models.py` as a library; the difference with each model left out and with a Student interval built from the per-model matrices (`results/agreement_budget/agreement_jackknife.csv`); the difference by containment stratum of the genome (`results/agreement_strata.csv`) |
| `src/containment.py` | Containment of each genome in the best same-species genome of another fold, from canonical 21-mers (`results/containment.csv`; Section 10 and Section S2) |
| `src/containment_accuracy.py` | Accuracy per read and per specimen, forwarding and accuracy of the retained specimens by containment stratum of the test genome (`--thresholds 0.5,0.99`), from the per-read records of a tree and, with `--kraken_folds`, of Kraken2 (`results/containment_accuracy_main.csv`: main model, 128x64 tree, 96 kB tree and Kraken2, Table S20; `results/containment_accuracy.csv`: 4-bit 128x64 tree, folds 3 and 4) |
| `scripts/l40_reference_tree96.sbatch` | The best tree within 96 kB composed from seeds 0 to 2 and explained (`results/eval_c96/`, `results/attribution_c96/`); the second Shapley starting input, `src/explain.py --reference read` (every permutation starts from the values that the read's 5-mers have in a random read of another species of the fold), for the seven 32-bit and seven 4-bit models and three 1-bit models of folds 0 and 1 (`results/agreement_ref/agreement_models_reference.csv`) |
| `scripts/node_budget_equivalence.sbatch` | Equivalence of 4-bit and 32-bit explanations with 8, 32 and 128 permutations (the budgets a node can afford): the seven 32-bit and seven 4-bit main models of folds 0 and 1, each with its own permutation seed, then `src/agreement_models.py --any_perm_seed` |
| `src/exact_linear.py`, `src/genome_map.py` | Exact attribution of linear networks; attribution laid back onto the genome |
| `src/energy_model.py`, `src/integer_reference.py`, `src/explain_cost.py`, `src/cost_sensitivity.py` | Operation counts, energy per read and per explanation on the chip; how the energy of the 4-bit main model, the cost of an explanation in classifications, the energy ratios of single networks to the tree and the 1-bit saving change when each assumed cycle cost is halved or doubled (Section 6.5, Table S21) |
| `src/compose_tree.py`, `src/compose_checkpoint.py`, `src/compose_budgets.py` | Trees whose three levels are sized separately; the best tree within a memory budget (Table S8; `--min_bits 4` excludes networks below 4 bit) |
| `src/specimen_triage.py`, `src/two_models.py`, `src/thresholds_on_validation.py` | Which specimens an edge node settles itself; agreement of two trees as confidence; forwarding and gating thresholds fixed on the validation reads |
| `src/forwarding_curve.py` | Forwarding curve of the edge node (Fig. 7): specimens forwarded against the accuracy on the specimens retained, for the main model at 32, 4 and 1 bit and the 96 kB mixed tree; `margins` needs the GPU, `curve` only its output (`scripts/l40_forwarding.sbatch`); `margins --composition "64x32@2,linear@4,linear@2" --skip_main --every 1` votes with one fixed composition on every fold (last row of Table S23) |
| `src/reads_per_specimen.py`, `src/flat_vote.py`, `src/flat_summary.py`, `src/tree_size_paired.py` | Specimen accuracy against the number of reads; single networks against the tree; 4-bit against 1-bit trees fold by fold |
| `src/kraken2_baseline.py`, `src/same_machine.py` | Kraken2 on the same genomes and reads; timing on one machine |
| `src/gap_vs_baseline.py` | Difference from the retraining baseline against the level of the baseline, for every tree, tree level and precision explained (Table S24; `results/gap_vs_baseline.csv`) |
| `src/agreement_top10.py` | Overlap of the 10 highest-ranked 5-mers between models, with the bootstrap of `src/agreement_models.py` (Section S2; `results/agreement_top10.csv`) |
| `src/onchip_tree_folds.py`, `src/logsoftmax_cost.py`, `src/cost_sensitivity_all.py` | The tree within 96 kB fold by fold (Table S23); the cost of an explanation without and with the log-probability step (Section S12); all cycle costs scaled together (Table S21) |
| `src/real_runs_forwarding.py`, `scripts/l40_round18.sbatch` | The on-chip tree on the public runs and the forwarding rule applied to the runs (Section 9.1, Table 8, Section S12); the composition of fold 0 on every fold with all reads; the integer-only form of the 2-bit linear tree |
| `scripts/l40_round19.sbatch`, `src/recost_compose.py` | The public runs through all seven 32-bit and seven 4-bit main models of fold 0 (Section 9.1, Section S12); the cycle columns of `results/compose/` brought up to date with the cycle costs |
| `src/recount_real_runs.py`, `src/recount_error_reads.py` | Public runs by library type and the species voted for each run (Section 9.1, Table S22); decisions kept among the reads that carry a sequencing error (Section 7.6, Section S1) |
| `src/containment_any_species.py`, `src/containment_closest_accuracy.py`, `src/containment_stratum_composition.py` | Containment of each test genome in genomes of other species; accuracy by whether the closest genome is of the same species; families and misclassified specimens of each containment stratum (Section S12) |
| `src/real_reads.py`, `src/real_reads_aligned.py`, `src/real_matched_simulated.py`, `src/reject_root.py`, `src/mixed_samples.py`, `src/novel_species.py`, `src/host_task.py` | Public sequencing runs, background rejection, mixed samples, unseen species, host prediction |

Every script begins with a description of what it measures and how it is run.

## What is not in the repository

Nothing that can be downloaded or regenerated is stored here.
Every record is linked instead: [data/links/](data/links/) lists the page and the download link of each of the 2,246 genomes of the main dataset (4,103 of the larger one), the 44 public sequencing runs (41 are used; three are left out for their library type), and the human and bacterial background sequences (`python data/make_links.py` rebuilds the lists from the manifests).

| Not stored | How to obtain it |
|---|---|
| Genomes (2,246 for the main set, 4,103 for the large set) | `python data/build_genome_set.py fetch` downloads the 3,060 ranked candidates from NCBI (`data/manifests/candidates_ranked.csv`; the 2,246 genomes of the main set, `genome_manifest.csv`, are among them); for the large set add `--ranked_csv data/manifests/candidates_ranked_full.csv` to `fetch`, then run `finalize` with the same option and `--manifest data/manifests/genome_manifest_full.csv` |
| Simulated reads and their encoding | `python data/simulate_reads.py`, then `python src/encode_reads.py` |
| Human and bacterial background reads | `python data/build_background.py fetch`, then `reads` |
| Public sequencing runs | `python data/fetch_sra.py fetch` (runs listed in `data/manifests/sra_runs.csv`) |
| Gene annotations for the genome maps | `python data/fetch_annotation.py` |
| NCBI taxonomy and Kraken2 databases | Unpack NCBI's `taxdump` (`nodes.dmp`, `names.dmp`) into `data/kraken2/taxonomy/`; `src/kraken2_baseline.py` then builds each fold's database from the same genomes |
| Trained networks (416 MB) and per-read records (about 1.6 GB, mostly `.npz`) | Retrained and recomputed by the scripts below (a tree trains in 3 to 15 minutes on one GPU). The authors keep the networks and records behind the paper's seven-model results; `results/` in git holds the summary tables |
| The two pictures of the chip in the platform figure | They belong to IEEE. With your copy of the article at `refs/kra2024_hamsa-di.pdf`, run `scripts/extract_hamsa_figures.sh` |

## Reproducing the results

Requirements: Python 3.12 with the packages of `requirements.txt`, a GPU with
about 16 GB of memory, and the external tools ART (`art_illumina`), the SRA
toolkit (`fastq-dump`), Kraken2 and, for the viral reads of the public runs, BWA. The figures need matplotlib.
The recorded results were obtained with ART 2.5.8 (release 2016-06-05), SRA toolkit 3.4.1, Kraken2 2.17.2,
BWA 0.7.19 and PyTorch 2.6.0, on NVIDIA L40S and H100 GPUs.

```bash
# 1. Dataset (the manifests in data/manifests/ already fix the selection)
python data/build_genome_set.py fetch          # genomes from NCBI
python data/simulate_reads.py                  # 3 specimens of 2,000 read pairs per genome
python src/encode_reads.py                     # 5-mer occurrence vectors

# 2. One tree: train, evaluate, explain
python src/train_tree.py --bits 4 --fold 0 --seed 0 --hidden 64 32 --tag _h64x32 \
    --steps 9000 --eval_every 1000 --stacked
python src/evaluate_tree.py --checkpoint checkpoints/gtype-family-species_b4_f0_s0_h64x32.pt \
    --out results/eval_h64x32/b4_f0_s0.npz
python src/explain.py --checkpoint checkpoints/gtype-family-species_b4_f0_s0_h64x32.pt \
    --reads_per_leaf 8 --permutations 512 --out results/attribution_h64x32/b4_f0_s0_p0.npz

# 3. Tables from the records
python src/analyse_eval.py results/eval_h64x32/b*_f*_s0.npz --out_dir results/eval_h64x32/analysis_folds
python src/analyse_attribution.py results/attribution_h64x32/b*_f0_s*_p0.npz \
    --out_dir results/attribution_h64x32/analysis_f0 \
    --checkpoint_for_names checkpoints/gtype-family-species_b32_f0_s0_h64x32.pt
python src/energy_model.py

# 4. Figures (written to paper/figs/)
python paper/make_figures.py && (cd paper && python make_concept_figures.py)
```

`scripts/replicate_main_model.sh` runs steps 2 and 3 for the main model at 32 and
4 bit with two seeds (settings through the environment: `BITS`, `SEEDS`, `FOLD`,
`PERMS`, `READS`, `STEPS`, `OUT`, `PYTHON`); its paths are relative to the
repository and its output goes to `replication/`. With more seeds,
`python src/agreement_models.py replication/attribution/b{32,4}_f0_s*_p0.npz --arm_a 32 --arm_b 4 --out agreement.csv`
gives the interval over models and species.

`scripts/l40_model_pipeline.sh` runs step 2 for every precision, fold and seed
of one tree size (`HIDDEN="64 32" TAG=_h64x32 bash scripts/l40_model_pipeline.sh`).
It and the `.sbatch` files are the jobs as they were run on the authors' two
servers: their Slurm partitions are specific to those machines, and their paths
(the `HOME`, `PATH` and `cd` lines at the top) are placeholders to replace with
your own.

The tests in `tests/` need the dataset of step 1 (`python tests/test_stacked.py`
runs on the CPU).

Training is deterministic on a given GPU model: a retrained tree reproduces the
recorded validation accuracy of every network to the last digit. Trees trained
on different GPU models differ slightly.

## Where each result of the paper comes from

| In the paper | Files |
|---|---|
| Accuracy per precision and width | `results/runs/*.json`, `results/eval_h64x32/analysis_folds/gating.csv` |
| Faithfulness, agreement, base composition | `results/attribution*/analysis_f0/` |
| Agreement intervals (two folds, predicted species, sequenced reads); explanations applied to another network | `results/agreement_pairs/`, `results/agreement_models*.csv`, `results/agreement_levels.csv`, `results/cross_deletion/` |
| Equivalence with 8, 32 and 128 permutations, baseline matched in precision, number of models (Table 5, Section S2, Table S18) | `results/agreement_budget/agreement_models_budget.csv`, `agreement_models_matched.csv` (`src/agreement_models.py --matched`), `agreement_models_check512.csv`, `agreement_models_subsets.csv` (nested and leave-one-out sets of models), `agreement_jackknife.csv` (leave-one-model-out and Student intervals, `src/agreement_jackknife.py`); the per-read records, 322 MB, are not in the repository |
| Containment of the genomes; agreement by containment (Section 10, Section S2) | `results/containment.csv` (`src/containment.py`), `results/agreement_strata.csv` (`src/agreement_strata.py`) |
| Accuracy and forwarding by containment of the test genome (Sections 7.1 and 10, Table S20) | `results/containment_accuracy_main.csv`, `results/containment_accuracy.csv` (`src/containment_accuracy.py`) |
| Second Shapley starting input (Section 10, Section S2, Table S2) | `results/agreement_ref/agreement_models_reference.csv` (`src/explain.py --reference read`, `scripts/l40_reference_tree96.sbatch`) |
| Quantization after training | `results/eval_h64x32ptq/analysis_f0/`, `results/attribution_h64x32ptq/analysis_f0/` |
| Networks behind a decision | `results/path_clarity*/` |
| Confidence, ties, loss per species | `results/eval*/analysis_folds/` (`risk_coverage.csv`, `ties.csv`, `disparity*.csv`) |
| Stability and fragility; inexpensive attributions | `results/error_pairs/`, `results/robustness_sim*/`, `results/robustness*/`, `results/cheap*/` |
| Energy, storage, two cores; sensitivity to the cycle costs (Section 6.5, Table S21); trees with a shared first layer (Section S11) | `results/energy_model.csv`, `results/dual_core.csv`, `results/explain_cost.csv`, `results/onchip_explain_cost.csv`, `results/cost_sensitivity.csv` |
| Single networks matched to a tree; specimen accuracy against the number of reads (Section 8.3, Tables S14 and S15, Fig. S6) | `results/flat/`, `results/flat_summary.csv`, `results/flat_long/`, `results/reads_per_specimen_h64x32.csv`, `results/tree_size_paired.csv` |
| Gating regimes (Section 8.5, Table S19) | `results/eval*/analysis_folds/gating.csv`, `adaptive.csv` |
| Edge node in a pipeline; thresholds fixed on validation reads | `results/triage_h64x32.csv`, `results/thresholds_val.csv` |
| Forwarding curve of the edge node (Fig. 7) | `results/forwarding/specimens.csv`, `results/forwarding/curve.csv` (`src/forwarding_curve.py`); the 96 kB tree voted over all 4,000 reads (`margins --bits 4 --every 1`): `results/forwarding/specimens_all_reads.csv`, `results/forwarding/curve_all_reads.csv` (used for the 96 kB tree in Fig. 7 and Table 6); the main model at 8 and 2 bit (Table 3, last column; `scripts/l40_forwarding_8_2bit.sbatch`): `results/forwarding/curve_8_2bit.csv` |
| The tree within 96 kB with 128 permutations: stability and cheaper attributions (Section S3, Tables S6 and S7) | `results/budget_c96/` (`src/permutation_budget.py`, `src/permutation_budget_table.py`, `scripts/l40_budget_tree96.sbatch`) |
| The tree within 96 kB fold by fold (Table S23); log-probability step and all cycle costs together (Table S21) | `results/onchip_tree_folds.csv`, `results/onchip_tree_memory.csv`, `results/logsoftmax_cost.csv`, `results/cost_sensitivity_all.csv` (both scripts take the classes and reads of every network from `results/tree_species.csv` when the reads have not been generated); the on-chip tree (the composition of fold 0 on every fold), all reads: `results/forwarding/specimens_fixed_all_reads.csv`, and its forwarding curve `results/forwarding/curve_fixed_all_reads.csv` (`python src/forwarding_curve.py curve --specimens results/forwarding/specimens_fixed_all_reads.csv --out results/forwarding/curve_fixed_all_reads.csv`) |
| The on-chip tree on the public runs (Table 8) and forwarding on the runs (Section 9.1, Section S12) | `results/real_reads_aligned_c96.json`, `results/real_reads_aligned_c96.csv`, `results/real_reads_votes_c96.csv`, `results/real_reads_by_library_c96.csv`, `results/real_runs_forwarding.csv`; the runs through seven models per precision: `results/real_reads_aligned_seeds.json`, `results/real_reads_aligned_seeds.csv`; integer-only form of the 2-bit linear tree: `results/integer/b2_f0_s0_hlinear.json` |
| Top-10 overlap with intervals (Section S2); reads that carry an error (Section 7.6, Section S1); runs by library type (Section 9.1); composition of the containment strata (Section S12) | `results/agreement_top10.csv`, `results/error_pairs/kept_by_error_h64x32.csv`, `results/real_reads_by_library.csv`, `results/real_reads_votes.csv`, `results/containment_any_species.csv`, `results/containment_closest_accuracy.csv`, `results/containment_stratum_families.csv`, `results/containment_stratum_errors.csv` |
| Trees with separately sized levels; best tree within a memory budget | `results/compose/`, `results/compose_budgets.csv`, `results/compose_budgets_min4.csv`, `results/attribution_c192/`, `results/exact_linear/`; the 96 kB tree explained: `results/eval_c96/`, `results/attribution_c96/` |
| Genome maps | `results/genome_map_h64x32/` |
| Sequenced reads (Table 8; per run: Table S22; agreement of explanations on the 507 viral reads, Table S2: key `explained_reads` of the JSON file), rejection, mixed samples, unseen species | `results/real_reads_aligned.json`, `results/real_reads_aligned.csv` (`src/real_reads_aligned.py`: the viral reads of a run are those that align to the labeled species with BWA-MEM over at least 80% of the read at 80% identity or more; the same with 90% and 90% and with the reads that Kraken2 assigns to the species, Section S12), `results/real_reads.json` (votes and per-read records), `results/real_matched_simulated.csv`, `results/reject/`, `results/mixed*.csv` |
| 453 species | `results/scaling/` |
| Kraken2 | `results/kraken2_fold*.json`, `results/same_machine.json`; with the whole database within 1 MB and within 96 kB (`src/kraken2_baseline.py --max_db_kb 965` or `61`; the option caps the hash table, and the taxonomy file adds 35 kB): `results/kraken2_cap965kB_fold*.json`, `results/kraken2_cap61kB_fold*.json`; with the hash table alone at 1 MB and 96 kB (`--max_db_kb 1000` or `96`): `results/kraken2_cap1000kB_fold*.json`, `results/kraken2_cap96kB_fold*.json` |
| Host prediction (supplement) | `results/host/` |

## A note on 8-bit training

During this work the learned step size of a quantizer was found to reach zero
or turn negative in some networks, mostly at 8 bit, after which the network
stops learning. The step is now held at or above 1e-6 (`STEP_FLOOR` in
`src/quant.py`). The affected trees were retrained; `tests/diagnose_step.py`
trains a tree with and without the bound and lists the networks that differ,
and `results/stepbug/` keeps the reports and the records that were replaced.

## License

The code is released under the [MIT License](LICENSE). The genomes, sequencing
runs, and reference databases that the scripts download remain under the terms
of their providers (NCBI and the Sequence Read Archive).

## Contact

Questions and problems: please open an issue in this repository.
