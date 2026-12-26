#!/usr/bin/env python3
"""
Draw the data figures of the manuscript from the analysis tables.

    /path/to/envs/plot/bin/python paper/make_figures.py

Reads the analysis tables of the main model, the tree of 64 x 32 units
(results/attribution_h64x32/analysis_f0 and results/eval_h64x32/analysis_folds;
QX_ATTR and QX_EVAL name other folders), and writes vector PDFs to paper/figs/. The marks of the data figures are rows of
those tables. The overview, platform, and system drawings (fig_overview, fig_platform, fig_system) and the energy of the tree
in fig_specimen_energy carry values typed in from results/energy_model.csv and the paper (cycles, 48.3 pJ, 1.41 uJ); they do
not follow a rerun of the analysis.

Precision is an ordered quantity, so the five bit widths share one hue and run
from light (1 bit) to dark (32 bit). Reference lines (random order, noise
floor) are grey.
"""

import collections
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import matplotlib.patheffects as pe      # noqa: E402
import numpy as np                       # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATTR = os.environ.get("QX_ATTR", os.path.join(ROOT, "results", "attribution_h64x32", "analysis_f0"))
EVAL = os.environ.get("QX_EVAL", os.path.join(ROOT, "results", "eval_h64x32", "analysis_folds"))
OUT = os.path.join(ROOT, "paper", "figs")

BITS = [32, 8, 4, 2, 1]
COLOR = {32: "#0d366b", 8: "#1c5cab", 4: "#2a78d6", 2: "#5598e7", 1: "#86b6ef"}
LS = {32: "-", 8: (0, (5, 1.6)), 4: (0, (3, 1.4)), 2: (0, (1.2, 1.2)), 1: "-"}     # line styles, so the precisions differ in grey too
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SINGLE, DOUBLE = 3.45, 7.1               # column and page width of the journal, inches
COLUMN, TEXT = 252 / 72.27, 522 / 72.27  # \columnwidth and \textwidth of the manuscript class (252 and 522 TeX points), inches
SMALL = 7.2                              # smallest text of a figure drawn at its printed size; the journal asks for 7 pt

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def rows(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


def save(fig, name, exact=False):
    """exact: the page keeps the size of the figure, without the tight crop. A figure drawn at the width it is
    included at then prints its text at the size it is set."""
    os.makedirs(OUT, exist_ok=True)
    with plt.rc_context({"savefig.bbox": None} if exact else {}):
        fig.savefig(os.path.join(OUT, name))
        if os.environ.get("QX_PNG"):                    # a raster copy for a quick look
            fig.savefig(os.path.join(os.environ["QX_PNG"], name.replace(".pdf", ".png")), dpi=140)
    plt.close(fig)
    print("wrote", os.path.join("paper", "figs", name))


def panel_label(ax, text):
    ax.text(0.0, 1.04, text, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


# ---------------------------------------------------------------- faithfulness
def fig_faithfulness():
    data = rows(os.path.join(ATTR, "curves.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 1.75), sharey=True)
    for ax, mode, label in zip(axes, ("deletion", "insertion"), ("(a) Deletion", "(b) Insertion")):
        curves = collections.defaultdict(list)          # (bits, order) -> list of curves (one per seed)
        per_run = collections.defaultdict(list)
        for r in data:
            if r["mode"] == mode:
                per_run[(int(r["bits"]), r["order"], r["run"])].append(
                    (float(r["fraction_changed"]), float(r["normalized_output"])))
        for (bits, order, _), pts in per_run.items():
            pts.sort()
            curves[(bits, order)].append([y for _, y in pts])
            x = [x for x, _ in pts]
        random = np.mean([np.mean(v, axis=0) for (b, o), v in curves.items() if o == "random"], axis=0)
        ax.plot(x, random, color=MUTED, lw=1.0, ls=(0, (3, 2)), label="Random order")
        for bits in BITS:
            if (bits, "most important first") in curves:
                ax.plot(x, np.mean(curves[(bits, "most important first")], axis=0), color=COLOR[bits], lw=1.3, ls=LS[bits],
                        label=f"{bits} bit")
        ax.set_xlabel("Fraction of 5-mers " + ("removed" if mode == "deletion" else "added"))
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        panel_label(ax, label)
    axes[0].set_ylabel("Normalized output")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, 0.97), handlelength=1.2, columnspacing=0.8, handletextpad=0.4)
    save(fig, "fig-faithfulness.pdf")


# ------------------------------------------------------------------- agreement
def short(run):                                          # b32_f0_s1_p0 -> (32, 1)
    parts = run.split("_")
    return int(parts[0][1:]), int(parts[2][1:])


def fig_agreement():
    """(a) A ruler for the agreement of explanations: where a quantized network stands between chance and
    a repeated explanation of one network, against the range of two trainings at 32 bit. (b) How many
    networks a decision rests on under soft gating."""
    data = rows(os.path.join(ATTR, "agreement.csv"))
    leaf = [r for r in data if r["level"] == "leaf"]
    groups = collections.defaultdict(list)                 # (other bit width, same seed?) -> [(spearman, top-10 overlap)]
    for r in leaf:
        pair = sorted((int(r["bits_a"]), int(r["bits_b"])), reverse=True)
        if pair[0] != 32:
            continue
        same = short(r["run_a"])[1] == short(r["run_b"])[1]
        groups[(pair[1], same)].append((float(r["spearman_mean"]), float(r["top10_overlap_mean"])))
    floor = [v[0] for v in groups[(32, False)]]
    fig = plt.figure(figsize=(COLUMN, 1.86), layout="constrained")       # drawn at the width of a column
    fig.get_layout_engine().set(w_pad=0.012, h_pad=0.012)
    ax = fig.add_subplot()
    entries = []                                           # (label, value, overlap, colour, filled)
    noise = os.path.join(os.path.dirname(ATTR), "estimator_noise.json")
    if os.path.exists(noise):
        with open(noise) as handle:
            repeat = json.load(handle)["32"]
        entries.append(("one model, two estimates", repeat["spearman"], repeat["top10"], MUTED, True))
    for bits in (8, 4):
        v = groups[(bits, True)]
        entries.append((f"32 vs {bits} bit, same seed", np.mean([x[0] for x in v]), np.mean([x[1] for x in v]),
                        COLOR[bits], False))
    v = groups[(32, False)]
    entries.append(("32 vs 32 bit, different seeds", np.mean(floor), np.mean([x[1] for x in v]), INK, True))
    for bits in (8, 4, 2, 1):
        v = groups[(bits, False)]
        entries.append((f"32 vs {bits} bit, different seeds", np.mean([x[0] for x in v]), np.mean([x[1] for x in v]),
                        COLOR[bits], True))
    entries.append(("chance", 0.0, 10 / 129.2, MUTED, True))
    n = len(entries)
    ax.axvspan(np.mean(floor) - 0.02, np.mean(floor) + 0.02, color=MUTED, alpha=0.28, lw=0)
    for i, (label, value, overlap, color, filled) in enumerate(entries):
        y = n - 1 - i
        ax.plot([0, value], [y, y], color=GRID, lw=0.8, zorder=1)
        ax.plot(value, y, marker="o", ms=4.6, ls="none", mfc=color if filled else "white", mec=color, mew=1.1, zorder=3)
        before = value >= 0.9 or 0 < np.mean(floor) - 0.02 - value < 0.14      # on the right it would leave the axes, or lie on the band
        ax.text(value + (-0.035 if before else 0.035), y, f"{value:.2f}", va="center",
                ha="right" if before else "left", fontsize=SMALL, color=INK,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    ax.text(np.mean(floor) + 0.035, 0, "band: baseline \u00b10.02", ha="left", va="center", fontsize=SMALL, color=INK2)
    ax.text(0.99, 0.40, "hollow: same seed\nfilled: different seeds", transform=ax.transAxes, ha="right", va="center",
            fontsize=SMALL, color=INK2, linespacing=1.25)
    ax.set_yticks(range(n), [e[0] for e in entries][::-1])
    ax.tick_params(axis="both", labelsize=SMALL)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_ylim(-0.6, n - 0.1)
    ax.set_xlim(-0.03, 1.04)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Agreement of two explanations (rank correlation)", fontsize=7.6, labelpad=2.5)

    save(fig, "fig-agreement.pdf", exact=True)


# --------------------------------------------------------------------- biology
def fig_biology():
    data = [r for r in rows(os.path.join(ATTR, "biology_points.csv")) if r["level"] == "family"]
    present = [b for b in BITS if any(int(r["bits"]) == b for r in data)]
    fig, axes = plt.subplots(1, len(present), figsize=(DOUBLE, 1.8), sharex=True, sharey=True)
    for ax, bits in zip(np.atleast_1d(axes), present):
        seed = min(int(r["seed"]) for r in data if int(r["bits"]) == bits)
        pts = [(float(r["genome_gc"]), float(r["top_kmer_gc"])) for r in data
               if int(r["bits"]) == bits and int(r["seed"]) == seed]
        x, y = np.array(pts).T
        ax.plot([0.3, 0.74], [0.3, 0.74], color=MUTED, lw=0.8, ls=(0, (3, 2)))
        ax.plot(x, y, marker="o", ms=4, ls="none", mfc=COLOR[bits], mec="white", mew=0.6)
        ax.text(0.04, 0.95, f"$r$ = {np.corrcoef(x, y)[0, 1]:.2f}", transform=ax.transAxes, va="top", fontsize=7.5)
        ax.set_xlim(0.3, 0.74)
        ax.set_ylim(0.05, 0.97)
        panel_label(ax, f"{bits} bit")
    np.atleast_1d(axes)[0].set_ylabel("GC content of its highest-ranked 5-mers")
    fig.supxlabel("GC content of the family's genomes", fontsize=8, y=-0.06)
    save(fig, "fig-biology.pdf")


# ---------------------------------------------------------------------- gating
def fig_gating():
    gating = rows(os.path.join(EVAL, "gating.csv"))
    adaptive = rows(os.path.join(EVAL, "adaptive.csv"))
    fig, (ax, side) = plt.subplots(1, 2, figsize=(SINGLE, 2.1), sharey=True,
                                   gridspec_kw={"width_ratios": [4.2, 1], "wspace": 0.08})
    ends = []
    for bits in BITS:
        runs = sorted({r["run"] for r in gating if int(r["bits"]) == bits})
        if not runs:
            continue
        run = runs[0]
        hard = next(float(r["read_accuracy"]) for r in gating if r["run"] == run and r["regime"] == "hard")
        soft = next(float(r["read_accuracy"]) for r in gating if r["run"] == run and r["regime"] == "soft")
        curve = sorted((float(r["classifiers_per_read"]), 100 * (float(r["read_accuracy"]) - hard))
                       for r in adaptive if r["run"] == run)
        x, y = zip(*curve)
        ax.plot(x, y, color=COLOR[bits], lw=1.3, ls=LS[bits], marker="o", ms=2.4, label=f"{bits} bit")
        side.plot(0, 100 * (soft - hard), marker="s", ms=4.2, color=COLOR[bits], mec="white", mew=0.6, ls="none")
        ends.append([100 * (soft - hard), f"{bits} bit"])
    ends.sort()
    merged = []                                         # squares that coincide (within 0.05 point) share one label
    for y, text in ends:
        if merged and y - merged[-1][0] < 0.05:
            merged[-1][1].append(int(text.split()[0]))
        else:
            merged.append([y, [int(text.split()[0])]])
    labels = [[y, ", ".join(str(b) for b in sorted(bits, reverse=True)) + " bit"] for y, bits in merged]
    for i in range(1, len(labels)):
        if labels[i][0] - labels[i - 1][0] < 0.3:
            labels[i][0] = labels[i - 1][0] + 0.3
    for y, text in labels:
        side.text(0.28, y, text, fontsize=7, va="center")
    ax.set_xlim(2.93, 5.07)
    ax.set_xticks([3, 3.5, 4, 4.5, 5], ["3\nhard", "3.5", "4", "4.5", "5\ntop-2"])
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right", fontsize=6.5, handlelength=2.4, labelspacing=0.2)
    ax.set_xlabel("Networks evaluated per read (margin-adaptive)")
    ax.set_ylabel("Per-read accuracy gained over\nhard gating (percentage points)")
    side.set_xlim(-0.5, 1.6)
    side.set_xticks([0], ["30\nsoft"])
    side.spines["left"].set_visible(False)
    side.tick_params(axis="y", length=0)
    save(fig, "fig-gating.pdf")


# --------------------------------------------------------------- risk coverage
def fig_risk():
    data = [r for r in rows(os.path.join(EVAL, "risk_coverage.csv")) if r["confidence"] == "smallest gate margin"]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.0))
    ends = []
    for bits in BITS:
        runs = sorted({r["run"] for r in data if int(r["bits"]) == bits})
        if not runs:
            continue
        pts = sorted((float(r["coverage"]), 100 * float(r["accuracy_on_answered"])) for r in data if r["run"] == runs[0])
        x, y = zip(*pts)
        ax.plot(x, y, color=COLOR[bits], lw=1.3)
        ends.append([y[-1], f"{bits} bit", COLOR[bits]])
    ends.sort()
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < 4.0:
            ends[i][0] = ends[i - 1][0] + 4.0
    for y, text, _ in ends:
        ax.text(1.008, y, text, fontsize=7, va="center")
    ax.set_xlim(0.5, 1.07)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Coverage (fraction of reads classified)")
    ax.set_ylabel("Accuracy on classified reads (%)")
    save(fig, "fig-risk.pdf")


# -------------------------------------------------------------------- overview
def fig_overview():
    """Schematic of the classifier and of the study: encoding, tree with its
    gating regimes, precision ladder. Storage figures are those of the tree at
    each precision."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    fig = plt.figure(figsize=(0.84 * TEXT, 2.11))            # drawn at the width it is included at
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.6, 105.8)
    ax.set_ylim(-0.3, 39.6)
    ax.axis("off")
    dark, mid, light, faint = COLOR[32], COLOR[4], COLOR[1], "#dfe9f7"

    def box(x, y, w, h, text, fc="white", ec=AXIS, color=INK, size=7.4, lw=0.7, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.7",
                                    fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, fontweight=weight)

    def arrow(x0, y0, x1, y1, color=INK2, lw=0.8, ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                    mutation_scale=6))

    def title(x, text):
        ax.text(x, 39.3, text, fontsize=8.4, fontweight="bold", va="top", ha="left")

    # ---- (a) encoding ----
    title(0, "(a) One read")
    box(0, 25.5, 19, 4, "150-base read", fc="white")
    ax.text(9.5, 23.2, "…ACGTTGCAAC…", fontsize=SMALL, ha="center", va="center", color=INK2, family="DejaVu Sans Mono")
    arrow(9.5, 21.6, 9.5, 18.4)
    rng = np.random.default_rng(3)
    for i in range(16):
        for j in range(3):
            on = rng.random() < 0.13
            ax.add_patch(Rectangle((1.2 + i * 1.04, 13.6 + j * 1.3), 0.9, 1.1, fc=mid if on else "white",
                                   ec=AXIS, lw=0.4))
    ax.text(9.5, 11.6, "1,024 bits, one per 5-mer", fontsize=7.4, ha="center", va="center")
    ax.text(9.5, 9.2, "about 130 set per read", fontsize=SMALL, ha="center", va="center", color=INK2)

    # ---- (b) tree and gating ----
    title(25, "(b) A tree of 30 networks, one per node of the taxonomy")
    arrow(20.5, 15, 25.5, 24.5)
    box(26, 22.2, 13, 5.6, "Genome-type\nnetwork", fc=dark, ec=dark, color="white", weight="bold")
    fam_y = [29, 22.5, 16, 9.5]
    fam_fc = [faint, dark, light, faint]
    fam_tc = [INK2, "white", INK, INK2]
    for y, fc, tc in zip(fam_y, fam_fc, fam_tc):
        box(45, y, 12, 4.6, "family network", fc=fc, ec=fc if fc != faint else AXIS, color=tc, size=SMALL)
    ax.text(50.5, 6.9, "5, one per genome type", fontsize=SMALL, ha="center", color=INK2)
    arrow(39.2, 25, 44.8, 24.8, color=dark, lw=1.3)
    arrow(39.2, 24.2, 44.8, 18.6, color=mid, lw=0.9, ls=(0, (2, 1.5)))
    arrow(39.2, 25.8, 44.8, 31, color=AXIS, lw=0.6)
    arrow(39.2, 23.6, 44.8, 12, color=AXIS, lw=0.6)
    sp_y = [30.2, 25.6, 21, 16.4, 11.8, 7.2]
    sp_fc = [faint, dark, light, faint, faint, faint]
    sp_tc = [INK2, "white", INK, INK2, INK2, INK2]
    for y, fc, tc in zip(sp_y, sp_fc, sp_tc):
        box(62.5, y, 13, 3.4, "species network", fc=fc, ec=fc if fc != faint else AXIS, color=tc, size=SMALL)
    ax.text(67.3, 4.3, "24, one per family; 234 species", fontsize=SMALL, ha="center", color=INK2)
    arrow(57.2, 24.8, 62.3, 27.2, color=dark, lw=1.3)
    arrow(57.2, 24.2, 62.3, 22.8, color=mid, lw=0.9, ls=(0, (2, 1.5)))
    arrow(57.2, 18.3, 62.3, 18.1, color=AXIS, lw=0.6)
    arrow(57.2, 31.3, 62.3, 31.9, color=AXIS, lw=0.6)
    arrow(57.2, 11.8, 62.3, 13.5, color=AXIS, lw=0.6)
    arrow(57.2, 11.2, 62.3, 8.9, color=AXIS, lw=0.6)
    # gating key: how many networks a read passes through
    ax.text(25, 1.2, "Networks per read:", fontsize=SMALL, va="center", color=INK, fontweight="bold")
    key = [(dark, "-", 1.3, "hard gating: 3", 43),
           (mid, (0, (2, 1.5)), 0.9, "margin-adaptive: 3 to 5", 60),
           (AXIS, "-", 0.6, "soft gating: all 30", 83.5)]
    for color, ls, lw, text, x in key:
        ax.plot([x, x + 2.6], [1.2, 1.2], color=color, ls=ls, lw=lw)
        ax.text(x + 3.2, 1.2, text, fontsize=SMALL, va="center", color=INK2)

    # ---- (c) from reads to a call, and the precisions studied ----
    title(80, "(c) Prediction and precisions")
    box(80, 30.2, 20, 4.2, "4,000 reads of a specimen", fc="white", size=SMALL)
    arrow(90, 30, 90, 27.6)
    box(80, 21.8, 20, 5.6, "vote of the reads:\npredicted species", fc=faint, ec=AXIS, size=SMALL)
    ax.text(80, 16.6, "Trained at five precisions", fontsize=7.4, va="center", fontweight="bold")
    sizes = {32: 8.14, 8: 2.04, 4: 1.02, 2: 0.51, 1: 0.25}          # the main model, 64 x 32 units
    for i, bits in enumerate(BITS):
        y = 12.6 - i * 2.3
        width = 11.1 * sizes[bits] / sizes[32]                    # linear in the storage
        ax.add_patch(Rectangle((86.5, y), width, 1.5, fc=COLOR[bits], ec="none"))
        ax.text(85.8, y + 0.75, f"{bits} bit", fontsize=SMALL, ha="right", va="center")
        ax.text(86.5 + width + 0.6, y + 0.75, f"{sizes[bits]:g} MB", fontsize=SMALL, va="center", color=INK2)
    save(fig, "fig-overview.pdf", exact=True)


# ------------------------------------------------------------- composed trees
def fig_compose():
    """Accuracy against storage: trees whose three levels are chosen separately
    (frontier chosen on the validation fold, drawn at its test accuracy)
    against trees with one width and precision throughout."""
    path = os.path.join(ROOT, "results", "compose", "f0.csv")
    if not os.path.exists(path):
        return
    data = rows(path)
    for r in data:
        for key in ("storage_kb", "val_read", "test_read", "val_specimen", "test_specimen"):
            r[key] = float(r[key])
    data = [r for r in data if 30 <= r["storage_kb"] <= 4200]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.25), gridspec_kw={"wspace": 0.28})
    for ax, metric, label, title in zip(axes, ("specimen", "read"), ("Per-specimen accuracy (%)", "Per-read accuracy (%)"),
                                        ("(a) Specimens", "(b) Single reads")):
        # Frontier on the validation fold for this metric.
        best, frontier = -1.0, []
        for r in sorted(data, key=lambda r: (r["storage_kb"], -r[f"val_{metric}"])):
            if r[f"val_{metric}"] > best:
                best = r[f"val_{metric}"]
                frontier.append(r)
        # Test accuracy of the tree selected on the validation fold at each budget.
        x = [r["storage_kb"] for r in frontier]
        y = [100 * r[f"test_{metric}"] for r in frontier]
        ax.step(x, y, where="post", color=INK, lw=1.4, zorder=3)
        uniform = [r for r in data if r["uniform"] == "1"]
        for bits in (8, 4, 2, 1):
            pts = sorted((r["storage_kb"], 100 * r[f"test_{metric}"]) for r in uniform
                         if r["root"].endswith(f"@{bits}"))
            if pts:
                ax.plot(*zip(*pts), color=COLOR[bits], lw=0.9, ls=LS[bits], marker="o", ms=3.6, mec="white", mew=0.6,
                        zorder=4, label=f"{bits} bit")
        ax.set_xscale("log")
        ax.set_xticks([32, 64, 128, 256, 512, 1024, 2048, 4096],
                      ["32 k", "64 k", "128 k", "256 k", "512 k", "1 M", "2 M", "4 M"])
        ax.minorticks_off()
        ax.set_xlabel("Storage of the weights (bytes)")
        ax.set_ylabel(label)
        panel_label(ax, title)
    axes[0].set_ylim(85, 99.5)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend([plt.Line2D([], [], color=INK, lw=1.4)] + handles,
                   ["levels chosen separately"] + [f"uniform tree, {text}" for text in labels],
                   loc="lower right", handlelength=1.6, labelspacing=0.3)
    save(fig, "fig-compose.pdf")


if __name__ == "__main__":
    fig_overview()
    fig_faithfulness()
    fig_agreement()
    fig_biology()
    fig_gating()
    fig_risk()
    fig_compose()
