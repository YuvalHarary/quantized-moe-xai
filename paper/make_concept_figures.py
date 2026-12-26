#!/usr/bin/env python3
"""
Explanatory figures: what the study does, shown on real numbers where it can be.

    /path/to/envs/plot/bin/python paper/make_concept_figures.py

  concept-example.pdf    one real read explained by three networks
  concept-agreement.pdf  the networks as a map: who agrees with whom
  concept-quantize.pdf   what 32, 4, 2 and 1 bit do to a layer's weights
                         (illustration on synthetic weights, labelled as such)
  concept-gating.pdf     which networks each gating regime evaluates
  concept-size.pdf       tree sizes against the MobileViT family, with the
                         accuracy measured so far
  concept-tradeoff.pdf   accuracy against modelled energy per read on the
                         target core, for every model trained
  fig-forwarding.pdf     edge node: specimens forwarded against the accuracy
                         on the specimens retained
"""

import collections
import csv
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle   # noqa: E402

from make_figures import (AXIS, COLOR, DOUBLE, GRID, INK, INK2, MUTED, ROOT, SINGLE, SMALL, TEXT, rows, save)  # noqa: E402

ATTR_DIR = os.path.join(ROOT, "results", "attribution_h64x32")           # the main model: 64 x 32 units
POS, NEG = "#2a78d6", "#e34948"            # supports / opposes the true species
NEG_INK = "#6e1212"                        # outline and hatch of the opposing bars, which set them apart in grey


def kmer_name(index):
    return "".join("ACGT"[(index >> (2 * (4 - i))) & 3] for i in range(5))


def species_names():
    with open(os.path.join(ROOT, "data", "manifests", "genome_manifest.csv")) as handle:
        return sorted({r["species"] for r in csv.DictReader(handle)})


# ------------------------------------------------------------- worked example
def fig_example(species="Lentivirus humimdef1", common="HIV-1", pick=0, top=8):
    """One read explained by four networks trained separately: two at 32 bit, one at 4 bit, one at 1 bit."""
    runs = [("b32_f0_s0_p0", "32-bit"), ("b32_f0_s1_p0", "32-bit, retrained"),
            ("b4_f0_s1_p0", "4-bit"), ("b1_f0_s1_p0", "1-bit")]
    data = []
    for name, _ in runs:
        path = os.path.join(ATTR_DIR, name + ".npz")
        if not os.path.exists(path):
            print("skip concept-example: missing", path)
            return
        data.append(np.load(path))
    def rank(v):
        order = np.argsort(v)
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        return r

    # A typical read, not a flattering one: among the reads that all four networks assign to the true
    # species with probability above one half, the read whose three agreements with the first network
    # are closest to their means over all reads.
    leaf = [d["phi"].sum(2) for d in data]
    sure = np.all([np.exp(d["f_full"].sum(1)) > 0.5 for d in data], axis=0)
    rhos = np.full((len(leaf[0]), 3), np.nan)
    for r in range(len(leaf[0])):
        m = leaf[0][r] != 0
        for j in range(3):
            rhos[r, j] = np.corrcoef(rank(leaf[0][r][m]), rank(leaf[j + 1][r][m]))[0, 1]
    distance = ((rhos - np.nanmean(rhos, axis=0)) ** 2).sum(1)
    distance[~sure] = np.inf
    row = int(np.nanargmin(distance))
    assert all(int(d["read_index"][row]) == int(data[0]["read_index"][row]) for d in data), "not the same read"
    common = species_names()[int(data[0]["labels"][row, 2])]
    phis = [d["phi"][row].sum(1) for d in data]
    probs = [float(np.exp(d["f_full"][row].sum())) for d in data]
    present = np.abs(np.stack(phis)).sum(0) > 0
    first_top = set(np.argsort(-np.abs(phis[0]))[:top])

    # Means over all reads and all pairs of separately trained networks, from the agreement table.
    pooled = collections.defaultdict(list)
    for r in rows(os.path.join(ATTR_DIR, "analysis_f0", "agreement.csv")):
        if r["level"] == "leaf" and r["run_a"].split("_")[2] != r["run_b"].split("_")[2]:
            pooled[tuple(sorted((int(r["bits_a"]), int(r["bits_b"])), reverse=True))].append(float(r["spearman_mean"]))
    means = [np.mean(pooled[(32, 32)]), np.mean(pooled[(32, 4)]), np.mean(pooled[(32, 1)])]
    # Every panel shows the same eight 5-mers, the strongest of the first network, in the same order:
    # were two networks to explain the read alike, their panels would look alike.
    order = np.argsort(-np.abs(phis[0]))[:top][::-1]
    ranks = [len(phi[present]) - rank(np.abs(phi[present])) for phi in phis]      # 1 = strongest, among the present 5-mers
    where = {int(k): i for i, k in enumerate(np.nonzero(present)[0])}
    fig = plt.figure(figsize=(0.94 * TEXT, 2.83))            # drawn at the width it is included at
    grid = fig.add_gridspec(1, len(runs) + 2, width_ratios=[1] * len(runs) + [0.3, 1.5], wspace=0.12,
                            left=0.061, right=0.924, top=0.892, bottom=0.214)
    axes = [fig.add_subplot(grid[0, 0])]
    axes += [fig.add_subplot(grid[0, k], sharey=axes[0]) for k in range(1, len(runs))]
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    limit = max(np.abs(p[order]).max() for p in phis) * 1.45
    summary = []
    for k, (ax, phi, prob, (_, title)) in enumerate(zip(axes, phis, probs, runs)):
        colors = [POS if phi[i] > 0 else NEG for i in order]
        bars = ax.barh(range(top), phi[order], color=colors, height=0.68)
        for bar, i in zip(bars, order):
            if not phi[i] > 0:                                # hatched and outlined: the two signs differ without color
                bar.set(hatch="//////", edgecolor=NEG_INK, linewidth=0.5, hatch_linewidth=0.5)
        for y, i in enumerate(order):
            ax.text(limit * 0.98, y, f"#{int(ranks[k][where[int(i)]])}", ha="right", va="center", fontsize=SMALL, color=INK2)
        ax.set_yticks(range(top), [kmer_name(i) for i in order], family="DejaVu Sans Mono", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=8)
        ax.axvline(0, color=AXIS, lw=0.6)
        ax.set_xlim(-limit * 0.55, limit)
        ax.grid(axis="y", visible=False)
        rho = float(np.corrcoef(rank(phis[0][present]), rank(phi[present]))[0, 1])
        summary.append((title, rho, prob))
        ax.set_title(("(a)  " if k == 0 else "") + title, loc="left", fontsize=8.4, fontweight="bold", pad=14)
        note = "its 8 highest-ranked" if k == 0 else f"this read: {rho:.2f}"
        ax.text(0.0, 1.03, note, transform=ax.transAxes, fontsize=7.3, color=INK2, va="bottom")

    # (b) The same three agreements for every explained read: the finding, not one example of it.
    ax = fig.add_subplot(grid[0, -1])
    edges = np.linspace(-0.2, 1.0, 41)
    centres = (edges[1:] + edges[:-1]) / 2
    styles = [("32-bit, retrained", COLOR[32], "-", 1.9), ("4-bit", COLOR[4], "--", 1.5), ("1-bit", COLOR[1], "-", 1.5)]
    for j, (label, color, ls, lw) in enumerate(styles):
        values = rhos[:, j][~np.isnan(rhos[:, j])]
        share = np.histogram(values, edges)[0] / len(values) * 100
        ax.plot(centres, share, color=color, ls=ls, lw=lw, label=f"{label}: {values.mean():.2f}")
        ax.plot([rhos[row, j]], [-0.6], marker="^", ms=4.5, color=color, clip_on=False, zorder=5)
    ax.set_xlim(-0.2, 1.0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.6)
    ax.set_xlabel("Agreement with the first 32-bit model\n(▲, in the color of the curve: the read shown in (a))", fontsize=7.9)
    ax.set_ylabel("Reads (%) per 0.03 bin", fontsize=7.9)
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.tick_params(labelsize=8)
    ax.set_title(f"(b)  All {len(rhos):,} reads", loc="left", fontsize=8.4, fontweight="bold", pad=14)
    ax.legend(loc="upper left", title=f"Mean over {len(rhos):,} reads", title_fontsize=SMALL, fontsize=SMALL, frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.95, handlelength=1.8, borderaxespad=0.2, labelspacing=0.25)
    # The axis title of (a), level with that of (b).
    fig.canvas.draw()
    level = ax.xaxis.label.get_window_extent().y1 / fig.bbox.height
    left, right = axes[0].get_position().x0, axes[-1].get_position().x1
    fig.text((left + right) / 2, level, "Contribution of the 5-mer to the log-probability of the true species\n"
             f"(Shapley value, in nats); #: its rank among the read's {int(present.sum())} 5-mers",
             fontsize=7.9, ha="center", va="top", color=INK)
    print(f"concept-example: one read of {common}, {int(present.sum())} distinct 5-mers; pooled means", np.round(means, 3), summary)
    save(fig, "concept-example.pdf", exact=True)


# ------------------------------------------------------------- agreement map
def fig_agreement_map():
    leaf = [r for r in rows(os.path.join(ATTR_DIR, "analysis_f0", "agreement.csv")) if r["level"] == "leaf"]

    def mean(select):
        values = [float(r["spearman_mean"]) for r in leaf if select(r)]
        return (sum(values) / len(values), len(values)) if values else (None, 0)

    differ = lambda r: r["run_a"].split("_")[2] != r["run_b"].split("_")[2]        # different seed
    pair = lambda a, b: (lambda r: {r["bits_a"], r["bits_b"]} == {str(a), str(b)} and differ(r))
    floor32, n32 = mean(lambda r: r["bits_a"] == "32" and r["bits_b"] == "32")
    floor1, n1 = mean(lambda r: r["bits_a"] == "1" and r["bits_b"] == "1")
    v8, _ = mean(pair(32, 8))
    v4, _ = mean(pair(32, 4))
    v2, _ = mean(pair(32, 2))
    cross, ncross = mean(lambda r: {r["bits_a"], r["bits_b"]} == {"32", "1"})

    fig, ax = plt.subplots(figsize=(DOUBLE, 2.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def group(x, y, w, h, title):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=1.2",
                                    fc="#f4f7fc", ec=AXIS, lw=0.7, zorder=0))
        ax.text(x + 1.5, y + h - 1.2, title, fontsize=7.5, fontweight="bold", va="top", zorder=4)

    def node(x, y, text, color, light=False):
        ax.add_patch(FancyBboxPatch((x - 5.2, y - 2.1), 10.4, 4.2, boxstyle="round,pad=0.02,rounding_size=0.8",
                                    fc=color, ec=color, lw=0.7, zorder=2))
        ax.text(x, y, text, ha="center", va="center", fontsize=7, color=INK if light else "white", zorder=3)

    def link(x0, y0, x1, y1, value, width, ls="-", dy=1.3, dx=0.0):
        if value is None:
            return
        ax.plot([x0, x1], [y0, y1], color=INK2, lw=width, ls=ls, solid_capstyle="round", zorder=1)
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                fontweight="bold", bbox=dict(fc="white", ec="none", pad=0.6), zorder=4)

    group(2, 3, 54, 31, "32, 8, 4 bit: close to the agreement of two 32-bit trainings")
    node(14, 25, "32 bit, A", COLOR[32]); node(14, 10, "32 bit, B", COLOR[32])
    node(42, 25, "8 bit", COLOR[8]); node(42, 10, "4 bit", COLOR[4])
    link(14, 22.9, 14, 12.1, floor32, 2.6, dx=-4.2, dy=0)
    link(19.2, 10.9, 36.8, 24.1, v8, 2.6, dy=2.0, dx=-2.0)
    link(19.2, 10, 36.8, 10, v4, 2.5)
    group(70, 3, 28, 31, "1 bit: agree with each other")
    node(84, 25, "1 bit, A", COLOR[1], light=True); node(84, 10, "1 bit, B", COLOR[1], light=True)
    link(84, 22.9, 84, 12.1, floor1, 3.0, dx=4.2, dy=0)
    link(47.2, 25, 78.8, 25, cross, 1.0, ls=(0, (2, 2)), dy=1.6)
    ax.text(63, 20.6, "but not with\nfull precision", ha="center", va="top", fontsize=7, color=INK2)
    ax.text(2, 0.6, "Numbers: rank agreement between the explanations two networks give of the same reads "
                    "(1 = identical). Line width follows agreement. Networks joined by a line differ in training seed.",
            fontsize=6.8, color=INK2, va="bottom")
    save(fig, "concept-agreement.pdf")


# ---------------------------------------------------------------- quantization
def fig_quantize():
    rng = np.random.default_rng(1)
    weights = rng.normal(0, 0.035, 60000)
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 1.7), sharey=True)
    for ax, bits in zip(axes, (32, 4, 2, 1)):
        if bits == 32:
            ax.hist(weights, bins=90, color=COLOR[32], lw=0)
            note = "any value"
        else:
            qn, qp = (-1, 1) if bits == 1 else (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
            step = 2 * np.abs(weights).mean() / np.sqrt(max(qp, 1))
            if bits == 1:
                codes = np.where(weights > 0, 1, -1)
                levels, values = np.unique(codes, return_counts=True)
                positions = levels * np.abs(weights).mean()
            else:
                codes = np.clip(np.round(weights / step), qn, qp)
                levels, values = np.unique(codes, return_counts=True)
                positions = levels * step
            ax.bar(positions, values, width=0.004 if bits > 2 else 0.006, color=COLOR[bits], lw=0)
            note = f"{len(levels)} values"
        ax.set_title(f"{bits} bit", loc="left", fontsize=8, fontweight="bold")
        ax.text(0.97, 0.93, note, transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
        ax.set_xlim(-0.13, 0.13)
        ax.set_xticks([-0.1, 0, 0.1])
        ax.set_yticks([])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
    fig.supxlabel("Value of a weight (illustration on synthetic weights)", fontsize=8, y=-0.08)
    save(fig, "concept-quantize.pdf")


# ---------------------------------------------------------------------- gating
def fig_gating_concept():
    regimes = [("Hard", "3 networks", {"r": 1, "f": [1], "s": [1]}),
               ("Margin-adaptive", "3 to 5 networks", {"r": 1, "f": [1, 2], "s": [1], "adaptive": True}),
               ("Top-2", "5 networks", {"r": 1, "f": [1, 2], "s": [1, 2]}),
               ("Soft", "all 30 networks", {"r": 1, "f": [0, 1, 2, 3], "s": [0, 1, 2, 3, 4]})]
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 1.9))
    for ax, (name, cost, on) in zip(axes, regimes):
        ax.set_xlim(0, 30)
        ax.set_ylim(0, 22)
        ax.axis("off")

        def node(x, y, active, dashed=False):
            fc = COLOR[32] if active and not dashed else (COLOR[1] if active else "white")
            ax.add_patch(FancyBboxPatch((x, y), 5.4, 2.2, boxstyle="round,pad=0.02,rounding_size=0.5",
                                        fc=fc, ec=COLOR[32] if active else AXIS, lw=0.7,
                                        ls=(0, (2, 1.5)) if dashed else "-"))
        fam_y = [16.5, 12.5, 8.5, 4.5]
        sp_y = [17.2, 14, 10.8, 7.6, 4.4]
        node(1, 10.5, True)
        for i, y in enumerate(fam_y):
            active = i in on["f"]
            dashed = on.get("adaptive", False) and i == 2
            node(12, y, active, dashed)
            ax.plot([6.4, 12], [11.6, y + 1.1], color=COLOR[32] if active else AXIS, lw=1.0 if active else 0.5,
                    ls=(0, (2, 1.5)) if dashed else "-", zorder=0)
        for i, y in enumerate(sp_y):
            active = i in on["s"]
            node(23, y, active)
            src = fam_y[min(i, 3)] if name == "Soft" else fam_y[1 if i <= 1 else 2]
            ax.plot([17.4, 23], [src + 1.1, y + 1.1], color=COLOR[32] if active else AXIS,
                    lw=1.0 if active else 0.5, zorder=0)
        ax.text(0.5, 21.6, name, fontsize=8, fontweight="bold", va="top")
        ax.text(0.5, 3.6 if name == "Margin-adaptive" else 1.6, cost, fontsize=7.5, color=INK2, va="top")
    axes[1].text(9.5, 1.6, "second branch only when unsure", fontsize=6.6, color=INK2, va="top")
    fig.subplots_adjust(wspace=0.05)
    save(fig, "concept-gating.pdf")


# ------------------------------------------------------------------------ size
def fig_size():
    # MobileViT parameter counts as reported for its three sizes.
    references = [("MobileViT-S", 5.6), ("MobileViT-XS", 2.3), ("MobileViT-XXS", 1.3)]
    measured = {}
    for path in glob.glob(os.path.join(ROOT, "results", "runs", "gtype-family-species_b*_f0_s0*.json")):
        match = re.search(r"_b(\d+)_f0_s0(_h\d+x\d+)?\.json$", path)
        if not match:
            continue
        with open(path) as handle:
            r = json.load(handle)
        hidden = tuple(r["hidden"])
        measured.setdefault(hidden, {})[r["bits"]] = (r["weight_bits"] / r["bits"] / 1e6,
                                                     100 * r["per_specimen"]["hard_leaf"],
                                                     100 * r["per_read"]["hard_leaf"])
    trees = sorted(measured, key=lambda h: -h[0] * h[1])
    fig, (left, right) = plt.subplots(1, 2, figsize=(DOUBLE, 2.3), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.32})

    labels, values, colors = [], [], []
    for name, millions in references:
        labels.append(name); values.append(millions); colors.append(MUTED)
    for hidden in trees:
        any_bits = next(iter(measured[hidden].values()))
        labels.append(f"Tree, {hidden[0]} x {hidden[1]}"); values.append(any_bits[0]); colors.append(COLOR[4])
    order = np.argsort(values)
    left.barh(range(len(order)), [values[i] for i in order], color=[colors[i] for i in order], height=0.62)
    left.set_yticks(range(len(order)), [labels[i] for i in order])
    for y, i in enumerate(order):
        left.text(values[i] * 1.08, y, f"{values[i]:.1f} M", va="center", fontsize=7, color=INK2)
    left.set_xscale("log")
    left.set_xlim(0.7, 90)
    left.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    left.set_xticks([], minor=True)
    left.axvline(5.6, color=INK2, lw=0.8, ls=(0, (3, 2)))
    left.text(6.1, -0.42, "your upper bound", fontsize=7, color=INK2, va="bottom")
    left.set_xlabel("Weights (millions)")
    left.grid(axis="y", visible=False)
    left.set_title("(a) Size", loc="left", fontsize=8, fontweight="bold")

    for bits in (32, 8, 4, 2, 1):
        pts = sorted((measured[h][bits][0], measured[h][bits][1]) for h in trees if bits in measured[h])
        if pts:
            x, y = zip(*pts)
            right.plot(x, y, color=COLOR[bits], lw=1.3, marker="o", ms=3.6, label=f"{bits} bit")
    right.set_xscale("log")
    right.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    right.set_xticks([], minor=True)
    right.axvline(5.6, color=INK2, lw=0.8, ls=(0, (3, 2)))
    right.set_xlabel("Weights (millions)")
    right.set_ylabel("Specimens correct (%)")
    right.legend(loc="lower right", ncol=2, handlelength=1.2, columnspacing=0.8)
    right.set_title("(b) Accuracy against size, fold 0", loc="left", fontsize=8, fontweight="bold")
    save(fig, "concept-size.pdf")


# ------------------------------------------------------------------ trade-off
def fig_tradeoff():
    """Specimens correct against calculated energy per read on the HAMSA-DI core: one curve through the
    network sizes at 4 bit and one at 1 bit, every point labelled with its size. Drawn at the size it is
    printed, so that the lettering is not scaled down. Accuracy is the mean over the folds trained (seed 0);
    the trees at 8 and 2 bit and the linear tree are in the table, not here."""
    import matplotlib.patheffects as pe
    path = os.path.join(ROOT, "results", "energy_model.csv")
    if not os.path.exists(path):
        print("skip concept-tradeoff: run src/energy_model.py first")
        return
    tags = {"32x32": "_h32x32", "64x32": "_h64x32", "128x64": "_h128x64", "256x64": "_h256x64", "512x128": "_h512x128",
            "1024x128": ""}
    data = [r for r in rows(path) if int(r["trunk"]) == 0 and r["model"] in tags and int(r["bits"]) in (4, 1)]
    for r in data:
        found = []
        for fold in range(5):
            run = os.path.join(ROOT, "results", "runs", f"gtype-family-species_b{r['bits']}_f{fold}_s0{tags[r['model']]}.json")
            if os.path.exists(run):
                with open(run) as handle:
                    found.append(100 * json.load(handle)["per_specimen"]["hard_leaf"])
        r["y"], r["x"], r["n"] = float(np.mean(found)), float(r["microjoule_hard"]), len(found)
        r["sd"] = float(np.std(found, ddof=1)) if len(found) > 1 else 0.0
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    style = {4: ("s", COLOR[32], "4 bit"), 1: ("D", "#d9822b", "1 bit")}
    from matplotlib.lines import Line2D
    handles = []
    for bits, (marker, color, label) in style.items():
        pts = sorted((r for r in data if int(r["bits"]) == bits), key=lambda r: r["x"])
        for a, b in zip(pts[:-1], pts[1:]):
            both_full = a["n"] == 5 and b["n"] == 5
            ax.plot([a["x"], b["x"]], [a["y"], b["y"]], color=color, lw=1.2, ls="-" if both_full else (0, (1.2, 1.6)), zorder=2)
        for r in pts:
            full = r["n"] == 5
            ax.errorbar(r["x"], r["y"], yerr=r["sd"] if full else None, fmt=marker, color=color, ms=4.4, mew=0.8,
                        mec=color, mfc=color if full else "white", elinewidth=0.8, capsize=1.6, zorder=3)
            name = r["model"].replace("x", r"$\times$")
            above = bits == 4
            if (r["model"], bits) == ("64x32", 4):
                name += "\n(main)"
            # label offsets in points, set by hand for the column-width figure: 4 bit above, 1 bit below right
            dx, dy, ha = (0, 9, "center") if above else (5, -4, "left")
            if (r["model"], bits) == ("256x64", 1):
                dx, dy, ha = 7, -3, "left"                                 # right of the whisker of this marker
            if r["model"] == "512x128":
                dx, ha = (-7, "center") if above else (-4, "center")
                dy = 9 if above else -9
            if r["model"] == "1024x128":
                dx, ha = (5, "center") if above else (9, "center")
                dy = 9 if above else -9
            ax.annotate(name, (r["x"], r["y"]), textcoords="offset points", xytext=(dx, dy),
                        ha=ha, va="bottom" if above else "top", fontsize=6.6, color=color, linespacing=1.0,
                        fontweight="bold" if (r["model"], bits) == ("64x32", 4) else "normal",
                        path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
        handles.append(Line2D([], [], color=color, marker=marker, ms=4.4, mec=color, mfc=color, lw=1.2, label=label))
    handles.append(Line2D([], [], color=INK2, marker="s", ms=4.4, mec=INK2, mfc="white", lw=0, label="fewer than 5 folds"))
    main = next(r for r in data if r["model"] == "64x32" and int(r["bits"]) == 4)
    rival = next(r for r in data if r["model"] == "256x64" and int(r["bits"]) == 1)
    ax.plot([main["x"], rival["x"]], [main["y"], rival["y"]], color=INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
    handles.append(Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 2)), label="equal storage (1 MB)"))
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 40], ["0.5", "1", "2", "5", "10", "20", "40"])
    ax.set_xticks([], minor=True)
    ax.set_xlim(0.3, 62)
    ax.set_ylim(91, 100)
    ax.tick_params(labelsize=7)
    # the on-chip tree: the composition of fold 0 on every fold (energy from results/onchip_tree_folds.csv)
    chip = next(b for b in rows(os.path.join(ROOT, "results", "onchip_tree_folds.csv"))
                if b["selection"].startswith("composition") and b["fold"] == "mean")
    cx = float(chip["microjoule_per_read"])
    # its accuracy over all 4,000 reads of a specimen, as for the other models of the figure
    full = next(r for r in rows(os.path.join(ROOT, "results", "forwarding", "curve_fixed_all_reads.csv"))
                if r["model"] == "mixed96kB" and float(r["target"]) == 0.0)
    cy, csd = float(full["accuracy_kept"]), float(full["accuracy_kept_sd"])
    ax.errorbar(cx, cy, yerr=csd, fmt="*", color="#2e7d5b", ms=8.5, mew=0.6, mec="#2e7d5b", elinewidth=0.8, capsize=1.6, zorder=4)
    ax.annotate("on-chip\ntree", (cx, cy), textcoords="offset points", xytext=(7, 1), ha="left",
                va="bottom", fontsize=6.6, color="#2e7d5b", fontweight="bold", linespacing=1.0,
                path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    ax.set_xlabel("Energy per read (\u00b5J)", fontsize=7.6)
    ax.set_ylabel("Specimens correct (%)", fontsize=7.6)
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=6.8, handlelength=2.0)
    save(fig, "concept-tradeoff.pdf")


def fig_forwarding():
    """Edge node: share of the test specimens forwarded against the accuracy on the specimens retained, with the
    threshold on the vote margin fixed on the validation specimens (results/forwarding/curve.csv, written by
    src/forwarding_curve.py; mean over five folds). Markers: the threshold at the 5% quantile, with the standard
    deviation over the folds."""
    from matplotlib.lines import Line2D
    path = os.path.join(ROOT, "results", "forwarding", "curve.csv")
    if not os.path.exists(path):
        print("skip fig-forwarding: run src/forwarding_curve.py first")
        return
    data = rows(path)
    # the on-chip tree votes over all 4,000 reads of a specimen, as the main model does
    # (one composition on every fold: results/forwarding/curve_fixed_all_reads.csv)
    full = rows(os.path.join(ROOT, "results", "forwarding", "curve_fixed_all_reads.csv"))
    data = [r for r in data if r["model"] != "mixed96kB"] + [r for r in full if r["model"] == "mixed96kB"]
    style = [("main@32", "main model, 32 bit", INK2, (0, (3, 2)), 0.9, None),
             ("main@4", "main model, 4 bit", COLOR[32], "-", 1.4, "s"),
             ("mixed96kB", "on-chip tree", "#2e7d5b", "-", 1.4, "*"),
             ("main@1", "main model, 1 bit", "#d9822b", "-", 1.4, "D")]
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    handles = []
    for model, label, color, ls, lw, marker in style:
        pts = [r for r in data if r["model"] == model and float(r["target"]) <= 0.1]
        ax.plot([float(r["forwarded"]) for r in pts], [float(r["accuracy_kept"]) for r in pts], color=color, lw=lw, ls=ls,
                zorder=3 if model == "main@32" else 2)
        if marker:
            at = next(r for r in pts if abs(float(r["target"]) - 0.05) < 1e-9)
            ax.errorbar(float(at["forwarded"]), float(at["accuracy_kept"]), yerr=float(at["accuracy_kept_sd"]), fmt=marker,
                        color=color, ms=8.0 if marker == "*" else 4.4, mew=0.6, mec=color, elinewidth=0.8, capsize=1.6, zorder=4)
        handles.append(Line2D([], [], color=color, lw=lw, ls=ls, marker=marker, ms=7.0 if marker == "*" else 4.4,
                              mec=color, mfc=color, label=label))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(93, 100)
    ax.set_xticks(range(0, 11, 2))
    ax.tick_params(labelsize=7)
    ax.set_xlabel("Specimens forwarded (%)", fontsize=7.6)
    ax.set_ylabel("Retained specimens correct (%)", fontsize=7.6)
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=6.8, handlelength=2.2)
    save(fig, "fig-forwarding.pdf")


def fig_specimen_energy():
    """Specimen accuracy against the energy of classifying a specimen with n reads, for the tree and for single
    4-bit networks trained with 1 and 10 times the steps (mean of folds 0 and 1). Energy per read from the energy
    model; n = 1 ... 4000 reads."""
    import sys
    import matplotlib.patheffects as pe
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import energy_model as em
    vote = os.path.join(ROOT, "results", "flat_long", "vote.csv")
    if not os.path.exists(vote):
        print("skip fig-specimen-energy: run src/flat_vote.py first")
        return
    curves = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(vote)):
        curves[(r["hidden"], int(r["steps"]) // 9000)][int(r["reads"])].append(100 * float(r["specimen_accuracy"]))
    tree = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(ROOT, "results", "reads_per_specimen_h64x32.csv"))):
        if r["bits"] == "4" and r["seed"] == "0" and int(r["fold"]) in (0, 1):
            tree[int(r["reads"])].append(100 * float(r["specimen_accuracy"]))
    fig, ax = plt.subplots(figsize=(SINGLE, 2.5))
    uj_tree = 1.41

    def draw(curve, uj, **kw):
        ns = sorted(curve)
        ax.plot([n * uj / 1000 for n in ns], [np.mean(curve[n]) for n in ns], **kw)

    singles = [("1744x128", 10, "#7a4a1d", "-", "single $1744\\times128$, 10$\\times$ steps"),
               ("1744x128", 1, "#7a4a1d", ":", "single $1744\\times128$, 1$\\times$ steps"),
               ("1024x128", 10, "#d9822b", "-", "single $1024\\times128$, 10$\\times$ steps"),
               ("512x128", 10, "#e9b27a", "-", "single $512\\times128$, 10$\\times$ steps")]
    handles = []
    draw(tree, uj_tree, color=COLOR[32], lw=1.9, marker="s", ms=3.2, zorder=3)
    handles.append(plt.Line2D([], [], color=COLOR[32], lw=1.9, marker="s", ms=3.2, label="tree $64\\times32$ (30 networks)"))
    for hidden, mult, color, ls, label in singles:
        h = [int(x) for x in hidden.split("x")]
        uj = em.cycles_of(em.network_operations(h, 234, 4), 4) * em.PJ_PER_CYCLE * 1e-6
        mk = {"1744x128": "o", "1024x128": "^", "512x128": "D"}[hidden] if mult == 10 else "o"
        draw(curves[(hidden, mult)], uj, color=color, ls=ls, lw=1.3, marker=mk, ms=2.8, zorder=2)
        handles.append(plt.Line2D([], [], color=color, ls=ls, lw=1.3, marker=mk, ms=2.8, label=label))
    for level in (95, 97, 97.5):
        ax.axhline(level, color=MUTED, lw=0.5, ls=(0, (1, 2)), zorder=1)
    for n in (1, 10, 100, 1000, 4000):
        if n in tree and np.mean(tree[n]) >= 85:
            above = n >= 100
            ax.annotate(f"{n:,}", (n * uj_tree / 1000, np.mean(tree[n])), xytext=(0, 6) if above else (7, -2), textcoords="offset points",
                        fontsize=6.4, color=COLOR[32], ha="center" if above else "left", va="bottom" if above else "top",
                        path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    ax.set_xscale("log")
    ax.set_xlim(8e-4, 120)
    ax.set_ylim(85, 100)
    ax.set_yticks([85, 90, 95, 97, 100])
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    ax.text(9e-4, 95.05, "95%", fontsize=6.2, color=INK2, va="bottom")
    ax.text(9e-4, 97.55, "97.5%", fontsize=6.2, color=INK2, va="bottom")
    ax.set_xlabel("Energy per specimen (mJ), by the number of reads used")
    ax.set_ylabel("Specimens correct (%)")
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=6.8, handlelength=2.2, labelspacing=0.3,
              title="4-bit, folds 0 and 1", title_fontsize=6.8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    save(fig, "fig-specimen-energy.pdf")


# -------------------------------------------------------------------- platform
def fig_platform():
    """The fabricated target chip and the classifier's place on it. The annotated layout and the
    photograph of the packaged die are reproduced from Kra et al. (IEEE TCAS-I, 2024), as are the
    measured figures; the orange tags and the steps of a read are of this work."""
    import matplotlib.image as mpimg
    fig = plt.figure(figsize=(DOUBLE, 2.75))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.22, 0.92, 1.18], wspace=0.06)
    core, ours = COLOR[32], "#fbe9d7"

    # (a) the annotated layout, with the parts of the classifier
    ax = fig.add_subplot(grid[0])
    if not os.path.exists(os.path.join(ROOT, "paper", "figs", "hamsa", "sansa-layout.png")):
        print("skip fig-platform: run scripts/extract_hamsa_figures.sh first (the chip pictures are not stored)")
        plt.close(fig)
        return
    layout = mpimg.imread(os.path.join(ROOT, "paper", "figs", "hamsa", "sansa-layout.png"))
    ax.imshow(layout, interpolation="none")
    ax.axis("off")
    h, w = layout.shape[:2]
    # the second ("exploratory") core holds the weights in its data memory and classifies; the first explains
    for (x, y), text in (((0.36, 0.905), "explanation"), ((0.71, 0.475), "classification, weights")):
        ax.text(x * w, y * h, text, fontsize=7.0, color="#8a4b12", ha="center", va="center", fontweight="bold",
                bbox=dict(fc=ours, ec="#e3b98f", lw=0.6, boxstyle="round,pad=0.22"))
    ax.set_title("(a) Sansa test chip: annotated layout", loc="left", fontsize=8, fontweight="bold", pad=4)

    # (b) the packaged die and what was measured on it
    ax = fig.add_subplot(grid[1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    inset = ax.inset_axes([0.14, 0.44, 0.72, 0.56])
    inset.imshow(mpimg.imread(os.path.join(ROOT, "paper", "figs", "hamsa", "sansa-package.jpg")), interpolation="none")
    inset.axis("off")
    ax.set_title("(b) Packaged die", loc="left", fontsize=8, fontweight="bold", pad=4)
    ax.text(0.3, 4.1, "Specifications and measurements", fontsize=7.3, fontweight="bold", va="top")
    ax.text(0.3, 3.3, "16 nm, 2 mm $\\times$ 2 mm die, two cores\n1 GHz at 0.8 V; runs from 0.65 V\n"
                      "48.3 pJ per clock cycle at about\n300 MHz (CoreMark; core with\n64 kB + 32 kB memories)",
            fontsize=7.0, color=INK2, va="top", linespacing=1.32)

    # (c) one read, step by step
    ax = fig.add_subplot(grid[2])
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 42)
    ax.axis("off")
    ax.set_title("(c) One read: 29,200 cycles $\\times$ 48.3 pJ = 1.4 µJ", loc="left", fontsize=7.6, fontweight="bold", pad=4)
    steps = [("1", "Encode  (860 cycles)", "150 bases to a 1,024-bit vector;\nlist its set bits (about 130)"),
             ("2", "First layer  (22,500)", "add the weight columns of the\nset bits, four bytes per instruction"),
             ("3", "Requantize  (720)", "multiply, shift and clip per neuron\n(one comparison at 1 bit)"),
             ("4", "Next layers  (5,100)", "byte dot products, four per instruction\n(XNOR and bit count at 1 bit)"),
             ("5", "Decide  (20)", "largest score picks the branch;\ncycle counts are totals over the 3 levels")]
    for i, (number, name, detail) in enumerate(steps):
        y = 37.5 - i * 8.3
        ax.add_patch(plt.Circle((3.2, y), 1.7, fc=core, ec=core))
        ax.text(3.2, y, number, ha="center", va="center", fontsize=7, color="white", fontweight="bold")
        ax.text(6.6, y + 1.2, name, fontsize=7.3, fontweight="bold", va="center")
        ax.text(6.6, y - 2.6, detail, fontsize=7.0, color=INK2, va="center", linespacing=1.2)
        if i < len(steps) - 1:
            ax.plot([3.2, 3.2], [y - 2.0, y - 6.3], color=AXIS, lw=0.9)
    save(fig, "fig-platform.pdf")


def fig_system():
    """The chip as a node of a distributed pipeline: what stays on the node, what goes to the
    server and what comes back. The chip box gives the modeled energy per read of the two trees of the paper:
    the 4-bit main model (1 MB, for a core with 1 MB of memory) and the best tree within the 96 kB on-chip memory."""
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 37)
    ax.axis("off")
    pale, core, mem, ours = "#eef2f8", COLOR[32], COLOR[4], "#fbe9d7"

    def box(x, y, w, h, text, fc, tc=INK, ec=None, size=6.8, weight="normal", lw=0.7, spacing=1.3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.7", fc=fc, ec=ec or AXIS, lw=lw))
        if text:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=tc, fontweight=weight,
                    linespacing=spacing)

    def arrow(x0, y0, x1, y1, color=INK2):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.9,
                                                        "shrinkA": 0, "shrinkB": 0, "mutation_scale": 8})

    # ---- the edge nodes (several, one drawn in full) ----
    for shift in (1.6, 0.8):
        ax.add_patch(FancyBboxPatch((0.5 + shift, 3 + shift), 52, 30, boxstyle="round,pad=0.02,rounding_size=1.2",
                                    fc="white", ec=AXIS, lw=0.7))
    ax.add_patch(FancyBboxPatch((0.5, 3), 52, 30, boxstyle="round,pad=0.02,rounding_size=1.2", fc=pale, ec=AXIS, lw=0.9))
    ax.text(2, 31.9, "Edge node, one of many", fontsize=8, fontweight="bold", va="top")
    ax.text(2, 28.9, "isolate or enriched sample", fontsize=6.9, color=INK2, va="top")
    box(1.6, 12.5, 8.9, 9, "Sequencer", "white", INK2)
    arrow(10.5, 17, 14.3, 17)
    ax.text(12.4, 18.4, "reads", fontsize=6.8, color=INK2, ha="center")
    box(14.3, 5.2, 37.0, 22.0, "", "white")
    ax.text(15.4, 26.2, "Sansa RISC-V SoC, 16 nm, silicon-proven", fontsize=7, color=INK2, va="top")
    box(15.2, 12.0, 18.3, 12.3, "Second core: classify\non-chip tree\n0.5 µJ per read\n27,000 reads per second", core, "white", ec=core, size=6.8, spacing=1.25)
    box(34.2, 12.0, 16.2, 12.3, "First core: explain\nselected reads\n0.11 to 1.8 mJ per read", core, "white", ec=core, size=6.8, spacing=1.25)
    box(14.8, 5.5, 36, 6.1, "Data memory of the second core: 96 kB\non-chip tree: 96.1% of specimens correct", mem, "white", ec=mem, size=6.8, spacing=1.2)
    ax.text(26.5, 4.15, "1 MB tree, larger data memory: 97.9% correct, 1.4 µJ per read", fontsize=6.8, color=INK2, ha="center", va="center")
    ax.text(26.5, 1.0, "94 of 100 specimens stay on the node", fontsize=6.9, color="#8a4b12", ha="center",
            va="center", fontweight="bold", bbox=dict(fc=ours, ec="#e3b98f", lw=0.6, boxstyle="round,pad=0.25"))

    # ---- the server ----
    ax.add_patch(FancyBboxPatch((75, 3), 24.5, 30, boxstyle="round,pad=0.02,rounding_size=1.2", fc=pale, ec=AXIS, lw=0.9))
    ax.text(76.5, 31.9, "Server or data center", fontsize=8, fontweight="bold", va="top")
    box(76.5, 21.3, 21.5, 6.2, "Classification against an\nindex of reference genomes", "white", INK2, size=6.8)
    box(76.5, 12.7, 21.5, 7.2, "Audit of predictions and\nexplanations of forwarded\nspecimens", "white", INK2, size=6.8)
    box(76.5, 5.1, 21.5, 6.2, "Retraining\non new genomes", "white", INK2, size=6.8)

    # ---- what travels ----
    arrow(54.5, 25.5, 75, 25.5)
    ax.text(64.6, 28.6, "6 of 100 specimens, the least\nconfident: reads forwarded", fontsize=6.7, color=INK, ha="center", va="center",
            linespacing=1.25)
    arrow(54.5, 16.3, 75, 16.3)
    ax.text(64.6, 21.0, "report of each specimen:\nspecies, vote share,\nhighest-ranked 5-mers,\neight explained reads: 1.3 kB", fontsize=6.7, color=INK,
            ha="center", va="center", linespacing=1.25)
    arrow(75, 8.2, 54.5, 8.2)
    ax.text(64.6, 10.6, "new weights", fontsize=6.7, color=INK, ha="center", va="center")
    save(fig, "fig-system.pdf")


if __name__ == "__main__":
    fig_specimen_energy()
    fig_platform()
    fig_system()
    fig_tradeoff()
    fig_forwarding()
    fig_example()
    fig_agreement_map()
    fig_quantize()
    fig_gating_concept()
    fig_size()
