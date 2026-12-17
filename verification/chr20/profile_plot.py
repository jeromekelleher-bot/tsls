"""Contrast fourth-target CPU profiles with the earlier diploid implementation."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, FuncFormatter

with Path("profile.csv").open() as f:
    current = list(csv.DictReader(f))
with (Path(__file__).parent / "previous/profile.csv").open() as f:
    previous = list(csv.DictReader(f))

ink = "#152e41"
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
fig.subplots_adjust(
    left=0.085, right=0.97, bottom=0.14, top=0.81, wspace=0.22, hspace=0.41
)
fig.text(
    0.08,
    0.927,
    "tsls   /   CPU profile",
    fontsize=19,
    weight="bold",
    color=ink,
)
fig.text(
    0.08,
    0.875,
    "Chromosome 20   •   141,504 sites   •   One diploid or two independent haplotypes   •   Index construction excluded",
    color=ink,
)
sizes = sorted({int(r["n"]) for r in current})
for ax, key, title in zip(
    axes.flat,
    ["seconds", "instructions", "ipc", "mpki"],
    [
        "Solve time per pair (s)",
        "Instructions per pair (billions)",
        "Instructions per cycle",
        "Cache misses per 1,000 instructions",
    ],
):
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{j // 1000}k" if j >= 1000 else str(j) for j in sizes])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, pad=6, colors=ink)
    ax.set_axisbelow(True)
    ax.grid(color="#dde6ea")
    for mode, color, label, marker in [
        ("previous", "#8a738a", "Diploid · 4a9a8d3", "^"),
        ("diploid", "#006d77", "Diploid · f4bae1f", "o"),
        ("phased", "#3263b0", "Haploid pair · f4bae1f", "s"),
    ]:
        rows = (
            [r for r in previous if int(r["n"]) in sizes]
            if mode == "previous"
            else [r for r in current if r["mode"] == mode]
        )
        values = [float(r[key]) / (1e9 if key == "instructions" else 1) for r in rows]
        ax.plot(
            sizes,
            values,
            color=color,
            lw=2,
            ls="--" if mode == "previous" else "-",
            marker=marker,
            ms=7,
            mec="white",
            label=label,
        )
    if key in ("seconds", "instructions"):
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    else:
        ax.set_ylim(bottom=0)
    ax.set_title(title, loc="left", pad=12, color=ink, weight="bold", size=11)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="upper right",
    bbox_to_anchor=(0.98, 0.97),
    ncol=3,
    frameon=False,
    fontsize=9,
)
fig.text(
    0.52,
    0.06,
    "Reference haplotypes  (log scale)",
    ha="center",
    color=ink,
    weight="bold",
)
fig.savefig("profile.png", dpi=180)
