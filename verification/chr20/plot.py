"""Replot from summary.csv alone."""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

data = list(csv.DictReader(Path("summary.csv").open()))
ink = "#152e41"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.titlecolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }
)
fig, axes = plt.subplots(2, 3, figsize=(13.2, 8))
fig.subplots_adjust(
    left=0.065, right=0.975, bottom=0.15, top=0.78, hspace=0.48, wspace=0.27
)
fig.text(0.06, 0.918, "French Canadian ARG   /   Chromosome 20", size=21, weight="bold")
fig.text(
    0.06,
    0.865,
    "Four matched diploids for accuracy    •    28,402 typed sites    •    113,102 masked sites    •    One inference thread",
    size=11,
)
panels = [
    ("ser_pct", "Switch error (%)"),
    ("rmse", "Dosage RMSE"),
    ("centered_r2", "Site-centred dosage r²"),
    ("inference_per_target_s", "Inference per target (s)"),
    ("total_per_target_s", "Incl. export per target (s)"),
    ("total_mib", "Peak memory (MiB)"),
]
ticks = sorted({int(r["n"]) for r in data})
for k, (ax, (key, title)) in enumerate(zip(axes.flat, panels)):
    ax.set_title(title)
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{n // 1000}k" if n >= 1000 else str(n) for n in ticks])
    ax.set_xlim(min(ticks) / 1.44, max(ticks) * 1.44)
    ax.tick_params(which="both", length=0, pad=6)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(color="#dde6ea", linewidth=0.75)
    if k >= 3:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(
            FixedLocator([m * 10**e for e in range(-1, 6) for m in (1, 3)])
        )
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda y, _: f"{y:,.0f}" if y >= 1 else f"{y:.1f}")
        )
        if k == 5:
            ax.set_yticks([200, 400, 800, 1600, 3200, 6400])
            ax.set_ylim(175, 7200)
    elif k == 0:
        ax.set_yscale("symlog", linthresh=0.001, linscale=0.55)
        ax.set_yticks(
            [0, 0.001, 0.01, 0.1, 1, 10], ["0", "0.001", "0.01", "0.1", "1", "10"]
        )
        ax.set_ylim(-0.0001, 12)
    else:
        ax.set_ylim(0, 0.39)
        if k == 2:
            ax.set_ylim(0.6, 1.01)
    for name, color, marker in [("tsls", "#006d77", "o"), ("beagle", "#cc5429", "s")]:
        rows = [r for r in data if r["method"] == name]

        def values(field):
            return np.array([float(r[field]) for r in rows])

        x = values("n")
        y = values(key)
        if k < 3:
            ax.fill_between(
                x,
                values(key + "_low"),
                values(key + "_high"),
                color=color,
                alpha=0.14,
                lw=0,
            )
        ax.plot(
            x,
            y,
            color=color,
            lw=2,
            marker=marker,
            ms=6,
            mec="white",
            label="tsls" if name == "tsls" else "Beagle 5.5",
        )
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="upper right",
    bbox_to_anchor=(0.975, 0.96),
    ncol=2,
    frameon=False,
    fontsize=12,
)
fig.text(
    0.52, 0.072, "Reference haplotypes  (log scale)", ha="center", size=12, weight="bold"
)
fig.text(
    0.52,
    0.025,
    "95% target bootstrap bands. Switch error is logarithmic above 0.001%. Timed batches contain 8 targets except tsls at 100k (4).",
    ha="center",
    size=10,
)
for ext in ["pdf", "png"]:
    fig.savefig(f"scaling.{ext}", dpi=180)
