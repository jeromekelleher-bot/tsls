"""Plot whole-target profiles from profile.csv."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

data = np.genfromtxt("profile.csv", names=True, delimiter=",")
n = data["n"]
ink = "#152e41"
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
fig.subplots_adjust(left=0.065, right=0.975, bottom=0.24, top=0.67, wspace=0.31)
fig.text(
    0.06,
    0.88,
    "tsls   /   CPU profile for one diploid",
    fontsize=18,
    weight="bold",
    color=ink,
)
fig.text(
    0.06,
    0.78,
    "Chromosome 20    •    Rank 4    •    141,504 sites    •    Counters exclude loading and index construction",
    color=ink,
)
for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{j / 1000:g}k" if j >= 1000 else f"{j:g}" for j in n])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, pad=6, colors=ink)
    ax.set_axisbelow(True)
    ax.grid(color="#dde6ea")
for ax, key, title, color in zip(
    axes,
    ["instructions", "ipc", "mpki"],
    [
        "Instructions (billions)",
        "Instructions per cycle",
        "Cache misses per 1,000 instructions",
    ],
    ["#006d77", "#365f97", "#cc5429"],
):
    values = data[key]
    if key == "instructions":
        values = values / 1e9
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
    ax.plot(n, values, color=color, lw=2, marker="o", ms=6, mec="white")
    ax.set_title(title, loc="left", pad=12, color=ink, weight="bold", size=11)
    if key != "instructions":
        ax.set_ylim(0, values.max() * 1.08)
fig.text(
    0.52,
    0.087,
    "Reference haplotypes  (log scale)",
    ha="center",
    color=ink,
    weight="bold",
)
fig.savefig("profile.png", dpi=180)
