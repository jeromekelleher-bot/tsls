"""Measure dense filtering matrices at regular marker intervals and heterozygotes."""

import argparse
import csv
import sys

import numpy as np
import tskit
from model import Dense, Factors, allele


def blocks(tree, labels):
    # A homogeneous clade replaces all its child clades by one group.
    group = dict(zip(tree.tree_sequence.samples(), labels))
    count = len(group)
    for u in tree.nodes(order="postorder"):
        if not tree.is_leaf(u):
            children = tree.children(u)
            label = group[children[0]]
            if label != -1 and all(group[c] == label for c in children):
                group[u] = label
                count -= len(children) - 1
            else:
                group[u] = -1
    return count


def describe(state, tree, approx):
    a = state.symmetric()
    s = np.sort(abs(np.linalg.eigvalsh(a)))[::-1]
    cumulative = np.cumsum(s**2)
    mass = np.cumsum(np.sort(a.ravel())[::-1])
    _, labels = np.unique(a, axis=0, return_inverse=True)
    stats = dict(
        groups=int(labels.max() + 1),
        clades="" if tree is None else blocks(tree, labels),
        pairs99=np.searchsorted(mass, 0.99) + 1,
        rank99=np.searchsorted(cumulative, cumulative[-1] * 0.99) + 1,
        rank6=np.searchsorted(cumulative, cumulative[-1] * (1 - 1e-12)) + 1,
    )
    for k, b in approx.items():
        stats[f"tv{k}"] = abs(a - b.symmetric()).sum() / 2
    return stats


def run(folder, name, i, density):
    data = np.load(f"{folder}/{name}.npz")
    typed = np.flatnonzero(data["typed"])[::density]
    x = data["x"][typed]
    pos = data["pos"][typed]
    calls = data["truth"][i, typed]
    panel = np.load(f"{folder}/{name}.npy", mmap_mode="r")[typed, :128]
    ts = None if name == "human" else tskit.load(f"{folder}/{name}.trees")
    tree = None if ts is None else ts.first()
    state = Dense.start(128)
    approx = {k: Factors.start(128, k) for k in (1, 4, 16)}
    approx["merge4"] = Factors.start(128, 4, merge=True)
    for j, g in enumerate(calls):
        p = allele(panel[j], 0.08 if name == "rice" else 0.01)
        stay = 1 if j == 0 else np.exp(x[j - 1] - x[j])
        state, _ = state.move(stay).observe(g, p)
        for k, b in approx.items():
            approx[k], _ = b.move(stay).observe(g, p)
        if j % 50 == 0 or g == 1:
            if tree is not None:
                tree.seek(pos[j])
            yield dict(
                dataset=name,
                target=i,
                stride=density,
                marker=j,
                g=g,
                **describe(state, tree, approx),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    args = parser.parse_args()
    writer = None
    for dataset in ("sim", "human", "rice"):
        for target in (0, 3):
            for stride in (1, 4):
                for row in run(args.folder, dataset, target, stride):
                    if writer is None:
                        writer = csv.DictWriter(
                            sys.stdout, fieldnames=row, lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
