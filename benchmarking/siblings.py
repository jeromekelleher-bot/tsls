"""One fixed rice query per process. Keep inputs and returned arrays private."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import tskit

import tsls


def run(cache, arm, task, output):
    stem = f"{arm}-100000"
    ts = tskit.load(cache / f"{stem}.trees")
    with np.load(cache / f"{arm}-50-100000-True.npz") as data:
        names = json.loads((cache.parents[1] / "panel.json").read_text())["paired"]
        np.testing.assert_array_equal(data["names"], names)
        assert len(set(names)) == 50 and ts.num_samples == 37870
        pos = data["pos"]
        np.testing.assert_array_equal(ts.sites_position, pos)
        truth = data["truth"][:, :2]
        typed = data["typed"]
        alleles = data["alleles"]
    cm = (pos - pos[0]) * (1e-5 * ts.num_samples / 400)
    rho = -np.expm1(-400 * np.diff(cm, prepend=cm[0]) / ts.num_samples)
    index = tsls.Index(ts, alleles=alleles)
    if task == "imputation":
        solver = tsls.AlleleProbabilities(index, model="tree_nodes")
        g = np.where(typed, truth[:, 0], -1)
    else:
        solver = tsls.Diploid(index, model="tree_nodes")
        g = truth.sum(axis=1)
        if task == "joint":
            g = np.where(typed, g, -1)
    start = time.perf_counter()
    cpu = time.process_time()
    if task == "imputation":
        p, norm = solver.run(g, rho, 0.001)
        arrays = dict(probabilities=p, normalisation_factor=norm)
    else:
        arrays = vars(solver.run(g, rho, 0.001, rank=4))
    cpu = time.process_time() - cpu
    wall = time.perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    np.savez(output, **arrays)
    print(output, wall, cpu, rss, flush=True)


def compare(before, after):
    """Check all returned values, including the phase decisions around ties."""
    with np.load(before) as a, np.load(after) as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            x, y = a[key], b[key]
            if key == "haplotypes":
                print(key, "changed calls", np.count_nonzero(x != y))
                np.testing.assert_array_equal(x, y)
            else:
                print(key, "max absolute error", np.max(np.abs(x - y), initial=0))
                np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10, equal_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("arm")
    parser.add_argument("task", choices=["imputation", "joint", "phasing"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path, help="Reference npz from the same query")
    args = parser.parse_args()
    run(args.cache, args.arm, args.task, args.output)
    if args.compare is not None:
        compare(args.compare, args.output)
