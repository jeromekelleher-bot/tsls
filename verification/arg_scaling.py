"""Run from either build with uv run python /path/to/arg_scaling.py N solver output."""

import argparse
import json
import os
import subprocess
import resource
import time
from pathlib import Path

import numpy as np
import tskit

import tsls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("solver", choices=["diploid", "phased"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("/tmp/fc"))
    parser.add_argument("--sites", type=int)
    parser.add_argument("--targets", type=int, default=8)
    parser.add_argument("--start", type=int, default=0, help="First target index")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument(
        "--instrument", action="store_true", help="Enable Callgrind after setup"
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    data = np.load(args.data / "test.npz")
    m = args.sites or len(data["pos"])
    if args.fixed:
        tables = tskit.TableCollection(m)
        for u in range(2 * args.n - 1):
            tables.nodes.add_row(time=u, flags=int(u < args.n))
            if u < 2 * args.n - 2:
                tables.edges.add_row(0, m, args.n + u // 2, u)
        rng = np.random.default_rng(42)
        for j, u in enumerate(rng.integers(2 * args.n - 2, size=m)):
            tables.sites.add_row(j, "0")
            tables.mutations.add_row(j, u, "1")
        tables.sort()
        ts = tables.tree_sequence()
    else:
        ts = tskit.load(args.data / f"{args.n}.trees")
        assert np.array_equal(data["pos"], ts.sites_position)
    if m < ts.num_sites:
        ts = ts.keep_intervals([[0, ts.sites_position[m]]], simplify=False)
    cm = data["cm"][:m]
    rho = -np.expm1(-np.diff(cm, prepend=cm[0]) * 400 / args.n)
    typed = data["typed"][:m]
    truth = data["truth"][:m].T.astype(np.int8)
    dip = args.solver == "diploid"
    cls = tsls.Diploid if dip else tsls.AlleleProbabilities
    alg = cls(tsls.Index(ts), model="conserving")
    if args.instrument:
        subprocess.run(
            ["callgrind_control", "-i", "on", str(os.getpid())],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    for i in range(args.start, args.targets):
        pair = truth[2 * i : 2 * i + 2]
        g = pair.sum(axis=0, dtype=np.int8)
        start = time.perf_counter()
        cpu = time.process_time()
        if dip:
            res = alg.run(np.where(typed, g, -1), rho, 0.0005, rank=4)
            values = vars(res)
            dosage = res.dosage
            het = typed & (g == 1)
            switches = int(np.diff(res.haplotypes[0, het] != pair[0, het]).sum())
        else:
            p, nf = zip(*(alg.run(np.where(typed, h, -1), rho, 0.0005) for h in pair))
            values = dict(probabilities=p, normalisation_factor=nf)
            dosage = p[0][:, 1] + p[1][:, 1]
            switches = None
        print(
            json.dumps(
                dict(
                    n=args.n,
                    solver=args.solver,
                    target=i,
                    wall=time.perf_counter() - start,
                    cpu=time.process_time() - cpu,
                    kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    switches=switches,
                    rmse=float(np.sqrt(np.mean((dosage[~typed] - g[~typed]) ** 2))),
                )
            ),
            flush=True,
        )
        np.savez(args.output / f"{args.n}-{args.solver}-{i}", **values)


if __name__ == "__main__":
    main()
