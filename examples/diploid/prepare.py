"""Build reproducible masked benchmarks from the local rice cache or a phased VCF."""

import argparse
import gzip
from pathlib import Path

import msprime
import numpy as np
import tskit

ARM = "chr3-right-t30"


def rice(root, dest):
    path = root / "rice-arg-prototype/work/weights" / ARM
    base = root / "rice-data/run/dev"
    data = np.load(path.with_suffix(".npz"))
    typed = data["typed"]
    pos = data["pos"]
    mapping = base / "tuning/beagle" / ARM / "nam-1.hapmap"
    bp, cm = np.loadtxt(mapping, skiprows=1, usecols=(1, 3)).T
    x = np.interp(pos, bp, cm) * 0.04 * 3e6 / 37870
    idx = np.load(path / "index.npz")
    flip = idx["flip"]
    offsets = idx["offsets"]
    ids = np.memmap(path / "ids.bin", mode="r", dtype="i4")
    markers = np.empty((typed.sum(), 37870), dtype="i1")
    for row, i in zip(markers, np.flatnonzero(typed)):
        row.fill(flip[i])
        row[ids[offsets[i] : offsets[i + 1]]] ^= 1
    np.save(dest / "markers.npy", markers)
    np.savez(
        dest / "rice.npz",
        x=x,
        typed=typed,
        truth=data["truth"],
        phase=data["queries"][:, 0, typed],
        pos=pos,
    )
    # A common nested random subpanel for matched compression comparisons.
    keep = np.random.default_rng(42).choice(37870, 128, replace=False)
    ts = tskit.load(base / ARM / "result.trees")
    np.testing.assert_array_equal(ts.sites_position, pos)
    small = ts.simplify(ts.samples()[keep], filter_sites=False)
    small.dump(dest / "rice.trees")
    alleles = data["alleles"]
    panel = np.empty((len(x), len(keep)), dtype="i1")
    for v in small.variants(isolated_as_missing=False):
        panel[v.index] = np.asarray(v.alleles)[v.genotypes] == alleles[v.index, 1]
    np.testing.assert_array_equal(panel[typed], markers[:, keep])
    np.save(dest / "rice.npy", panel)


def human(path, dest):
    # First 100k biallelic SNPs, including singletons. Fixed random sample split.
    order = np.random.default_rng(42).permutation(2504)
    cols = (2 * order[:, None] + np.arange(2)).ravel()
    positions = []
    calls = []
    with gzip.open(path, "rb") as f:
        for line in f:
            if line.startswith(b"#"):
                continue
            fields = line.rstrip().split(b"\t", 9)
            if len(fields[3]) != 1 or len(fields[4]) != 1:
                continue
            gt = np.frombuffer(fields[9], dtype="u1")[::2] - 48
            assert len(gt) == 5008
            assert gt.max() <= 1
            positions.append(int(fields[1]))
            calls.append(gt[cols])
            if len(calls) == 100000:
                break
    pos = np.array(positions)
    save(dest, "human", pos, np.array(calls), 8)


def save(dest, name, pos, a, targets):
    sample = a[:, : 2 * targets].T.reshape(targets, 2, -1)
    panel = a[:, 2 * targets :]
    common = np.flatnonzero(abs(panel.mean(axis=1) - 0.5) < 0.45)
    typed = np.zeros(len(pos), bool)
    typed[common[::4]] = True
    np.savez(
        dest / f"{name}.npz",
        x=(pos - pos[0]) * 1e-5,
        typed=typed,
        truth=sample.sum(axis=1),
        phase=sample[:, 0, typed],
        pos=pos,
    )
    np.save(dest / f"{name}.npy", panel)


def simulate(dest):
    ts = msprime.sim_ancestry(
        72,
        sequence_length=2e6,
        population_size=10000,
        recombination_rate=1e-8,
        random_seed=17,
    )
    ts = msprime.sim_mutations(ts, rate=1.25e-8, model="binary", random_seed=18)
    save(dest, "sim", ts.sites_position, ts.genotype_matrix(), 8)
    ts.simplify(ts.samples()[16:], filter_sites=False).dump(dest / "sim.trees")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--rice", type=Path)
    parser.add_argument("--human", type=Path)
    args = parser.parse_args()
    simulate(args.dest)
    if args.rice is not None:
        rice(args.rice, args.dest)
    if args.human is not None:
        human(args.human, args.dest)
