"""Use tsls directly on a fixed donor panel, with one donor at the root."""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import tskit
from model import allele
from prepare import ARM
from run import metrics

import tsls


def index_panel(panel):
    m, n = panel.shape
    tables = tskit.TableCollection(m)
    tables.nodes.add_row(flags=1, time=1)
    for i in range(1, n):
        tables.nodes.add_row(flags=1, time=0)
        tables.edges.add_row(0, m, 0, i)
    tables.sites.set_columns(
        position=np.arange(m, dtype=float),
        ancestral_state=(48 + panel[:, 0]).astype("i1"),
        ancestral_state_offset=np.arange(m + 1, dtype="u4"),
    )
    site, node = np.nonzero(panel != panel[:, 0, None])
    tables.mutations.set_columns(
        site=site.astype("i4"),
        node=node.astype("i4"),
        derived_state=(48 + panel[site, node]).astype("i1"),
        derived_state_offset=np.arange(len(site) + 1, dtype="u4"),
    )
    ts = tables.tree_sequence()
    return tsls.Index(ts, alleles=np.tile(["0", "1"], (m, 1)))


def gibbs(index, g, r, mu, rng, draws=64, burn=16):
    sampler = tsls.PathSampler(index)
    het = g == 1
    h = g // 2
    h[het] = rng.integers(2, size=het.sum())
    counts = np.zeros(len(h))
    same = np.zeros(het.sum() - 1)
    for j in range(draws + burn):
        k = h.copy()
        k[het] = 1 - h[het]
        paths = []
        for query in (h, k):
            res = sampler.run(query, r, mu, seed=int(rng.integers(2**62)))
            paths.append(res.path.matched_haplotype)
        a, b = paths
        p = allele(a[het], mu[het])
        q = allele(b[het], mu[het])
        w = p * (1 - q)
        h[het] = rng.random(len(p)) < w / (w + (1 - p) * q)
        if j >= burn:
            counts += a + b
            same += np.diff(h[het]) == 0
    return counts / draws, same / draws


def beagle(root, data):
    path = root / "rice-data/run/dev"
    names = json.loads((path / "panel.json").read_text())["masked"]
    vcf = next((path / "tuning/beagle" / ARM).glob("unphased*.vcf.gz"))
    pos = data["pos"]
    phase = np.zeros((8, len(pos)), dtype="i1")
    dose = np.zeros((8, len(pos)))
    with gzip.open(vcf, "rt") as f:
        for line in f:
            if line.startswith("#CHROM"):
                assert line.split()[9:] == names
                break
        for j, line in enumerate(f):
            row = line.split("\t", 17)
            assert int(row[1]) == pos[j]
            assert row[8] == "GT:DS"
            for i, call in enumerate(row[9:17]):
                phase[i, j] = int(call[0])
                dose[i, j] = float(call.split(":")[1])
    assert j + 1 == len(pos)
    return phase, dose


def run(folder, name, root):
    data = dict(np.load(folder / f"{name}.npz"))
    panel = np.load(folder / f"{name}.npy", mmap_mode="r")[:, :64]
    index = index_panel(panel)
    engine = tsls.AlleleProbabilities(index)
    typed = data["typed"]
    r = -np.expm1(-np.diff(data["x"], prepend=data["x"][0]))
    mu = np.where(typed, 0.08 if name == "rice" else 0.01, 0.0)
    if name == "rice":
        phased, dose = beagle(root, data)
    for i in range(8):
        truth = data["truth"][i].astype("i1")
        g = np.where(typed, truth, -1).astype("i1")
        het = g == 1
        supplied = g.copy()
        supplied[typed] = data["phase"][i]
        real = np.diff(supplied[het]) == 0

        def report(method, pred, same, elapsed, i=i, real=real, truth=truth):
            print(
                json.dumps(
                    dict(
                        dataset=name,
                        target=i,
                        method=method,
                        seconds=elapsed,
                        links=len(real),
                        switch=int(((same >= 0.5) != real).sum()),
                        **metrics(truth[~typed], pred[~typed]),
                    )
                ),
                flush=True,
            )

        queries = {"supplied": supplied}
        if name == "rice":
            h = np.where(typed, phased[i], -1).astype("i1")
            np.testing.assert_array_equal(h[typed & ~het], supplied[typed & ~het])
            queries["prephased"] = h
            report("beagle", dose[i], np.diff(h[het]) == 0, None)
        for label, h in queries.items():
            start = time.monotonic()
            k = h.copy()
            k[het] = 1 - h[het]
            a, _ = engine.run(h, r, mu)
            b, _ = engine.run(k, r, mu)
            report(
                label, a[:, 1] + b[:, 1], np.diff(h[het]) == 0, time.monotonic() - start
            )
        if name != "rice":
            start = time.monotonic()
            pred, same = gibbs(index, g, r, mu, np.random.default_rng(42 + i))
            report("gibbs", pred, same, time.monotonic() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dataset")
    parser.add_argument("--rice", type=Path)
    args = parser.parse_args()
    run(args.folder, args.dataset, args.rice)
