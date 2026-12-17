"""Compare the compressed sampler to dense checkpointed backward sampling.

Run from the tsls root with uv run python verification/posterior_sampling.py.
This small-panel reference uses the conserving model and unit missing emissions.
"""

import pathlib
import sys
import time

import msprime
import numpy as np

import tsls

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tests"))
import reference


def checkpointed(states, h, rho, mu, draws, seed, block):
    a, present, continuous = states
    m, n = a.shape
    counts = present.sum(axis=1)
    rng = np.random.default_rng(seed)
    paths = np.empty((m, draws), dtype=np.int32)

    def advance(f, j):
        redraw = f * np.where(continuous[j], rho[j], 1.0)
        incoming = f - redraw + redraw.sum() / counts[j]
        mass = incoming * present[j] * reference.emission(a[j], h[j], mu[j], 2)
        return mass / mass.sum()

    checkpoints = []
    f = present[0] / counts[0]
    for j in range(m):
        if j % block == 0:
            checkpoints.append((j, f))
        f = advance(f, j)
    paths[-1] = rng.choice(n, draws, p=f)
    while checkpoints:
        start, f = checkpoints.pop()
        end = min(m, start + block)
        rows = []
        for j in range(start, end):
            rows.append(f)
            f = advance(f, j)
        for j in range(end - 1, max(0, start - 1), -1):
            # Conditional on a redraw, the source is independent of the
            # destination. Otherwise the donor must have survived the gap.
            f = rows[j - start]
            redraw = f * np.where(continuous[j], rho[j], 1.0)
            stay = (f - redraw)[paths[j]]
            total = redraw.sum()
            paths[j - 1] = paths[j]
            if total > 0:
                switch = rng.random(draws) < total / (total + counts[j] * stay)
                paths[j - 1, switch] = rng.choice(n, switch.sum(), p=redraw / total)
    return a[np.arange(m)[:, None], paths].T


def compare(ts):
    states = reference.node_states(ts, ["0", "1"])
    sampler = tsls.PathSampler(tsls.Index(ts, alleles=["0", "1"]), model="conserving")
    m = ts.num_sites
    rho = np.full(m, 0.04)
    h = ts.genotype_matrix()[:, 0].astype(np.int8)
    h[np.arange(m) % 5 != 0] = -1
    mu = np.where(h == -1, 0.0, 0.04)
    for count in [1, 4, 16, 64, 2048]:
        start = time.process_time()
        reference_draws = checkpointed(states, h, rho, mu, count, 53, 32)
        checkpoint_time = time.process_time() - start
        start = time.process_time()
        batch = sampler.run_many(h, rho, mu, num_draws=count, seed=52)
        observed = np.array([p.matched_haplotype for p in batch.paths])
        batch_time = time.process_time() - start
        delta = observed.mean(axis=0) - reference_draws.mean(axis=0)
        print(
            f"{count} draws: checkpoint {checkpoint_time:.4f}s, batch {batch_time:.4f}s, max allele difference {abs(delta).max():.4f}"
        )
        if count == 2048:
            np.testing.assert_allclose(delta, 0, atol=0.09)


if __name__ == "__main__":
    panel = msprime.sim_ancestry(
        12, sequence_length=250, recombination_rate=0.02, random_seed=31
    )
    compare(msprime.sim_mutations(panel, rate=0.2, model="binary", random_seed=42))
