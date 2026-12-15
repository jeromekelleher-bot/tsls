"""Diploid copying on changing donor trees."""

import itertools

import msprime
import numpy as np
import pytest

import reference


@pytest.fixture(scope="module")
def panel():
    ts = msprime.sim_ancestry(
        3, sequence_length=60, recombination_rate=0.03, random_seed=42
    )
    ts = msprime.sim_mutations(ts, rate=0.15, model="binary", random_seed=7)
    return ts, reference.node_states(ts, ["0", "1"])


def enumerate_phase(states, g, rho, mu, model):
    """Sum both labellings using only the two haploid recurrences."""
    A, present, _ = states
    n, forced = reference.model_arguments(present, model)
    het = np.flatnonzero(g == 1)
    gp = np.zeros((len(g), 3))
    same = np.zeros(max(0, len(het) - 1))
    total = 0
    for bits in itertools.product((0, 1), repeat=len(het)):
        h = g // 2
        h[het] = bits
        weight = 1
        probabilities = []
        for query in (h, np.where(g == -1, -1, g - h)):
            args = (*states, query, rho, mu, 2, n)
            F, c = reference.forward(*args, forced=forced)
            B = reference.backward(*args, c, forced=forced)
            weight *= np.prod(c)
            probabilities.append((F * B * A).sum(axis=1))
        p, q = probabilities
        total += weight
        gp += weight * np.column_stack(
            ((1 - p) * (1 - q), p * (1 - q) + q * (1 - p), p * q)
        )
        same += weight * (np.diff(bits) == 0)
    gp[g != -1] = total * np.eye(3)[g[g != -1]]
    return gp / total, same / total, np.log(total)


@pytest.mark.parametrize("model", reference.MODELS)
@pytest.mark.parametrize("num_hets", [0, 1, 2, 3, 5])
def test_exact(panel, model, num_hets):
    ts, states = panel
    m = ts.num_sites
    g = np.full(m, -1)
    g[[1, 3]] = [0, 2]
    g[np.linspace(0, m - 1, num_hets, dtype=int)] = 1
    rho = np.linspace(0.1, 0.3, m)
    mu = np.linspace(0.01, 0.1, m)
    gp, same, c = reference.diploid(*states, g, rho, mu, model)
    expected = enumerate_phase(states, g, rho, mu, model)
    np.testing.assert_allclose(gp, expected[0], atol=1e-12)
    np.testing.assert_allclose(same, expected[1], atol=1e-12)
    assert np.log(c).sum() == pytest.approx(expected[2])


def test_likelihoods_sum_to_one(panel):
    _, states = panel
    states = [a[:3] for a in states]
    total = 0
    for g in itertools.product(range(3), repeat=3):
        _, _, c = reference.diploid(
            *states, np.array(g), [0, 0.1, 0.2], [0.02] * 3, "conserving"
        )
        total += np.prod(c)
    assert total == pytest.approx(1)


@pytest.mark.parametrize("model", reference.MODELS)
@pytest.mark.parametrize("rank", [2, 4])
def test_factors(panel, model, rank):
    ts, states = panel
    m = ts.num_sites
    rho = np.linspace(0.01, 0.3, m)
    mu = np.linspace(0.05, 0.2, m)
    g = np.full(m, -1)
    g[1::4] = 2
    g[np.linspace(0, m - 1, rank.bit_length(), dtype=int)] = 1
    args = (*states, g, rho, mu, model)
    exact = reference.diploid(*args)
    limited = reference.diploid_factors(*args, rank)
    for a, b in zip(exact, limited):
        np.testing.assert_allclose(a, b, atol=1e-12)
    g[::2] = 1
    gp, same, c = reference.diploid_factors(*args, rank)
    np.testing.assert_allclose(gp.sum(axis=1), 1)
    assert np.all((same >= 0) & (same <= 1))
    assert np.all(c > 0)
    assert not np.allclose(reference.diploid(*args)[1], same, rtol=1e-10)


def test_merge():
    rng = np.random.default_rng(42)
    p, q, x, y = rng.dirichlet(np.ones(6), size=4)
    joint = 0.2 * np.outer(p, q) + 0.3 * np.outer(x, y)
    w, u, v = reference.merge_histories((0.2, p, q), (0.3, x, y))
    for axis in (0, 1):
        np.testing.assert_allclose(joint.sum(axis), w * np.outer(u, v).sum(axis))
