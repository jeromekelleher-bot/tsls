"""Diploid copying on changing donor trees."""

import itertools

import msprime
import numpy as np
import pytest
import tskit
from test_models import changing_forest_ts, empty_tree_ts

import reference
import tsls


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


def check_run(algorithm, states, g, rho, mu, rank):
    gp, same, c = reference.diploid_factors(*states, g, rho, mu, algorithm.model, rank)
    result = algorithm.run(g, rho, mu, rank=rank)
    np.testing.assert_allclose(result.normalisation_factor, c, rtol=1e-10)
    np.testing.assert_allclose(result.genotype_probabilities, gp, atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(result.same_phase, same, atol=1e-11, rtol=1e-10)
    assert result.log_likelihood == pytest.approx(np.log(c).sum())
    np.testing.assert_allclose(result.dosage, gp[:, 1] + 2 * gp[:, 2], atol=1e-11)
    assert np.all(result.haplotypes[:, g == -1] == -1)
    np.testing.assert_array_equal(result.haplotypes[:, g >= 0].sum(axis=0), g[g >= 0])
    np.testing.assert_array_equal(
        np.diff(result.haplotypes[0, g == 1]) == 0, result.same_phase >= 0.5
    )


@pytest.mark.parametrize("model", reference.MODELS)
@pytest.mark.parametrize("alleles", [["0", "1"], ["1", "0"]])
def test_against_reference(panel, model, alleles):
    ts, _ = panel
    states = reference.node_states(ts, alleles)
    algorithm = tsls.Diploid(tsls.Index(ts, alleles=alleles), model=model)
    rng = np.random.default_rng(42)
    m = ts.num_sites
    for rank in [2, 4]:
        for g in [
            np.full(m, -1),
            np.ones(m, int),
            rng.integers(-1, 3, m),
            np.where(np.arange(m) % 3, -1, 1),
        ]:
            check_run(algorithm, states, g, rng.random(m), rng.random(m), rank)


@pytest.mark.parametrize("model", reference.MODELS)
@pytest.mark.parametrize("m", [1, 2, 8, 16, 29, 91])
def test_forests(model, m):
    rng = np.random.default_rng(m)
    ts = changing_forest_ts(rng, m, 8)
    states = reference.node_states(ts, ["A", "C"])
    algorithm = tsls.Diploid(tsls.Index(ts), model=model)
    for rank in [2, 4]:
        g = rng.integers(-1, 3, m)
        check_run(algorithm, states, g, rng.choice([0.01, 1], m), np.full(m, 0.01), rank)


@pytest.mark.parametrize("model", reference.MODELS)
def test_gap(model):
    ts = empty_tree_ts()
    with pytest.raises(tsls.MatchImpossible):
        tsls.diploid(ts, [-1] * 5, 0.1, 0.01, model=model)
    # The same donors reappear after an intervening tree with no sites.
    ts = ts.delete_sites([2])
    algorithm = tsls.Diploid(tsls.Index(ts), model=model)
    g = np.array([1, -1, 0, 1])
    check_run(
        algorithm, reference.node_states(ts), g, np.full(4, 0.1), np.full(4, 0.02), 2
    )
    if model == "conserving":
        check_run(
            algorithm, reference.node_states(ts), g, np.zeros(4), np.full(4, 0.02), 4
        )
    else:
        with pytest.raises(tsls.MatchImpossible):
            algorithm.run(g, 0, 0.02)


def test_one_shot(panel):
    ts, _ = panel
    m = ts.num_sites
    g = np.full(m, -1)
    g[::3] = 1
    algorithm = tsls.Diploid(tsls.Index(ts))
    assert algorithm.model == "all_nodes"
    a = tsls.diploid(ts, g, 0.01, 0.02, rank=2)
    b = algorithm.run(g.tolist(), np.full(m, 0.01), np.full(m, 0.02), rank=2)
    assert isinstance(a, tsls.DiploidResult)
    for name in vars(a):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_no_sites():
    ts = tskit.TableCollection(1).tree_sequence()
    result = tsls.diploid(ts, [], 0, 0)
    assert result.genotype_probabilities.shape == (0, 3)
    assert result.haplotypes.shape == (2, 0)
    assert result.same_phase.size == 0
    assert result.log_likelihood == 0


def test_boundary_rates():
    tables = tskit.Tree.generate_balanced(2, span=6).tree_sequence.dump_tables()
    for j in range(6):
        tables.sites.add_row(j, "A")
        tables.mutations.add_row(j, 0, "C")
    ts = tables.tree_sequence()
    algorithm = tsls.Diploid(tsls.Index(ts))
    g = np.ones(6, dtype=np.int8)
    for mu in [0, 1]:
        check_run(
            algorithm, reference.node_states(ts), g, np.zeros(6), np.full(6, mu), 2
        )
    with pytest.raises(tsls.MatchImpossible):
        algorithm.run([0, 2, 0, 0, 0, 0], 0, 0)
    result = algorithm.run([1, -1, 1, -1, 1, 1], 0, 0)
    np.testing.assert_allclose(result.dosage, 1)
    np.testing.assert_allclose(result.same_phase, 1)


def test_inputs(panel):
    ts, _ = panel
    index = tsls.Index(ts)
    algorithm = tsls.Diploid(index)
    g = np.zeros(ts.num_sites, dtype=int)
    with pytest.raises(TypeError):
        tsls.Diploid(ts)
    with pytest.raises(ValueError):
        tsls.Diploid(index, model="hierarchy")
    with pytest.raises(ValueError):
        tsls.Diploid(tsls.Index(ts, alleles=["0", "1", "2"]))
    for bad in [g[:-1], g + 3, g - 2, g + 256, g + 0.1, g[None, :]]:
        with pytest.raises(ValueError):
            algorithm.run(bad, 0, 0)
    for rate in [-0.1, 1.1, np.nan, np.inf, g[:-1]]:
        with pytest.raises(ValueError):
            algorithm.run(g, rate, 0)
        with pytest.raises(ValueError):
            algorithm.run(g, 0, rate)
    with pytest.raises(ValueError):
        algorithm.run(g, 0, 0, rank=3)


@pytest.mark.parametrize("rank", [2, 4])
def test_conserving_haploid_products(panel, rank):
    ts, states = panel
    index = tsls.Index(ts, alleles=["0", "1"])
    m = ts.num_sites
    g = np.full(m, -1)
    het = np.linspace(0, m - 1, rank.bit_length(), dtype=int)
    g[het] = 1
    rho = np.linspace(0, 0.1, m)
    mu = 0.02
    engine = tsls.AlleleProbabilities(index, model="conserving")
    gp = np.zeros((m, 3))
    same = np.zeros(len(het) - 1)
    total = 0
    for bits in itertools.product([0, 1], repeat=len(het)):
        h = g.astype(np.int8)
        h[het] = bits
        a, za = engine.run(h, rho, mu)
        h[het] = 1 - h[het]
        b, zb = engine.run(h, rho, mu)
        p, q = a[:, 1], b[:, 1]
        w = np.prod(za * zb)
        total += w
        gp += w * np.column_stack(((1 - p) * (1 - q), p * (1 - q) + q * (1 - p), p * q))
        same += w * (np.diff(bits) == 0)
    result = tsls.Diploid(index, model="conserving").run(g, rho, mu, rank=rank)
    np.testing.assert_allclose(
        result.genotype_probabilities[g == -1], gp[g == -1] / total, atol=1e-10
    )
    np.testing.assert_allclose(result.same_phase, same / total, atol=1e-10)
    assert result.log_likelihood == pytest.approx(np.log(total))


def test_long_missing_interval():
    rng = np.random.default_rng(42)
    ts = changing_forest_ts(rng, 300, 6)
    algorithm = tsls.Diploid(tsls.Index(ts), model="conserving")
    g = np.full(ts.num_sites, -1)
    g[:4] = g[-4:] = 1
    rho = np.linspace(0, 0.02, len(g))
    mu = np.full(len(g), 0.01)
    check_run(algorithm, reference.node_states(ts, ["A", "C"]), g, rho, mu, 4)
    mu[100] = 1
    with pytest.raises(tsls.MatchImpossible):
        algorithm.run(g, rho, mu)


def test_back_mutation():
    tables = tskit.Tree.generate_balanced(4, span=3).tree_sequence.dump_tables()
    for j in range(3):
        tables.sites.add_row(j, "A")
        parent = tables.mutations.add_row(j, 4, "C")
        tables.mutations.add_row(j, 0, "A", parent=parent)
        tables.mutations.add_row(j, 2, "C")
    ts = tables.tree_sequence()
    alleles = [["C", "A"], ["A", "C"], ["A", "C"]]
    algorithm = tsls.Diploid(tsls.Index(ts, alleles=alleles))
    check_run(
        algorithm,
        reference.node_states(ts, alleles),
        np.array([1, -1, 1]),
        np.full(3, 0.02),
        np.full(3, 0.01),
        4,
    )


class TestTerminalInheritance:
    @pytest.mark.parametrize("model", reference.MODELS)
    @pytest.mark.parametrize("alleles", [["0", "1"], ["1", "0"]])
    def test_dense(self, panel, model, alleles):
        ts, _ = panel
        states = reference.node_states(ts, alleles)
        a, present, continuous = states
        q = a.astype(float)
        g = np.full(ts.num_sites, -1)
        g[1::4] = 0
        g[3::6] = 2
        g[[0, 7, ts.num_sites - 1]] = 1
        rho = np.linspace(0, 0.1, ts.num_sites)
        mu = np.linspace(0.01, 0.08, ts.num_sites)
        probability = np.linspace(0, 1, ts.num_sites)
        for tree in ts.trees():
            for site in tree.sites():
                j = site.id
                for u in tree.samples():
                    p = tree.parent(u)
                    if p != -1 and tree.is_leaf(u):
                        q[j, u] = (
                            probability[j] * a[j, u] + (1 - probability[j]) * a[j, p]
                        )
        expected = reference.diploid(q, present, continuous, g, rho, mu, model)
        engine = tsls.Diploid(tsls.Index(ts, alleles=alleles), model=model)
        actual = engine.run(g, rho, mu, terminal_inheritance=probability)
        np.testing.assert_allclose(
            actual.genotype_probabilities, expected[0], atol=1e-12
        )
        np.testing.assert_allclose(actual.same_phase, expected[1], atol=1e-12)
        np.testing.assert_allclose(actual.normalisation_factor, expected[2], atol=1e-12)
        check_run(engine, states, g, rho, mu, 4)

    def test_endpoint_changes(self):
        tables = tskit.Tree.generate_balanced(2, span=3).tree_sequence.dump_tables()
        for j in range(3):
            tables.sites.add_row(j, "A")
            m = tables.mutations.add_row(j, 0, "C")
            if j > 0:
                tables.mutations.add_row(j, 0, "A", parent=m)
            if j == 2:
                tables.mutations.add_row(j, 0, "C", parent=m + 1)
        ts = tables.tree_sequence()
        for p in (0.0, 0.3, 1.0):
            r = tsls.diploid(ts, [-1] * 3, 0, 0.01, terminal_inheritance=p)
            np.testing.assert_allclose(r.dosage, [2 * p / 3, 0, 2 * p / 3])
            assert r.genotype_probabilities[0, 2] == pytest.approx((p / 3) ** 2)

    @pytest.mark.parametrize("bad", [-0.01, 1.1, np.inf, np.nan, [0.2]])
    def test_invalid(self, panel, bad):
        ts, _ = panel
        with pytest.raises(ValueError):
            tsls.diploid(
                ts, np.zeros(ts.num_sites, int), 0, 0.1, terminal_inheritance=bad
            )
