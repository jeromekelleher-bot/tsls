"""Diploid copying on changing donor trees."""

import itertools
from concurrent.futures import ThreadPoolExecutor

import msprime
import numpy as np
import pytest
import tskit
from test_models import changing_forest_ts, check_allele_probabilities, empty_tree_ts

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
@pytest.mark.parametrize("rank", [1, 2, 4, 8, 16, 32])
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
    for rank in [1, 2, 4, 8, 16, 32]:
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
    for rank in [-4, -1, 0, 3, 6, 12, 31]:
        with pytest.raises(ValueError, match="rank"):
            algorithm.run(g, 0, 0, rank=rank)
    with pytest.raises(TypeError):
        algorithm.run(g, 0, 0, rank=2.5)


@pytest.mark.parametrize("rank", [1, 2, 4, 8, 16, 32])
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


@pytest.mark.parametrize("model", reference.MODELS)
def test_change_rank(panel, model):
    ts, states = panel
    algorithm = tsls.Diploid(tsls.Index(ts, alleles=["0", "1"]), model=model)
    m = ts.num_sites
    rho = np.linspace(0.01, 0.1, m)
    mu = np.full(m, 0.02)
    g = np.full(m, -1)
    g[::3] = 1
    original = algorithm.run(g, rho, mu)
    for rank in [32, 1, 8, 2, 64, 4]:
        check_run(algorithm, states, g, rho, mu, rank)
    repeated = algorithm.run(g, rho, mu, rank=4)
    for name in vars(original):
        np.testing.assert_array_equal(getattr(original, name), getattr(repeated, name))

    # Seven anchors produce at most 64 histories. A very large cap
    # should use just that space and reproduce the exact pair matrix.
    g[19:] = -1
    exact = reference.diploid(*states, g, rho, mu, model)
    result = algorithm.run(g, rho, mu, rank=1 << 30)
    for x, y in zip(
        (result.genotype_probabilities, result.same_phase, result.normalisation_factor),
        exact,
    ):
        np.testing.assert_allclose(x, y, atol=1e-11, rtol=1e-10)


class TestMissingRunReplay:
    @pytest.fixture
    def forest(self):
        # Remove most sites but retain the intervening edge differences.
        ts = changing_forest_ts(np.random.default_rng(358), 520, 7)
        ts = ts.delete_sites(np.flatnonzero(np.arange(ts.num_sites) % 4))
        alleles = [["A", "C"], ["C", "A"]] * (ts.num_sites // 2)
        return tsls.Index(ts, alleles=alleles), reference.node_states(ts, alleles)

    @pytest.mark.parametrize("seed", [31, 53, 78])
    def test_change_frame_and_rank(self, forest, seed):
        index, states = forest
        alg = tsls.Diploid(index, model="conserving")
        rng = np.random.default_rng(seed)
        m = index.ts.num_sites
        mu = rng.uniform(0.001, 0.1, m)
        for rank in [1, 2, 4, 8, 16, 32, 4]:
            g = np.full(m, -1)
            g[rng.choice(m, 12, replace=False)] = 1
            rho = rng.choice([0, 1e-14, 0.01, 0.1], size=m)
            rho[32:34] = [1, 0.5]
            check_run(alg, states, g, rho, mu, rank)

    def test_failure_then_reuse(self, forest):
        index, states = forest
        alg = tsls.Diploid(index, model="conserving")
        m = index.ts.num_sites
        g = np.full(m, -1)
        rho = np.zeros(m)
        mu = np.full(m, 0.02)
        mu[112] = 1
        with pytest.raises(tsls.MatchImpossible):
            alg.run(g, rho, mu)
        mu[112] = 0
        check_run(alg, states, g, rho, mu, 4)

    def test_nested_mutations(self):
        tables = tskit.Tree.generate_balanced(4, span=260).tree_sequence.dump_tables()
        for j in range(260):
            tables.sites.add_row(j, "A")
            root = tables.mutations.add_row(j, 6, "C")
            back = tables.mutations.add_row(j, 4, "A", parent=root)
            child = tables.mutations.add_row(j, 0, "C", parent=back)
            tables.mutations.add_row(j, 0, "A", parent=child)
            tables.mutations.add_row(j, 1, "C", parent=back)
        ts = tables.tree_sequence()
        alg = tsls.Diploid(tsls.Index(ts), model="conserving")
        g = np.full(ts.num_sites, -1)
        g[[0, 259]] = 1
        rho = np.full(ts.num_sites, 1e-4)
        mu = np.full(ts.num_sites, 0.04)
        check_run(alg, reference.node_states(ts, ["A", "C"]), g, rho, mu, 2)

    def test_tiny_entry_after_large_shift(self):
        tables = tskit.TableCollection(4)
        for t in (0, 0, 0, 1):
            tables.nodes.add_row(time=t)
        for u in range(3):
            tables.edges.add_row(2 if u == 2 else 0, 4, 3, u)
        for j in range(4):
            tables.sites.add_row(j, "A")
            tables.mutations.add_row(j, 2, "C")
        ts = tables.tree_sequence()
        alg = tsls.Diploid(tsls.Index(ts, alleles=["A", "C"]), model="conserving")
        g = np.array([-1, -1, -1, 2])
        rho = np.array([0, 0.25, 1e-20, 0])
        check_run(alg, reference.node_states(ts), g, rho, np.zeros(4), 1)

    def test_concurrent_reuse(self, forest):
        index, _ = forest
        m = index.ts.num_sites

        def run(seed):
            rng = np.random.default_rng(seed)
            solver = tsls.Diploid(index, model="conserving")
            for rank in [4, 1, 8, 2]:
                g = np.full(m, -1)
                g[rng.choice(m, 10, replace=False)] = 1
                rho = rng.uniform(0, 0.02, m)
                mu = rng.uniform(0.01, 0.2, m)
                result = solver.run(g, rho, mu, rank=rank)
                expected = tsls.Diploid(index, model="conserving").run(
                    g, rho, mu, rank=rank
                )
                for name in vars(result):
                    np.testing.assert_array_equal(
                        getattr(result, name), getattr(expected, name)
                    )

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(run, range(4)))


class TestWideSiblings:
    @pytest.fixture
    def wide(self):
        tables = tskit.TableCollection(1050)
        for _ in range(41):
            tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE)
        for _ in range(2):
            tables.nodes.add_row(time=1)
        for start, end, size in [
            (0, 5, 41),
            (5, 12, 9),
            (12, 1024, 33),
            (1024, 1025, 2),
            (1025, 1050, 41),
        ]:
            for child in range(41):
                tables.edges.add_row(start, end, 41 if child < size else 42, child)
        for j in range(1050):
            site = tables.sites.add_row(j, "A")
            tables.mutations.add_row(site, j % 42, "C")
        tables.sort()
        return tables.tree_sequence()

    @pytest.mark.parametrize("model", reference.MODELS)
    def test_change_degree(self, wide, model):
        rng = np.random.default_rng(42)
        m = wide.num_sites
        rho = rng.uniform(0.01, 0.1, m)
        mu = np.full(m, 0.01)
        check_allele_probabilities(
            wide, model, rng.integers(-1, 2, m, dtype=np.int8), rho, mu
        )
        algorithm = tsls.Diploid(tsls.Index(wide), model=model)
        check_run(
            algorithm,
            reference.node_states(wide, ["A", "C"]),
            rng.integers(-1, 3, m),
            rho,
            mu,
            4,
        )

    @pytest.mark.parametrize("model", reference.MODELS)
    def test_isolation_and_partial_replacement(self, model):
        rng = np.random.default_rng(16)
        # Some nodes disappear or change parents more than once between sites.
        ts = changing_forest_ts(rng, 64, 80).delete_sites(np.arange(1, 64, 2))
        m = ts.num_sites
        rho = np.full(m, 0.02)
        mu = np.full(m, 0.001)
        check_allele_probabilities(
            ts, model, rng.integers(-1, 2, m, dtype=np.int8), rho, mu
        )
        check_run(
            tsls.Diploid(tsls.Index(ts), model=model),
            reference.node_states(ts, ["A", "C"]),
            rng.integers(-1, 3, m),
            rho,
            mu,
            4,
        )
