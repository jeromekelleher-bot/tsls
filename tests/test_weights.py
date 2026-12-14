"""Weighted recursions against explicit, dense transition matrices."""

import concurrent.futures

import numpy as np
import pytest
import tskit
from test_matching import ALLELES, EXAMPLES, single_tree_ts, wright_fisher_ts

import reference
import tsls


def dense(ts, model, h, rho, mu, weights):
    alleles, present, continuous = reference.node_states(ts, ALLELES)
    pi = weights * present
    denom = weights if model == "all_nodes" else pi
    pi = pi / denom.sum(1, keepdims=True)
    e = np.where(
        (alleles == h[:, None]) | (h[:, None] == -1), 1 - (len(ALLELES) - 1) * mu, mu
    )
    f = np.zeros_like(pi)
    b = present.astype(float)
    factors = np.zeros(len(h))
    steps = []
    prior = pi[0]
    for j, r in enumerate(rho):
        refresh = np.full(ts.num_nodes, r)
        if model == "conserving":
            refresh[~continuous[j]] = 1
        matrix = np.outer(refresh, pi[j]) + np.diag((1 - r) * continuous[j])
        steps.append(matrix * e[j])
        row = prior @ steps[j]
        factors[j] = row.sum()
        prior = f[j] = row / factors[j]
    for j in range(len(h) - 1, 0, -1):
        b[j - 1] *= (steps[j] @ b[j]) / factors[j]
    q = np.array(
        [
            np.bincount(a, weights=p, minlength=len(ALLELES))
            for a, p in zip(alleles, f * b)
        ]
    )
    return f, b, factors, q


class TestWeights:
    @pytest.mark.parametrize("model", ["tree_nodes", "all_nodes", "conserving"])
    @pytest.mark.parametrize("example", EXAMPLES.values())
    @pytest.mark.parametrize("period", [1, 3, 10000])
    def test_dense(self, model, example, period):
        ts = example()
        idx = tsls.Index(ts, alleles=ALLELES)
        m, n = ts.num_sites, ts.num_nodes
        rng = np.random.default_rng(42)
        starts = np.arange(0, m, period)
        weights = rng.integers(1, 8, (len(starts), n)).astype(float)
        weights[:, ::4] = 0
        w = tsls.CopyingWeights(
            idx,
            starts,
            np.arange(len(starts) + 1) * n,
            np.tile(np.arange(n), len(starts)),
            weights.ravel(),
        )
        rho = rng.uniform(0.01, 0.3, m)
        rho[::5] = 1
        h = rng.integers(0, 4, m, dtype=np.int8)
        h[1:] = -1
        kw = dict(model=model, copying_weights=w)
        args = (ts, h, rho, 0.03)
        f, b, nf, q = dense(ts, model, h, rho, 0.03, weights[np.arange(m) // period])
        forward = tsls.forward(*args, **kw)
        back = tsls.backward(*args, nf, **kw)
        p, scales = tsls.allele_probabilities(*args, **kw)
        for actual, expected in [
            (forward.decode(), f),
            (forward.normalisation_factor, nf),
            (back.decode(), b),
            (scales, nf),
            (p, q),
        ]:
            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)

    def test_reuse(self):
        ts = single_tree_ts()
        idx = tsls.Index(ts, alleles=ALLELES)
        h = np.full(ts.num_sites, -1, dtype="i1")
        args = h, 0.2, 0.03
        engine = tsls.AlleleProbabilities(idx)
        ref = engine.run(*args)
        with pytest.raises(tsls.MatchImpossible):
            engine.run(*args, copying_weights=np.zeros(ts.num_nodes))

        def run(scale):
            return tsls.AlleleProbabilities(idx).run(
                *args, copying_weights=np.full(ts.num_nodes, scale)
            )

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            for pair in [engine.run(*args), *pool.map(run, [1e-300, 1e300])]:
                for a, b in zip(pair, ref):
                    np.testing.assert_allclose(a, b)

    def test_persistence(self):
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        weights = tsls.CopyingWeights(index, [0, 1], [0, 1, 2], [0, 1], [1, 1])
        h = np.full(4, -1, dtype=np.int8)
        f = tsls.forward(ts, h, [1, 0, 0.25, 1], 0.01, copying_weights=weights)
        np.testing.assert_allclose(
            f.decode()[:, :2], [[1, 0], [1, 0], [0.75, 0.25], [0, 1]]
        )
        p, _ = tsls.allele_probabilities(
            ts, h, [1, 0, 0.25, 1], 0.01, copying_weights=weights
        )
        alleles = reference.node_states(ts, ALLELES)[0]
        np.testing.assert_allclose(p[1, alleles[1, 0]], 1)

    @pytest.mark.parametrize(
        "bad",
        [
            ([1], [0, 1], [0], [1]),
            ([0, 0], [0, 0, 1], [0], [1]),
            ([0, 4], [0, 0, 1], [0], [1]),
            ([0], [0, 2], [1, 1], [2, 1]),
            ([0], [0, 1], [0], [-1]),
            ([0], [0, 1], [0], [np.nan]),
            ([0], [0, 1], [0], [np.inf]),
            ([0], [0, 1], [7], [1]),
            ([0], [0, 1], [-1], [1]),
            ([0], [0, 2], [1], [1]),
            ([0], [0, 1], [0.5], [1]),
            ([0], [0, 1], [2**32], [1]),
            ([0], [0, 1], [0], [[1]]),
        ],
    )
    def test_validation(self, bad):
        with pytest.raises(ValueError):
            tsls.CopyingWeights(tsls.Index(single_tree_ts()), *bad)

    def test_default_and_ownership(self):
        ts = single_tree_ts()
        idx = tsls.Index(ts)
        nodes = np.array([0, 2, 1, 3])
        w = tsls.CopyingWeights(
            idx, [0, 2, 3], [0, 1, 3, 4], nodes, [0.5, 2, 3, 4], default_weight=1
        )
        nodes[:] = 1
        assert w.nodes[0] == 0
        with pytest.raises(ValueError):
            w.nodes.setflags(write=True)
        args = np.array([-1] * 4, dtype=np.int8), 0.2, 0.01
        with pytest.raises(ValueError, match="different index"):
            tsls.Forward(tsls.Index(ts)).run(*args, copying_weights=w)
        with pytest.raises(ValueError, match="different tree"):
            tsls.forward(single_tree_ts(), *args, copying_weights=w)
        with pytest.raises(ValueError):
            tsls.forward(ts, *args, copying_weights=[1, 2])
        f = tsls.forward(ts, *args, copying_weights=w)
        np.testing.assert_allclose(f.decode()[0], np.r_[0.5, np.ones(6)] / 6.5)
        b = tsls.backward(ts, *args, f.normalisation_factor, copying_weights=w)
        p, _ = tsls.allele_probabilities(ts, *args, copying_weights=w)
        alleles = reference.node_states(ts, [list(a) for a in idx.alleles])[0]
        for j, row in enumerate(f.decode() * b.decode()):
            np.testing.assert_allclose(
                p[j],
                np.bincount(alleles[j], weights=row, minlength=p.shape[1]),
                atol=1e-10,
            )

    def test_no_refresh(self):
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        empty = tsls.CopyingWeights(index, [0, 1], [0, 1, 1], [0], [1])
        h = np.full(4, -1, dtype=np.int8)
        f = tsls.forward(ts, h, 0, 0.01, copying_weights=empty)
        np.testing.assert_array_equal(f.decode()[:, 0], 1)
        p, nf = tsls.allele_probabilities(ts, h, 0, 0.01, copying_weights=empty)
        b = tsls.backward(ts, h, 0, 0.01, nf, copying_weights=empty)
        np.testing.assert_allclose(b.decode(), 1)
        np.testing.assert_allclose(p.sum(1), 1)
        with pytest.raises(tsls.MatchImpossible):
            tsls.allele_probabilities(ts, h, 0.01, 0.01, copying_weights=empty)

    def test_paths(self):
        # Exhaustively sum all paths through a schedule with changing support.
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        w = tsls.CopyingWeights(index, [0, 2], [0, 2, 4], [0, 4, 1, 6], [1, 3, 2, 3])
        pi = np.zeros((4, ts.num_nodes))
        pi[:2, [0, 4]] = [0.25, 0.75]
        pi[2:, [1, 6]] = [0.4, 0.6]
        h = np.array([1, -1, -1, 2], dtype="i1")
        alleles = reference.node_states(ts, ALLELES)[0]
        paths = np.indices((ts.num_nodes,) * 4).reshape(4, -1)
        prob = pi[0, paths[0]]
        for j, u in enumerate(paths):
            if j > 0:
                prob *= 0.2 * pi[j, u] + 0.8 * (u == paths[j - 1])
            prob *= np.where((h[j] == -1) | (alleles[j, u] == h[j]), 0.8, 0.05)
        p, nf = tsls.allele_probabilities(ts, h, 0.2, 0.05, copying_weights=w)
        np.testing.assert_allclose(nf.prod(), prob.sum())
        for j, u in enumerate(paths):
            expected = np.bincount(
                alleles[j, u], weights=prob / prob.sum(), minlength=len(ALLELES)
            )
            np.testing.assert_allclose(p[j], expected, atol=1e-12)

    def test_random_trees(self):
        ts = wright_fisher_ts(43, num_trees_hint=20, population_size=6, generations=10)
        idx = tsls.Index(ts, alleles=ALLELES)
        rng = np.random.default_rng(16)
        n = ts.num_nodes
        m = ts.num_sites
        starts = np.arange(0, m, 13)
        nodes = np.array([rng.choice(n, 12, replace=False) for _ in starts])
        for model in ["tree_nodes", "conserving", "all_nodes"]:
            values = rng.choice([0, 0.1, 0.4, 1, 3], size=nodes.shape)
            weights = np.full((len(starts), n), 0.03)
            weights[np.arange(len(starts))[:, None], nodes] = values
            w = tsls.CopyingWeights(
                idx,
                starts,
                np.arange(len(starts) + 1) * 12,
                nodes.ravel(),
                values.ravel(),
                0.03,
            )
            rho = rng.uniform(0, 0.1, m)
            h = np.full(m, -1, dtype=np.int8)
            h[::17] = 0
            f, b, nf, q = dense(ts, model, h, rho, 0.03, weights[np.arange(m) // 13])
            args = (ts, h, rho, 0.03)
            kw = dict(model=model, copying_weights=w)
            p, scales = tsls.allele_probabilities(*args, **kw)
            np.testing.assert_allclose(p, q, atol=1e-9, rtol=1e-9)
            np.testing.assert_allclose(scales, nf, atol=1e-10)
            np.testing.assert_allclose(tsls.forward(*args, **kw).decode(), f, atol=1e-10)
            np.testing.assert_allclose(
                tsls.backward(*args, nf, **kw).decode(), b, atol=1e-10
            )

    def test_stats(self):
        ts = single_tree_ts()
        engine = tsls.AlleleProbabilities(tsls.Index(ts, alleles=ALLELES))
        h = np.full(ts.num_sites, -1, dtype=np.int8)
        engine.run(h, 0.1, 0.01, copying_weights=np.ones(ts.num_nodes))
        stats = engine._stats()
        assert stats["missing_breaks"] == stats["missing_scans"] == 0
        assert stats["snapshot_entries"] > 0
        assert stats["spilled_entries"] == 0
        engine.run(h, 1, 0.01)
        assert engine._stats()["missing_breaks"] == ts.num_sites

    def test_unreachable_suffix(self):
        tables = tskit.Tree.generate_balanced(2, span=500).tree_sequence.dump_tables()
        for j in range(500):
            site = tables.sites.add_row(j, "A")
            tables.mutations.add_row(site, 0, "C")
        ts = tables.tree_sequence()
        args = ts, np.zeros(500, dtype="i1"), 0.1, 0.01
        p, nf = tsls.allele_probabilities(*args, copying_weights=[1, 0, 0])
        np.testing.assert_array_equal(p[:, 0], 0)
        np.testing.assert_allclose(p[:, 1], 1)
        b = tsls.backward(*args, nf, copying_weights=[1, 0, 0])
        np.testing.assert_allclose(b.decode([0]), 1)
