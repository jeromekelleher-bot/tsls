"""Dense map oracle. Pad rectangular products only at site cuts."""

import msprime
import numpy as np
import pytest
from scipy.linalg import expm
from test_models import changing_forest_ts, empty_tree_ts

import reference
import tsls


def donors(tree):
    return np.flatnonzero(
        (tree.parent_array[:-1] >= 0) | (tree.left_child_array[:-1] >= 0)
    )


def generator(tree, fraction):
    ids = donors(tree)
    n = len(ids)
    local = np.zeros((n, n))
    D = 0
    for u in ids:
        group = np.flatnonzero([tree.is_descendant(v, u) for v in ids])
        m = len(group)
        D += m - 1
        local[np.ix_(group, group)] += 1 / m - np.eye(m)
    return (1 - fraction) * (1 / n - np.eye(n)) + fraction * n / max(1, D) * local


def matrices(ts, positions, hazards, fraction):
    out = [np.eye(ts.num_nodes)]
    for x, y in zip(ts.sites_position, ts.sites_position[1:]):
        tree = ts.at(x)
        initial = ids = donors(tree)
        product = np.eye(len(ids))
        while True:
            end = min(y, tree.interval.right)
            a, b = np.interp([x, end], positions, hazards)
            product = product @ expm((b - a) * generator(tree, fraction))
            if end < tree.interval.right:
                break
            tree.next()
            new = donors(tree)
            boundary = (ids[:, None] == new).astype(float)
            boundary[boundary.sum(axis=1) == 0] = 1 / len(new)
            product = product @ boundary
            ids = new
            x = end
        np.testing.assert_allclose(product.sum(axis=1), 1)
        assert np.min(product) >= -1e-14
        padded = np.zeros_like(out[0])
        padded[np.ix_(initial, ids)] = product
        out.append(padded)
    return out


class TestHierarchy:
    @pytest.mark.parametrize("seed", range(4))
    def test_smoothing(self, seed):
        rng = np.random.default_rng(seed)
        if seed % 2:
            ts = changing_forest_ts(rng, 40, 7).delete_sites(np.arange(1, 38, 2))
            alleles = ["C", "A"]
        else:
            ts = msprime.sim_ancestry(
                3, sequence_length=45, recombination_rate=0.1, random_seed=seed + 1
            )
            ts = msprime.sim_mutations(ts, rate=0.2, model="binary", random_seed=23)
            alleles = ["1", "0"]
        engine = tsls.Diploid(tsls.Index(ts, alleles=alleles), model="conserving")
        states = reference.node_states(ts, alleles)
        x = [0, 5, 12, ts.sequence_length]
        h = [0, 0, 1e-13, 3]
        m = ts.num_sites
        for f in [0.5, 0, 1]:
            T = matrices(ts, x, h, f)
            for rank in [2, 4]:
                for g in [
                    np.full(m, -1),
                    rng.choice([0, 2], m),
                    np.ones(m, int),
                    rng.integers(-1, 3, m),
                ]:
                    args = (*states, g, None, np.full(m, 0.03), "conserving")
                    if (g == 1).sum() <= 2:
                        expected = reference.diploid(*args, T=T)
                    else:
                        expected = reference.diploid_factors(*args, rank, T=T)
                    p = engine.run_map(g, x, h, 0.03, local_fraction=f, rank=rank)
                    for a, b in zip(
                        expected,
                        [p.genotype_probabilities, p.same_phase, p.normalisation_factor],
                    ):
                        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
                    assert p.log_likelihood == pytest.approx(
                        np.log(expected[2]).sum(), abs=1e-10
                    )
                    np.testing.assert_allclose(
                        p.dosage, expected[0] @ [0, 1, 2], rtol=0, atol=1e-10
                    )

    def test_empty_gap(self):
        ts = empty_tree_ts().delete_sites([2])
        engine = tsls.Diploid(tsls.Index(ts, alleles=["A", "C"]), model="conserving")
        with pytest.raises(tsls.LibraryError, match="No active donors"):
            engine.run_map([-1] * 4, [0, 12], [0, 0], 0.1, local_fraction=1)

    def test_inputs(self):
        ts = changing_forest_ts(np.random.default_rng(42), 3, 5)
        engine = tsls.Diploid(tsls.Index(ts, alleles=["A", "C"]), model="conserving")
        for x, h, f in [
            ([], [], 0),
            ([0, 2], [0], 1),
            ([0, 0], [0, 1], 0),
            ([0, 1], [0, 1], 0),
            ([0, np.inf], [0, 1], 0),
            ([0, 2], [0, np.nan], 0),
            ([0, 2], [1, 0], 0),
            ([0, 2], [0, 1], np.nan),
            ([0, 2], [0, 1], 1.1),
        ]:
            with pytest.raises((ValueError, tsls.LibraryError)):
                engine.run_map([1, -1, 1], x, h, 0.1, local_fraction=f)
        p = engine.run_map([1, -1, 1], [0, 2], [0, 1e6], 0.1, local_fraction=0.5)
        np.testing.assert_allclose(p.same_phase, [0.5])
