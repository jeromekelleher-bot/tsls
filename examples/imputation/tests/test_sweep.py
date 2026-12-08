"""
Tests for the allele probabilities of sweep.py, against those from the
matrices of tsls (posterior.py) and from the dense matrices.
"""

import msprime
import numpy as np
import pytest
import tskit
import tsls
from test_posterior import dense_allele_probabilities, mosaic, simulate

import posterior
import sweep


def check(ts, h, *, recombination=1e-2, mismatch=1e-2, alleles=None):
    index = tsls.Index(ts, alleles=alleles)
    hmm = tsls.Hmm(index)
    arrays = posterior.tree_arrays(index)
    forward = hmm.forward_matrix(h, recombination, mismatch)
    backward = hmm.backward_matrix(
        h, recombination, mismatch, forward.normalisation_factor
    )
    state = sweep.forward(arrays, index.num_alleles, h, recombination, mismatch)
    np.testing.assert_allclose(state[0], forward.normalisation_factor, rtol=1e-9)
    Q, total = sweep.allele_probabilities(
        arrays, index.num_alleles, h, recombination, mismatch, state
    )
    np.testing.assert_allclose(total, 1, rtol=1e-9)
    expected, _ = posterior.allele_probabilities(arrays, forward, backward)
    np.testing.assert_allclose(Q, expected, rtol=1e-7, atol=1e-10)
    dense = dense_allele_probabilities(index, forward, backward)
    np.testing.assert_allclose(Q, dense, rtol=1e-7, atol=1e-10)
    # The same two passes in the C library
    library, factor = hmm.allele_probabilities(h, recombination, mismatch)
    np.testing.assert_allclose(factor, state[0], rtol=1e-9)
    width = library.shape[1]
    np.testing.assert_allclose(library, Q[:, :width], rtol=1e-7, atol=1e-10)
    assert np.all(Q[:, width:] == 0)
    return Q, state


def many_trees(seed, *, num_samples=20):
    """
    Return a tree sequence with a tree for every few sites, so that nodes
    enter and leave the tree between the sites with alleles.
    """
    ts = msprime.sim_ancestry(
        num_samples,
        population_size=1e3,
        sequence_length=2e5,
        recombination_rate=2e-7,
        random_seed=seed,
    )
    return msprime.sim_mutations(ts, rate=5e-7, random_seed=seed)


class TestAlleleProbabilities:
    @pytest.mark.parametrize("seed", range(1, 6))
    def test_infinite_alleles_like(self, seed):
        ts = simulate(seed, mutation_rate=2e-5)
        check(ts, mosaic(ts, seed, missing=0.5))

    @pytest.mark.parametrize("seed", range(1, 6))
    def test_binary_recurrent_and_back_mutations(self, seed):
        ts = simulate(seed, model=msprime.BinaryMutationModel(), mutation_rate=1e-3)
        num_mutations = np.bincount(ts.mutations_site, minlength=ts.num_sites)
        assert np.max(num_mutations) > 2
        assert np.any(ts.mutations_parent != tskit.NULL)
        check(ts, mosaic(ts, seed, missing=0.8, noise=0.05))

    @pytest.mark.parametrize("seed", range(1, 6))
    def test_several_alleles(self, seed):
        ts = simulate(seed, mutation_rate=1e-3)
        index = tsls.Index(ts)
        assert np.max(index.num_alleles) > 2
        check(ts, mosaic(ts, seed, missing=0.8, noise=0.05), mismatch=1e-3)

    def test_two_mutations_on_a_node(self):
        ts = simulate(3, mutation_rate=3e-3)
        site = ts.mutations_site
        node = ts.mutations_node
        assert np.any((site[1:] == site[:-1]) & (node[1:] == node[:-1]))
        check(ts, mosaic(ts, 3, missing=0.5), mismatch=1e-3)

    @pytest.mark.parametrize("missing", [0.0, 0.2, 0.9, 0.99, 1.0])
    def test_missing_data(self, missing):
        ts = simulate(4, model=msprime.BinaryMutationModel())
        h = mosaic(ts, 4, missing=missing)
        _, state = check(ts, h)
        is_break = state[3]
        assert np.all(is_break[h != tsls.MISSING_DATA])

    @pytest.mark.parametrize("seed", range(1, 4))
    def test_specified_alleles(self, seed):
        ts = simulate(seed, mutation_rate=1e-3)
        alleles = ("A", "C", "G", "T")
        h = mosaic(ts, seed, alleles=alleles, missing=0.7, noise=0.05)
        Q, _ = check(ts, h, mismatch=1e-3, alleles=alleles)
        assert Q.shape == (ts.num_sites, 4)

    @pytest.mark.parametrize("seed", range(1, 4))
    def test_many_roots(self, seed):
        ts = simulate(seed, model=msprime.BinaryMutationModel())
        ts = ts.decapitate(np.quantile(ts.nodes_time, 0.8))
        assert max(tree.num_roots for tree in ts.trees()) > 1
        check(ts, mosaic(ts, seed, missing=0.9, noise=0.02))

    def test_nodes_not_in_the_trees(self):
        ts = simulate(5, model=msprime.BinaryMutationModel())
        tables = ts.dump_tables()
        # Detach two samples, which leaves them in no tree
        tables.edges.keep_rows(~np.isin(tables.edges.child, [0, 1]))
        tables.mutations.keep_rows(~np.isin(tables.mutations.node, [0, 1]))
        tables.build_index()
        tables.compute_mutation_parents()
        detached = tables.tree_sequence()
        check(detached, mosaic(ts, 5, missing=0.9))

    def test_mutation_above_a_node_not_in_the_tree(self):
        ts = simulate(6, model=msprime.BinaryMutationModel())
        tables = ts.dump_tables()
        node = ts.mutations_node[0]
        tables.edges.keep_rows(
            (tables.edges.child != node) & (tables.edges.parent != node)
        )
        tables.build_index()
        tables.compute_mutation_parents()
        detached = tables.tree_sequence()
        assert node in detached.mutations_node
        h = mosaic(ts, 6, missing=0.9)
        # The site of the mutation is one that is summed from the nodes
        h[0] = tsls.MISSING_DATA
        check(detached, h)

    @pytest.mark.parametrize(
        ["recombination", "mismatch"],
        [(1e-6, 1e-6), (0.5, 0.1), (1e-3, 0.4), (0.0, 1e-2), (1.0, 1e-2)],
    )
    def test_rates(self, recombination, mismatch):
        ts = simulate(7, model=msprime.BinaryMutationModel())
        h = mosaic(ts, 7, missing=0.9, noise=0.05)
        check(ts, h, recombination=recombination, mismatch=mismatch)

    @pytest.mark.parametrize("seed", range(1, 4))
    def test_rates_of_each_site(self, seed):
        ts = many_trees(seed)
        rng = np.random.default_rng(seed)
        recombination = 10 ** rng.uniform(-8, 0, size=ts.num_sites)
        # Some sites forget everything, and some nothing
        recombination[rng.random(ts.num_sites) < 0.02] = 1
        recombination[rng.random(ts.num_sites) < 0.02] = 0
        mismatch = 10 ** rng.uniform(-6, -1, size=ts.num_sites)
        h = mosaic(ts, seed, missing=0.9, noise=0.05)
        check(ts, h, recombination=recombination, mismatch=mismatch)


class TestTreeChanges:
    """
    Nodes enter and leave the tree between the sites with alleles.
    """

    @pytest.mark.parametrize("seed", range(1, 6))
    @pytest.mark.parametrize("missing", [0.5, 0.95, 1.0])
    def test_many_trees(self, seed, missing):
        ts = many_trees(seed)
        assert ts.num_trees > 300
        h = mosaic(ts, seed, missing=missing, noise=0.02)
        _, state = check(ts, h, mismatch=1e-3)
        leave_node = state[12]
        assert len(leave_node) > 300

    @pytest.mark.parametrize("seed", range(1, 4))
    def test_nodes_leave_and_come_back(self, seed):
        ts = many_trees(seed, num_samples=40)
        h = mosaic(ts, seed, missing=0.98)
        _, state = check(ts, h, recombination=1e-3, mismatch=1e-4)
        leave_node = state[12]
        assert np.max(np.bincount(leave_node)) > 1

    @pytest.mark.parametrize(
        ["first", "last"], [(0, None), (5, -5), (None, -1), (100, 101)]
    )
    def test_alleles_at_a_few_sites(self, first, last):
        ts = many_trees(2)
        h = mosaic(ts, 2)
        typed = np.zeros(ts.num_sites, dtype=bool)
        for site in [first, last]:
            if site is not None:
                typed[site] = True
        h[~typed] = tsls.MISSING_DATA
        _, state = check(ts, h, recombination=1e-3)
        np.testing.assert_array_equal(state[3], typed)

    def test_one_site(self):
        ts = many_trees(1)
        ts = ts.delete_sites(np.arange(1, ts.num_sites))
        check(ts, np.array([1], dtype=np.int8))
        check(ts, np.array([tsls.MISSING_DATA], dtype=np.int8))

    def test_sites_of_empty_trees_at_the_ends(self):
        ts = many_trees(3)
        ts = ts.keep_intervals([[5e4, 1.5e5]], simplify=False)
        assert ts.first().num_edges == 0
        assert ts.last().num_edges == 0
        check(ts, mosaic(ts, 3, missing=0.95))


class TestFrames:
    def test_frame_is_reset_before_it_drifts(self):
        ts = simulate(2, model=msprime.BinaryMutationModel())
        h = np.full(ts.num_sites, tsls.MISSING_DATA, dtype=np.int8)
        _, state = check(ts, h, recombination=0.05)
        frame_P = state[1]
        is_break = state[3]
        assert 0 < np.sum(is_break) < 0.05 * ts.num_sites
        assert np.min(frame_P) >= sweep.SMALL_FRAME
        assert np.max(frame_P) <= sweep.LARGE_FRAME

    def test_values_are_stored_at_the_breaks_only(self):
        ts = many_trees(4)
        h = mosaic(ts, 4, missing=0.95)
        _, state = check(ts, h, recombination=1e-3)
        is_break = state[3]
        snap_start = state[7]
        snap_end = state[8]
        stored = snap_end - snap_start
        np.testing.assert_array_equal(is_break, h != tsls.MISSING_DATA)
        assert np.all(stored[:-1][is_break] > 0)
        assert np.all(stored[:-1][~is_break] == 0)
        # The values after the last site, which is not a break
        assert not is_break[-1]
        assert stored[-1] > 0

    def test_impossible_haplotype(self):
        ts = simulate(2, model=msprime.BinaryMutationModel())
        index = tsls.Index(ts)
        arrays = posterior.tree_arrays(index)
        h = mosaic(ts, 2, noise=0.2)
        with pytest.raises(ValueError, match="likelihood of zero"):
            sweep.forward(arrays, index.num_alleles, h, 0.0, 0.0)


class TestImpute:
    def haplotypes(self, ts, missing, **kwargs):
        return np.array(
            [mosaic(ts, seed, missing=missing, **kwargs) for seed in range(4)]
        )

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize(["window_size", "margin"], [(None, 0), (300, 100)])
    def test_same_as_the_matrices(self, num_threads, window_size, margin):
        ts = many_trees(2)
        H = self.haplotypes(ts, 0.9, noise=0.02)
        r = np.full(ts.num_sites, 1e-2)
        if window_size is None:
            window_size = ts.num_sites
        results = [
            posterior.impute(
                ts,
                H,
                r,
                1e-3,
                window_size=window_size,
                margin=margin,
                num_threads=num_threads,
                method=method,
            )
            for method in ["matrices", "sweep", "library"]
        ]
        for result in results[1:]:
            for matrices, swept in zip(results[0][:3], result[:3]):
                np.testing.assert_allclose(swept, matrices, rtol=1e-6, atol=1e-7)
        assert results[2][3]["sites"] == results[0][3]["sites"]
        assert results[2][3]["forward_time"] > 0
        stats = results[1][3]
        num_sites = results[0][3]["sites"]
        assert stats["sites"] == num_sites
        # Values are stored for the sites with alleles, and none backward
        assert 0 < stats["forward_values"] < results[0][3]["forward_values"] / 5
        assert stats["backward_values"] == 0
        assert stats["sum_time"] == 0

    @pytest.mark.parametrize("method", ["sweep", "library"])
    def test_specified_alleles(self, method):
        ts = simulate(4, mutation_rate=5e-4)
        alleles = ("A", "C", "G", "T")
        H = np.array([mosaic(ts, seed, alleles=alleles) for seed in range(2)])
        r = np.full(ts.num_sites, 1e-2)
        P, _, _, _ = posterior.impute(
            ts, H, r, 1e-9, alleles=alleles, window_size=50, method=method
        )
        assert P.shape == (2, ts.num_sites, 4)
        np.testing.assert_array_equal(np.argmax(P, axis=2), H)

    @pytest.mark.parametrize("method", ["sweep", "library"])
    def test_all_missing_has_likelihood_one(self, method):
        ts = many_trees(5)
        H = np.full((1, ts.num_sites), tsls.MISSING_DATA)
        r = np.full(ts.num_sites, 0.01)
        _, log_likelihood, log_leave_one_out, _ = posterior.impute(
            ts, H, r, 0.01, method=method
        )
        np.testing.assert_allclose(log_likelihood, 0, atol=1e-9)
        assert log_leave_one_out[0] == 0

    def test_bad_method(self):
        ts = simulate(1)
        H = np.zeros((1, ts.num_sites))
        with pytest.raises(ValueError, match="method"):
            posterior.impute(ts, H, np.zeros(ts.num_sites), 0.01, method="other")
