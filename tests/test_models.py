"""
Tests for the likelihood models of tsls.Hmm, tsls.Sweep and
tsls.MatchingManager (docs/likelihood_model.md): every algorithm against
the reference implementation in each model.
"""

import numpy as np
import pytest
import tskit
from test_matching import (
    ALLELES,
    FULL,
    check_breakpoint_ranges,
    finalise,
    isolated_root_ts,
    noisy_queries,
    path_by_site,
    queries,
    single_tree_ts,
)
from test_reference import MODEL_EXAMPLES

import reference
import tsls

A_NUM = len(ALLELES)
MODELS = ["all_nodes", "tree_nodes"]
RATES = [(0.05, 0.02), (0.3, 0.1), (1e-4, 1e-3)]


@pytest.fixture(scope="module", params=list(MODEL_EXAMPLES))
def example(request):
    ts = MODEL_EXAMPLES[request.param]()
    return ts, tsls.Index(ts, alleles=ALLELES), reference.node_states(ts, ALLELES)


def example_queries(ts, states):
    A, present, _ = states
    return queries(ts, A, present)[:5] + noisy_queries(ts, A, present, 11)[:3]


def reference_arguments(states, model, h, rho, mu, start=0, end=None):
    """
    Return the (args, forced) tuple of the positional arguments of the
    reference's functions, from A to n, and its forced argument, for the
    specified model and the sites [start, end) of a haplotype, with a rate
    for every site or one for all of them.
    """
    A, present, continuous = states
    m = len(A)
    if end is None:
        end = m
    n, forced = reference.model_arguments(present, model)
    if np.ndim(n) > 0:
        n = n[start:end]
    # The first site of a window has no site before it
    continuous = continuous[start:end].copy()
    continuous[0] = present[start]
    args = (
        A[start:end],
        present[start:end],
        continuous,
        h[start:end],
        np.broadcast_to(rho, m)[start:end],
        np.broadcast_to(mu, m)[start:end],
        A_NUM,
        n,
    )
    return args, forced


def check_viterbi(ts, hmm, states, h, rho, mu, start=0, end=None, **kwargs):
    """
    Check the Viterbi path of the Hmm, and the ranges of its breakpoints,
    against the reference in the Hmm's model, and return the match.
    """
    A = states[0]
    if end is None:
        end = ts.num_sites
    args, forced = reference_arguments(states, hmm.model, h, rho, mu, start, end)
    match = hmm.viterbi(h, rho, mu, start, end, **kwargs)
    path = path_by_site(ts, match.left, match.right, match.parent, start, end)
    np.testing.assert_array_equal(
        match.matched_haplotype[start:end], A[np.arange(start, end), path]
    )
    value = reference.path_log_likelihood(*args, path, forced=forced)
    optimum = reference.viterbi_log_likelihood(*args, forced=forced)
    assert value == pytest.approx(optimum, rel=1e-9)
    check_breakpoint_ranges(ts, match, args, start, forced=forced)
    return match


def check_matrices(hmm, states, h, rho, mu, *, rtol=1e-10):
    """
    Check the Viterbi, forward and backward matrices of the Hmm, and the
    allele probabilities of a Sweep, against the reference in the Hmm's
    model.
    """
    A = states[0]
    args, forced = reference_arguments(states, hmm.model, h, rho, mu)
    vm = hmm.viterbi_matrix(h, rho, mu).matrix
    V, c = reference.viterbi_matrix(*args, forced=forced)
    np.testing.assert_allclose(vm.normalisation_factor, c, rtol=rtol)
    np.testing.assert_allclose(vm.decode(), V, rtol=rtol, atol=1e-300)

    fm = hmm.forward_matrix(h, rho, mu)
    F, c = reference.forward(*args, forced=forced)
    np.testing.assert_allclose(fm.normalisation_factor, c, rtol=rtol)
    np.testing.assert_allclose(fm.decode(), F, rtol=rtol, atol=1e-300)
    bm = hmm.backward_matrix(h, rho, mu, fm.normalisation_factor)
    B = reference.backward(*args, c, forced=forced)
    np.testing.assert_allclose(bm.decode(), B, rtol=rtol, atol=1e-300)

    sweep = tsls.Sweep(hmm.index, model=hmm.model)
    Q, norm = sweep.allele_probabilities(h, rho, mu)
    np.testing.assert_allclose(norm, c, rtol=rtol)
    expected = np.zeros_like(Q)
    for allele in range(A_NUM):
        expected[:, allele] = np.sum(np.where(A == allele, F * B, 0), axis=1)
    np.testing.assert_allclose(Q, expected, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("model", MODELS)
class TestAgainstReference:
    @pytest.mark.parametrize(("rho", "mu"), RATES)
    @pytest.mark.parametrize("sparse_min_sites", [None, 1, FULL])
    def test_viterbi(self, example, model, rho, mu, sparse_min_sites):
        ts, index, states = example
        hmm = tsls.Hmm(index, model=model, extended_checks=True)
        for h in example_queries(ts, states):
            check_viterbi(ts, hmm, states, h, rho, mu, sparse_min_sites=sparse_min_sites)

    @pytest.mark.parametrize(("rho", "mu"), RATES)
    def test_matrices(self, example, model, rho, mu):
        ts, index, states = example
        hmm = tsls.Hmm(index, model=model, extended_checks=True)
        for h in example_queries(ts, states):
            check_matrices(hmm, states, h, rho, mu)

    @pytest.mark.parametrize("sparse_min_sites", [None, 1, FULL])
    def test_windows(self, example, model, sparse_min_sites):
        ts, index, states = example
        hmm = tsls.Hmm(index, model=model, extended_checks=True)
        m = ts.num_sites
        rng = np.random.default_rng(5)
        windows = [(start, end) for start in range(m) for end in range(start + 1, m + 1)]
        if len(windows) > 40:
            windows = [windows[j] for j in rng.choice(len(windows), 40, replace=False)]
        for h in example_queries(ts, states)[-2:]:
            for start, end in windows:
                check_viterbi(
                    ts,
                    hmm,
                    states,
                    h,
                    0.05,
                    0.02,
                    start,
                    end,
                    sparse_min_sites=sparse_min_sites,
                )

    @pytest.mark.parametrize("seed", [1, 2])
    def test_per_site_rates(self, example, model, seed):
        ts, index, states = example
        hmm = tsls.Hmm(index, model=model, extended_checks=True)
        rng = np.random.default_rng(seed)
        m = ts.num_sites
        rho = rng.uniform(0.001, 0.3, size=m)
        mu = rng.uniform(0.001, 0.1, size=m)
        for h in example_queries(ts, states):
            for sparse_min_sites in [None, 1, FULL]:
                check_viterbi(
                    ts, hmm, states, h, rho, mu, sparse_min_sites=sparse_min_sites
                )
            check_matrices(hmm, states, h, rho, mu)

    def test_pruning(self, example, model):
        # The path is exact with a threshold for more mismatches and
        # switches than it has, from the number of nodes of the model
        ts, index, states = example
        hmm = tsls.Hmm(index, model=model, extended_checks=True)
        m = ts.num_sites
        rho = np.full(m, 0.05)
        mu = np.full(m, 0.02)
        n, _ = reference.model_arguments(states[1], model)
        threshold = tsls.path_threshold(
            min(8, m),
            mu,
            A_NUM,
            num_switches=min(5, m),
            recombination=rho,
            num_nodes=np.maximum(n, 1),
        )
        for h in noisy_queries(ts, states[0], states[1], 3):
            check_viterbi(ts, hmm, states, h, rho, mu, prune_threshold=threshold)


def nodes_leave_ts():
    """
    Return a tree sequence in which the tree of each site has a different
    number of nodes, and none has all six: node 5 is in no tree.

    2.00┊   4   ┊   4   ┊   4   ┊   4   ┊
        ┊   ┃   ┊  ┏┻┓  ┊ ┏━╋━┓ ┊ ┏━┻┓  ┊
    1.00┊   ┃   ┊  ┃ ┃  ┊ ┃ ┃ ┃ ┊ ┃  3  ┊
        ┊   ┃   ┊  ┃ ┃  ┊ ┃ ┃ ┃ ┊ ┃ ┏┻┓ ┊
    0.00┊   0   ┊  0 1  ┊ 0 1 2 ┊ 0 1 2 ┊
        0       2       4       6       8
    """
    tables = tskit.TableCollection(sequence_length=8)
    for time in [0, 0, 0, 1, 2, 0]:
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE if time == 0 else 0, time=time)
    for left, right, parent, child in [
        (0, 8, 4, 0),
        (2, 6, 4, 1),
        (4, 6, 4, 2),
        (6, 8, 4, 3),
        (6, 8, 3, 1),
        (6, 8, 3, 2),
    ]:
        tables.edges.add_row(left, right, parent, child)
    for position, node in [(1, 0), (3, 1), (5, 2), (7, 3)]:
        site = tables.sites.add_row(position=position, ancestral_state="A")
        tables.mutations.add_row(site=site, node=node, derived_state="C")
    return finalise(tables)


class TestModelsDiffer:
    def test_num_tree_nodes(self):
        ts = nodes_leave_ts()
        assert ts.num_nodes == 6
        assert list(tsls.Index(ts).num_tree_nodes) == [2, 3, 4, 5]

    def test_first_site(self):
        # The start is uniform over the nodes that a recombination chooses
        # among: at the first site all 6 nodes, or the 2 in the tree, of
        # which one has the allele of the haplotype. There is no
        # recombination, so the values are those of the start.
        ts = nodes_leave_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        mu = 1e-9
        c_all = tsls.Hmm(index).forward_matrix(h, 0, mu).normalisation_factor
        hmm = tsls.Hmm(index, model="tree_nodes")
        c_tree = hmm.forward_matrix(h, 0, mu).normalisation_factor
        assert c_all[0] == pytest.approx(1 / 6)
        assert c_tree[0] == pytest.approx(1 / 2)

    def test_certain_recombination(self):
        # After a certain recombination every node in the tree is as likely
        # as the others. Nothing is lost in tree_nodes; in all_nodes the
        # recombinations onto the nodes that are not in the tree are. With
        # no mismatch, a site with no allele has the same value for all.
        ts = nodes_leave_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        h = np.full(ts.num_sites, tsls.MISSING_DATA, dtype=np.int8)
        num_tree_nodes = index.num_tree_nodes
        fm = tsls.Hmm(index, model="tree_nodes").forward_matrix(h, 1, 0)
        np.testing.assert_allclose(fm.normalisation_factor, 1)
        F = fm.decode()
        for j in range(ts.num_sites):
            assert np.sum(F[j] > 0) == num_tree_nodes[j]
            np.testing.assert_allclose(F[j][F[j] > 0], 1 / num_tree_nodes[j])
        fm = tsls.Hmm(index, model="all_nodes").forward_matrix(h, 1, 0)
        # The start is uniform over the same nodes, so the first site has
        # the factor twice
        expected = num_tree_nodes / 6
        expected[0] *= num_tree_nodes[0] / 6
        np.testing.assert_allclose(fm.normalisation_factor, expected)

    def test_same_when_every_node_is_in_the_tree(self):
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        A, present, _ = reference.node_states(ts, ALLELES)
        assert np.all(present)
        hmm1 = tsls.Hmm(index, model="all_nodes")
        hmm2 = tsls.Hmm(index, model="tree_nodes")
        for h in queries(ts, A, present):
            np.testing.assert_array_equal(
                hmm1.forward_matrix(h, 0.05, 0.02).normalisation_factor,
                hmm2.forward_matrix(h, 0.05, 0.02).normalisation_factor,
            )
            match1 = hmm1.viterbi(h, 0.05, 0.02)
            match2 = hmm2.viterbi(h, 0.05, 0.02)
            for name in ["left", "parent", "left_min", "left_max"]:
                np.testing.assert_array_equal(
                    getattr(match1, name), getattr(match2, name)
                )

    def test_switch_where_fewer_nodes(self):
        # Nodes 1 and 2 have the same alleles at the sites between the
        # first and the last, and the haplotype has the allele of node 1 at
        # the first and of node 2 at the last, so the path switches between
        # them. Every position costs the same when a recombination chooses
        # among all the nodes. Among the nodes in the tree, it costs least
        # where the tree has the fewest, which is where node 3 is not in
        # it.
        tables = tskit.TableCollection(sequence_length=6)
        for time in [1, 0, 0, 0]:
            tables.nodes.add_row(time=time)
        for left, right, parent, child in [
            (0, 6, 0, 1),
            (0, 6, 0, 2),
            (0, 2, 0, 3),
            (4, 6, 0, 3),
        ]:
            tables.edges.add_row(left, right, parent, child)
        for position in range(6):
            tables.sites.add_row(position=position, ancestral_state="A")
        tables.mutations.add_row(site=0, node=1, derived_state="C")
        tables.mutations.add_row(site=5, node=2, derived_state="C")
        ts = finalise(tables)
        index = tsls.Index(ts, alleles=ALLELES)
        assert list(index.num_tree_nodes) == [4, 4, 3, 3, 4, 4]
        h = np.array([1, 0, 0, 0, 0, 1], dtype=np.int8)
        match = tsls.Hmm(index).viterbi(h, 0.01, 1e-6)
        assert list(match.parent) == [2, 1]
        assert (match.left_min[0], match.left_max[0]) == (1, 5)
        match = tsls.Hmm(index, model="tree_nodes").viterbi(h, 0.01, 1e-6)
        assert list(match.parent) == [2, 1]
        assert (match.left_min[0], match.left_max[0]) == (2, 3)


@pytest.mark.parametrize("rho", [0.05, 0.3, 1e-4])
def test_tree_nodes_is_all_nodes_with_other_rates(example, rho):
    # The two models are the same up to a factor that is the same for every
    # path when the rates are converted with the number of nodes of each
    ts, index, states = example
    m = ts.num_sites
    num_tree_nodes = np.maximum(index.num_tree_nodes, 1)
    r_tree = np.full(m, rho)
    r_all = tsls.recombination_probability(
        tsls.switch_odds(r_tree, num_tree_nodes), ts.num_nodes
    )
    mu = np.full(m, 0.02)
    hmm_tree = tsls.Hmm(index, model="tree_nodes", extended_checks=True)
    hmm_all = tsls.Hmm(index, model="all_nodes", extended_checks=True)
    # The factor of the transition into each site, and of the start
    factor = (1 - r_all) / (1 - r_tree)
    factor[0] *= num_tree_nodes[0] / ts.num_nodes
    for h in example_queries(ts, states):
        fm_tree = hmm_tree.forward_matrix(h, r_tree, mu)
        fm_all = hmm_all.forward_matrix(h, r_all, mu)
        np.testing.assert_allclose(
            fm_tree.decode(), fm_all.decode(), rtol=1e-9, atol=1e-300
        )
        np.testing.assert_allclose(
            fm_all.normalisation_factor / fm_tree.normalisation_factor,
            factor,
            rtol=1e-9,
        )
        bm_tree = hmm_tree.backward_matrix(h, r_tree, mu, fm_tree.normalisation_factor)
        bm_all = hmm_all.backward_matrix(h, r_all, mu, fm_all.normalisation_factor)
        np.testing.assert_allclose(
            bm_tree.decode(), bm_all.decode(), rtol=1e-9, atol=1e-300
        )
        np.testing.assert_allclose(
            hmm_tree.viterbi_matrix(h, r_tree, mu).matrix.decode(),
            hmm_all.viterbi_matrix(h, r_all, mu).matrix.decode(),
            rtol=1e-9,
            atol=1e-300,
        )
        # The path of one is a best path of the other
        match = hmm_all.viterbi(h, r_all, mu)
        path = path_by_site(ts, match.left, match.right, match.parent)
        args, forced = reference_arguments(states, "tree_nodes", h, r_tree, mu)
        value = reference.path_log_likelihood(*args, path, forced=forced)
        optimum = reference.viterbi_log_likelihood(*args, forced=forced)
        assert value == pytest.approx(optimum, rel=1e-9)


def empty_tree_ts():
    """
    Return a tree sequence with five sites, the third of which is in a tree
    with no nodes.
    """
    tables = tskit.TableCollection(sequence_length=12)
    for time in [0, 0, 1]:
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE if time == 0 else 0, time=time)
    for left, right in [(0, 4), (8, 12)]:
        tables.edges.add_row(left, right, 2, 0)
        tables.edges.add_row(left, right, 2, 1)
    for position in [1, 2, 6, 9, 10]:
        tables.sites.add_row(position=position, ancestral_state="A")
    tables.mutations.add_row(site=0, node=0, derived_state="C")
    tables.mutations.add_row(site=4, node=1, derived_state="C")
    return finalise(tables)


@pytest.mark.parametrize("model", MODELS)
class TestEmptyTree:
    """
    A site in a tree with no nodes has no states, in any model.
    """

    def test_match_impossible(self, model):
        ts = empty_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        assert list(index.num_tree_nodes) == [3, 3, 0, 3, 3]
        hmm = tsls.Hmm(index, model=model, extended_checks=True)
        h = np.zeros(ts.num_sites, dtype=np.int8)
        with pytest.raises(tsls.MatchImpossible):
            hmm.viterbi(h, 0.1, 0.01)
        with pytest.raises(tsls.MatchImpossible):
            hmm.forward_matrix(h, 0.1, 0.01)
        with pytest.raises(tsls.MatchImpossible):
            tsls.Sweep(index, model=model).allele_probabilities(h, 0.1, 0.01)

    def test_windows_on_either_side(self, model):
        ts = empty_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        states = reference.node_states(ts, ALLELES)
        hmm = tsls.Hmm(index, model=model, extended_checks=True)
        h = np.array([1, 0, 0, 0, 1], dtype=np.int8)
        for start, end in [(0, 2), (0, 1), (3, 5), (4, 5)]:
            match = check_viterbi(ts, hmm, states, h, 0.1, 0.01, start, end)
            assert len(match.parent) == 1


class TestParameter:
    def test_default(self):
        index = tsls.Index(isolated_root_ts())
        assert tsls.Hmm(index).model == "all_nodes"
        assert tsls.Sweep(index).model == "all_nodes"
        with tsls.MatchingManager(index) as manager:
            assert manager.model == "all_nodes"

    @pytest.mark.parametrize("model", MODELS)
    def test_attribute(self, model):
        index = tsls.Index(isolated_root_ts())
        assert tsls.Hmm(index, model=model).model == model
        assert tsls.Sweep(index, model=model).model == model
        with tsls.MatchingManager(index, model=model) as manager:
            assert manager.model == model

    def test_keyword_only(self):
        index = tsls.Index(isolated_root_ts())
        with pytest.raises(TypeError):
            tsls.Hmm(index, "tree_nodes")
        with pytest.raises(TypeError):
            tsls.Sweep(index, "tree_nodes")
        with pytest.raises(TypeError):
            tsls.MatchingManager(index, "tree_nodes")

    @pytest.mark.parametrize(
        "model", ["", "tree", "ALL_NODES", None, 0, 1, ["all_nodes"]]
    )
    @pytest.mark.parametrize("cls", [tsls.Hmm, tsls.Sweep, tsls.MatchingManager])
    def test_unknown_model(self, cls, model):
        index = tsls.Index(isolated_root_ts())
        with pytest.raises(ValueError, match="Unknown model.*all_nodes"):
            cls(index, model=model)

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_manager(self, model, num_threads):
        # The Hmms of a manager have its model
        ts = MODEL_EXAMPLES["wright_fisher_1"]()
        index = tsls.Index(ts, alleles=ALLELES)
        states = reference.node_states(ts, ALLELES)
        H = example_queries(ts, states)
        hmm = tsls.Hmm(index, model=model)
        expected = [hmm.viterbi(h, 0.05, 0.02) for h in H]

        def run_match(hmm, item):
            k, h = item
            return k, hmm.model, hmm.viterbi(h, 0.05, 0.02)

        with tsls.MatchingManager(
            index, model=model, num_threads=num_threads
        ) as manager:
            results = list(manager.run(run_match, enumerate(H)))
        # The results are in the order that the matches finish
        assert sorted(k for k, _, _ in results) == list(range(len(H)))
        for k, hmm_model, match in results:
            other = expected[k]
            assert hmm_model == model
            for name in ["left", "parent", "left_min", "left_max"]:
                np.testing.assert_array_equal(getattr(match, name), getattr(other, name))
