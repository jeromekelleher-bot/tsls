"""
Tests for the reference implementation (reference.py) under each of the
likelihood models, against the transition matrices of the models written
out in full.
"""

import itertools

import numpy as np
import pytest
from test_matching import ALLELES, EXAMPLES, gap_ts, noisy_queries, wright_fisher_ts

import reference
import tsls

A_NUM = len(ALLELES)
MODEL_EXAMPLES = dict(
    EXAMPLES,
    wright_fisher_1=lambda: wright_fisher_ts(1, num_trees_hint=60),
    wright_fisher_2=lambda: wright_fisher_ts(2, num_trees_hint=60),
)
RATES = [(0.05, 0.02), (0.3, 0.1), (1e-4, 1e-3)]


def transition_matrix(present, continuous, rho, model, j):
    """
    Return the matrix T of the specified model at site j: T[u, v] is the
    probability of copying node v at site j given node u at site j - 1.
    A recombination chooses among n nodes, either all the nodes or those in
    the tree at site j. A node that is in every tree from site j - 1 to
    site j recombines with probability rho, and otherwise stays. In the
    conserving model the other nodes of site j - 1 recombine, and in the
    other two they recombine with probability rho and are lost otherwise.
    The first site has no site before it: its nodes take the place of the
    nodes of the site before, and continuous[0] is present[0].
    """
    N = present.shape[1]
    n = N if model == "all_nodes" else np.sum(present[j])
    before = present[max(j - 1, 0)]
    T = np.zeros((N, N))
    for u in np.flatnonzero(before):
        for v in np.flatnonzero(present[j]):
            if continuous[j, u]:
                T[u, v] = rho[j] / n + (1 - rho[j]) * (u == v)
            elif model == "conserving":
                T[u, v] = 1 / n
            else:
                T[u, v] = rho[j] / n
    return T


def emissions(A, h, mu):
    """
    Return the (num_sites, num_nodes) array of the probability that each
    node emits the allele of the haplotype at each site.
    """
    return np.array(
        [reference.emission(A[j], h[j], mu[j], A_NUM) for j in range(len(h))]
    )


def model_example(name, model, rho, mu):
    """
    Return the (ts, args, forced, matrices) tuple for an example and a
    model: the leading arguments of the reference's functions up to the
    haplotype, those after it, and the transition matrix of each site.
    """
    ts = MODEL_EXAMPLES[name]()
    A, present, continuous = reference.node_states(ts, ALLELES)
    m = ts.num_sites
    rho_a = np.full(m, rho)
    mu_a = np.full(m, mu)
    n, forced = reference.model_arguments(present, model)
    T = [transition_matrix(present, continuous, rho_a, model, j) for j in range(m)]
    return ts, (A, present, continuous), (rho_a, mu_a, A_NUM, n), forced, T


def example_queries(ts, A, present):
    return noisy_queries(ts, A, present, 7)[:4]


class TestModelArguments:
    def test_arguments(self):
        ts = gap_ts()
        _, present, _ = reference.node_states(ts, ALLELES)
        assert reference.model_arguments(present, "all_nodes") == (6, False)
        n, forced = reference.model_arguments(present, "tree_nodes")
        assert list(n) == [5, 5, 5, 5]
        assert not forced
        n, forced = reference.model_arguments(present, "conserving")
        assert list(n) == [5, 5, 5, 5]
        assert forced

    def test_unknown_model(self):
        _, present, _ = reference.node_states(gap_ts(), ALLELES)
        with pytest.raises(ValueError, match="Unknown model"):
            reference.model_arguments(present, "none")

    def test_site_num_nodes(self):
        assert reference.site_num_nodes(7, 3) == 7
        assert reference.site_num_nodes(np.array([4, 0, 6]), 2) == 6
        # No nodes in the tree: the number is not used
        assert reference.site_num_nodes(np.array([4, 0, 6]), 1) == 1


@pytest.mark.parametrize("name", list(MODEL_EXAMPLES))
class TestTransitionMatrices:
    """
    What the models are, in their matrices.
    """

    def test_conserving_is_stochastic(self, name):
        _, (_, present, continuous), (rho, _, _, _), _, T = model_example(
            name, "conserving", 0.1, 0.02
        )
        for j in range(len(T)):
            before = present[max(j - 1, 0)]
            np.testing.assert_allclose(np.sum(T[j], axis=1)[before], 1, rtol=1e-12)

    @pytest.mark.parametrize("model", ["all_nodes", "tree_nodes"])
    def test_others_lose_probability(self, name, model):
        _, (_, present, continuous), _, _, T = model_example(name, model, 0.1, 0.02)
        num_tree_nodes = np.sum(present, axis=1)
        N = present.shape[1]
        for j in range(1, len(T)):
            before = present[j - 1]
            total = np.sum(T[j], axis=1)
            stays = before & continuous[j]
            leaves = before & ~continuous[j]
            n = N if model == "all_nodes" else num_tree_nodes[j]
            # A node that stays loses the part of its recombination that
            # lands outside the tree, and a node that leaves keeps only
            # the part that recombines into it.
            np.testing.assert_allclose(
                total[stays], 1 - 0.1 * (1 - num_tree_nodes[j] / n), rtol=1e-12
            )
            np.testing.assert_allclose(
                total[leaves], 0.1 * num_tree_nodes[j] / n, rtol=1e-12
            )

    def test_nodes_leave(self, name):
        # The models differ in every example but the single tree
        _, (_, present, continuous), _, _, _ = model_example(
            name, "all_nodes", 0.1, 0.02
        )
        leaves = np.sum(present[:-1] & ~continuous[1:])
        isolated = np.any(np.sum(present, axis=1) < present.shape[1])
        if name == "single_tree":
            assert leaves == 0
            assert not isolated
        else:
            assert leaves > 0 or isolated
        if name in ["gap", "wright_fisher_1", "wright_fisher_2"]:
            assert leaves > 0


@pytest.mark.parametrize("model", reference.MODELS)
@pytest.mark.parametrize("name", list(MODEL_EXAMPLES))
@pytest.mark.parametrize(("rho", "mu"), RATES)
class TestAgainstMatrices:
    """
    The recursions of the reference give what the matrices give.
    """

    def test_forward(self, name, model, rho, mu):
        ts, states, rates, forced, T = model_example(name, model, rho, mu)
        A, present, _ = states
        n = rates[3]
        for h in example_queries(ts, A, present):
            F, c = reference.forward(*states, h, *rates, forced=forced)
            E = emissions(A, h, rates[1])
            f = present[0] / reference.site_num_nodes(n, 0)
            for j in range(ts.num_sites):
                f = (f @ T[j]) * E[j]
                assert c[j] == pytest.approx(np.sum(f), rel=1e-10)
                f = f / np.sum(f)
                np.testing.assert_allclose(F[j], f, rtol=1e-10, atol=1e-300)

    def test_backward(self, name, model, rho, mu):
        ts, states, rates, forced, T = model_example(name, model, rho, mu)
        A, present, _ = states
        m = ts.num_sites
        for h in example_queries(ts, A, present):
            F, c = reference.forward(*states, h, *rates, forced=forced)
            B = reference.backward(*states, h, *rates, c, forced=forced)
            E = emissions(A, h, rates[1])
            b = present[m - 1].astype(float)
            np.testing.assert_array_equal(B[m - 1], b)
            for j in range(m - 2, -1, -1):
                b = T[j + 1] @ (E[j + 1] * b) / c[j + 1]
                np.testing.assert_allclose(B[j], b, rtol=1e-10, atol=1e-300)
            # The copying probabilities at each site
            np.testing.assert_allclose(np.sum(F * B, axis=1), 1, rtol=1e-10)

    def test_viterbi(self, name, model, rho, mu):
        ts, states, rates, forced, T = model_example(name, model, rho, mu)
        A, present, _ = states
        for h in example_queries(ts, A, present):
            V, c = reference.viterbi_matrix(*states, h, *rates, forced=forced)
            E = emissions(A, h, rates[1])
            # A path starts with the weight that forward gives its first
            # node before the emission there. Then the best path to each
            # node: one that stays on a node takes the diagonal, which is
            # the larger of staying and switching to the same node
            n_0 = reference.site_num_nodes(rates[3], 0)
            v = (present[0] / n_0) @ T[0]
            for j in range(ts.num_sites):
                if j > 0:
                    v = np.max(v[:, None] * T[j], axis=0)
                v = v * E[j]
                assert c[j] == pytest.approx(np.max(v), rel=1e-10)
                v = v / np.max(v)
                np.testing.assert_allclose(V[j], v, rtol=1e-10, atol=1e-300)
            log_likelihood = reference.viterbi_log_likelihood(
                *states, h, *rates, forced=forced
            )
            assert log_likelihood == pytest.approx(np.sum(np.log(c)))
            # One path is no more likely than all of them
            _, c = reference.forward(*states, h, *rates, forced=forced)
            assert log_likelihood <= np.sum(np.log(c)) + 1e-9

    def test_path_log_likelihood(self, name, model, rho, mu):
        ts, states, rates, forced, T = model_example(name, model, rho, mu)
        A, present, continuous = states
        m = ts.num_sites
        rng = np.random.default_rng(3)
        n_0 = reference.site_num_nodes(rates[3], 0)
        for h in example_queries(ts, A, present):
            E = emissions(A, h, rates[1])
            for _ in range(5):
                path = np.array(
                    [rng.choice(np.flatnonzero(present[j])) for j in range(m)]
                )
                # Stay on the node where that is possible, half of the time
                for j in range(1, m):
                    if continuous[j, path[j - 1]] and rng.random() < 0.5:
                        path[j] = path[j - 1]
                start = (present[0] / n_0) @ T[0]
                expected = np.log(start[path[0]] * E[0, path[0]])
                for j in range(1, m):
                    u, v = path[j - 1], path[j]
                    expected += np.log(T[j][u, v] * E[j, v])
                value = reference.path_log_likelihood(
                    *states, h, *rates, path, forced=forced
                )
                assert value == pytest.approx(expected, rel=1e-10)
                assert value <= reference.viterbi_log_likelihood(
                    *states, h, *rates, forced=forced
                ) * (1 - 1e-12)


@pytest.mark.parametrize("name", list(MODEL_EXAMPLES))
class TestConserving:
    """
    The conserving model loses no probability.
    """

    def test_all_missing(self, name):
        # A missing allele has the weight of a match, and nothing else is
        # lost
        ts = MODEL_EXAMPLES[name]()
        A, present, continuous = reference.node_states(ts, ALLELES)
        m = ts.num_sites
        h = np.full(m, tsls.MISSING_DATA, dtype=np.int8)
        rho = np.full(m, 0.1)
        mu = np.full(m, 0.02)
        expected = m * np.log(1 - (A_NUM - 1) * 0.02)
        leaves = np.any(present[:-1] & ~continuous[1:])
        isolated = np.any(np.sum(present, axis=1) < ts.num_nodes)
        for model in reference.MODELS:
            n, forced = reference.model_arguments(present, model)
            _, c = reference.forward(
                A, present, continuous, h, rho, mu, A_NUM, n, forced=forced
            )
            value = np.sum(np.log(c))
            if model == "conserving":
                assert value == pytest.approx(expected, rel=1e-12)
            elif leaves or (model == "all_nodes" and isolated):
                assert value < expected - 1e-6
            else:
                assert value == pytest.approx(expected, rel=1e-12)


def test_conserving_likelihoods_sum_to_one():
    # Over every haplotype of four sites with five alleles
    ts = gap_ts()
    A, present, continuous = reference.node_states(ts, ALLELES)
    m = ts.num_sites
    rho = np.array([0.1, 0.2, 0.05, 0.3])
    mu = np.array([0.02, 0.1, 0.01, 0.05])
    totals = {}
    for model in reference.MODELS:
        n, forced = reference.model_arguments(present, model)
        total = 0
        for h in itertools.product(range(A_NUM), repeat=m):
            _, c = reference.forward(
                A, present, continuous, np.array(h), rho, mu, A_NUM, n, forced=forced
            )
            total += np.prod(c)
        totals[model] = total
    assert totals["conserving"] == pytest.approx(1, rel=1e-12)
    assert totals["all_nodes"] < totals["tree_nodes"] < 0.9


@pytest.mark.parametrize("name", list(MODEL_EXAMPLES))
@pytest.mark.parametrize("rho", [0.05, 0.3, 1e-4])
def test_tree_nodes_is_all_nodes_with_other_rates(name, rho):
    # A recombination among the nodes in the tree with probability r' is a
    # recombination among all n nodes with probability r, up to a factor
    # that is the same for every path, when the odds r / (n (1 - r)) are
    # the same: tsls's helpers convert one to the other.
    ts = MODEL_EXAMPLES[name]()
    A, present, continuous = reference.node_states(ts, ALLELES)
    m = ts.num_sites
    N = ts.num_nodes
    num_tree_nodes = np.sum(present, axis=1)
    r_tree = np.full(m, rho)
    r_all = tsls.recombination_probability(tsls.switch_odds(r_tree, num_tree_nodes), N)
    np.testing.assert_allclose(
        r_all / (N * (1 - r_all)), r_tree / (num_tree_nodes * (1 - r_tree)), rtol=1e-12
    )
    assert np.all(r_all >= r_tree)
    mu = np.full(m, 0.02)
    for h in example_queries(ts, A, present):
        args = (A, present, continuous, h)
        F1, c1 = reference.forward(*args, r_tree, mu, A_NUM, num_tree_nodes)
        F2, c2 = reference.forward(*args, r_all, mu, A_NUM, N)
        np.testing.assert_allclose(F1, F2, rtol=1e-10, atol=1e-300)
        factor = (1 - r_all) / (1 - r_tree)
        factor[0] *= num_tree_nodes[0] / N
        np.testing.assert_allclose(c2 / c1, factor, rtol=1e-10)
        B1 = reference.backward(*args, r_tree, mu, A_NUM, num_tree_nodes, c1)
        B2 = reference.backward(*args, r_all, mu, A_NUM, N, c2)
        np.testing.assert_allclose(B1, B2, rtol=1e-10, atol=1e-300)
        V1, _ = reference.viterbi_matrix(*args, r_tree, mu, A_NUM, num_tree_nodes)
        V2, _ = reference.viterbi_matrix(*args, r_all, mu, A_NUM, N)
        np.testing.assert_allclose(V1, V2, rtol=1e-10, atol=1e-300)
