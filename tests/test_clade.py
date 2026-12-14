"""Compare the sparse segment bridge with dense smoothing at every site."""

import concurrent.futures

import msprime
import numpy as np
import pytest
import tskit

import tsls


def dense(index, x, mask, k, h, mu, g, local):
    ts = index.ts
    n = ts.num_samples
    eye = np.eye(n)
    matrices = []
    cuts = []
    last = None
    for j in np.flatnonzero(mask):
        tree = ts.at(ts.site(j).position)
        labels = []
        for u in ts.samples():
            while tree.parent(u) != -1 and tree.num_samples(tree.parent(u)) <= k:
                u = tree.parent(u)
            labels.append(u)
        same = np.equal.outer(labels, labels)
        generator = g * (1 / n - eye) + local * (same / same.sum(axis=1)[:, None] - eye)
        matrices.append(np.linalg.eigh(generator))
        if last is not None:
            cuts.append((last + x[j]) / 2)
        last = x[j]
    transitions = [eye]
    for a, b in zip(x[:-1], x[1:], strict=True):
        t = eye
        for (eig, vec), lo, hi in zip(
            matrices, [-np.inf, *cuts], [*cuts, np.inf], strict=True
        ):
            d = min(hi, b) - max(lo, a)
            if d > 0:
                t = t @ ((vec * np.exp(eig * d)) @ vec.T)
        transitions.append(t)
    genotypes = []
    forward = []
    norm = []
    emissions = []
    f = np.full(n, 1 / n)
    for j, v in enumerate(ts.variants(isolated_as_missing=False)):
        codes = [list(index.alleles[j]).index(a) for a in v.alleles]
        a = np.array(codes)[v.genotypes]
        genotypes.append(a)
        e = np.ones(n)
        if h[j] != -1:
            e = np.where(a == h[j], 1 - (int(index.num_alleles[j]) - 1) * mu[j], mu[j])
        emissions.append(e)
        f = (f @ transitions[j]) * e
        norm.append(f.sum())
        f = f / f.sum()
        forward.append(f)
    b = np.ones(n)
    out = np.zeros((len(x), max(index.num_alleles)))
    for j in reversed(range(len(x))):
        post = forward[j] * b
        np.add.at(out[j], genotypes[j], post / post.sum())
        b = transitions[j] @ (b * emissions[j]) / norm[j]
    return out, norm


@pytest.fixture
def example():
    tables = tskit.TableCollection(6)
    for time in [0, 0, 1, 2, 0]:
        tables.nodes.add_row(flags=1, time=time)
    for p, c in [(2, 0), (2, 1), (3, 2)]:
        tables.edges.add_row(0, 6, p, c)
    for j, u in enumerate([4, 0, 2, 3, 1, 0]):
        tables.sites.add_row(j, "0")
        tables.mutations.add_row(j, u, "1")
    return tsls.Index(tables.tree_sequence())


class TestCladeImputation:
    @pytest.mark.parametrize("k", [1, 4, 50])
    @pytest.mark.parametrize(("g", "local"), [(0, 0), (0.4, 0), (0, 1.3), (0.4, 1.3)])
    @pytest.mark.parametrize("binary", [True, False])
    def test_dense(self, k, g, local, binary):
        ts = msprime.sim_ancestry(
            6, sequence_length=103, recombination_rate=0.1, random_seed=11
        )
        ts = msprime.sim_mutations(
            ts, rate=0.6, model="binary" if binary else "jc69", random_seed=22
        )
        idx = tsls.Index(ts, alleles=["1", "0"] if binary else ["T", "A", "C", "G"])
        rng = np.random.default_rng(42)
        x = np.cumsum(rng.integers(0, 4, ts.num_sites)) * 0.08 - 1
        mask = np.arange(len(x)) % 4 == 2
        mask[[3, 4, 5]] = True
        h = np.where(mask, rng.integers(idx.num_alleles), -1).astype("i1")
        h[4] = -1
        mu = rng.uniform(0.01, 0.2, len(x))
        panel = tsls.CladeImputation(idx, x, mask, max_clade_size=k)
        expected = dense(idx, x, mask, k, h, mu, g, local)
        got = panel.run(h, mismatch=mu, global_rate=g, local_rate=local)
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)

    def test_internal_and_isolated(self, example):
        idx = example
        x = np.arange(6, dtype=float)
        mask = np.array([False, True, False, False, True, False])
        h = np.array([-1, 1, -1, -1, 0, -1], dtype="i1")
        panel = tsls.CladeImputation(idx, x, mask, max_clade_size=3)
        expected = dense(idx, x, mask, 3, h, np.full(6, 0.1), 0.2, 1)
        x[:] = 0
        mask[:] = False

        def run(_):
            return panel.run(h, global_rate=0.2, local_rate=1, mismatch=0.1)

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for prob, norm in pool.map(run, range(20)):
                np.testing.assert_allclose(prob, expected[0], atol=1e-14)
                np.testing.assert_allclose(norm, expected[1])

    @pytest.mark.parametrize("n", [1, 130, 65537])
    def test_storage(self, n):
        tables = tskit.TableCollection(4)
        for _ in range(n):
            tables.nodes.add_row(flags=1, time=0)
        root = tables.nodes.add_row(time=1)
        for u in range(n // 2):
            tables.edges.add_row(0, 4, root, u)
        for j, u in enumerate([0, root, 0, root]):
            tables.sites.add_row(j, "0")
            tables.mutations.add_row(j, u, "1")
        idx = tsls.Index(tables.tree_sequence())
        panel = tsls.CladeImputation(
            idx, [0, 0, 1, 2], [True, False, False, False], max_clade_size=n
        )
        prob, norm = panel.run([-1] * 4, global_rate=1e300, local_rate=1e300, mismatch=0)
        np.testing.assert_allclose(prob[:, 1], np.array([1, n // 2, 1, n // 2]) / n)
        np.testing.assert_equal(norm, 1)

    @pytest.mark.parametrize(
        ("x", "mask", "k"),
        [
            ([0] * 5, [True] * 6, 1),
            ([0] * 6, [True] * 5, 1),
            ([0] * 6, [False] * 6, 1),
            ([0] * 6, [True] * 6, 0),
            ([0] * 5 + [-1], [True] * 6, 1),
            ([np.nan] * 6, [True] * 6, 1),
        ],
    )
    def test_bad_panel(self, example, x, mask, k):
        with pytest.raises(ValueError):
            tsls.CladeImputation(example, x, mask, max_clade_size=k)

    def test_errors(self, example):
        panel = tsls.CladeImputation(
            example, [0] * 6, [True] * 5 + [False], max_clade_size=2
        )

        def run(h, mu=0.01, g=0.1, local=0.2):
            return panel.run(h, mismatch=mu, global_rate=g, local_rate=local)

        with pytest.raises(tsls.MatchImpossible):
            run([1] * 5 + [-1], 0)
        for h in [[0] * 6, [2] * 5 + [-1], [-1] * 5, [-2] * 6]:
            with pytest.raises(ValueError):
                run(h)
        for params in [(-1,), (1.01,), (0.1, np.nan), (0.1, 0.1, np.inf), ([0] * 2,)]:
            with pytest.raises(ValueError):
                run([-1] * 6, *params)

    def test_tiny_distance(self, example):
        # The two observed derived states are on disjoint donors.
        # Only a global draw can produce this path.
        panel = tsls.CladeImputation(
            example, [0, 1e-20, 1, 2, 3, 4], [True] * 6, max_clade_size=1
        )
        prob, norm = panel.run(
            [1, 1, -1, -1, -1, -1], mismatch=0, global_rate=2, local_rate=0
        )
        np.testing.assert_allclose(norm[:2], [0.2, 4e-21], rtol=1e-13)
        np.testing.assert_allclose(prob[:2, 1], 1)

    def test_one_site(self):
        tables = tskit.TableCollection(1)
        tables.nodes.add_row(flags=1, time=0)
        tables.sites.add_row(0, "A")
        index = tsls.Index(tables.tree_sequence(), alleles=["A"])
        panel = tsls.CladeImputation(index, [0], [True], max_clade_size=1)
        prob, norm = panel.run([0], global_rate=0, local_rate=1, mismatch=1)
        np.testing.assert_array_equal(prob, [[1.0]])
        np.testing.assert_array_equal(norm, [1.0])

    def test_no_samples(self):
        tables = tskit.TableCollection(1)
        tables.nodes.add_row(flags=0, time=0)
        tables.sites.add_row(0, "A")
        index = tsls.Index(tables.tree_sequence())
        with pytest.raises(ValueError):
            tsls.CladeImputation(index, [0], [True], max_clade_size=1)

    def test_mask_and_encoding_errors(self, example):
        panel = tsls.CladeImputation(
            example, np.arange(6), [True] + [False] * 5, max_clade_size=3
        )
        options = {"mismatch": 0.1, "global_rate": 1, "local_rate": 2}
        with pytest.raises(ValueError, match="non-marker"):
            panel.run([-1, 0, -1, -1, -1, -1], **options)
        with pytest.raises(ValueError, match="num_alleles"):
            panel.run([2, -1, -1, -1, -1, -1], **options)
        # A failed run leaves the immutable panel usable.
        prob, norm = panel.run([-1] * 6, **options)
        np.testing.assert_array_equal(norm, 1)
        np.testing.assert_allclose(prob[:, 1], [0.2, 0.2, 0.6, 0.8, 0.2, 0.2])
