"""Distributional checks for repeated haploid posterior draws."""

import numpy as np
import pytest
import tskit
from test_matching import path_by_site
from test_models import changing_forest_ts

import reference
import tsls


@pytest.fixture
def forest():
    ts = changing_forest_ts(np.random.default_rng(42), 16, 8)
    return tsls.Index(ts, alleles=["A", "C"])


@pytest.fixture
def pair():
    t = tskit.TableCollection(4)
    t.nodes.add_row(flags=1, time=0)
    t.nodes.add_row(flags=1, time=1)
    t.edges.add_row(0, 4, 1, 0)
    for j in range(4):
        t.sites.add_row(j, "0")
        t.mutations.add_row(j, 0, "1")
    return tsls.Index(t.tree_sequence())


def same_path(a, b):
    for key in ["parent", "left", "right", "matched_haplotype"]:
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))


class TestBatch:
    @pytest.mark.parametrize("model", reference.MODELS)
    def test_prefix(self, forest, model):
        sampler = tsls.PathSampler(forest, model=model, extended_checks=True)
        score = tsls.LogLikelihood(forest, model=model, extended_checks=True)
        ts = forest.ts
        states = reference.node_states(ts, ["A", "C"])[0]
        h = np.arange(ts.num_sites, dtype=np.int8) % 3 - 1
        args = (h, 0.15, 0.02, 2, 14)
        ll = score.run(*args)
        first = sampler.run(*args, seed=2**64 - 1)
        assert first.log_likelihood == pytest.approx(ll)
        big = sampler.run_many(*args, num_draws=19, seed=2**64 - 1)
        same_path(big.paths[0], first.path)
        for count in [1, 2, 3, 4, 6, 9, 16, 17]:
            small = sampler.run_many(*args, num_draws=count, seed=2**64 - 1)
            assert len(small.paths) == count
            for i, path in enumerate(small.paths):
                same_path(path, big.paths[i])
                donors = path_by_site(ts, path.left, path.right, path.parent, 2, 14)
                expected = np.full(ts.num_sites, -1)
                expected[2:14] = states[np.arange(2, 14), donors]
                np.testing.assert_array_equal(path.matched_haplotype, expected)

    def test_independent_paths(self, pair):
        sampler = tsls.PathSampler(pair)
        paths = sampler.run_many([-1] * 4, 0.25, 0, num_draws=8192, seed=17).paths
        a = np.array([p.matched_haplotype for p in paths])
        assert a.mean() == pytest.approx(0.5, abs=0.02)
        assert np.mean(a[1:, 0] == a[:-1, 0]) == pytest.approx(0.5, abs=0.02)
        assert np.mean(a[:, 0] == a[:, 1]) == pytest.approx(0.875, abs=0.02)
        # Within each eight-draw forward pass the draws must also be independent.
        assert np.mean(a[8::8, 3] == a[9::8, 3]) == pytest.approx(0.5, abs=0.05)

    def test_reuse(self, pair):
        h = [0, 1, 0, 1]
        score = tsls.LogLikelihood(pair)
        with pytest.raises(tsls.MatchImpossible):
            score.run(h, 0, 0)
        assert np.isfinite(score.run(h, 0, 1e-200))
        with pytest.raises(ValueError):
            tsls.PathSampler(pair).run_many(h, 0.1, 0.1, num_draws=0, seed=5)
        with pytest.raises(ValueError):
            score.run(h, 0.1, 0.1, start=4)
