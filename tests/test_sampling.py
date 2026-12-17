"""Distributional checks for posterior draws, including the labelled phase law."""

import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import tskit
from test_diploid import enumerate_phase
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


class TestUnphased:
    @pytest.mark.parametrize("model", reference.MODELS)
    @pytest.mark.parametrize("hets", [0, 1, 3, 4, 5])
    def test_exact(self, forest, model, hets):
        states = reference.node_states(forest.ts, ["A", "C"])
        g = np.full(16, -1)
        g[2:4] = [0, 2]
        g[::3][:hets] = 1
        r = np.linspace(0.05, 0.4, 16)
        mu = np.where(g < 0, 0, 0.1)
        gp, same, ll = enumerate_phase(states, g, r, mu, model)
        sampler = tsls.DiploidPathSampler(forest, model=model)
        draws = sampler.run_many(g, r, mu, num_draws=768, seed=913)
        assert draws[0].log_likelihood == pytest.approx(ll)
        one = sampler.run(g, r, mu, seed=913)
        for x, y in zip(one.paths, draws[0].paths, strict=True):
            same_path(x, y)
        h = np.array([x.haplotypes for x in draws])
        assert np.all(h[:, :, g < 0] == -1)
        assert np.all(h.sum(axis=1)[:, g >= 0] == g[g >= 0])
        if hets:
            assert h[:, 0, g == 1].mean() == pytest.approx(0.5, abs=0.07)
            links = np.diff(h[:, 0, g == 1], axis=1) == 0
            np.testing.assert_allclose(links.mean(axis=0), same, atol=0.07)
        hidden = np.array(
            [x.paths[0].matched_haplotype + x.paths[1].matched_haplotype for x in draws]
        )
        for k in range(3):
            np.testing.assert_allclose(
                (hidden[:, g < 0] == k).mean(axis=0), gp[g < 0, k], atol=0.08
            )

    @pytest.mark.parametrize("method", ["links", "merges"])
    @pytest.mark.parametrize("rank", [1, 2, 4, 8])
    def test_labelled_probabilities(self, pair, method, rank):
        sampler = tsls.DiploidPathSampler(pair)
        score = tsls.LogLikelihood(pair)
        args = ([1] * 4, 0.7, 0.25)
        outcomes = {}
        for seed in range(800):
            draw = sampler.propose(*args, rank=rank, method=method, seed=seed)
            h, k = draw.haplotypes
            mass = score.run(h, 0.7, 0.25) + score.run(k, 0.7, 0.25)
            assert (
                draw.log_importance_weight + draw.log_phase_probability
                == pytest.approx(mass)
            )
            outcomes[tuple(h)] = draw
            if len(outcomes) == 16:
                break
        assert set(outcomes) == set(itertools.product([0, 1], repeat=4))
        q = np.exp([d.log_phase_probability for d in outcomes.values()])
        weights = np.exp([d.log_importance_weight for d in outcomes.values()])
        assert q.sum() == pytest.approx(1)
        assert q @ weights == pytest.approx(
            np.exp(sampler.run(*args, seed=8).log_likelihood)
        )

    def test_impossible_proposal(self, pair):
        sampler = tsls.DiploidPathSampler(pair)
        for seed in range(1000):
            draw = sampler.propose([1] * 4, 0, 0, rank=1, seed=seed)
            if draw.paths is None:
                assert draw.log_importance_weight == -np.inf
                break
        else:
            pytest.fail("No unsupported orientation proposed")

    def test_validation(self, forest):
        s = tsls.DiploidPathSampler(forest)
        with pytest.raises(ValueError, match="12 heterozygotes"):
            s.run([1] * 16, 0.1, 0.1, seed=1)
        with pytest.raises(ValueError, match="power"):
            s.propose([1] * 16, 0.1, 0.1, rank=3, seed=1)
        with pytest.raises(ValueError, match="method"):
            s.propose([1] * 16, 0.1, 0.1, method="other", seed=1)
        with pytest.raises(OverflowError):
            s.run([0] * 16, 0.1, 0.1, seed=-1)
        with pytest.raises(ValueError, match="positive"):
            s.run_many([0] * 16, 0.1, 0.1, num_draws=0, seed=1)

    def test_concurrent(self, forest):
        def sample(seed):
            sampler = tsls.DiploidPathSampler(forest)
            return sampler.propose([1] * 16, 0.2, 0.1, seed=seed)

        with ThreadPoolExecutor(4) as pool:
            result = list(pool.map(sample, range(16)))
        for seed, draw in enumerate(result):
            other = sample(seed)
            np.testing.assert_array_equal(draw.haplotypes, other.haplotypes)
            same_path(draw.paths[0], other.paths[0])
