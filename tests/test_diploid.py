"""Exact controls for paired ARG copying."""

import itertools

import msprime
import numpy as np
import pytest
import tskit

import tsls


class TestDiploid:
    @pytest.fixture
    def index(self):
        ts = msprime.sim_ancestry(
            5,
            sequence_length=300,
            population_size=100,
            recombination_rate=0.0004,
            random_seed=51,
        )
        ts = msprime.sim_mutations(ts, rate=0.0003, model="binary", random_seed=17)
        return tsls.Index(ts, alleles=["0", "1"])

    @pytest.mark.parametrize("block", [1, 19, 512])
    @pytest.mark.parametrize("rank", [2, 4])
    def test_enumerate_orientations(self, index, rank, block):
        x = index.ts.sites_position * 0.002
        y = np.full(len(x), -1)
        het = [0, len(y) // 2]
        if rank == 4:
            het.append(len(y) - 1)
        y[het] = 1
        y[[5, 10]] = [2, 0]
        engine = tsls.AlleleProbabilities(index, model="conserving")
        r = -np.expm1(-np.diff(x, prepend=x[0]))
        gp = np.zeros((len(y), 3))
        same = np.zeros(len(het) - 1)
        total = 0
        for bits in itertools.product([0, 1], repeat=len(het)):
            h = y // 2
            h[het] = bits
            k = np.where(y == -1, -1, y - h)
            a, za = engine.run(h.astype(np.int8), r, 0.02)
            p = a[:, 1].copy()
            w = np.prod(za)
            b, zb = engine.run(k.astype(np.int8), r, 0.02)
            q = b[:, 1]
            w *= np.prod(zb)
            total += w
            gp += w * np.column_stack(
                ((1 - p) * (1 - q), p * (1 - q) + q * (1 - p), p * q)
            )
            same += w * (np.diff(bits) == 0)
        result = tsls.diploid(
            index, y, x, 0.02, model="conserving", rank=rank, block_size=block
        )
        np.testing.assert_allclose(
            result.genotype_probabilities[y == -1], gp[y == -1] / total, atol=1e-10
        )
        np.testing.assert_allclose(result.same_phase, same / total, atol=1e-10)
        # Haploid tsls includes the common match factor at missing sites.
        total /= 0.98 ** (2 * np.sum(y == -1))
        assert result.log_likelihood == pytest.approx(np.log(total))
        np.testing.assert_array_equal(
            result.haplotypes[:, y != -1].sum(axis=0), y[y != -1]
        )
        np.testing.assert_array_equal(
            np.diff(result.haplotypes[0, het]) == 0, result.same_phase >= 0.5
        )
        np.testing.assert_array_equal(result.dosage[y != -1], y[y != -1])

    @pytest.mark.parametrize("rank", [2, 4])
    def test_replay(self, index, rank):
        x = index.ts.sites_position * 0.003
        y = np.full(len(x), -1)
        y[1::3] = 1
        a = tsls.diploid(index, y, x, 0.01, rank=rank, block_size=1)
        b = tsls.diploid(
            index, y, [0, 0.9], 0.01, positions=[0, 300], rank=rank, block_size=500
        )
        np.testing.assert_allclose(a.same_phase, b.same_phase, atol=1e-11)
        np.testing.assert_allclose(
            a.genotype_probabilities, b.genotype_probabilities, atol=1e-11
        )
        np.testing.assert_allclose(a.genotype_probabilities.sum(1), 1)
        assert np.all(a.haplotypes[:, y < 0] == -1)

    @pytest.mark.parametrize("model", ["hierarchy", "conserving"])
    def test_single_site(self, model):
        tables = tskit.TableCollection(1)
        for t in (0, 0, 1):
            tables.nodes.add_row(time=t, flags=int(t == 0))
        for u in (0, 1):
            tables.edges.add_row(0, 1, 2, u)
        tables.sites.add_row(0.5, "A")
        tables.mutations.add_row(0, 0, "G")
        index = tsls.Index(tables.tree_sequence())
        p = tsls.diploid(index, [-1], [0], 0.1, model=model)
        np.testing.assert_allclose(p.genotype_probabilities, [[4 / 9, 4 / 9, 1 / 9]])
        assert p.same_phase.size == 0

    def test_inputs(self, index):
        x = index.ts.sites_position
        y = np.zeros(len(x), int)
        for kwargs in (
            dict(rank=3),
            dict(model="bogus"),
            dict(local_fraction=1.1),
            dict(block_size=0),
            dict(model="conserving", local_fraction=0.5),
        ):
            with pytest.raises(ValueError):
                tsls.diploid(index, y, x, 0.02, **kwargs)
        for bad in (y[:-1], y + 3, y + 256, y + 0.1):
            with pytest.raises(ValueError):
                tsls.diploid(index, bad, x, 0.01)
        for bad in (-x, x[:-1], np.full_like(x, np.inf)):
            with pytest.raises(ValueError):
                tsls.diploid(index, y, bad, 0.02)

    def test_flip(self, index):
        # The non-ancestral subset can represent either allele.
        flipped = tsls.Index(index.ts, alleles=["1", "0"])
        x = index.ts.sites_position * 0.005
        y = np.full(len(x), -1)
        y[::6] = 1
        y[5::12] = 2
        a = tsls.diploid(index, y, x, 0.002)
        b = tsls.diploid(flipped, np.where(y < 0, -1, 2 - y), x, 0.002)
        np.testing.assert_allclose(a.same_phase, b.same_phase, atol=1e-10)
        np.testing.assert_allclose(
            a.genotype_probabilities, b.genotype_probabilities[:, ::-1], atol=1e-10
        )

    def test_hierarchy(self):
        # Two cherries and one root. The root clock refreshes globally.
        tables = tskit.TableCollection(10)
        for t in (0, 0, 0, 0, 1, 1, 2):
            tables.nodes.add_row(time=t, flags=int(t == 0))
        for parent, child in [(4, 0), (4, 1), (5, 2), (5, 3), (6, 4), (6, 5)]:
            tables.edges.add_row(0, 10, parent, child)
        for pos, node in enumerate([4, 0, 5]):
            tables.sites.add_row(pos, "0")
            tables.mutations.add_row(pos, node, "1")
        idx = tsls.Index(tables.tree_sequence())
        # Restricting observations to homozygotes makes the posterior
        # a product of two independent copies of one haploid posterior.
        local = np.eye(7)
        for group in ([0, 1, 4], [2, 3, 5]):
            local[np.ix_(group, group)] = 1 / 3
        clock = 0.6 * 7 / 10
        stay = np.exp(-clock)
        keep = np.exp(-0.4 - clock)
        transition = (1 - keep) / 7 + keep * (stay * np.eye(7) + (1 - stay) * local)
        f = np.full(7, 0.02)
        f[[0, 1, 4]] = 0.98
        b = np.full(7, 0.02)
        b[[2, 3, 5]] = 0.98
        post = (f @ transition) * (transition @ b)
        x = post[0] / post.sum()
        result = tsls.diploid(idx, [2, -1, 2], [0, 1, 2], 0.02, local_fraction=0.6)
        np.testing.assert_allclose(
            result.genotype_probabilities[1],
            [(1 - x) ** 2, 2 * x * (1 - x), x * x],
            atol=1e-12,
        )

    @pytest.mark.parametrize("model", ["conserving", "hierarchy"])
    def test_batch(self, index, model):
        x = index.ts.sites_position * 0.003
        calls = np.full((3, len(x)), -1, dtype=int)
        calls[0, ::3] = 1
        calls[1, 1::5] = 2
        results = tsls.diploid(index, calls[::-1], x, 0.01, model=model)
        for row, result in zip(calls[::-1], results, strict=True):
            ref = tsls.diploid(index, row, x, 0.01, model=model)
            np.testing.assert_array_equal(result.same_phase, ref.same_phase)
            np.testing.assert_array_equal(
                result.genotype_probabilities, ref.genotype_probabilities
            )
            assert result.log_likelihood == ref.log_likelihood
        for bad in (calls[:0], calls[:, :-1], calls[..., None]):
            with pytest.raises(ValueError):
                tsls.diploid(index, bad, x, 0.01)

    @pytest.mark.parametrize("model", ["conserving", "hierarchy"])
    @pytest.mark.parametrize("rank", [2, 4])
    def test_adaptive(self, index, rank, model):
        x = index.ts.sites_position * 0.002
        y = np.full(len(x), -1)
        het = np.arange(2, len(x), 5)
        y[het] = 1
        y[3::5] = 0
        args = dict(model=model, rank=rank, merge_tolerance=0.001)
        a = tsls.diploid(index, y, x, 0.02, block_size=1, **args)
        b, empty = tsls.diploid(index, [y, y * 0], x, 0.02, block_size=109, **args)
        assert empty.reductions.shape == (0, 2, 3)
        assert a.reductions.shape == (len(het), 2, 3)
        np.testing.assert_allclose(a.reductions, b.reductions, atol=1e-10)
        np.testing.assert_allclose(a.same_phase, b.same_phase, atol=1e-10)
        np.testing.assert_allclose(
            a.genotype_probabilities, b.genotype_probabilities, atol=1e-10
        )
        assert a.log_likelihood == pytest.approx(b.log_likelihood)
        records = np.concatenate([a.reductions[1:, 0], a.reductions[:-1, 1]])
        assert np.all((records[:, 0] >= 1) & (records[:, 0] <= rank))
        assert np.all((records[:, 1] > 0.001) == (records[:, 2] > 0))
        assert records[:, 2].sum() > 0

    def test_adaptive_limits(self, index):
        x = index.ts.sites_position * 0.002
        y = np.full(len(x), -1)
        y[[0, 7, -1]] = 1
        fixed = tsls.diploid(index, y, x, 0.02)
        assert fixed.reductions is None
        unmerged = tsls.diploid(index, y, x, 0.02, merge_tolerance=0)
        np.testing.assert_allclose(fixed.same_phase, unmerged.same_phase)
        np.testing.assert_allclose(
            fixed.genotype_probabilities, unmerged.genotype_probabilities, atol=1e-12
        )
        merged = tsls.diploid(index, y, x, 0.02, merge_tolerance=10)
        assert merged.reductions[:, :, 0].max() == 1
        for bad in (-1, np.inf, np.nan):
            with pytest.raises(ValueError):
                tsls.diploid(index, y, x, 0.02, merge_tolerance=bad)
