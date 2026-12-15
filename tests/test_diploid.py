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
