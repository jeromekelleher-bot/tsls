"""Compare large donor trees with small, exactly equivalent dense problems."""

import numpy as np
import pytest
import tskit
from test_diploid import check_run

import reference
import tsls


def check_phased(idx, states, model, h, rho, mu):
    n, forced = reference.model_arguments(states[1], model)
    args = (*states, h, rho, mu, 2, n)
    f, c = reference.forward(*args, forced=forced)
    b = reference.backward(*args, c, forced=forced)
    p, nf = tsls.AlleleProbabilities(idx, model=model).run(h, rho, mu)
    np.testing.assert_allclose(
        p[:, 1], (f * b * states[0]).sum(axis=1), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(nf, c, rtol=0, atol=1e-10)


class TestArgSmoothing:
    @pytest.fixture
    def panel(self):
        # Replace each donor by an equal-size clade. The root's allele and
        # presence apply to the entire clade, including the internal donors.
        # Edges between clades still change between observations.
        def build(copies):
            tables = tskit.TableCollection(1050)
            for u in range(6):
                tables.nodes.add_row(time=10 + u)
            for u in range(6):
                if copies > 1:
                    ids = [u]
                    for k in range(1, copies):
                        child = tables.nodes.add_row(time=10 - k.bit_length())
                        ids.append(child)
                        parent = ids[(k - 1) // 2]
                        tables.edges.add_row(0, 1023.2, parent, child)
                        tables.edges.add_row(1023.8, 1050, parent, child)
            for u in range(4):
                tables.edges.add_row(0, 1023.2, 4 + u % 2, u)
                tables.edges.add_row(1023.8, 1050, 5 - u % 2, u)
            for j in range(1050):
                tables.sites.add_row(j, "A")
                tables.mutations.add_row(j, j % 6, "C")
                if j % 6 == 4:
                    tables.mutations.add_row(j, 0, "A")
            tables.sort()
            tables.build_index()
            tables.compute_mutation_parents()
            return tables.tree_sequence()

        return tsls.Index(build(1023)), reference.node_states(build(1), ["A", "C"])

    @pytest.mark.parametrize("model", reference.MODELS)
    def test_checkpoint(self, panel, model):
        idx, states = panel
        rng = np.random.default_rng(42)
        m = idx.ts.num_sites
        rho = rng.uniform(0.01, 0.2, m)
        rho[15] = 1
        mu = np.full(m, 0.02)
        mu[15] = 0
        g = rng.choice([-1, 0, 1, 2], m).astype(np.int8)
        g[15] = 1
        check_run(tsls.Diploid(idx, model=model), states, g, rho, mu, 4)
        check_phased(idx, states, model, np.minimum(g, 1), rho, mu)


class TestTreeTraversal:
    @pytest.fixture
    def chain(self):
        tables = tskit.TableCollection(6)
        for u in range(4096):
            tables.nodes.add_row(time=u, flags=int(u == 0))
            if u > 0:
                tables.edges.add_row(0, 6, u, u - 1)
        for j in range(6):
            tables.sites.add_row(j, "A")
            tables.mutations.add_row(j, 0, "C")
        return tsls.Index(tables.tree_sequence())

    def test_deep_path(self, chain):
        # The single mutated leaf and all 4095 ancestors are donors.
        h = np.full(6, -1, dtype=np.int8)
        p, nf = tsls.AlleleProbabilities(chain).run(h, 1, 0)
        q = 1 / 4096
        np.testing.assert_allclose(p[:, 1], q)
        np.testing.assert_allclose(nf, 1)
        result = tsls.Diploid(chain).run(h, 1, 0)
        np.testing.assert_allclose(result.dosage, 2 * q)

    def test_impossible_switch_then_reuse(self, chain):
        solver = tsls.AlleleProbabilities(chain)
        h = np.array([0, 1, -1, -1, -1, -1], dtype=np.int8)
        with pytest.raises(tsls.MatchImpossible):
            solver.run(h, 0, 0)
        p, _ = solver.run(h, 1, 0)
        np.testing.assert_array_equal(p[:2], np.eye(2))

    @pytest.fixture
    def mixed(self):
        tables = tskit.Tree.generate_balanced(4, span=1030).tree_sequence.dump_tables()
        alleles = []
        for j in range(1030):
            tables.sites.add_row(j, "A")
            tables.mutations.add_row(j, 4, "C")
            if j % 3 == 0:
                tables.mutations.add_row(j, 0, "G")
                alleles.append(["G", "A", "C"])
            else:
                alleles.append(["C", "A", ""])
        tables.sort()
        tables.build_index()
        tables.compute_mutation_parents()
        ts = tables.tree_sequence()
        return tsls.Index(ts, alleles=alleles), reference.node_states(ts, alleles)

    def test_mixed_alleles_across_blocks(self, mixed):
        index, states = mixed
        m = index.ts.num_sites
        h = np.resize(np.array([2, 1, -1, 0, -1, 0], dtype=np.int8), m)
        rho = np.full(m, 0.1)
        mu = np.full(m, 0.02)
        n, forced = reference.model_arguments(states[1], "conserving")
        args = (*states, h, rho, mu, index.num_alleles, n)
        f, c = reference.forward(*args, forced=forced)
        b = reference.backward(*args, c, forced=forced)
        p, nf = tsls.AlleleProbabilities(index, model="conserving").run(h, rho, mu)
        np.testing.assert_allclose(nf, c, atol=1e-12)
        for allele in range(3):
            expected = (f * b * (states[0] == allele)).sum(axis=1)
            np.testing.assert_allclose(p[:, allele], expected, atol=1e-12)
        np.testing.assert_array_equal(p[index.num_alleles == 2, 2], 0)


class TestChangingLeaf:
    @pytest.fixture
    def panel(self):
        # Donor 2 remains present while gaining and losing a child. It
        # carries a mutation on both sides of each change in subtree size.
        tables = tskit.TableCollection(24)
        for u in range(4):
            tables.nodes.add_row(time=u)
        tables.edges.add_row(0, 24, 3, 2)
        tables.edges.add_row(0, 24, 3, 1)
        for left in range(0, 24, 4):
            parent = 2 if left % 8 == 0 else 3
            tables.edges.add_row(left, left + 4, parent, 0)
        for j in range(24):
            site = tables.sites.add_row(j, "A")
            tables.mutations.add_row(site, [2, 1, 0, 2][j % 4], "C")
        tables.sort()
        ts = tables.tree_sequence()
        return tsls.Index(ts), reference.node_states(ts)

    @pytest.mark.parametrize("model", reference.MODELS)
    def test_restore_leaf(self, panel, model):
        idx, states = panel
        g = np.array([1, -1, 2, -1, 1, 0, -1, -1] * 3, dtype=np.int8)
        rho = np.linspace(0, 0.2, len(g))
        mu = np.full(len(g), 0.01)
        check_run(tsls.Diploid(idx, model=model), states, g, rho, mu, 8)
        check_phased(idx, states, model, np.minimum(g, 1), rho, mu)
