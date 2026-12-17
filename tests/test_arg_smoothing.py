"""Compare large donor trees with small, exactly equivalent dense problems."""

import numpy as np
import pytest
import tskit
from test_diploid import check_run

import reference
import tsls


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
        h = np.minimum(g, 1)
        n, forced = reference.model_arguments(states[1], model)
        args = (*states, h, rho, mu, 2, n)
        f, c = reference.forward(*args, forced=forced)
        b = reference.backward(*args, c, forced=forced)
        p, nf = tsls.AlleleProbabilities(idx, model=model).run(h, rho, mu)
        np.testing.assert_allclose(
            p[:, 1], (f * b * states[0]).sum(axis=1), rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(nf, c, rtol=0, atol=1e-10)
