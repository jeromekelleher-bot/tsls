import numpy as np
import pytest
from baseline import index_panel
from model import Factors, allele, enumerate_phase, haploid, infer
from smooth import Sparse, smooth

import tsls


class TestDiploid:
    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(16)
        panel = rng.integers(2, size=(14, 9), dtype=np.int8)
        return panel, rng.exponential(0.13, len(panel)).cumsum()

    @pytest.mark.parametrize("merge", [False, True])
    @pytest.mark.parametrize("cap", [None, 1, 2, 64])
    @pytest.mark.parametrize(
        "calls", [".01.1..2.1.1..", "0..0..2.0.2..2", "11..1..111.1.0", "..1..........."]
    )
    def test_smoothing(self, data, cap, calls, merge):
        panel, x = data
        g = np.array([int(a) if a != "." else -1 for a in calls])
        typed = g != -1
        ref = infer(panel, x, g, 0.07, cap, merge)
        hidden = panel if cap is None else Sparse.from_panel(panel)
        fast = smooth(
            panel[typed],
            x,
            typed,
            g[typed],
            0.07,
            cap,
            hidden,
            block=3,
            merge=merge,
            hidden_error=0.07,
        )
        for k in vars(ref):
            np.testing.assert_allclose(
                getattr(ref, k), getattr(fast, k), rtol=0, atol=1e-12
            )
        if cap in (None, 64):
            oracle = enumerate_phase(panel, x, g, 0.07)
            for k in vars(ref):
                np.testing.assert_allclose(
                    getattr(ref, k), getattr(oracle, k), rtol=0, atol=1e-12
                )

    def test_haploid_tsls(self, data):
        panel, x = data
        engine = tsls.AlleleProbabilities(index_panel(panel))
        h = np.array([0, 1, -1, 1, -1, 0, 1, -1, 1, -1, 0, -1, 0, 1], dtype="i1")
        error = 0.07
        r = -np.expm1(-np.diff(x, prepend=x[0]))
        probs, norm = engine.run(h, r, np.where(h < 0, 0, error))
        p, log_z = haploid(panel, x, h, error)
        np.testing.assert_allclose(np.log(norm).sum(), log_z, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            allele(probs[h < 0, 1], error), p[h < 0], atol=1e-12, rtol=0
        )

    def test_merge_marginals(self, data):
        panel, _ = data
        before = Factors.start(panel.shape[1], 2, True)
        for row in panel[:2]:
            before, _ = before.observe(1, allele(row, 0.07))
        exact = Factors(before.w, before.u, before.v, 4)
        after, z = before.observe(1, allele(panel[2], 0.07))
        full, ref = exact.observe(1, allele(panel[2], 0.07))
        assert z == pytest.approx(ref)
        for name in ("u", "v"):
            np.testing.assert_allclose(
                after.w @ getattr(after, name), full.w @ getattr(full, name)
            )

    def test_all_missing(self, data):
        panel, x = data
        res = infer(panel, x, np.full(len(x), -1), 0.02)
        assert res.log_likelihood == 0
        assert len(res.same) == 0
        alt = allele(panel.mean(axis=1), 0.02)
        np.testing.assert_allclose(res.gp[:, 2], alt**2)
