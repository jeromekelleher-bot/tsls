"""Checkpointed two-filter smoother and native interval contractions."""

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from model import Dense, Factors, Result, allele


def kernel(name):
    ptr = ct.c_void_p
    real = ct.c_double
    size = ct.c_int
    fn = getattr(ct.CDLL(str(Path(__file__).with_name("bridge.so"))), name)
    fn.restype = None
    if name == "dense":
        fn.argtypes = [size, ptr, ptr, real, real, size, ptr, ptr, ptr]
    else:
        fn.argtypes = [size] * 3 + [ptr] * 4 + [real, real, size] + [ptr] * 5
    return fn


@dataclass
class Sparse:
    offsets: np.ndarray
    ids: np.ndarray
    flip: np.ndarray

    def validate(self, m, n):
        assert self.offsets.dtype == np.int64
        assert self.ids.dtype == np.int32
        assert self.flip.dtype == bool
        assert self.flip.shape == (m,)
        assert all(a.flags.c_contiguous for a in vars(self).values())
        assert len(self.offsets) == m + 1
        assert self.offsets[-1] == len(self.ids)
        assert self.offsets[0] == 0
        assert np.all(np.diff(self.offsets) >= 0)
        if len(self.ids):
            assert self.ids.min() >= 0
            assert self.ids.max() < n

    @classmethod
    def from_panel(cls, panel):
        flip = panel.mean(axis=1) > 0.5
        nonzero = panel != flip[:, None]
        offsets = np.r_[0, nonzero.sum(axis=1).cumsum()]
        ids = np.nonzero(nonzero)[1].astype(np.int32)
        return cls(offsets, ids, flip)


def packed(state):
    return np.stack((state.u, state.v), axis=1)


def smooth(
    markers, x, typed, calls, error, cap, hidden, block=128, hidden_error=0, merge=False
):
    """hidden is either the complete int8 panel (dense) or its carrier lists."""
    sites = np.flatnonzero(typed)
    m, n = markers.shape
    x = np.ascontiguousarray(x, dtype=float)
    assert typed.dtype == bool
    assert typed.shape == x.shape
    assert m > 0
    assert m == len(sites) == len(calls)
    if cap is None:
        start = Dense.start(n)
        fn = kernel("dense")
        assert hidden.dtype == np.int8
        assert hidden.flags.c_contiguous
        assert hidden.shape == (len(x), n)
    else:
        start = Factors.start(n, cap, merge)
        fn = kernel("bridge")
        hidden.validate(len(x), n)
    gp = np.zeros((len(x), 3))
    gp[typed] = np.eye(3)[calls]

    def gap(a, b, left, right):
        sl = slice(left + 1, right)
        if right <= left + 1:
            return
        args = [
            x[max(0, left)],
            x[min(len(x) - 1, right)],
            right - left - 1,
            x[sl].ctypes.data,
        ]
        if cap is None:
            u = a.symmetric()
            v = b.symmetric()
            fn(
                n,
                u.ctypes.data,
                v.ctypes.data,
                *args,
                hidden[sl].ctypes.data,
                gp[sl].ctypes.data,
            )
        else:
            u = packed(a)
            v = packed(b)
            fn(
                n,
                len(a.w),
                len(b.w),
                u.ctypes.data,
                v.ctypes.data,
                a.w.ctypes.data,
                b.w.ctypes.data,
                *args,
                hidden.offsets[sl].ctypes.data,
                hidden.ids.ctypes.data,
                hidden.flip[sl].ctypes.data,
                gp[sl].ctypes.data,
            )

    stay = np.exp(-np.diff(x[sites], prepend=x[sites[0]]))

    def advance(state, i):
        return state.move(stay[i]).observe(calls[i], allele(markers[i], error))

    state = start
    checkpoints = []
    log_z = 0
    for i in range(m):
        if i % block == 0:
            checkpoints.append(state)
        state, z = advance(state, i)
        log_z += np.log(z)
    right = start
    same = []
    for lo in reversed(range(0, m, block)):
        state = checkpoints.pop()
        rows = []
        for i in range(lo, min(lo + block, m)):
            state, _ = advance(state, i)
            rows.append(state)
        for i in reversed(range(lo, min(lo + block, m))):
            left = rows.pop()
            gap(left, right, sites[i], sites[i + 1] if i + 1 < m else len(x))
            if i + 1 < m:
                right = right.move(stay[i + 1])
            if calls[i] == 1:
                mass = left.overlap(right)
                same.append(mass[0] / mass.sum())
            right, _ = right.observe(calls[i], allele(markers[i], error))
    gap(start, right, -1, sites[0])
    if hidden_error > 0:
        e = hidden_error
        a = 1 - e
        noise = np.array(
            [
                [a * a, 2 * a * e, e * e],
                [a * e, a * a + e * e, a * e],
                [e * e, 2 * a * e, a * a],
            ]
        )
        gp[~typed] = gp[~typed] @ noise
    np.testing.assert_allclose(gp.sum(axis=1), 1, atol=1e-7)
    assert gp.min() > -1e-7
    return Result(log_z, gp, np.array(same[:0:-1]))
