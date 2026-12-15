"""Diploid Li-Stephens filters on a fixed, uniform panel of biallelic donors."""

import itertools
from dataclasses import dataclass

import numpy as np


def allele(row, error):
    return error + (1 - 2 * error) * row


@dataclass
class Dense:
    # First homolog has allele 0 at the most recently encountered heterozygote.
    matrix: np.ndarray

    @classmethod
    def start(cls, n):
        return cls(np.full((n, n), 1 / n**2))

    def move(self, stay):
        a = self.matrix
        b = stay * a + (1 - stay) * a.mean(axis=0)
        return Dense(stay * b + (1 - stay) * b.mean(axis=1, keepdims=True))

    def observe(self, g, p):
        a = self.matrix
        if g == 1:
            a = (a + a.T) * (1 - p[:, None]) * p
        else:
            e = p if g == 2 else 1 - p
            a = a * e[:, None] * e
        z = a.sum()
        return Dense(a / z), z

    def overlap(self, other):
        a = self.matrix
        b = other.matrix
        return np.array([np.sum(a * b), np.sum(a * b.T)])

    def symmetric(self):
        return (self.matrix + self.matrix.T) / 2


@dataclass
class Factors:
    # Each component is w[i] times the outer product u[i] v[i]^T.
    w: np.ndarray
    u: np.ndarray
    v: np.ndarray
    cap: int
    merge: bool = False

    @classmethod
    def start(cls, n, cap, merge=False):
        if merge and cap & (cap - 1):
            raise ValueError("Merge needs a power of two")
        return cls(
            np.ones(1), np.full((1, n), 1 / n), np.full((1, n), 1 / n), cap, merge
        )

    def move(self, stay):
        reset = (1 - stay) / self.u.shape[1]
        return Factors(
            self.w, stay * self.u + reset, stay * self.v + reset, self.cap, self.merge
        )

    def observe(self, g, p):
        u, v, w = self.u, self.v, self.w
        if g == 1:
            if not np.array_equal(u, v):
                u, v = np.vstack((u, v)), np.vstack((v, u))
                w = np.tile(w, 2) / 2
            u = u * (1 - p)
            v = v * p
            w = 2 * w
        else:
            e = p if g == 2 else 1 - p
            u = u * e
            v = v * e
        a = u.sum(axis=1)
        b = v.sum(axis=1)
        w = w * a * b
        z = w.sum()
        if self.merge and len(w) > self.cap:
            # Consecutive components differ only at the oldest retained link.
            # Forget that link and preserve each conditional donor marginal.
            pair = w.reshape(-1, 2).sum(axis=1)

            def combine(rows, norm):
                scaled = rows * (w / norm)[:, None]
                return (scaled[::2] + scaled[1::2]) / pair[:, None]

            return Factors(pair / z, combine(u, a), combine(v, b), self.cap, True), z
        keep = np.flatnonzero(w > 0)
        if len(keep) > self.cap:
            keep = keep[np.argsort(-w[keep], kind="stable")[: self.cap]]
        mass = w[keep].sum()
        return Factors(
            w[keep] / mass,
            u[keep] / a[keep, None],
            v[keep] / b[keep, None],
            self.cap,
            self.merge,
        ), z

    def overlap(self, other):
        weights = self.w[:, None] * other.w
        same = (self.u @ other.u.T) * (self.v @ other.v.T)
        opposite = (self.u @ other.v.T) * (self.v @ other.u.T)
        return np.array([(weights * same).sum(), (weights * opposite).sum()])

    def symmetric(self):
        a = (self.u.T * self.w) @ self.v
        return (a + a.T) / 2


@dataclass
class Result:
    log_likelihood: float
    gp: np.ndarray
    same: np.ndarray


def infer(panel, x, genotype, error, cap=None, merge=False):
    """Reference smoother. Missing calls are -1. x is cumulative refresh hazard."""
    m, n = panel.shape
    start = Dense.start(n) if cap is None else Factors.start(n, cap, merge)
    state = start
    forward = []
    log_likelihood = 0
    p = allele(panel, error)
    for i, g in enumerate(genotype):
        if i > 0:
            state = state.move(np.exp(x[i - 1] - x[i]))
        if g != -1:
            state, z = state.observe(g, p[i])
            log_likelihood += np.log(z)
        forward.append(state)
    state = start
    same = []
    gp = np.eye(3)[genotype]
    for i in reversed(range(m)):
        g = genotype[i]
        if g == -1:
            joint = forward[i].symmetric() * state.symmetric()
            joint /= joint.sum()
            a = p[i]
            gp[i, 2] = a @ joint @ a
            gp[i, 0] = (1 - a) @ joint @ (1 - a)
            gp[i, 1] = 1 - gp[i, 0] - gp[i, 2]
        if g == 1:
            mass = forward[i].overlap(state)
            same.append(mass[0] / mass.sum())
        if g != -1:
            state, _ = state.observe(g, p[i])
        if i > 0:
            state = state.move(np.exp(x[i - 1] - x[i]))
    return Result(log_likelihood, gp, np.array(same[:0:-1]))


def haploid(panel, x, h, error):
    """Independent oracle using explicit transition matrices."""
    n = panel.shape[1]
    trans = [s * np.eye(n) + (1 - s) / n for s in np.exp(-np.diff(x))]
    a = allele(panel, error)
    e = np.where(h[:, None] == 1, a, 1 - a)
    e[h == -1] = 1
    f = np.full(n, 1 / n)
    rows = []
    logs = 0
    for i, row in enumerate(e):
        if i > 0:
            f = f @ trans[i - 1]
        f = f * row
        logs += np.log(f.sum())
        f /= f.sum()
        rows.append(f)
    b = np.ones(n)
    out = h.astype(float)
    for i in reversed(range(len(h))):
        if h[i] == -1:
            weights = rows[i] * b
            out[i] = weights @ a[i] / weights.sum()
        if i > 0:
            b = trans[i - 1] @ (b * e[i])
            b /= b.sum()
    return out, logs


def enumerate_phase(panel, x, g, error):
    """Small-case oracle, including both homolog labellings exactly once."""
    het = np.flatnonzero(g == 1)
    terms = []
    for bits in itertools.product((0, 1), repeat=len(het)):
        h = g // 2
        h[het] = bits
        k = h.copy()
        k[het] = 1 - h[het]
        p, l1 = haploid(panel, x, h, error)
        q, l2 = haploid(panel, x, k, error)
        gp = np.column_stack(((1 - p) * (1 - q), p * (1 - q) + q * (1 - p), p * q))
        terms.append(Result(l1 + l2, gp, np.diff(bits) == 0))
    log_z = np.logaddexp.reduce([t.log_likelihood for t in terms])
    weights = np.exp([t.log_likelihood - log_z for t in terms])
    return Result(
        log_z,
        np.einsum("i,ijk->jk", weights, [t.gp for t in terms]),
        weights @ np.array([t.same for t in terms]),
    )
