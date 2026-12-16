"""Dense map oracle. Pad rectangular products only at site cuts."""

import numpy as np
from scipy.linalg import expm


def donors(tree):
    return np.flatnonzero(
        (tree.parent_array[:-1] >= 0) | (tree.left_child_array[:-1] >= 0)
    )


def generator(tree, fraction):
    ids = donors(tree)
    n = len(ids)
    local = np.zeros((n, n))
    D = 0
    for u in ids:
        group = np.flatnonzero([tree.is_descendant(v, u) for v in ids])
        m = len(group)
        D += m - 1
        local[np.ix_(group, group)] += 1 / m - np.eye(m)
    return (1 - fraction) * (1 / n - np.eye(n)) + fraction * n / max(1, D) * local


def matrices(ts, positions, hazards, fraction):
    out = [np.eye(ts.num_nodes)]
    for x, y in zip(ts.sites_position, ts.sites_position[1:]):
        tree = ts.at(x)
        initial = ids = donors(tree)
        product = np.eye(len(ids))
        while True:
            end = min(y, tree.interval.right)
            a, b = np.interp([x, end], positions, hazards)
            product = product @ expm((b - a) * generator(tree, fraction))
            if end < tree.interval.right:
                break
            tree.next()
            new = donors(tree)
            boundary = (ids[:, None] == new).astype(float)
            boundary[boundary.sum(axis=1) == 0] = 1 / len(new)
            product = product @ boundary
            ids = new
            x = end
        np.testing.assert_allclose(product.sum(axis=1), 1)
        assert np.min(product) >= -1e-14
        padded = np.zeros_like(out[0])
        padded[np.ix_(initial, ids)] = product
        out.append(padded)
    return out
