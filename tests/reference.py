"""
A matrix-based implementation of the Li and Stephens HMM, with a value for
every node of a tree sequence at every site, used as a reference for the
tree-based engine.

The states at a site are the nodes in the tree at that site (nodes with a
parent or at least one child). We can only continue copying a node from one
site to the next if it is in the tree over the whole interval between them
(in every tree from the tree of the previous site to the tree of this one);
otherwise reaching it again requires a recombination. Nodes entering the
tree have probability zero, and so can only be reached by recombination.
Recombination redistributes the total over all states at the previous site,
including nodes that are no longer in the tree.

There are three models (see model_arguments), which differ in two ways. A
recombination chooses among n nodes: every node of the tree sequence, or
the nodes in the tree at the site, a number that changes from site to site.
And a node that is not in every tree between two sites either keeps only
the part of its probability that recombines, or must recombine (forced).
"""

import numpy as np


def node_states(ts, alleles=None):
    """
    Return the (A, present, continuous) tuple of (num_sites, num_nodes)
    arrays, where A[j, u] is the allele index of node u at site j,
    present[j, u] is True if node u is in the tree at site j, and
    continuous[j, u] is True if node u is in every tree between site j - 1
    and site j (continuous[0] = present[0]). If alleles is None, the
    ancestral state is 0 and every derived state is 1. Otherwise alleles is
    one list of alleles for every site, or a list of lists, one per site,
    and each state is its index in its site's list.
    """
    A = np.zeros((ts.num_sites, ts.num_nodes), dtype=np.int8)
    present = np.zeros((ts.num_sites, ts.num_nodes), dtype=bool)
    tree_index = np.zeros(ts.num_sites, dtype=int)
    in_tree = np.zeros((ts.num_trees, ts.num_nodes), dtype=bool)

    per_site = alleles is not None and not isinstance(alleles[0], str)

    def encode(site, state, default):
        if alleles is None:
            return default
        site_alleles = alleles[site] if per_site else alleles
        return site_alleles.index(state)

    for tree in ts.trees():
        for u in range(ts.num_nodes):
            in_tree[tree.index, u] = tree.parent(u) != -1 or tree.num_children(u) > 0
        for site in tree.sites():
            state = {}
            for mutation in site.mutations:
                state[mutation.node] = encode(site.id, mutation.derived_state, 1)
            ancestral = encode(site.id, site.ancestral_state, 0)
            for u in range(ts.num_nodes):
                v = u
                while v != -1 and v not in state:
                    v = tree.parent(v)
                A[site.id, u] = ancestral if v == -1 else state[v]
            present[site.id] = in_tree[tree.index]
            tree_index[site.id] = tree.index
    continuous = present.copy()
    for j in range(1, ts.num_sites):
        trees = in_tree[tree_index[j - 1] : tree_index[j] + 1]
        continuous[j] = np.all(trees, axis=0)
    return A, present, continuous


MODELS = ["all_nodes", "tree_nodes", "conserving"]


def draw(seed, site, stream, item):
    """The unsigned 64-bit rank used by the C traceback."""
    mask = (1 << 64) - 1

    def mix(x):
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)

    return mix(mix(seed ^ mix((int(site) << 32) | stream)) ^ int(item))


def draw_uniform(seed, site, stream, item=0):
    midpoint = ((draw(seed, site, stream, item) >> 11) + 0.5) * 2**-53
    return min(midpoint, float.fromhex("0x1.fffffffffffffp-1"))


def posterior_transition(f, continuous, rho, n, *, forced=False):
    """Recombination mass per destination, fraction from leavers, and
    recombination probability conditional on each destination."""
    staying = np.where(continuous, f, 0)
    left_mass = f[~continuous].sum() * (1 if forced else rho)
    total = left_mass + rho * staying.sum()
    b = total / n
    denominator = (1 - rho) * staying + b
    probability = np.divide(b, denominator, where=denominator > 0, out=np.zeros_like(f))
    return b, left_mass / total if total else 0, probability


def model_arguments(present, model):
    """
    Return the (n, forced) tuple of arguments that give the specified model
    of tsls: the number of nodes that a recombination chooses among (a
    number for every site, or an array of the number at each site), and
    whether a node that is not in every tree between two sites must
    recombine.
    """
    if model == "all_nodes":
        return present.shape[1], False
    num_tree_nodes = np.sum(present, axis=1)
    if model == "tree_nodes":
        return num_tree_nodes, False
    if model == "conserving":
        return num_tree_nodes, True
    raise ValueError(f"Unknown model {model}")


def site_num_nodes(n, j):
    """
    Return the number of nodes that a recombination chooses among at site
    j, from a number for every site or an array of the number at each site.
    A site with no nodes in the tree has no states, so the number is not
    used there, and is 1 so that nothing is divided by zero.
    """
    n = np.asarray(n)
    return max(n if n.ndim == 0 else n[j], 1)


def site_num_alleles(num_alleles, j):
    """
    Return the number of alleles at site j, from a number for every site or
    an array of the number at each site.
    """
    num_alleles = np.asarray(num_alleles)
    return num_alleles if num_alleles.ndim == 0 else num_alleles[j]


def emission(A_site, h_site, mu, num_alleles):
    match = (A_site == h_site) | (h_site == -1)
    return np.where(match, 1 - (num_alleles - 1) * mu, mu)


def forward(A, present, continuous, h, rho, mu, num_alleles, n, *, forced=False):
    """
    Return the (F, c) tuple of normalised forward probabilities and
    normalisation factors. We start from the uniform distribution over the
    n nodes, of which the nodes not in the tree at the first site are lost.
    If forced is true, the nodes that are not in every tree up to a site
    recombine with all of their probability, and not just rho of it.
    """
    m, N = A.shape
    F = np.zeros((m, N))
    c = np.zeros(m)
    f = present[0] / site_num_nodes(n, 0)
    for j in range(m):
        total = np.sum(f)
        left = np.sum(np.where(continuous[j], 0, f)) if forced else 0
        f = np.where(continuous[j], f, 0)
        recombining = rho[j] * total + (1 - rho[j]) * left
        f = (f * (1 - rho[j]) + recombining / site_num_nodes(n, j)) * emission(
            A[j], h[j], mu[j], site_num_alleles(num_alleles, j)
        )
        f = np.where(present[j], f, 0)
        c[j] = np.sum(f)
        f = np.where(present[j], f / c[j], 0)
        F[j] = f
    return F, c


def backward(A, present, continuous, h, rho, mu, num_alleles, n, c, *, forced=False):
    """
    Return the backward probabilities, scaled by the forward normalisation
    factors c.
    """
    m, N = A.shape
    B = np.zeros((m, N))
    b = present[m - 1].astype(float)
    total = 0
    for j in range(m - 1, -1, -1):
        if j < m - 1:
            recombined = total / site_num_nodes(n, j + 1)
            # (1 - rho) x + rho * recombined is recombined when x is
            b = np.where(continuous[j + 1], b, recombined if forced else 0)
            b = ((1 - rho[j + 1]) * b + rho[j + 1] * recombined) / c[j + 1]
            b = np.where(present[j], b, 0)
        B[j] = b
        b = np.where(
            present[j],
            b * emission(A[j], h[j], mu[j], site_num_alleles(num_alleles, j)),
            0,
        )
        total = np.sum(b)
    return B


def start_weight(present, rho, n):
    """
    Return the weight that a path starts with on a node in the tree at the
    first site, before the emission there: the value that forward gives
    each of those nodes. The start is uniform over n nodes, of which those
    in the tree keep the part that does not recombine, and the recombining
    part of all of them is shared out among n nodes again.
    """
    n_0 = site_num_nodes(n, 0)
    return (1 - rho[0] + rho[0] * np.sum(present[0]) / n_0) / n_0


def viterbi_matrix(A, present, continuous, h, rho, mu, num_alleles, n, *, forced=False):
    """
    Return the (V, c) tuple of Viterbi values normalised by the maximum at
    each site, and the maximum values c, where a path starts with the
    weight of start_weight, staying on a node has probability
    (1 - rho + rho / n) and switching to a given node has probability
    rho / n. If forced is true, switching from a node that is not in every
    tree up to the site has probability 1 / n. The product of c is the
    weight of the most likely path.
    """
    m, N = A.shape
    V = np.zeros((m, N))
    c = np.zeros(m)
    v = present[0] * start_weight(present, rho, n)
    for j in range(m):
        n_j = site_num_nodes(n, j)
        if j > 0:
            # The best value at the last site is 1
            switch = rho[j] / n_j
            if forced:
                switch = max(switch, np.max(np.where(continuous[j], 0, v)) / n_j)
            v = np.where(continuous[j], v, 0)
            v = np.maximum(v * (1 - rho[j] + rho[j] / n_j), switch)
        v = np.where(
            present[j],
            v * emission(A[j], h[j], mu[j], site_num_alleles(num_alleles, j)),
            0,
        )
        c[j] = np.max(v)
        v = v / c[j]
        V[j] = v
    return V, c


def viterbi_log_likelihood(
    A, present, continuous, h, rho, mu, num_alleles, n, *, forced=False
):
    """
    Return the log likelihood of the most likely path.
    """
    _, c = viterbi_matrix(
        A, present, continuous, h, rho, mu, num_alleles, n, forced=forced
    )
    return np.sum(np.log(c))


def path_log_likelihood(
    A, present, continuous, h, rho, mu, num_alleles, n, path, *, forced=False
):
    """
    Return the log likelihood of the specified path (the node copied at
    each site) under the same model as viterbi_log_likelihood, starting
    with the weight of start_weight. Copying the same node at consecutive
    sites counts as a switch if the node is not in the tree over the whole
    interval between them.
    """
    log_likelihood = 0
    for j, u in enumerate(path):
        assert present[j, u]
        n_j = site_num_nodes(n, j)
        if j == 0:
            p_t = start_weight(present, rho, n)
        elif path[j - 1] == u and continuous[j, u]:
            p_t = 1 - rho[j] + rho[j] / n_j
        elif forced and not continuous[j, path[j - 1]]:
            p_t = 1 / n_j
        else:
            p_t = rho[j] / n_j
        e = emission(A[j, u], h[j], mu[j], site_num_alleles(num_alleles, j))
        log_likelihood += np.log(p_t * e)
    return log_likelihood


def breakpoint_range(
    A,
    present,
    continuous,
    h,
    rho,
    mu,
    num_alleles,
    n,
    path,
    first,
    site,
    last,
    *,
    forced=False,
):
    """
    Return the (first, last) tuple of the sites that a breakpoint of the
    specified path can move to without changing the likelihood of the path,
    by moving it a site at a time for as long as the likelihood stays the
    same. The path copies a node v over the sites [first, site) and a node
    u over [site, last), and both keep at least one site. Each must be in
    the tree over the whole interval between the sites it is copied at, as
    the path has another switch otherwise. v and u can be the same node:
    the path still switches at the breakpoint.
    """
    args = (A, present, continuous, h, rho, mu, num_alleles, n)
    v = path[site - 1]
    u = path[site]

    def log_likelihood(j):
        moved = np.array(path)
        moved[first:j] = v
        moved[j:last] = u
        sites = np.arange(first, last)
        if not np.all(present[sites, moved[sites]]):
            return -np.inf
        inside = sites[(sites != first) & (sites != j)]
        if not np.all(continuous[inside, moved[inside]]):
            return -np.inf
        value = path_log_likelihood(*args, moved, forced=forced)
        if u == v and continuous[j, u]:
            # The switch at j was counted as staying. It has no likelihood
            # where there is no recombination.
            n_j = site_num_nodes(n, j)
            with np.errstate(divide="ignore"):
                value += np.log(rho[j] / n_j) - np.log(1 - rho[j] + rho[j] / n_j)
        return value

    value = log_likelihood(site)
    lo = site
    while lo - 1 > first and abs(log_likelihood(lo - 1) - value) < 1e-9:
        lo -= 1
    hi = site
    while hi + 1 < last and abs(log_likelihood(hi + 1) - value) < 1e-9:
        hi += 1
    return lo, hi


def transition_matrix(present, continuous, rho, model, j):
    """
    Return the matrix T of the specified model at site j: T[u, v] is the
    probability of copying node v at site j given node u at site j - 1.
    A recombination chooses among n nodes, either all the nodes or those in
    the tree at site j. A node that is in every tree from site j - 1 to
    site j recombines with probability rho, and otherwise stays. In the
    conserving model the other nodes of site j - 1 recombine, and in the
    other two they recombine with probability rho and are lost otherwise.
    The first site has no site before it: its nodes take the place of the
    nodes of the site before, and continuous[0] is present[0].
    """
    N = present.shape[1]
    n = N if model == "all_nodes" else np.sum(present[j])
    before = present[max(j - 1, 0)]
    T = np.zeros((N, N))
    for u in np.flatnonzero(before):
        for v in np.flatnonzero(present[j]):
            if continuous[j, u]:
                T[u, v] = rho[j] / n + (1 - rho[j]) * (u == v)
            elif model == "conserving":
                T[u, v] = 1 / n
            else:
                T[u, v] = rho[j] / n
    return T


def diploid(A, present, continuous, g, rho, mu, model):
    """Dense donor-pair smoother. F includes the current emission, B excludes it.

    Orient each matrix at the nearest heterozygote on its side of the cut.
    A symmetric matrix before the first heterozygote needs no orientation.
    """
    m, N = A.shape
    n, _ = model_arguments(present, model)
    T = [transition_matrix(present, continuous, rho, model, j) for j in range(m)]

    def observe(matrix, j):
        # A may contain allele-1 probabilities after integrating over attachment.
        def weight(allele):
            if allele == -1:
                return np.full(N, 1 - mu[j])
            match = A[j] if allele == 1 else 1 - A[j]
            return mu[j] + (1 - 2 * mu[j]) * match

        if g[j] == 1:
            matrix = matrix + matrix.T
        a, b = (-1, -1) if g[j] == -1 else (g[j] // 2, (g[j] + 1) // 2)
        matrix = matrix * np.outer(weight(a), weight(b))
        total = matrix.sum()
        if total == 0:
            raise ValueError("Impossible genotype sequence")
        return matrix / total, total

    f = present[0] / site_num_nodes(n, 0)
    F = np.empty((m, N, N))
    c = np.empty(m)
    matrix = np.outer(f, f)
    for j in range(m):
        matrix, c[j] = observe(T[j].T @ matrix @ T[j], j)
        F[j] = matrix
    B = np.outer(present[-1], present[-1]).astype(float)
    gp = np.eye(3)[g]
    same = []
    for j in reversed(range(m)):
        if g[j] == -1:
            joint = F[j] * (B + B.T)
            one = A[j]
            zero = 1 - one
            gp[j] = [
                zero @ joint @ zero,
                zero @ joint @ one + one @ joint @ zero,
                one @ joint @ one,
            ]
            gp[j] /= joint.sum()
        if g[j] == 1:
            aligned = np.sum(F[j] * B)
            same.append(aligned / (aligned + np.sum(F[j] * B.T)))
        if j > 0:
            B, _ = observe(B, j)
            B = T[j] @ B @ T[j].T
    return gp, np.array(same[:0:-1]), c


def merge_histories(first, second):
    """Replace two weighted products by the product of their marginals."""
    w, p, q = first
    v, x, y = second
    if w + v == 0:
        return first
    a = w / (w + v)
    b = v / (w + v)
    return w + v, a * p + b * x, a * q + b * y


def diploid_factors(A, present, continuous, g, rho, mu, model, rank):
    """The rank-limited algorithm, storing explicit vectors for every site.

    A history is a weight and two donor vectors. Order histories by the
    phase links from newest to oldest, so adjacent pairs can be merged.
    """
    m = len(g)
    n, _ = model_arguments(present, model)
    T = [transition_matrix(present, continuous, rho, model, j) for j in range(m)]

    def observe(histories, j, anchored):
        if g[j] == 1:
            if anchored:
                histories = histories + [(w, q, p) for w, p, q in histories]
            else:
                histories = [(2 * w, p, q) for w, p, q in histories]
        a, b = {-1: (-1, -1), 0: (0, 0), 1: (0, 1), 2: (1, 1)}[g[j]]
        left = emission(A[j], a, mu[j], 2)
        right = emission(A[j], b, mu[j], 2)
        updated = []
        for w, p, q in histories:
            x, y = p * left, q * right
            u, v = x.sum(), y.sum()
            updated.append((w * u * v, x / (u or 1), y / (v or 1)))
        total = sum(w for w, _, _ in updated)
        if total == 0:
            raise ValueError("Impossible genotype sequence")
        if len(updated) > rank:
            updated = [
                merge_histories(x, y) for x, y in zip(updated[::2], updated[1::2])
            ]
        return [(w / total, p, q) for w, p, q in updated], total

    f = present[0] / site_num_nodes(n, 0)
    prefix = [(1, f, f)]
    forward = []
    anchored = False
    c = np.empty(m)
    for j in range(m):
        prefix = [(w, p @ T[j], q @ T[j]) for w, p, q in prefix]
        prefix, c[j] = observe(prefix, j, anchored)
        forward.append(prefix)
        anchored |= g[j] == 1

    b = present[-1].astype(float)
    suffix = [(1, b, b)]
    anchored = False
    gp = np.eye(3)[g]
    same = []
    for j in reversed(range(m)):
        if g[j] == -1 or (g[j] == 1 and anchored):
            # Expand the products here so the native contractions are
            # checked without depending on their implementation.
            F = sum(w * np.outer(p, q) for w, p, q in forward[j])
            B = sum(w * np.outer(p, q) for w, p, q in suffix)
            joint = F * (B + B.T)
            if g[j] == 1:
                same.append(np.sum(F * B) / joint.sum())
            else:
                counts = np.add.outer(A[j], A[j])
                gp[j] = [joint[counts == k].sum() / joint.sum() for k in range(3)]
        if j > 0:
            suffix, _ = observe(suffix, j, anchored)
            suffix = [(w, T[j] @ p, T[j] @ q) for w, p, q in suffix]
            anchored |= g[j] == 1
    return gp, np.array(same[::-1]), c
