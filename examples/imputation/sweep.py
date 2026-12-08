"""
Allele probabilities without the forward and backward matrices.

At a site where the haplotype is missing, every node has the same emission,
so the forward recursion applies one affine map to the value of every node
that stays in the tree, and so does the backward recursion. Between two
sites with alleles, the value of node u at site j is therefore

    P[j] * (y[u] + S[j])

where P and S are two numbers for the site (the frame) and y[u] does not
change. A node that enters the tree has the value 0, which is y = -S. So a
missing site costs the changes to the tree, and not a pass over the nodes.

With f and g the y of the forward and backward values, the probability of
copying a node below w at site j is

    PF[j] * PB[j] * (FG(w) + SB[j] * F(w) + SF[j] * G(w) + SF[j] * SB[j] * N(w))

where FG, F, G and N are the sums of f * g, f, g and 1 over the nodes below
w. These are kept for every node as edges are removed and inserted, by
walking to the root, so the probability of an allele is a lookup at the
nodes of the site's mutations.

The forward pass keeps its values only at the sites with alleles (and where
the frame has to be reset), the frame of each site, and the value of each
node as it leaves the tree. The backward pass takes the sums as it goes, and
stores nothing. The model is that of docs/likelihood_model.md, with a value
for every node in the tree: see posterior.py for the same sums from the
matrices of tsls.
"""

import numba
import numpy as np

MISSING_DATA = -1
# Values at a site are not allowed below the smallest positive normal double
TINY = 2.2250738585072014e-308
# A frame is reset when its P would leave this range. The sums below lose
# precision in proportion to the square of how far P has moved, because a
# node that enters the tree has a y of -S, which is large when P is small.
SMALL_FRAME = 1e-2
LARGE_FRAME = 1e2
# The columns of the sums below each node: of 1, f, g and f * g
N = 0
F = 1
G = 2
FG = 3


@numba.njit(nogil=True, cache=True)
def _grown(array, size):
    """
    Return the array, or a longer copy of it if it is shorter than size.
    """
    if size <= len(array):
        return array
    longer = np.empty(max(size, 2 * len(array)), array.dtype)
    longer[: len(array)] = array
    return longer


@numba.njit(nogil=True, cache=True)
def _mark_mutations(
    site, mutation_offsets, mutations_node, mutations_allele, slot, allele_site, allele
):
    """
    Give the nodes of the site's mutations that are in the tree their
    alleles. A later mutation on a node replaces an earlier one.
    """
    for m in range(mutation_offsets[site], mutation_offsets[site + 1]):
        s = slot[mutations_node[m]]
        if s != -1:
            allele_site[s] = site
            allele[s] = mutations_allele[m]


@numba.njit(nogil=True, cache=True)
def _node_allele(s, site, ancestral, parent, allele_site, allele):
    """
    Return the allele at the site of the node in slot s, after
    _mark_mutations: that of its nearest ancestor with a mutation, or the
    ancestral allele. The nodes passed on the way are given the allele too.
    """
    v = s
    while allele_site[v] != site and parent[v] != -1:
        v = parent[v]
    if allele_site[v] != site:
        allele_site[v] = site
        allele[v] = ancestral
    a = allele[v]
    while s != v:
        allele_site[s] = site
        allele[s] = a
        s = parent[s]
    return a


@numba.njit(nogil=True, cache=True)
def _store_snapshot(num_slots, node, parent, y, snap_nodes, snap_values, size):
    """
    Add the values of the nodes in the tree to the snapshots, and return
    the (snap_nodes, snap_values, size) tuple. Only a root and a node whose
    value differs from its parent's are stored.
    """
    snap_nodes = _grown(snap_nodes, size + num_slots)
    snap_values = _grown(snap_values, size + num_slots)
    for s in range(num_slots):
        if node[s] != -1:
            p = parent[s]
            if p == -1 or y[s] != y[p]:
                snap_nodes[size] = node[s]
                snap_values[size] = y[s]
                size += 1
    return snap_nodes, snap_values, size


@numba.njit(nogil=True, cache=True)
def _load_snapshot(
    key,
    start,
    end,
    snap_nodes,
    snap_values,
    num_slots,
    node,
    slot,
    parent,
    snap_key,
    snap_value,
):
    """
    Set snap_value for every node in the tree from the snapshot stored in
    [start, end): a node that was not stored has the value of its nearest
    ancestor that was. key is a number that no other snapshot has.
    """
    for i in range(start, end):
        s = slot[snap_nodes[i]]
        snap_key[s] = key
        snap_value[s] = snap_values[i]
    for s in range(num_slots):
        if node[s] != -1:
            v = s
            while snap_key[v] != key:
                v = parent[v]
            value = snap_value[v]
            u = s
            while u != v:
                snap_key[u] = key
                snap_value[u] = value
                u = parent[u]


@numba.njit(nogil=True, cache=True)
def _forward(
    num_nodes,
    edges_left,
    edges_right,
    edges_parent,
    edges_child,
    insertion_order,
    removal_order,
    sites_position,
    ancestral_allele,
    mutation_offsets,
    mutations_node,
    mutations_allele,
    site_num_alleles,
    h,
    rho,
    mu,
):
    num_sites = len(sites_position)
    num_edges = len(edges_left)
    n = num_nodes
    # The normalisation factor of each site, and its frame: the forward
    # value of a node at the site is frame_P * (y + frame_S).
    nf = np.zeros(num_sites)
    frame_P = np.ones(num_sites)
    frame_S = np.zeros(num_sites)
    # At a break the values are computed for every node, and the frame is
    # reset. The y of the nodes before the break are stored as a snapshot,
    # with their frame (pre_P, pre_S) and the recombination term pre_b.
    is_break = np.zeros(num_sites, dtype=np.bool_)
    pre_P = np.zeros(num_sites)
    pre_S = np.zeros(num_sites)
    pre_b = np.zeros(num_sites)
    # Snapshot num_sites is of the y after the last site, if it is not a
    # break.
    snap_start = np.zeros(num_sites + 1, dtype=np.int64)
    snap_end = np.zeros(num_sites + 1, dtype=np.int64)
    snap_nodes = np.empty(1024, dtype=np.int32)
    snap_values = np.empty(1024)
    snap_size = 0
    # The nodes that leave the tree, with the position of the tree that
    # they are not in and their y
    leave_position = np.empty(1024)
    leave_node = np.empty(1024, dtype=np.int32)
    leave_value = np.empty(1024)
    num_left = 0

    # A node in the tree has a slot, and the state of the nodes is by slot,
    # so that it is as large as the tree and not as the tree sequence. The
    # slot of a node that leaves is free for the next node that enters.
    slot = np.full(n, -1, dtype=np.int32)
    node = np.empty(n, dtype=np.int32)
    free = np.empty(n, dtype=np.int32)
    num_slots = 0
    num_free = 0
    num_tree = 0
    # The slot of the parent, or -1
    parent = np.empty(n, dtype=np.int32)
    num_children = np.empty(n, dtype=np.int32)
    y = np.empty(n)
    # The nodes left with no edges by the removals between two trees: they
    # have left the tree unless an edge is inserted for them
    isolated = np.empty(n, dtype=np.int32)
    isolated_at = np.empty(n, dtype=np.int64)
    allele_site = np.empty(n, dtype=np.int64)
    allele = np.empty(n, dtype=np.int64)

    P = 1.0
    S = 0.0
    # The sum of y over the nodes in the tree, and the sum of the values
    # at the last site
    Y = 0.0
    T = 0.0
    j = 0
    k = 0
    left = 0.0
    site = 0
    boundary = 0
    while site < num_sites:
        num_isolated = 0
        while k < num_edges and edges_right[removal_order[k]] == left:
            e = removal_order[k]
            k += 1
            c = slot[edges_child[e]]
            p = slot[edges_parent[e]]
            parent[c] = -1
            num_children[p] -= 1
            for s in (c, p):
                if (
                    parent[s] == -1
                    and num_children[s] == 0
                    and isolated_at[s] != boundary
                ):
                    isolated_at[s] = boundary
                    isolated[num_isolated] = s
                    num_isolated += 1
        while j < num_edges and edges_left[insertion_order[j]] == left:
            e = insertion_order[j]
            j += 1
            for u in (edges_parent[e], edges_child[e]):
                if slot[u] == -1:
                    # The node enters the tree, with the value 0
                    if num_free > 0:
                        num_free -= 1
                        s = free[num_free]
                    else:
                        s = num_slots
                        num_slots += 1
                    slot[u] = s
                    node[s] = u
                    parent[s] = -1
                    num_children[s] = 0
                    isolated_at[s] = -1
                    allele_site[s] = -1
                    y[s] = -S
                    Y += y[s]
                    num_tree += 1
            c = slot[edges_child[e]]
            p = slot[edges_parent[e]]
            parent[c] = p
            num_children[p] += 1
        for i in range(num_isolated):
            s = isolated[i]
            if parent[s] == -1 and num_children[s] == 0:
                # The node has left the tree
                if site > 0:
                    leave_position = _grown(leave_position, num_left + 1)
                    leave_node = _grown(leave_node, num_left + 1)
                    leave_value = _grown(leave_value, num_left + 1)
                    leave_position[num_left] = left
                    leave_node[num_left] = node[s]
                    leave_value[num_left] = y[s]
                    num_left += 1
                Y -= y[s]
                num_tree -= 1
                slot[node[s]] = -1
                node[s] = -1
                free[num_free] = s
                num_free += 1
        boundary += 1
        right = np.inf
        if j < num_edges:
            right = min(right, edges_left[insertion_order[j]])
        if k < num_edges:
            right = min(right, edges_right[removal_order[k]])

        while site < num_sites and sites_position[site] < right:
            if site == 0:
                # Every node in the tree starts with the same value
                for s in range(num_slots):
                    y[s] = 1 / n
                Y = num_tree / n
                T = Y
            missing = h[site] == MISSING_DATA
            match = 1 - (site_num_alleles[site] - 1) * mu[site]
            a = 1 - rho[site]
            b = rho[site] * T / n
            scale = P * a * match
            if missing and SMALL_FRAME < scale and scale < LARGE_FRAME:
                P *= a
                S += b / P
                P *= match
                total = P * (Y + S * num_tree)
                if not total > 0:
                    raise ValueError("The haplotype has a likelihood of zero")
                P /= total
                T = 1.0
                frame_P[site] = P
                frame_S[site] = S
            else:
                is_break[site] = True
                pre_P[site] = P
                pre_S[site] = S
                pre_b[site] = b
                snap_start[site] = snap_size
                snap_nodes, snap_values, snap_size = _store_snapshot(
                    num_slots, node, parent, y, snap_nodes, snap_values, snap_size
                )
                snap_end[site] = snap_size
                if not missing:
                    _mark_mutations(
                        site,
                        mutation_offsets,
                        mutations_node,
                        mutations_allele,
                        slot,
                        allele_site,
                        allele,
                    )
                total = 0.0
                for s in range(num_slots):
                    if node[s] == -1:
                        continue
                    emission = match
                    if not missing:
                        node_allele = _node_allele(
                            s, site, ancestral_allele[site], parent, allele_site, allele
                        )
                        if node_allele != h[site]:
                            emission = mu[site]
                    value = (a * (P * (y[s] + S)) + b) * emission
                    y[s] = value
                    total += value
                if not total > 0:
                    raise ValueError("The haplotype has a likelihood of zero")
                T = 0.0
                for s in range(num_slots):
                    if node[s] != -1:
                        value = max(y[s] / total, TINY)
                        y[s] = value
                        T += value
                P = 1.0
                S = 0.0
                Y = T
            nf[site] = total
            site += 1
        left = right

    if not is_break[num_sites - 1]:
        snap_start[num_sites] = snap_size
        snap_nodes, snap_values, snap_size = _store_snapshot(
            num_slots, node, parent, y, snap_nodes, snap_values, snap_size
        )
        snap_end[num_sites] = snap_size
    return (
        nf,
        frame_P,
        frame_S,
        is_break,
        pre_P,
        pre_S,
        pre_b,
        snap_start,
        snap_end,
        snap_nodes[:snap_size],
        snap_values[:snap_size],
        leave_position[:num_left],
        leave_node[:num_left],
        leave_value[:num_left],
    )


@numba.njit(nogil=True, cache=True)
def _rebuild_sums(num_slots, node, parent, num_children, f, g, sums, pending, stack):
    """
    Set the sums of f, g and f * g below every node in the tree, from the
    leaves upwards, and return the (f, g, f * g) tuple of the sums over all
    the nodes in the tree. The numbers of nodes below are up to date.
    """
    total_f = 0.0
    total_g = 0.0
    total_fg = 0.0
    top = 0
    for s in range(num_slots):
        if node[s] == -1:
            continue
        sums[s, F] = f[s]
        sums[s, G] = g[s]
        sums[s, FG] = f[s] * g[s]
        total_f += sums[s, F]
        total_g += sums[s, G]
        total_fg += sums[s, FG]
        pending[s] = num_children[s]
        if pending[s] == 0:
            stack[top] = s
            top += 1
    while top > 0:
        top -= 1
        s = stack[top]
        p = parent[s]
        if p != -1:
            sums[p, F] += sums[s, F]
            sums[p, G] += sums[s, G]
            sums[p, FG] += sums[s, FG]
            pending[p] -= 1
            if pending[p] == 0:
                stack[top] = p
                top += 1
    return total_f, total_g, total_fg


@numba.njit(nogil=True, cache=True)
def _backward(
    num_nodes,
    sequence_length,
    edges_left,
    edges_right,
    edges_parent,
    edges_child,
    insertion_order,
    removal_order,
    sites_position,
    ancestral_allele,
    mutation_offsets,
    mutations_node,
    mutations_parent,
    mutations_allele,
    num_alleles,
    site_num_alleles,
    h,
    rho,
    mu,
    nf,
    frame_P,
    frame_S,
    is_break,
    pre_P,
    pre_S,
    pre_b,
    snap_start,
    snap_end,
    snap_nodes,
    snap_values,
    leave_position,
    leave_node,
    leave_value,
):
    num_sites = len(sites_position)
    num_edges = len(edges_left)
    n = num_nodes
    Q = np.zeros((num_sites, num_alleles))
    total = np.zeros(num_sites)

    # The state of the nodes in the tree is by slot, as in _forward
    slot = np.full(n, -1, dtype=np.int32)
    node = np.empty(n, dtype=np.int32)
    free = np.empty(n, dtype=np.int32)
    num_slots = 0
    num_free = 0
    num_tree = 0
    parent = np.empty(n, dtype=np.int32)
    num_children = np.empty(n, dtype=np.int32)
    f = np.empty(n)
    g = np.empty(n)
    # The sums over the nodes below each node, including itself, of 1, f,
    # g and f * g, side by side so that a walk to the root reads one place
    # for each node
    sums = np.empty((n, 4))
    isolated = np.empty(n, dtype=np.int32)
    isolated_at = np.empty(n, dtype=np.int64)
    allele_site = np.empty(n, dtype=np.int64)
    allele = np.empty(n, dtype=np.int64)
    snap_key = np.empty(n, dtype=np.int64)
    snap_value = np.empty(n)
    pending = np.empty(n, dtype=np.int32)
    stack = np.empty(n, dtype=np.int32)
    # The f of the nodes that the forward pass saw leave the tree, by node,
    # for when they come back
    returning = np.zeros(n)

    # The backward value of a node is P * (g + S), or after the emission of
    # a site, that value times the emission
    P = 1.0
    S = 0.0
    # The sums of f, g and f * g over the nodes in the tree
    total_f = 0.0
    total_g = 0.0
    total_fg = 0.0
    # The sum over the nodes of the backward value times the emission, at
    # the site after this one
    next_total = 0.0
    started = False
    j = num_edges - 1
    k = num_edges - 1
    right = sequence_length
    site = num_sites - 1
    boundary = 0
    top = len(leave_position) - 1
    while site >= 0:
        while top >= 0 and leave_position[top] == right:
            returning[leave_node[top]] = leave_value[top]
            top -= 1
        num_isolated = 0
        while j >= 0 and edges_left[insertion_order[j]] == right:
            e = insertion_order[j]
            j -= 1
            c = slot[edges_child[e]]
            p = slot[edges_parent[e]]
            parent[c] = -1
            num_children[p] -= 1
            s = p
            while s != -1:
                sums[s, N] -= sums[c, N]
                sums[s, F] -= sums[c, F]
                sums[s, G] -= sums[c, G]
                sums[s, FG] -= sums[c, FG]
                s = parent[s]
            for s in (c, p):
                if (
                    parent[s] == -1
                    and num_children[s] == 0
                    and isolated_at[s] != boundary
                ):
                    isolated_at[s] = boundary
                    isolated[num_isolated] = s
                    num_isolated += 1
        while k >= 0 and edges_right[removal_order[k]] == right:
            e = removal_order[k]
            k -= 1
            for u in (edges_parent[e], edges_child[e]):
                if slot[u] == -1:
                    # The node enters the tree, with the backward value 0
                    if num_free > 0:
                        num_free -= 1
                        s = free[num_free]
                    else:
                        s = num_slots
                        num_slots += 1
                    slot[u] = s
                    node[s] = u
                    parent[s] = -1
                    num_children[s] = 0
                    isolated_at[s] = -1
                    allele_site[s] = -1
                    snap_key[s] = -1
                    f[s] = returning[u]
                    g[s] = -S
                    sums[s, N] = 1
                    sums[s, F] = f[s]
                    sums[s, G] = g[s]
                    sums[s, FG] = f[s] * g[s]
                    total_f += sums[s, F]
                    total_g += sums[s, G]
                    total_fg += sums[s, FG]
                    num_tree += 1
            c = slot[edges_child[e]]
            p = slot[edges_parent[e]]
            parent[c] = p
            num_children[p] += 1
            s = p
            while s != -1:
                sums[s, N] += sums[c, N]
                sums[s, F] += sums[c, F]
                sums[s, G] += sums[c, G]
                sums[s, FG] += sums[c, FG]
                s = parent[s]
        for i in range(num_isolated):
            s = isolated[i]
            if parent[s] == -1 and num_children[s] == 0:
                total_f -= f[s]
                total_g -= g[s]
                total_fg -= f[s] * g[s]
                num_tree -= 1
                slot[node[s]] = -1
                node[s] = -1
                free[num_free] = s
                num_free += 1
        boundary += 1
        left = 0.0
        if j >= 0:
            left = max(left, edges_left[insertion_order[j]])
        if k >= 0:
            left = max(left, edges_right[removal_order[k]])

        while site >= 0 and sites_position[site] >= left:
            missing = h[site] == MISSING_DATA
            match = 1 - (site_num_alleles[site] - 1) * mu[site]
            rebuild = False
            if not started:
                started = True
                for s in range(num_slots):
                    g[s] = 1.0
                P = 1.0
                S = 0.0
                if not is_break[site]:
                    _load_snapshot(
                        num_sites,
                        snap_start[num_sites],
                        snap_end[num_sites],
                        snap_nodes,
                        snap_values,
                        num_slots,
                        node,
                        slot,
                        parent,
                        snap_key,
                        snap_value,
                    )
                    for s in range(num_slots):
                        f[s] = snap_value[s]
                    rebuild = True
            else:
                # The transition from the site after this one
                a = (1 - rho[site + 1]) / nf[site + 1]
                shift = rho[site + 1] * next_total / (n * nf[site + 1])
                scale = P * a
                if SMALL_FRAME < scale < LARGE_FRAME:
                    P = scale
                    S += shift / P
                else:
                    for s in range(num_slots):
                        g[s] = max(a * (P * (g[s] + S)) + shift, TINY)
                    P = 1.0
                    S = 0.0
                    rebuild = True

            if is_break[site]:
                _load_snapshot(
                    site,
                    snap_start[site],
                    snap_end[site],
                    snap_nodes,
                    snap_values,
                    num_slots,
                    node,
                    slot,
                    parent,
                    snap_key,
                    snap_value,
                )
                _mark_mutations(
                    site,
                    mutation_offsets,
                    mutations_node,
                    mutations_allele,
                    slot,
                    allele_site,
                    allele,
                )
                a = 1 - rho[site]
                for s in range(num_slots):
                    if node[s] == -1:
                        continue
                    node_allele = _node_allele(
                        s, site, ancestral_allele[site], parent, allele_site, allele
                    )
                    emission = match
                    if not missing and node_allele != h[site]:
                        emission = mu[site]
                    backward = max(P * (g[s] + S), TINY)
                    before = snap_value[s]
                    forward = a * (pre_P[site] * (before + pre_S[site])) + pre_b[site]
                    forward = max(forward * emission / nf[site], TINY)
                    Q[site, node_allele] += forward * backward
                    total[site] += forward * backward
                    f[s] = before
                    g[s] = emission * backward
                P = 1.0
                S = 0.0
                total_f, total_g, total_fg = _rebuild_sums(
                    num_slots, node, parent, num_children, f, g, sums, pending, stack
                )
                next_total = total_g
            else:
                if rebuild:
                    total_f, total_g, total_fg = _rebuild_sums(
                        num_slots,
                        node,
                        parent,
                        num_children,
                        f,
                        g,
                        sums,
                        pending,
                        stack,
                    )
                scale = frame_P[site] * P
                SF = frame_S[site]
                total[site] = scale * (
                    total_fg + S * total_f + SF * total_g + SF * S * num_tree
                )
                # The nodes below a mutation have its allele, apart from
                # the nodes below the mutations under it.
                ancestral = total[site]
                for m in range(mutation_offsets[site], mutation_offsets[site + 1]):
                    s = slot[mutations_node[m]]
                    if s == -1:
                        continue
                    below = scale * (
                        sums[s, FG]
                        + S * sums[s, F]
                        + SF * sums[s, G]
                        + SF * S * sums[s, N]
                    )
                    Q[site, mutations_allele[m]] += below
                    above = mutations_parent[m]
                    if above == -1:
                        ancestral -= below
                    else:
                        Q[site, mutations_allele[above]] -= below
                Q[site, ancestral_allele[site]] += ancestral
                P *= match
                next_total = P * (total_g + S * num_tree)
            site -= 1
        right = left
    return Q, total


def _site_arrays(arrays, num_alleles, h, recombination, mismatch):
    num_sites = len(arrays[8])
    return (
        np.ascontiguousarray(num_alleles, dtype=np.int64),
        np.ascontiguousarray(h, dtype=np.int8),
        np.ascontiguousarray(
            np.broadcast_to(recombination, num_sites), dtype=np.float64
        ),
        np.ascontiguousarray(np.broadcast_to(mismatch, num_sites), dtype=np.float64),
    )


def forward(arrays, num_alleles, h, recombination, mismatch):
    """
    Run the forward pass on the haplotype and return its state, a tuple of
    arrays for allele_probabilities. The first is the normalisation factor
    of each site, which is that of tsls.Hmm.forward_matrix; the fourth is
    whether the values of every node were computed at each site; and the
    last but three is the values that were stored.

    :param arrays: The value of posterior.tree_arrays for the index.
    :param num_alleles: The number of alleles of each site
        (tsls.Index.num_alleles).
    :param h: The haplotype.
    :param recombination: The recombination probability at each site, or
        one for all of them.
    :param mismatch: The mismatch probability at each site, or one for all
        of them.
    """
    (
        num_nodes,
        _,
        edges_left,
        edges_right,
        edges_parent,
        edges_child,
        insertion_order,
        removal_order,
        sites_position,
        ancestral_allele,
        mutation_offsets,
        mutations_node,
        _,
        mutations_allele,
        _,
    ) = arrays
    return _forward(
        num_nodes,
        edges_left,
        edges_right,
        edges_parent,
        edges_child,
        insertion_order,
        removal_order,
        sites_position,
        ancestral_allele,
        mutation_offsets,
        mutations_node,
        mutations_allele,
        *_site_arrays(arrays, num_alleles, h, recombination, mismatch),
    )


def allele_probabilities(arrays, num_alleles, h, recombination, mismatch, state):
    """
    Return the (Q, total) tuple for the haplotype, as
    posterior.allele_probabilities does from the matrices: Q has a row for
    each site and a column for each allele of the index, with the
    probability that the site was copied from a node with the allele, and
    total is the sum of each row, which is 1 up to rounding.

    :param state: The value of forward for the same arguments.
    """
    return _backward(
        *arrays, *_site_arrays(arrays, num_alleles, h, recombination, mismatch), *state
    )
