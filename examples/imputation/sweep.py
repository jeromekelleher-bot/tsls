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
stores nothing. The model is that of docs/likelihood_model.md, with dense
values for the nodes in the tree: see posterior.py for the same sums from
the matrices of tsls.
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
    site, mutation_offsets, mutations_node, mutations_allele, allele_site, allele
):
    """
    Give the nodes of the site's mutations their alleles. A later mutation
    on a node replaces an earlier one.
    """
    for m in range(mutation_offsets[site], mutation_offsets[site + 1]):
        u = mutations_node[m]
        allele_site[u] = site
        allele[u] = mutations_allele[m]


@numba.njit(nogil=True, cache=True)
def _node_allele(u, site, ancestral, parent, allele_site, allele):
    """
    Return the allele of node u at the site, after _mark_mutations: that of
    its nearest ancestor with a mutation, or the ancestral allele. The
    nodes passed on the way are given the allele too.
    """
    v = u
    while allele_site[v] != site and parent[v] != -1:
        v = parent[v]
    if allele_site[v] != site:
        allele_site[v] = site
        allele[v] = ancestral
    a = allele[v]
    while u != v:
        allele_site[u] = site
        allele[u] = a
        u = parent[u]
    return a


@numba.njit(nogil=True, cache=True)
def _store_snapshot(num_tree, tree_nodes, parent, y, snap_nodes, snap_values, size):
    """
    Add the values of the nodes in the tree to the snapshots, and return
    the (snap_nodes, snap_values, size) tuple. Only a root and a node whose
    value differs from its parent's are stored.
    """
    snap_nodes = _grown(snap_nodes, size + num_tree)
    snap_values = _grown(snap_values, size + num_tree)
    for i in range(num_tree):
        u = tree_nodes[i]
        p = parent[u]
        if p == -1 or y[u] != y[p]:
            snap_nodes[size] = u
            snap_values[size] = y[u]
            size += 1
    return snap_nodes, snap_values, size


@numba.njit(nogil=True, cache=True)
def _load_snapshot(
    key,
    start,
    end,
    snap_nodes,
    snap_values,
    num_tree,
    tree_nodes,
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
        u = snap_nodes[i]
        snap_key[u] = key
        snap_value[u] = snap_values[i]
    for i in range(num_tree):
        u = tree_nodes[i]
        v = u
        while snap_key[v] != key:
            v = parent[v]
        value = snap_value[v]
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
    # value of node u at the site is frame_P * (y[u] + frame_S).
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

    parent = np.full(n, -1, dtype=np.int32)
    num_children = np.zeros(n, dtype=np.int32)
    y = np.zeros(n)
    # The nodes in the tree, and the place of each in the list
    tree_nodes = np.empty(n, dtype=np.int32)
    tree_slot = np.full(n, -1, dtype=np.int32)
    num_tree = 0
    # The nodes left with no edges by the removals between two trees: they
    # stay in the tree if an edge is inserted for them
    isolated = np.empty(n, dtype=np.int32)
    isolated_at = np.full(n, -1, dtype=np.int64)
    allele_site = np.full(n, -1, dtype=np.int64)
    allele = np.zeros(n, dtype=np.int64)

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
            c = edges_child[e]
            p = edges_parent[e]
            parent[c] = -1
            num_children[p] -= 1
            for u in (c, p):
                if (
                    parent[u] == -1
                    and num_children[u] == 0
                    and isolated_at[u] != boundary
                ):
                    isolated_at[u] = boundary
                    isolated[num_isolated] = u
                    num_isolated += 1
        while j < num_edges and edges_left[insertion_order[j]] == left:
            e = insertion_order[j]
            j += 1
            c = edges_child[e]
            p = edges_parent[e]
            for u in (p, c):
                if (
                    parent[u] == -1
                    and num_children[u] == 0
                    and isolated_at[u] != boundary
                ):
                    # The node enters the tree, with the value 0
                    tree_slot[u] = num_tree
                    tree_nodes[num_tree] = u
                    num_tree += 1
                    y[u] = -S
                    Y += y[u]
            parent[c] = p
            num_children[p] += 1
        for i in range(num_isolated):
            u = isolated[i]
            if parent[u] == -1 and num_children[u] == 0:
                # The node has left the tree
                if site > 0:
                    leave_position = _grown(leave_position, num_left + 1)
                    leave_node = _grown(leave_node, num_left + 1)
                    leave_value = _grown(leave_value, num_left + 1)
                    leave_position[num_left] = left
                    leave_node[num_left] = u
                    leave_value[num_left] = y[u]
                    num_left += 1
                Y -= y[u]
                num_tree -= 1
                last = tree_nodes[num_tree]
                tree_nodes[tree_slot[u]] = last
                tree_slot[last] = tree_slot[u]
                tree_slot[u] = -1
        boundary += 1
        right = np.inf
        if j < num_edges:
            right = min(right, edges_left[insertion_order[j]])
        if k < num_edges:
            right = min(right, edges_right[removal_order[k]])

        while site < num_sites and sites_position[site] < right:
            if site == 0:
                # Every node in the tree starts with the same value
                for i in range(num_tree):
                    y[tree_nodes[i]] = 1 / n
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
                    num_tree, tree_nodes, parent, y, snap_nodes, snap_values, snap_size
                )
                snap_end[site] = snap_size
                if not missing:
                    _mark_mutations(
                        site,
                        mutation_offsets,
                        mutations_node,
                        mutations_allele,
                        allele_site,
                        allele,
                    )
                total = 0.0
                for i in range(num_tree):
                    u = tree_nodes[i]
                    emission = match
                    if not missing:
                        node_allele = _node_allele(
                            u, site, ancestral_allele[site], parent, allele_site, allele
                        )
                        if node_allele != h[site]:
                            emission = mu[site]
                    value = (a * (P * (y[u] + S)) + b) * emission
                    y[u] = value
                    total += value
                if not total > 0:
                    raise ValueError("The haplotype has a likelihood of zero")
                T = 0.0
                for i in range(num_tree):
                    u = tree_nodes[i]
                    value = max(y[u] / total, TINY)
                    y[u] = value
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
            num_tree, tree_nodes, parent, y, snap_nodes, snap_values, snap_size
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
def _rebuild_sums(
    num_tree,
    tree_nodes,
    parent,
    num_children,
    f,
    g,
    sum_f,
    sum_g,
    sum_fg,
    pending,
    stack,
):
    """
    Set the sums of f, g and f * g below every node in the tree, from the
    leaves upwards, and return the (f, g, f * g) tuple of the sums over all
    the nodes in the tree.
    """
    total_f = 0.0
    total_g = 0.0
    total_fg = 0.0
    top = 0
    for i in range(num_tree):
        u = tree_nodes[i]
        sum_f[u] = f[u]
        sum_g[u] = g[u]
        sum_fg[u] = f[u] * g[u]
        total_f += sum_f[u]
        total_g += sum_g[u]
        total_fg += sum_fg[u]
        pending[u] = num_children[u]
        if pending[u] == 0:
            stack[top] = u
            top += 1
    while top > 0:
        top -= 1
        u = stack[top]
        p = parent[u]
        if p != -1:
            sum_f[p] += sum_f[u]
            sum_g[p] += sum_g[u]
            sum_fg[p] += sum_fg[u]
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

    parent = np.full(n, -1, dtype=np.int32)
    num_children = np.zeros(n, dtype=np.int32)
    # The number of nodes below each node, including itself, and the sums
    # of f, g and f * g over them
    size = np.ones(n, dtype=np.int64)
    f = np.zeros(n)
    g = np.zeros(n)
    sum_f = np.zeros(n)
    sum_g = np.zeros(n)
    sum_fg = np.zeros(n)
    tree_nodes = np.empty(n, dtype=np.int32)
    tree_slot = np.full(n, -1, dtype=np.int32)
    num_tree = 0
    isolated = np.empty(n, dtype=np.int32)
    isolated_at = np.full(n, -1, dtype=np.int64)
    allele_site = np.full(n, -1, dtype=np.int64)
    allele = np.zeros(n, dtype=np.int64)
    snap_key = np.full(n, -1, dtype=np.int64)
    snap_value = np.zeros(n)
    pending = np.zeros(n, dtype=np.int32)
    stack = np.empty(n, dtype=np.int32)

    # The backward value of node u is P * (g[u] + S), or after the
    # emission of a site, that value times the emission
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
        # The nodes that the forward pass saw leave here come back with
        # the y that they had
        while top >= 0 and leave_position[top] == right:
            f[leave_node[top]] = leave_value[top]
            top -= 1
        num_isolated = 0
        while j >= 0 and edges_left[insertion_order[j]] == right:
            e = insertion_order[j]
            j -= 1
            c = edges_child[e]
            p = edges_parent[e]
            parent[c] = -1
            num_children[p] -= 1
            u = p
            while u != -1:
                size[u] -= size[c]
                sum_f[u] -= sum_f[c]
                sum_g[u] -= sum_g[c]
                sum_fg[u] -= sum_fg[c]
                u = parent[u]
            for u in (c, p):
                if (
                    parent[u] == -1
                    and num_children[u] == 0
                    and isolated_at[u] != boundary
                ):
                    isolated_at[u] = boundary
                    isolated[num_isolated] = u
                    num_isolated += 1
        while k >= 0 and edges_right[removal_order[k]] == right:
            e = removal_order[k]
            k -= 1
            c = edges_child[e]
            p = edges_parent[e]
            for u in (p, c):
                if (
                    parent[u] == -1
                    and num_children[u] == 0
                    and isolated_at[u] != boundary
                ):
                    # The node enters the tree, with the backward value 0
                    tree_slot[u] = num_tree
                    tree_nodes[num_tree] = u
                    num_tree += 1
                    g[u] = -S
                    sum_f[u] = f[u]
                    sum_g[u] = g[u]
                    sum_fg[u] = f[u] * g[u]
                    total_f += sum_f[u]
                    total_g += sum_g[u]
                    total_fg += sum_fg[u]
            parent[c] = p
            num_children[p] += 1
            u = p
            while u != -1:
                size[u] += size[c]
                sum_f[u] += sum_f[c]
                sum_g[u] += sum_g[c]
                sum_fg[u] += sum_fg[c]
                u = parent[u]
        for i in range(num_isolated):
            u = isolated[i]
            if parent[u] == -1 and num_children[u] == 0:
                total_f -= f[u]
                total_g -= g[u]
                total_fg -= f[u] * g[u]
                num_tree -= 1
                last = tree_nodes[num_tree]
                tree_nodes[tree_slot[u]] = last
                tree_slot[last] = tree_slot[u]
                tree_slot[u] = -1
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
                for i in range(num_tree):
                    g[tree_nodes[i]] = 1.0
                P = 1.0
                S = 0.0
                if not is_break[site]:
                    _load_snapshot(
                        num_sites,
                        snap_start[num_sites],
                        snap_end[num_sites],
                        snap_nodes,
                        snap_values,
                        num_tree,
                        tree_nodes,
                        parent,
                        snap_key,
                        snap_value,
                    )
                    for i in range(num_tree):
                        u = tree_nodes[i]
                        f[u] = snap_value[u]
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
                    for i in range(num_tree):
                        u = tree_nodes[i]
                        g[u] = max(a * (P * (g[u] + S)) + shift, TINY)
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
                    num_tree,
                    tree_nodes,
                    parent,
                    snap_key,
                    snap_value,
                )
                _mark_mutations(
                    site,
                    mutation_offsets,
                    mutations_node,
                    mutations_allele,
                    allele_site,
                    allele,
                )
                a = 1 - rho[site]
                for i in range(num_tree):
                    u = tree_nodes[i]
                    node_allele = _node_allele(
                        u, site, ancestral_allele[site], parent, allele_site, allele
                    )
                    emission = match
                    if not missing and node_allele != h[site]:
                        emission = mu[site]
                    backward = max(P * (g[u] + S), TINY)
                    before = snap_value[u]
                    forward = a * (pre_P[site] * (before + pre_S[site])) + pre_b[site]
                    forward = max(forward * emission / nf[site], TINY)
                    Q[site, node_allele] += forward * backward
                    total[site] += forward * backward
                    f[u] = before
                    g[u] = emission * backward
                P = 1.0
                S = 0.0
                total_f, total_g, total_fg = _rebuild_sums(
                    num_tree,
                    tree_nodes,
                    parent,
                    num_children,
                    f,
                    g,
                    sum_f,
                    sum_g,
                    sum_fg,
                    pending,
                    stack,
                )
                next_total = total_g
            else:
                if rebuild:
                    total_f, total_g, total_fg = _rebuild_sums(
                        num_tree,
                        tree_nodes,
                        parent,
                        num_children,
                        f,
                        g,
                        sum_f,
                        sum_g,
                        sum_fg,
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
                    u = mutations_node[m]
                    if parent[u] == -1 and num_children[u] == 0:
                        continue
                    below = scale * (
                        sum_fg[u] + S * sum_f[u] + SF * sum_g[u] + SF * S * size[u]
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
