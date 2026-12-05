"""
The Li and Stephens HMM on a tree sequence.
"""

import numpy as np

import _tsls


def _site_alleles(alleles, num_sites):
    """
    Return the (alleles, num_alleles) tuple giving the specified alleles in
    the form _tsls.TreeSequence takes them: the concatenation of each site's
    list of alleles, and the number of alleles at each site. alleles is
    either one list of alleles for every site, or a list of alleles for each
    site, as a sequence of sequences or a 2D array, in which trailing empty
    strings are padding.
    """
    per_site = isinstance(alleles, np.ndarray) and alleles.ndim == 2
    if not per_site and not isinstance(alleles, np.ndarray):
        alleles = list(alleles)
        per_site = len(alleles) > 0 and not isinstance(alleles[0], str)
    if not per_site:
        alleles = [str(allele) for allele in alleles]
        if len(set(alleles)) != len(alleles):
            raise ValueError("Alleles must be unique")
        num_alleles = np.full(num_sites, len(alleles), dtype=np.uint64)
        return alleles * num_sites, num_alleles

    if isinstance(alleles, np.ndarray):
        table = alleles.astype(object)
    else:
        rows = [list(row) for row in alleles]
        width = max((len(row) for row in rows), default=0)
        table = np.full((len(rows), width), "", dtype=object)
        for j, row in enumerate(rows):
            table[j, : len(row)] = row
    if table.shape[0] != num_sites:
        raise ValueError(
            f"Per-site alleles must have one row for each of the {num_sites} sites"
        )
    present = table != ""
    if np.any(present[:, 1:] & ~present[:, :-1]):
        raise ValueError(
            "Empty strings in per-site alleles must come after all the alleles "
            "of a site (they are padding)"
        )
    num_alleles = np.sum(present, axis=1).astype(np.uint64)
    flat = [str(allele) for allele in table[present]]
    return flat, num_alleles


class TreeSequence(_tsls.TreeSequence):
    """
    A tskit tree sequence in the form used by the HMM, with its alleles
    encoded as integers. It can be shared between HMMs, including HMMs in
    different threads, so that it is only built once.

    By default the alleles are numbered at each site as tskit does: the
    ancestral state is 0 and derived states are numbered from 1 in order of
    their first appearance at the site. Every site has at least two alleles,
    so that 1 can be matched at a site with no mutations (as in tsinfer, for
    an ancestor's focal sites).

    Otherwise, ``alleles`` gives the alleles, and every state is its index
    in the list of alleles of its site. It is either:

    - one list of alleles (strings) for every site; or
    - a list of alleles for each site, as a sequence of sequences or a 2D
      array with one row for each site. Trailing empty strings in a row are
      padding, so a ``(num_sites, max_alleles)`` array padded with ``""``
      (as tsinfer's VCZ allele arrays are) can be used directly.

    The number of alleles at a site is then the length of its list, and a
    haplotype can have any of them at the site, whether or not they are in
    the tree sequence there. Every ancestral and derived state must be in
    its site's list, the alleles of a site must be unique, and a site can
    have at most 127 alleles.

    :param tskit.TreeSequence ts: The tree sequence.
    :param alleles: The alleles, as described above. The default is to
        number the alleles at each site as tskit does.

    The attributes of a TreeSequence are:

    - ``ts``: the :class:`tskit.TreeSequence`.
    - ``alleles``: the ``alleles`` argument.
    - ``num_nodes``: the number of nodes.
    - ``num_sites``: the number of sites.
    - ``num_alleles``: an array of the number of alleles at each site,
      which sets the emission probabilities (see
      :func:`tsls.mismatch_odds`).
    """

    def __init__(self, ts, *, alleles=None):
        tables = ts.dump_tables()
        ll_tables = _tsls.LightweightTableCollection(tables.sequence_length)
        ll_tables.fromdict(tables.asdict())
        flat_alleles = None
        num_alleles = None
        if alleles is not None:
            flat_alleles, num_alleles = _site_alleles(alleles, ts.num_sites)
        self.ts = ts
        self.alleles = alleles
        super().__init__(ll_tables, alleles=flat_alleles, num_alleles=num_alleles)


class CompressedMatrix:
    """
    The values computed by the Viterbi, forward or backward algorithm, as
    :meth:`tsls.Hmm.viterbi_matrix`, :meth:`tsls.Hmm.forward_matrix` and
    :meth:`tsls.Hmm.backward_matrix` return them. At each site it stores a
    list of (node, value) pairs, and the value of a node in the tree is the
    value of its nearest ancestor (including itself) in this list.

    For Viterbi, the values are the normalised likelihoods stored in the
    traceback at each site (before compression), and the normalisation
    factor is the maximum likelihood before normalisation.

    The attributes of a CompressedMatrix are:

    - ``ts``: the :class:`tskit.TreeSequence`.
    - ``normalisation_factor``: an array of the normalisation factor of
      each site.
    - ``offsets``: an array with one more value than there are sites. The
      pairs of site j are ``offsets[j]`` to ``offsets[j + 1]`` of ``nodes``
      and ``values``.
    - ``nodes``, ``values``: arrays of the node and the value of each pair.
    - ``flags``: for Viterbi, an array that is 1 for each pair whose node
      has to recombine at the site. For forward and backward it is None.
    - ``num_sites``: the number of sites.
    """

    def __init__(self, ts, normalisation_factor, offsets, nodes, values, flags=None):
        self.ts = ts
        self.normalisation_factor = normalisation_factor
        self.offsets = offsets
        self.nodes = nodes
        self.values = values
        self.flags = flags

    def dump(self, path):
        """
        Save the matrix to a ``.npz`` file, which
        :func:`tsls.load_compressed_matrix` loads given the same tree
        sequence. The contents of the file are experimental, and files may
        not be readable by later versions of tsls.

        :param path: The path of the file.
        """
        arrays = {
            "normalisation_factor": self.normalisation_factor,
            "offsets": self.offsets,
            "nodes": self.nodes,
            "values": self.values,
            "sites_position": self.ts.sites_position,
            "num_nodes": np.array(self.ts.num_nodes),
        }
        if self.flags is not None:
            arrays["flags"] = self.flags
        np.savez_compressed(path, **arrays)

    @property
    def num_sites(self):
        return len(self.normalisation_factor)

    @property
    def log_likelihood(self):
        """
        The log likelihood of the haplotype. This is only meaningful for
        the matrix of the forward algorithm.
        """
        return float(np.sum(np.log(self.normalisation_factor)))

    def get_site(self, site):
        """
        Return the pairs stored for a site.

        :param int site: The site.
        :return: The ``(nodes, values)`` tuple of arrays.
        """
        start = self.offsets[site]
        stop = self.offsets[site + 1]
        return self.nodes[start:stop], self.values[start:stop]

    def decode(self, nodes=None):
        """
        Return the values of nodes at every site as a dense array. This
        takes memory and time proportional to the number of sites times the
        number of nodes in the tree sequence.

        :param nodes: The nodes. The default is every node.
        :return: An array with a row for each site and a column for each
            of the nodes. Nodes that are not in the tree at a site have the
            value 0.
        """
        N = self.ts.num_nodes
        if nodes is None:
            nodes = np.arange(N)
        nodes = np.asarray(nodes, dtype=np.int32)
        D = np.zeros((self.num_sites, len(nodes)))
        for tree in self.ts.trees():
            # The parent array has an extra entry for the virtual root, which
            # is the parent of the roots (index -1) and never has a value.
            parent = tree.parent_array
            in_tree = (parent[:N] != -1) | (tree.num_children_array[:N] > 0)
            for site in tree.sites():
                site_nodes, site_values = self.get_site(site.id)
                value = np.full(N + 1, np.nan)
                value[site_nodes] = site_values
                # Each node takes the value of its nearest ancestor with a
                # value: at each step, copy values from the ancestor and move
                # up a level, so this takes as many steps as the tree is deep.
                ancestor = parent.copy()
                unset = np.where(in_tree & np.isnan(value[:N]))[0]
                while len(unset) > 0:
                    if np.any(ancestor[unset] == -1):
                        raise ValueError("Node in tree with no stored ancestor")
                    value[unset] = value[ancestor[unset]]
                    ancestor[unset] = parent[ancestor[unset]]
                    unset = unset[np.isnan(value[unset])]
                D[site.id] = np.where(in_tree[nodes], value[nodes], 0)
        return D


def load_compressed_matrix(path, ts):
    """
    Load a matrix that :meth:`tsls.CompressedMatrix.dump` saved.

    :param path: The path of the file.
    :param tskit.TreeSequence ts: The tree sequence the matrix was computed
        on.
    :return: The :class:`tsls.CompressedMatrix`.
    :raises ValueError: If the file is for a different tree sequence.
    """
    with np.load(path) as data:
        if int(data["num_nodes"]) != ts.num_nodes or not np.array_equal(
            data["sites_position"], ts.sites_position
        ):
            raise ValueError("Compressed matrix does not match the tree sequence")
        return CompressedMatrix(
            ts,
            data["normalisation_factor"],
            data["offsets"],
            data["nodes"],
            data["values"],
            data["flags"] if "flags" in data else None,
        )


class Hmm(_tsls.Hmm):
    """
    The Li and Stephens HMM for matching haplotypes against a tree sequence,
    with the Viterbi, forward and backward algorithms.

    The states of the HMM at a site are the nodes in the tree there: the
    nodes with a parent or at least one child. Isolated nodes cannot be
    copied. At each site the path recombines with the site's recombination
    probability, and then copies a node chosen uniformly from all the nodes
    of the tree sequence. See :ref:`sec_likelihood_model` for the model, and
    :func:`tsls.switch_odds` and :func:`tsls.mismatch_odds` for the odds
    that Viterbi depends on. To specify a recombination by its cost in
    mismatches, as sc2ts does, use :func:`tsls.recombination_probability`.

    A haplotype is an array with one ``int8`` value for each site: the index
    of an allele at the site, as described in :class:`tsls.TreeSequence`, or
    :data:`tsls.MISSING_DATA`.

    An Hmm holds the working memory of its last run, so it must not be used
    by two threads at the same time. Make one for each thread, from a shared
    :class:`tsls.TreeSequence`.

    :param ts: The tree sequence to match against: a
        :class:`tskit.TreeSequence`, or a :class:`tsls.TreeSequence` to
        share one between HMMs.
    :param recombination: The recombination probability at each site: an
        array with one value for each site, or one value for all of them.
    :param mismatch: The mismatch probability at each site: an array with
        one value for each site, or one value for all of them.
    :param alleles: The alleles, as in :class:`tsls.TreeSequence`. This can
        only be given with a :class:`tskit.TreeSequence`.
    :param float likelihood_threshold: After normalisation at each site,
        values below this are set to it. It is there to avoid underflow,
        and should be well below the switch odds. The default is the
        smallest positive normal float.
    :param float prune_threshold: In Viterbi, nodes whose values (normalised
        by the maximum at each site) are below this are dropped, and can
        only be reached again by recombination. Any path whose odds
        relative to the best are at least the threshold is kept:
        :func:`tsls.path_threshold` gives the threshold that finds the
        optimal path if it has at most a given number of mismatches. The
        default is 0, which drops nothing.
    :param float relative_prune_threshold: *Experimental.* Set the values of
        nodes less than this fraction of the maximum to
        ``likelihood_threshold``, in Viterbi, forward and backward. This is
        approximate in forward and backward (a fraction of at most the
        switch odds was accurate on the sc2ts and tsinfer benchmarks). In
        Viterbi it is the same as ``prune_threshold``.
    :param bool sparse: *For tuning and tests; may change.* If False,
        Viterbi processes every site in full. See the notes below.
    :param int index_min_sites: *For tuning and tests; may change.* Viterbi
        processes sites sparsely in trees with at least this many sites
        left. The default is 16.
    :param bool count_distinct: *For tuning and tests; may change.* Record
        the mean number of distinct values per site in Viterbi, in
        ``mean_num_distinct_values``.
    :param bool extended_checks: *For tests.* Check the internal state as
        the algorithms run, which is slow.

    The attributes of an Hmm are:

    - ``ts``: the :class:`tskit.TreeSequence`.
    - ``tree_sequence``: the :class:`tsls.TreeSequence`.
    - ``total_memory``: the memory used by this Hmm, in bytes.
    - ``mean_traceback_size``: the number of nodes with a value of their
      own at a site in the last Viterbi run, averaged over all the sites of
      the tree sequence.

    By default, Viterbi processes a site sparsely when the best node matches
    there, touching only the nodes that mismatch (see "Deferred Viterbi
    costs" in :ref:`sec_likelihood_model`). This finds a path with the same
    likelihood as processing every site in full (``sparse=False``), but may
    choose a different path among equally likely ones.

    The following attributes describe the last run. They are diagnostics
    for tuning the engine, and may change: ``mean_num_values`` and
    ``max_num_values`` (the mean and maximum number of nodes with their own
    value after each site), ``mean_num_updated`` (the mean number of node
    values computed per site), ``mean_delta_size`` (the mean number of
    traceback entries per site), ``num_sparse_sites`` (the number of sites
    processed sparsely) and ``mean_num_distinct_values`` (see
    ``count_distinct``).
    """

    def __init__(
        self,
        ts,
        recombination,
        mismatch,
        *,
        alleles=None,
        likelihood_threshold=None,
        prune_threshold=None,
        relative_prune_threshold=None,
        sparse=True,
        index_min_sites=None,
        count_distinct=False,
        extended_checks=False,
    ):
        if not isinstance(ts, TreeSequence):
            ts = TreeSequence(ts, alleles=alleles)
        elif alleles is not None:
            raise ValueError("Specify alleles when making the tsls.TreeSequence")
        if np.ndim(recombination) == 0:
            recombination = np.full(ts.num_sites, recombination, dtype=np.float64)
        if np.ndim(mismatch) == 0:
            mismatch = np.full(ts.num_sites, mismatch, dtype=np.float64)
        kwargs = {
            "extended_checks": extended_checks,
            "count_distinct": count_distinct,
            "sparse": sparse,
        }
        if relative_prune_threshold is not None:
            kwargs["relative_prune_threshold"] = relative_prune_threshold
        if likelihood_threshold is not None:
            kwargs["likelihood_threshold"] = likelihood_threshold
        if prune_threshold is not None:
            kwargs["prune_threshold"] = prune_threshold
        if index_min_sites is not None:
            kwargs["index_min_sites"] = index_min_sites
        self.tree_sequence = ts
        self.ts = ts.ts
        super().__init__(ts, recombination=recombination, mismatch=mismatch, **kwargs)

    def find_path(self, h, start=0, end=None):
        """
        Run the Viterbi algorithm on a haplotype over the sites
        ``[start, end)``, and return the copying path and the haplotype it
        gives.

        The path covers ``[x, y)``, where x is the position of site
        ``start`` (0 if ``start`` is 0) and y is the position of site
        ``end`` (the sequence length if ``end`` is the number of sites).
        Each breakpoint is the position of the first site copied from the
        next segment. Among equally likely paths, which one is returned is
        not specified, and can change between versions of tsls.

        :param h: The haplotype.
        :param int start: The first site to match.
        :param int end: One past the last site to match. The default is the
            number of sites.
        :return: The ``((left, right, parent), matched)`` tuple. ``left``,
            ``right`` and ``parent`` are arrays with one value for each
            segment of the path, **from right to left** along the sequence:
            ``parent`` is copied over ``[left, right)``. ``matched`` is the
            haplotype of the path, with :data:`tsls.MISSING_DATA` at the
            sites outside ``[start, end)``.
        :raises tsls.MatchImpossible: If no path has a likelihood above zero.
        """
        if end is None:
            end = self.ts.num_sites
        path_len, left, right, parent, matched = super().find_path(h, start, end)
        return (left[:path_len], right[:path_len], parent[:path_len]), matched

    def viterbi_matrix(self, h, start=0, end=None):
        """
        Run the Viterbi algorithm as :meth:`find_path` does, and also
        return the values stored in the traceback.

        :param h: The haplotype.
        :param int start: The first site to match.
        :param int end: One past the last site to match. The default is the
            number of sites.
        :return: The ``((left, right, parent), matched, matrix)`` tuple: the
            path and the matched haplotype, as :meth:`find_path` returns
            them, and the :class:`tsls.CompressedMatrix` of the values
            stored in the traceback.
        :raises tsls.MatchImpossible: If no path has a likelihood above zero.
        """
        if end is None:
            end = self.ts.num_sites
        path_len, left, right, parent, matched, arrays = super().viterbi_matrix(
            h, start, end
        )
        path = (left[:path_len], right[:path_len], parent[:path_len])
        return path, matched, CompressedMatrix(self.ts, *arrays)

    def forward_matrix(self, h):
        """
        Run the forward algorithm on a haplotype.

        :param h: The haplotype.
        :return: The :class:`tsls.CompressedMatrix` of forward
            probabilities, normalised at each site. Its
            ``log_likelihood`` is the log likelihood of the haplotype.
        :raises tsls.MatchImpossible: If the haplotype has a likelihood of zero.
        """
        return CompressedMatrix(self.ts, *super().forward_matrix(h))

    def backward_matrix(self, h, normalisation_factor):
        """
        Run the backward algorithm on a haplotype, scaled by the
        normalisation factors of its forward matrix. The product of the
        forward and backward values at a site is then proportional to the
        posterior probability of copying each node there.

        :param h: The haplotype.
        :param normalisation_factor: The ``normalisation_factor`` array of
            the :class:`tsls.CompressedMatrix` that :meth:`forward_matrix`
            returned for the haplotype.
        :return: The :class:`tsls.CompressedMatrix` of backward
            probabilities.
        """
        return CompressedMatrix(
            self.ts, *super().backward_matrix(h, normalisation_factor)
        )
