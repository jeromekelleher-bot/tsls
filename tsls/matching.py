"""
The Li and Stephens HMM on a tree sequence.
"""

import logging
import queue
import threading

import numpy as np

import _tsls

logger = logging.getLogger(__name__)


def _site_alleles(alleles, num_sites):
    """
    Return the (alleles, num_alleles) tuple giving the specified alleles in
    the form _tsls.Index takes them: the concatenation of each site's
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


class Index(_tsls.Index):
    """
    The read-only data that the HMM needs from a tskit tree sequence: a copy
    of the tree sequence in the form the HMM reads, with its alleles encoded
    as integers. An Index does not change after it is built, so it can be
    shared between HMMs, including HMMs in different threads, and is then
    only built once.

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

    The attributes of an Index are:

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


def _index(ts, alleles):
    """
    Return the tsls.Index for the ts and alleles arguments of an Hmm
    or a MatchingManager.
    """
    if not isinstance(ts, Index):
        return Index(ts, alleles=alleles)
    if alleles is not None:
        raise ValueError("Specify alleles when making the tsls.Index")
    return ts


class CompressedMatrix:
    """
    The values computed by the Viterbi, forward or backward algorithm:
    :meth:`tsls.Hmm.forward_matrix` and :meth:`tsls.Hmm.backward_matrix`
    return one, and :meth:`tsls.Hmm.viterbi_matrix` returns one as the
    ``matrix`` of its :class:`tsls.ViterbiMatch`. At each site it stores a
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


# The statistics of a Viterbi run that a ViterbiMatch copies from its Hmm.
_VITERBI_STATISTICS = [
    "mean_traceback_size",
    "mean_num_values",
    "max_num_values",
    "mean_num_updated",
    "mean_delta_size",
    "num_sparse_sites",
    "mean_num_distinct_values",
]


class ViterbiMatch:
    """
    The result of the Viterbi algorithm on a haplotype, as
    :meth:`tsls.Hmm.viterbi` and :meth:`tsls.Hmm.viterbi_matrix` return it:
    the copying path, the haplotype it gives, and statistics of the run.

    The path covers ``[x, y)``, where x is the position of site ``start``
    (0 if ``start`` is 0) and y is the position of site ``end`` (the
    sequence length if ``end`` is the number of sites). Each breakpoint is
    the position of the first site copied from the next segment.

    The attributes of a ViterbiMatch are:

    - ``left``, ``right``, ``parent``: arrays with one value for each
      segment of the path, **from right to left** along the sequence:
      ``parent`` is copied over ``[left, right)``.
    - ``matched_haplotype``: the haplotype of the path, with
      :data:`tsls.MISSING_DATA` at the sites outside ``[start, end)``.
    - ``start``, ``end``: the sites matched, ``[start, end)``.
    - ``matrix``: from :meth:`tsls.Hmm.viterbi_matrix`, the
      :class:`tsls.CompressedMatrix` of the values stored in the traceback.
      Otherwise None.
    - ``mean_traceback_size``: the number of nodes with a value of their
      own at a site, averaged over all the sites of the tree sequence.

    The following attributes are diagnostics for tuning the engine, and may
    change: ``mean_num_values`` and ``max_num_values`` (the mean and
    maximum number of nodes with their own value after each site),
    ``mean_num_updated`` (the mean number of node values computed per
    site), ``mean_delta_size`` (the mean number of traceback entries per
    site), ``num_sparse_sites`` (the number of sites processed sparsely)
    and ``mean_num_distinct_values`` (see ``count_distinct`` in
    :class:`tsls.Hmm`).
    """

    def __init__(
        self,
        left,
        right,
        parent,
        matched_haplotype,
        start,
        end,
        *,
        matrix=None,
        mean_traceback_size=None,
        mean_num_values=None,
        max_num_values=None,
        mean_num_updated=None,
        mean_delta_size=None,
        num_sparse_sites=None,
        mean_num_distinct_values=None,
    ):
        self.left = left
        self.right = right
        self.parent = parent
        self.matched_haplotype = matched_haplotype
        self.start = start
        self.end = end
        self.matrix = matrix
        self.mean_traceback_size = mean_traceback_size
        self.mean_num_values = mean_num_values
        self.max_num_values = max_num_values
        self.mean_num_updated = mean_num_updated
        self.mean_delta_size = mean_delta_size
        self.num_sparse_sites = num_sparse_sites
        self.mean_num_distinct_values = mean_num_distinct_values


def _site_rate(rate, num_sites):
    """
    Return the specified rate as an array with a value for each site, if it
    is one value for all of them.
    """
    if np.ndim(rate) == 0:
        rate = np.full(num_sites, rate, dtype=np.float64)
    return rate


def _thresholds(**kwargs):
    """
    Return the thresholds that were specified, leaving out the others so
    that they take their default values.
    """
    return {key: value for key, value in kwargs.items() if value is not None}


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

    An Hmm holds what is shared between the runs of the algorithms on a
    tree sequence. The parameters of the model are arguments of each run,
    so one Hmm can be used for any number of haplotypes with any
    parameters:

    - ``h``: the haplotype, an array with one ``int8`` value for each site:
      the index of an allele at the site, as described in
      :class:`tsls.Index`, or :data:`tsls.MISSING_DATA`.
    - ``recombination``: the recombination probability at each site: an
      array with one value for each site, or one value for all of them.
    - ``mismatch``: the mismatch probability at each site: an array with
      one value for each site, or one value for all of them.
    - ``likelihood_threshold``: after normalisation at each site, values
      below this are set to it. It is there to avoid underflow, and should
      be well below the switch odds. The default is the smallest positive
      normal float.
    - ``prune_threshold``: in Viterbi, nodes whose values (normalised by
      the maximum at each site) are below this are dropped, and can only be
      reached again by recombination. Any path whose odds relative to the
      best are at least the threshold is kept: :func:`tsls.path_threshold`
      gives the threshold that finds the optimal path if it has at most a
      given number of mismatches. The default is 0, which drops nothing.
    - ``relative_prune_threshold``: *Experimental.* Set the values of nodes
      less than this fraction of the maximum to ``likelihood_threshold``,
      in Viterbi, forward and backward. This is approximate in forward and
      backward (a fraction of at most the switch odds was accurate on the
      sc2ts and tsinfer benchmarks). In Viterbi it is the same as
      ``prune_threshold``. The default is 0, which turns it off.

    A threshold that is not specified takes its default, whatever it was in
    the runs before.

    An Hmm holds the working memory of its last run, so it must not be used
    by two threads at the same time. A :class:`tsls.MatchingManager` runs
    matches in threads, with an Hmm for each. Otherwise, make one for each
    thread from a shared :class:`tsls.Index`.

    :param ts: The tree sequence to match against: a
        :class:`tskit.TreeSequence`, or a :class:`tsls.Index` to share one
        between HMMs.
    :param alleles: The alleles, as in :class:`tsls.Index`. This can only
        be given with a :class:`tskit.TreeSequence`.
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
    - ``index``: the :class:`tsls.Index`.
    - ``total_memory``: the memory held for the Viterbi traceback, in bytes.
      This grows to what the largest run needed, and is kept for the runs
      after it. The rest of the working memory is not counted: it is in
      proportion to the number of nodes, and does not change.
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
    ``count_distinct``). A :class:`tsls.ViterbiMatch` has the statistics of
    its own Viterbi run.
    """

    def __init__(
        self,
        ts,
        *,
        alleles=None,
        sparse=True,
        index_min_sites=None,
        count_distinct=False,
        extended_checks=False,
    ):
        index = _index(ts, alleles)
        kwargs = {
            "extended_checks": extended_checks,
            "count_distinct": count_distinct,
            "sparse": sparse,
        }
        if index_min_sites is not None:
            kwargs["index_min_sites"] = index_min_sites
        self.index = index
        self.ts = index.ts
        super().__init__(index, **kwargs)

    def _viterbi_match(self, result, start, end):
        """
        Return the ViterbiMatch for the result of the Viterbi run that has
        just finished on the sites [start, end).
        """
        path_len, left, right, parent, matched = result[:5]
        matrix = None
        if len(result) > 5:
            matrix = CompressedMatrix(self.ts, *result[5])
        statistics = {name: getattr(self, name) for name in _VITERBI_STATISTICS}
        return ViterbiMatch(
            left[:path_len],
            right[:path_len],
            parent[:path_len],
            matched,
            start,
            end,
            matrix=matrix,
            **statistics,
        )

    def viterbi(
        self,
        h,
        recombination,
        mismatch,
        start=0,
        end=None,
        *,
        likelihood_threshold=None,
        prune_threshold=None,
        relative_prune_threshold=None,
    ):
        """
        Run the Viterbi algorithm on a haplotype over the sites
        ``[start, end)``, and return the copying path and the haplotype it
        gives. Among equally likely paths, which one is returned is not
        specified, and can change between versions of tsls.

        :param h: The haplotype.
        :param recombination: The recombination probability at each site.
        :param mismatch: The mismatch probability at each site.
        :param int start: The first site to match.
        :param int end: One past the last site to match. The default is the
            number of sites.
        :param float likelihood_threshold: See :class:`tsls.Hmm`.
        :param float prune_threshold: See :class:`tsls.Hmm`.
        :param float relative_prune_threshold: See :class:`tsls.Hmm`.
        :return: The :class:`tsls.ViterbiMatch`.
        :raises tsls.MatchImpossible: If no path has a likelihood above zero.
        """
        if end is None:
            end = self.ts.num_sites
        result = super().viterbi(
            h,
            _site_rate(recombination, self.ts.num_sites),
            _site_rate(mismatch, self.ts.num_sites),
            start,
            end,
            **_thresholds(
                likelihood_threshold=likelihood_threshold,
                prune_threshold=prune_threshold,
                relative_prune_threshold=relative_prune_threshold,
            ),
        )
        return self._viterbi_match(result, start, end)

    def viterbi_matrix(
        self,
        h,
        recombination,
        mismatch,
        start=0,
        end=None,
        *,
        likelihood_threshold=None,
        prune_threshold=None,
        relative_prune_threshold=None,
    ):
        """
        Run the Viterbi algorithm as :meth:`viterbi` does, and also return
        the values stored in the traceback. This processes every site in
        full.

        :param h: The haplotype.
        :param recombination: The recombination probability at each site.
        :param mismatch: The mismatch probability at each site.
        :param int start: The first site to match.
        :param int end: One past the last site to match. The default is the
            number of sites.
        :param float likelihood_threshold: See :class:`tsls.Hmm`.
        :param float prune_threshold: See :class:`tsls.Hmm`.
        :param float relative_prune_threshold: See :class:`tsls.Hmm`.
        :return: The :class:`tsls.ViterbiMatch`, whose ``matrix`` is the
            :class:`tsls.CompressedMatrix` of the values stored in the
            traceback.
        :raises tsls.MatchImpossible: If no path has a likelihood above zero.
        """
        if end is None:
            end = self.ts.num_sites
        result = super().viterbi_matrix(
            h,
            _site_rate(recombination, self.ts.num_sites),
            _site_rate(mismatch, self.ts.num_sites),
            start,
            end,
            **_thresholds(
                likelihood_threshold=likelihood_threshold,
                prune_threshold=prune_threshold,
                relative_prune_threshold=relative_prune_threshold,
            ),
        )
        return self._viterbi_match(result, start, end)

    def forward_matrix(
        self,
        h,
        recombination,
        mismatch,
        *,
        likelihood_threshold=None,
        relative_prune_threshold=None,
    ):
        """
        Run the forward algorithm on a haplotype.

        :param h: The haplotype.
        :param recombination: The recombination probability at each site.
        :param mismatch: The mismatch probability at each site.
        :param float likelihood_threshold: See :class:`tsls.Hmm`.
        :param float relative_prune_threshold: See :class:`tsls.Hmm`.
        :return: The :class:`tsls.CompressedMatrix` of forward
            probabilities, normalised at each site. Its
            ``log_likelihood`` is the log likelihood of the haplotype.
        :raises tsls.MatchImpossible: If the haplotype has a likelihood of zero.
        """
        arrays = super().forward_matrix(
            h,
            _site_rate(recombination, self.ts.num_sites),
            _site_rate(mismatch, self.ts.num_sites),
            **_thresholds(
                likelihood_threshold=likelihood_threshold,
                relative_prune_threshold=relative_prune_threshold,
            ),
        )
        return CompressedMatrix(self.ts, *arrays)

    def backward_matrix(
        self,
        h,
        recombination,
        mismatch,
        normalisation_factor,
        *,
        likelihood_threshold=None,
        relative_prune_threshold=None,
    ):
        """
        Run the backward algorithm on a haplotype, scaled by the
        normalisation factors of its forward matrix. The product of the
        forward and backward values at a site is then the posterior
        probability of copying each node there.

        :param h: The haplotype.
        :param recombination: The recombination probability at each site.
        :param mismatch: The mismatch probability at each site.
        :param normalisation_factor: The ``normalisation_factor`` array of
            the :class:`tsls.CompressedMatrix` that :meth:`forward_matrix`
            returned for the haplotype, with the same parameters.
        :param float likelihood_threshold: See :class:`tsls.Hmm`.
        :param float relative_prune_threshold: See :class:`tsls.Hmm`.
        :return: The :class:`tsls.CompressedMatrix` of backward
            probabilities.
        """
        arrays = super().backward_matrix(
            h,
            _site_rate(recombination, self.ts.num_sites),
            _site_rate(mismatch, self.ts.num_sites),
            normalisation_factor,
            **_thresholds(
                likelihood_threshold=likelihood_threshold,
                relative_prune_threshold=relative_prune_threshold,
            ),
        )
        return CompressedMatrix(self.ts, *arrays)


# The kinds of message that the worker threads of a MatchingManager send.
_RESULT = 0
_ERROR = 1
_DONE = 2


class MatchingManager:
    """
    Runs matches against a tree sequence in worker threads. Each worker has
    its own :class:`tsls.Hmm`, which it keeps between matches so that the
    working memory is allocated once, and the traceback memory that the
    Hmms hold can be limited.

    .. code-block:: python

        manager = tsls.MatchingManager(ts, num_threads=8)

        def run_match(hmm, h):
            return hmm.viterbi(h, recombination, mismatch)

        for match in manager.run(run_match, haplotypes):
            ...

    With a ``memory_limit``, a match is not started while the Hmms hold
    more than the limit in total and another match is running, and the Hmms
    that are not running then free their traceback memory. Below the limit,
    nothing is freed. The limit holds back new matches, and not the ones
    that are running, so the total can go over it while they finish. A match
    always starts when no other is running, so one match can take more than
    the limit, and a limit that is too small runs the matches one at a
    time. The limit applies to the ``total_memory``
    of each :class:`tsls.Hmm`, which is not available on Windows: there,
    any limit runs the matches one at a time.

    :param ts: The tree sequence to match against: a
        :class:`tskit.TreeSequence` or a :class:`tsls.Index`.
    :param alleles: The alleles, as in :class:`tsls.Index`. This can only
        be given with a :class:`tskit.TreeSequence`.
    :param int num_threads: The number of worker threads. The default is 0,
        which runs the matches in the calling thread.
    :param int memory_limit: The limit on the traceback memory of the Hmms,
        in bytes. The default is no limit.

    The attributes of a MatchingManager are:

    - ``ts``: the :class:`tskit.TreeSequence`.
    - ``index``: the :class:`tsls.Index`.
    - ``num_threads``: the number of worker threads.
    - ``memory_limit``: the memory limit, or None.
    - ``total_memory``: the sum of the ``total_memory`` of its Hmms.
    """

    def __init__(self, ts, *, alleles=None, num_threads=0, memory_limit=None):
        if num_threads < 0:
            raise ValueError("num_threads must be at least 0")
        if memory_limit is not None and memory_limit < 0:
            raise ValueError("memory_limit must be at least 0")
        self.index = _index(ts, alleles)
        self.ts = self.index.ts
        self.num_threads = num_threads
        self.memory_limit = memory_limit
        # The Hmm of each worker, made when the worker first runs a match.
        self._hmms = [None for _ in range(max(num_threads, 1))]
        # Guards the fields below, and the memory of the Hmms that are not
        # running. Workers waiting for memory are notified when a match ends.
        self._condition = threading.Condition()
        self._num_running = 0
        self._stop = False
        self._active = False

    @property
    def total_memory(self):
        return sum(hmm.total_memory for hmm in self._hmms if hmm is not None)

    def _over_limit(self):
        return self.total_memory > self.memory_limit

    def _start_match(self, worker):
        """
        Return the Hmm for the specified worker to run a match with, when
        the memory limit allows the match to start. Return None if the run
        is stopped while waiting.
        """
        hmm = self._hmms[worker]
        if hmm is None:
            hmm = Hmm(self.index)
            self._hmms[worker] = hmm
        if self.memory_limit is not None:
            with self._condition:
                if self._over_limit():
                    logger.debug("Worker %d over memory limit: releasing", worker)
                    hmm._release_memory()
                    while self._over_limit() and self._num_running > 0:
                        if self._stop:
                            return None
                        logger.debug("Worker %d over memory limit: waiting", worker)
                        self._condition.wait()
                self._num_running += 1
        return hmm

    def _finish_match(self, worker):
        if self.memory_limit is not None:
            with self._condition:
                self._num_running -= 1
                if self._over_limit():
                    logger.debug("Worker %d over memory limit: releasing", worker)
                    self._hmms[worker]._release_memory()
                self._condition.notify_all()

    def _stop_workers(self):
        with self._condition:
            self._stop = True
            self._condition.notify_all()

    def _worker(self, worker, function, work, work_lock, messages):
        """
        Run matches for items of work until there are none left or the run
        is stopped, sending the results.
        """
        try:
            while True:
                with work_lock:
                    if self._stop:
                        break
                    try:
                        item = next(work)
                    except StopIteration:
                        break
                hmm = self._start_match(worker)
                if hmm is None:
                    break
                try:
                    result = function(hmm, item)
                finally:
                    self._finish_match(worker)
                messages.put((_RESULT, result))
        except BaseException as error:
            self._stop_workers()
            messages.put((_ERROR, error))
        finally:
            messages.put((_DONE, None))

    def _run_threads(self, function, work):
        work = iter(work)
        work_lock = threading.Lock()
        messages = queue.SimpleQueue()
        threads = [
            threading.Thread(
                target=self._worker,
                args=(j, function, work, work_lock, messages),
                name=f"tsls-match-{j}",
                daemon=True,
            )
            for j in range(self.num_threads)
        ]
        started = []
        error = None
        try:
            for thread in threads:
                thread.start()
                started.append(thread)
            num_done = 0
            while num_done < len(threads) and error is None:
                kind, value = messages.get()
                if kind == _DONE:
                    num_done += 1
                elif kind == _ERROR:
                    error = value
                else:
                    yield value
        finally:
            self._stop_workers()
            for thread in started:
                thread.join()
        if error is not None:
            raise error

    def _run_calling_thread(self, function, work):
        for item in work:
            hmm = self._start_match(0)
            try:
                result = function(hmm, item)
            finally:
                self._finish_match(0)
            yield result

    def run(self, function, work):
        """
        Run ``function(hmm, item)`` for each item of work, and return an
        iterator over the values that it returns, **in the order that the
        matches finish**. The function is called in a worker thread with
        the worker's :class:`tsls.Hmm`, which it can run any number of
        times, and must not use after it returns. To tell the results
        apart, return the item or its key with the result.

        The work is any iterable. An item is taken from it when a worker is
        free, so a generator is consumed as the matches are run. Results
        wait until they are consumed, however many there are.

        If the function or the work raises an exception, the other workers
        stop after their current match, and the exception is raised here:
        results that were not yet returned are lost. Closing the iterator
        early stops the workers in the same way. The manager can be used
        again afterwards. It runs one set of work at a time.

        :param function: The function to call for each item, with the
            worker's Hmm and the item.
        :param work: An iterable of the items.
        :return: An iterator over the values returned by the function.
        :raises RuntimeError: If a run is already in progress.
        """
        with self._condition:
            if self._active:
                raise RuntimeError("A run is already in progress")
            self._active = True
            self._stop = False
        try:
            if self.num_threads == 0:
                yield from self._run_calling_thread(function, work)
            else:
                yield from self._run_threads(function, work)
        finally:
            with self._condition:
                self._active = False
