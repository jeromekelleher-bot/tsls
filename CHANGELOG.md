# Changelog

## [0.1.0a1] - 2026-XX-XX

Initial alpha release. tsls replaces the Li and Stephens HMM engines in tsinfer
and tskit.

- Viterbi (`Hmm.viterbi`, `Hmm.viterbi_matrix`), forward and backward
  (`Hmm.forward_matrix`, `Hmm.backward_matrix`) algorithms on a tskit tree
  sequence, in which every node in the tree is a state.
- A `tsls.Hmm` holds what is shared between runs on a tree sequence. The
  parameters of the model are arguments of each run: the recombination and
  mismatch probabilities, as one value for every site or an array with a
  value for each site, and the `likelihood_threshold`, `prune_threshold`
  and `relative_prune_threshold`. One `Hmm` can be used for any number of
  haplotypes and parameters.
- `Hmm.viterbi(h, recombination, mismatch, start=0, end=None)` returns a
  `tsls.ViterbiMatch`, as `Hmm.viterbi_matrix` does: the path (`left`,
  `right`, `parent`, in right-to-left order), the haplotype it gives
  (`matched_haplotype`), the statistics of the run, and from
  `viterbi_matrix` the `matrix` of values.
- `tsls.MatchingManager(index, num_threads=..., memory_limit=...)` runs
  matches against a `tsls.Index` in worker threads:
  `manager.run(function, work)` calls `function(hmm, item)` for each item
  of work with an `Hmm` that no other match is using, and returns the
  results as the matches finish. The `Hmm`s are kept between matches, and
  `memory_limit` limits the traceback memory (`Hmm.total_memory`) that they
  hold: over the limit, idle `Hmm`s free theirs and new matches wait. The
  manager is a context manager, which stops the threads and frees the
  `Hmm`s when it is closed.
- One likelihood model, with functions for its odds and exact Viterbi
  prune thresholds (`switch_odds`, `recombination_probability`,
  `mismatch_odds`, `path_threshold` etc.; see the likelihood model page of the documentation).
- Everything is in the `tsls` namespace.
- `tsls.Index` takes one list of alleles for every site, or a list
  for each site (including a 2D array padded with empty strings), and gives
  the number of alleles at each site (`num_alleles`).
- `tsls.mismatch_probability`, the inverse of `mismatch_odds`.
- Bad inputs raise `ValueError`, and `tsls.MatchImpossible` is raised
  when no path is possible.
- Missing data in a haplotype is `tsls.MISSING_DATA` (-1). The matched
  haplotype from `viterbi` and `viterbi_matrix` is missing outside the
  sites matched.
- `relative_prune_threshold` is experimental. The `sparse`,
  `index_min_sites`, `count_distinct` and `extended_checks` arguments of
  `tsls.Hmm`, its statistics other than `total_memory` and
  `mean_traceback_size`, and the file format of `CompressedMatrix.dump`
  may change.
