# Changelog

## [0.1.0a1] - 2026-XX-XX

Initial alpha release. tsls replaces the Li and Stephens HMM engines in tsinfer
and tskit.

- Viterbi (`Hmm.find_path`, `Hmm.viterbi_matrix`), forward and backward
  (`Hmm.forward_matrix`, `Hmm.backward_matrix`) algorithms on a tskit tree
  sequence, in which every node in the tree is a state.
- `Hmm.find_path(h, start=0, end=None)` returns the
  `((left, right, parent), matched)` tuple, the path and the haplotype it
  gives, as `Hmm.viterbi_matrix` does. The path is in right-to-left order.
- `tsls.Hmm` takes the recombination and mismatch probabilities as one
  value for every site, or an array with a value for each site.
- One likelihood model, with functions for its odds and exact Viterbi
  prune thresholds (`switch_odds`, `recombination_probability`,
  `mismatch_odds`, `path_threshold` etc.; see the likelihood model page of the documentation).
- Everything is in the `tsls` namespace.
- `tsls.TreeSequence` takes one list of alleles for every site, or a list
  for each site (including a 2D array padded with empty strings), and gives
  the number of alleles at each site (`num_alleles`).
- `tsls.mismatch_probability`, the inverse of `mismatch_odds`.
- Bad inputs raise `ValueError`, and `tsls.MatchImpossible` is raised
  when no path is possible.
- Missing data in a haplotype is `tsls.MISSING_DATA` (-1). The matched
  haplotype from `find_path` and `viterbi_matrix` is missing outside the
  sites matched.
- `relative_prune_threshold` is experimental. The `sparse`,
  `index_min_sites`, `count_distinct` and `extended_checks` arguments of
  `tsls.Hmm`, its statistics other than `total_memory` and
  `mean_traceback_size`, and the file format of `CompressedMatrix.dump`
  may change.
