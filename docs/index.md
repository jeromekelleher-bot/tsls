(sec_welcome)=

# Welcome to tsls

`tsls` runs the [Li and Stephens](https://doi.org/10.1093/genetics/165.4.2213)
hidden Markov model on a [tskit](https://tskit.dev/tskit) tree sequence. It
finds the most likely way to copy a haplotype from the nodes of a tree
sequence (the Viterbi algorithm), and computes the probability of copying
each node at each site (the forward and backward algorithms).

It is the HMM engine of [tsinfer](https://tskit.dev/software/tsinfer.html) and
[sc2ts](https://tskit.dev/software/sc2ts.html), and replaces the separate
implementations that were in tsinfer and tskit.

- The states of the HMM at a site are the nodes in the tree there, internal
  nodes as well as samples.
- It works on any tree sequence: multiple roots, multiple mutations at a
  site, any number of alleles, and any coordinates.
- There is one likelihood model, with exact thresholds for pruning the
  Viterbi algorithm that are derived from it. See {ref}`sec_likelihood_model`.

```{warning}
tsls is in alpha. The API described here may change between releases, and
the parts marked as experimental or for tuning are the most likely to.
```

To get started, see {ref}`sec_installation` and {ref}`sec_quickstart`.

```{tableofcontents}
```
