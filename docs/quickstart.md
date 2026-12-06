---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.12
    jupytext_version: 1.9.1
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(sec_quickstart)=

# Quickstart

This page matches a haplotype against a tree sequence: first with the
Viterbi algorithm, which finds the most likely copying path, and then with
the forward and backward algorithms, which give the probability of copying
each node at each site.

## A tree sequence and a haplotype

We simulate a tree sequence of 100 sample haplotypes with
[msprime](https://tskit.dev/msprime), to match against.

```{code-cell}
import msprime
import numpy as np
import tsls

ts = msprime.sim_ancestry(
    50,
    sequence_length=200_000,
    recombination_rate=1e-8,
    population_size=10_000,
    random_seed=42,
)
ts = msprime.sim_mutations(ts, rate=1e-8, random_seed=42)
print(ts.num_nodes, "nodes,", ts.num_sites, "sites,", ts.num_trees, "trees")
```

A haplotype is an array with one `int8` value for each site of the tree
sequence: the index of the haplotype's allele in a list of alleles, or
{data}`tsls.MISSING_DATA`. Here we give one list of alleles for every site.
Our haplotype is a mosaic of two of the samples, with a breakpoint at the
middle site and one allele changed at site 10.

```{code-cell}
alleles = ("A", "C", "G", "T")
G = ts.genotype_matrix(alleles=alleles)
middle = ts.num_sites // 2
h = np.concatenate([G[:middle, 3], G[middle:, 60]]).astype(np.int8)
h[10] = (h[10] + 1) % 4
print("The middle site is at position", ts.sites_position[middle])
```

## The Viterbi algorithm

A {class}`tsls.Hmm` takes the tree sequence, and holds what is shared
between the runs of the algorithms on it. The parameters of the model are
arguments of each run: the recombination and mismatch probabilities at each
site. Each can be one value for every site, or an array.
{func}`tsls.recombination_probabilities` computes the recombination
probabilities from a recombination rate, or from a genetic map.

```{code-cell}
hmm = tsls.Hmm(ts, alleles=alleles)
recombination = tsls.recombination_probabilities(1e-8, ts.sites_position)
mismatch = 1e-4
```

{meth}`tsls.Hmm.viterbi` returns a {class}`tsls.ViterbiMatch`, which has the
most likely path and the haplotype that the path gives. The path is three
arrays, with one value for each segment: the node `parent` is copied over
`[left, right)`. The segments are in right-to-left order, so we reverse them
here.

```{code-cell}
match = hmm.viterbi(h, recombination, mismatch)
for l, r, p in zip(match.left[::-1], match.right[::-1], match.parent[::-1]):
    print(f"[{l:6.0f}, {r:6.0f}) copies node {p}")
```

The path has two segments, and switches close to the middle site. The nodes
copied are not samples 3 and 60 but ancestors of them. Any node in the tree
can be copied, and an ancestor that has the same alleles as the sample over
a segment is as likely as the sample.

The matched haplotype differs from ours where the path mismatches:

```{code-cell}
print("Mismatches at sites", np.where(match.matched_haplotype != h)[0])
```

## The forward and backward algorithms

{meth}`tsls.Hmm.forward_matrix` and {meth}`tsls.Hmm.backward_matrix` return a
{class}`tsls.CompressedMatrix`, which stores a value for a few nodes at each
site and gives the others the value of their nearest ancestor that has one.
The forward matrix also gives the log likelihood of the haplotype.

```{code-cell}
F = hmm.forward_matrix(h, recombination, mismatch)
B = hmm.backward_matrix(h, recombination, mismatch, F.normalisation_factor)
print("Log likelihood:", F.log_likelihood)
```

The product of the forward and backward values is the posterior probability
of copying each node at each site. {meth}`tsls.CompressedMatrix.decode`
returns a dense array, with a row for each site and a column for each node,
which is only practical for small examples like this one.

```{code-cell}
P = F.decode() * B.decode()
for site in [0, middle - 1, middle, ts.num_sites - 1]:
    print(f"Site {site}: P(sample 3) = {P[site, 3]:.2f}, P(sample 60) = {P[site, 60]:.2f}")
```

The probability at a site is shared between the nodes that are equally good
to copy there, which is why sample 3 does not have a probability of 1 at
the first site.

## Matching many haplotypes

A {class}`tsls.Hmm` can be used for any number of haplotypes, one after
another. To match haplotypes in several threads, a
{class}`tsls.MatchingManager` runs a function for each item of work, and
gives it an `Hmm` that no other thread is using. The function runs the
match, and returns whatever is needed from it. The manager takes a
{class}`tsls.Index`, which holds what the Hmms share: the tree sequence and
its alleles. Here an item of work is the ID of a sample, and we match the
haplotype of each of the first five samples.

```{code-cell}
def run_match(hmm, sample):
    h = G[:, sample].astype(np.int8)
    return sample, hmm.viterbi(h, recombination, mismatch)

index = tsls.Index(ts, alleles=alleles)
with tsls.MatchingManager(index, num_threads=2) as manager:
    for sample, match in manager.run(run_match, range(5)):
        print(f"Sample {sample} copies {len(match.parent)} segment(s)")
```

The threads are stopped and the Hmms are freed at the end of the `with`
block.

The results are returned as the matches finish, which may not be the order
of the work, so the function returns the sample with its match. With a
`memory_limit`, the manager also limits the memory that the matches take:
see {class}`tsls.MatchingManager`.

## Next steps

- {ref}`sec_likelihood_model` defines the model, and shows how to choose
  the `prune_threshold` of {meth}`tsls.Hmm.viterbi`, which makes the Viterbi
  algorithm much faster on large tree sequences.
- {ref}`sec_python_api` documents every class and function.
