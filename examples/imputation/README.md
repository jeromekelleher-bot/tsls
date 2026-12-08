# Genotype imputation with the forward and backward matrices

An application of `tsls.Hmm.forward_matrix` and `tsls.Hmm.backward_matrix`
to real data. Individuals of the 1000 Genomes Project are left with their
alleles at the sites of a pretend genotyping array, and the rest are
imputed against tsinfer's tree sequence of chromosome 20p. The results are
scored against the true alleles, with Beagle 5.5 alongside.

It is an example, not an imputation method to use: its purpose is to show
what the matrices are for, and what it takes to use them on a tree
sequence of this size. [Bottlenecks](#bottlenecks) lists what it found.

**Status:** the rates were chosen and scored on 10 of the 100 target
individuals. The run of all 100 (`impute.py run`) was stopped before it
finished, and the margins of windows were measured on an earlier, larger
dataset. The numbers below say which they are.

## Method

### Allele probabilities

tsls copies a haplotype from the nodes of the tree sequence: the ancestors
as well as the samples. For a haplotype h, the product of the forward and
backward values of node u at site k is the probability that site k was
copied from u, given the alleles of h (and that the copying path survives:
see `docs/likelihood_model.md`). A node on its own means little, because
an ancestor and its descendants share the probability of the haplotype
that they have in common. What matters is a sum over nodes.

- **The allele copied.** Q(a) is the sum of the products over the nodes
  with allele a at the site.
- **The allele of the haplotype.** The haplotype has the allele it copies
  with probability m = 1 − (A − 1)μ, and each of the other A − 1 alleles
  of the site with the mismatch probability μ. So the probability that it
  has allele a is m Q(a) + μ (1 − Q(a)). This is what is imputed.
- **Untyped sites are missing data.** The haplotype has
  `tsls.MISSING_DATA` at every untyped site, and the HMM runs over all
  the sites of the tree sequence. At a missing site every node has the
  same emission, so Q there depends only on the typed sites, through the
  copying path. Nothing is interpolated between typed sites.

### Summing without decoding

`CompressedMatrix.decode` gives a value for every node at every site. The
panel here has 439,257 nodes, of which about 20,000 are in the tree at a
site, so a decoded matrix of the 20,000 sites would be 70 GB. A
compressed matrix stores a value for some of the nodes at a site, and
every other node has the value of its nearest ancestor that has one.
`posterior.allele_probabilities` works on that form:

1. List the nodes with a forward value, the nodes with a backward value,
   and the nodes of the site's mutations.
2. Find each listed node's nearest listed ancestor, by walking up the
   tree. A node without a forward (or backward) value takes it from its
   nearest listed ancestor that has one.
3. From the leaves of the listed nodes upwards, sum the probability below
   each: its forward value times its backward value, times the number of
   nodes below it that are not below one of its listed children, plus the
   sums of those children. This needs the number of nodes below each
   node, which is updated as edges are removed and inserted along the
   sequence.
4. The probability below a mutation's node, less the probability below
   the mutations under it, is the probability of its allele. The rest is
   the ancestral allele's.

The sums of the roots add up to 1, which is checked at every site. The
function is compiled with numba, and is tested against `decode` on
simulations (`tests/test_posterior.py`).

### Rates

The recombination probability at a site is 1 − exp(−s d), where d is the
genetic distance from the site before it (HapMap II map, in Morgans) and s
is a scale. tsls divides a recombination between all n nodes of the tree
sequence, whether or not they are in the tree, so s is the rate per Morgan
of choosing a node again at random. Here n is 439,257 and about 20,000
nodes are in a tree, so the rate of landing on a node that can be copied
is about s / 22.

The scale and the mismatch probability are chosen on a few targets, by two
scores that need no truth:

- **Likelihood given survival.** tsls's forward likelihood is the
  probability of the observed alleles *and* of the path surviving: a
  recombination onto a node that is not in the tree is lost. Survival
  gets less likely as s grows, whatever the data. Dividing by the forward
  likelihood of a haplotype with every site missing leaves the
  probability of the alleles given survival, which sums to 1 over all
  haplotypes (tested).
- **Leave one out.** Given all the other typed alleles, the probability
  of the allele o observed at a typed site is
  1 / (Q(o) / m + (1 − Q(o)) / μ), where Q is from the run with o
  included: taking an observation out divides each node's probability by
  its emission. So one run gives the probability of every typed allele
  from the others (tested by leaving each out in turn). The score is the
  sum of the logs. It is the closest thing to imputation accuracy that
  the typed sites can give.

### One window

The forward and backward algorithms have no `start` and `end`, so a run
on some of the sites needs a copy of the tree sequence cut down with
`keep_intervals` (which keeps the node IDs) and its own `tsls.Index`.
`posterior.impute` can run the sites in windows this way, each with a
margin of extra sites on each side whose results are discarded. The
[margins](#windows-need-wide-margins) needed turn out to be wider than a
window that fits in memory, so the example runs all the sites of the
dataset in one window, and the dataset is small enough for that. The
haplotypes run through a `tsls.MatchingManager`.

## Data

`prepare.py` makes a dataset from the chr20p data of the benchmarks (see
`../../benchmarking/README.md`): tsinfer's tree sequence of the 3,202
individuals, `tgp_chr20p_inferred_samples_raw.trees`.

- **Targets:** 20 individuals from each superpopulation, chosen at random
  from those with no parent, child or other family member in the 1000
  Genomes pedigree. That is 200 haplotypes. Their alleles in the tree
  sequence are the genotypes that tsinfer was given (checked against the
  VCF Zarr store; none were missing).
- **Panel:** the tree sequence cut down to 20,000 sites (0.89 Mb, from
  site 280,000), with the edges above the targets' sample nodes removed.
  It has 6,204 sample haplotypes and 439,257 nodes. The region is this
  small so that the matrices of a haplotype fit in memory (see
  [Bottlenecks](#bottlenecks)).
- **Typed sites:** sites with a minor allele frequency of at least 5% in
  the panel, at least 3 kb apart: 258 sites, one per 3.5 kb. This is a
  stand-in for a genotyping array, not a real one.

**The panel leaks.** tsinfer built its ancestors from all 3,202
individuals, the targets included, and each target was then matched to
them with no mismatches. So every allele of a target is in an ancestor,
even one that no panel haplotype has, and the target's haplotype is an
exact mosaic of ancestors that are still in the panel. Beagle's panel is
the 6,204 haplotypes, with no such leak. The comparison with Beagle
therefore shows that the probabilities are sensible, and not which method
is better. The sites where the panel haplotypes have no copy of the minor
allele, or one copy, would measure the leak: `evaluate.py` scores them
separately, but they are not in the results below. A panel inferred
without the targets is the proper test, and has not been done.

## Running

```
uv sync --group test
uv run pytest
```

The data go in `data/` and the results in `results/`, which are not
tracked by git. The pedigree file is
`20130606_g1k_3202_samples_ped_population.txt` from the 1000 Genomes FTP
site (`data_collections/1000G_2504_high_coverage`), and Beagle is
`beagle.27Feb25.75f.jar`.

```
MAP=../../benchmarking/data/genetic_maps/chr20_HapMapII_GRCh38.txt
uv run python prepare.py ../../benchmarking/data/tgp_chr20p \
    data/pedigree/20130606_g1k_3202_samples_ped_population.txt data/region
uv run python impute.py grid data/region $MAP results/region/grid.csv --threads 2
uv run python impute.py run data/region $MAP results/region/tsls.npz \
    --scale 10000 --mismatch 1e-4 --threads 1
uv run python beagle.py data/region $MAP data/beagle/beagle.27Feb25.75f.jar \
    results/region/beagle results/region/beagle.npz
uv run python evaluate.py data/region tsls=results/region/tsls.npz \
    beagle=results/region/beagle.npz
```

Each thread holds the matrices of one haplotype, which peak at about 5 GB
on this dataset. On a machine with 15 GB, `grid` ran with 2 threads, and
`run` with 2 threads came within 4 GB of the limit and was stopped.

## Results

All on a 4-core machine with 15 GB of memory. r² is the squared
correlation of the true and imputed number of minor alleles of each
individual, over the untyped sites.

### Rates

10 target individuals (20 haplotypes), all 20,000 sites in one window, 2
threads. The scores are means per haplotype. Values are the mean number
stored per site, and seconds are for the 20 haplotypes.

| scale | mismatch | log likelihood | leave one out | r² | forward values | backward values | seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1e-6 | -49.31 | -21.64 | 0.923 | 3,280 | 3,528 | 135 |
| 1,000 | 1e-6 | -41.80 | -18.53 | 0.929 | 3,235 | 3,489 | 129 |
| 3,000 | 1e-6 | -38.89 | -16.83 | 0.931 | 3,199 | 3,464 | 129 |
| 10,000 | 1e-6 | -38.65 | -15.55 | 0.931 | 3,142 | 3,421 | 126 |
| 30,000 | 1e-6 | -44.83 | -19.94 | 0.902 | 2,955 | 3,287 | 133 |
| 10,000 | 1e-4 | -38.63 | -15.42 | 0.931 | 4,212 | 4,287 | 161 |
| 10,000 | 1e-2 | -40.21 | -17.49 | 0.927 | 6,554 | 5,958 | 247 |

- **Both scores pick a scale of 10,000**, which is also the most accurate
  with 3,000. They fall away on both sides, as the accuracy does. On the
  earlier dataset a scale of 10⁶ gave an r² of 0.67.
- **The mismatch probability hardly matters below 10⁻⁴.** The targets are
  exact mosaics of the ancestors (see the leak above), so no mismatches
  are needed. A higher mismatch stores more values and takes longer.

### Accuracy

The same 10 individuals, at a scale of 10,000 and a mismatch probability
of 10⁻⁴, by the number of panel haplotypes with the minor allele. Beagle
ran on all 100 targets, and is scored on these 10.

| minor allele count | sites | minor alleles | tsls r² | Beagle 5.5 r² |
|:---|---:|---:|---:|---:|
| 2-5 | 9,399 | 91 | 0.388 | 0.328 |
| 6-20 | 3,688 | 175 | 0.610 | 0.586 |
| 21 to 1% | 1,987 | 244 | 0.614 | 0.615 |
| 1-5% | 1,921 | 649 | 0.824 | 0.792 |
| 5-50% | 2,506 | 10,467 | 0.932 | 0.930 |
| all | 19,742 | 11,640 | 0.931 | 0.927 |

- **The two are about level.** tsls is ahead here, with the leak in its
  favour. On 10 individuals over 14,000 sites of the earlier dataset it
  was behind (0.933 against 0.942 over all sites), so the difference is
  within what 10 individuals show.
- **The probabilities are sensible:** at every frequency they do about as
  well as an established method given the same typed sites.

### Windows need wide margins

Measured on the earlier dataset: 2 individuals over 18,000 sites, at a
scale of 10,000 and a mismatch of 10⁻⁴, in windows of 6,000 sites,
against one run over all 18,000.

| margin (sites) | largest difference in a probability | mean difference | differences over 0.01 |
|---:|---:|---:|---:|
| 0 | 0.963 | 0.0027 | 1.9% |
| 500 | 0.961 | 0.0021 | 1.5% |
| 1,000 | 0.761 | 0.0011 | 1.0% |
| 2,000 | 0.728 | 0.0007 | 1.0% |
| 4,000 | 0.312 | 0.0004 | 0.6% |

At this scale the path lands on a new node about 450 times per Morgan,
which is once in about 5,000 sites here. A margin has to be several times
that, and a margin of 4,000 on each side of a window of 6,000 already
runs 2.3 times the sites. Margins that are too narrow also bias the
choice of rates: with a margin of 2,000 the lower scales, whose paths
remember for longer, scored worse than they do in one window.

## Bottlenecks

What limits this use of the forward and backward matrices, on a panel
with about 20,000 nodes in a tree and 258 typed sites in 20,000:

- **Memory for the matrices.**
  - At the chosen rates a haplotype stores about 4,200 forward and 4,300
    backward values per site, a fifth of the nodes in the tree each. That
    is 2 GB of arrays for 20,000 sites.
  - The process held up to 5.4 GB per thread. One reason is that each
    matrix is built in the C library and then copied into numpy arrays
    (`compressed_matrix_to_tuple` in `_tslsmodule.c`), so it exists twice
    at its peak.
  - This is what set the size of the dataset. A run of 40,000 sites with
    2 threads ran out of memory, and all of chr20p (580,909 sites) would
    need about 60 GB of arrays for one haplotype.
  - The sample nodes cost most of this: against the ancestors alone, a
    haplotype stored about 1,200 and 1,400 values per site in an early
    test at other rates.
- **The matrices are only needed for a sum.** Imputation needs one number
  per site and allele. The forward values could be kept and the sum taken
  as the backward algorithm runs, which would never store the backward
  matrix. With sums over nodes inside tsls, neither the copies nor the
  Python-side pass below would be needed.
- **Summing over nodes takes as long as the two algorithms together.** On
  a window of 3,000 sites, one haplotype took 0.81 s forward, 0.75 s
  backward, and 1.40 s to sum in `posterior.py`. The sum redoes work that
  the algorithms have done: the tree, the number of nodes below each
  node, and which stored node each node takes its value from.
- **No `start` and `end`.** Viterbi has them, and forward and backward do
  not, so a window needs a cut-down tree sequence and a new index. As
  above, windows are of limited use here anyway.
- **Time.** About 16 s of CPU per haplotype for 20,000 sites, or 0.8 ms
  per site (161 s on 2 threads for 20 haplotypes). Beagle imputed all 200
  haplotypes in 3 s. Beagle runs its HMM on the 258 typed sites and
  interpolates between them. Running tsls on the typed sites alone was
  about ten times cheaper per haplotype in an early test on the
  ancestors alone, but then the probabilities at an untyped site are not
  those of the model, and an ancestor that is not in the tree at the
  untyped site has no allele to give.
- **One recombination rate for every node.** tsls divides a recombination
  between all the nodes of the tree sequence, so the scale has no simple
  meaning (a rate of 10,000 per Morgan here is 450 per Morgan onto nodes
  that can be copied), and it has to be found by a grid for each panel.
  The two scores in [Rates](#rates) make that possible without truth.

## Not done

- The run of all 100 targets, and so the scores by superpopulation, the
  calibration of the probabilities, and the sites with 0 or 1 copies of
  the minor allele in the panel.
- A panel inferred without the targets.
- The panel of ancestors alone (`impute.py grid --ancestors-only`), which
  stores a quarter of the values.
