# Genotype imputation with the forward and backward matrices

An application of `tsls.Hmm.forward_matrix` and `tsls.Hmm.backward_matrix`
to real data. Individuals of the 1000 Genomes Project are left with their
alleles at the sites of a pretend genotyping array, and the rest are
imputed against tsinfer's tree sequence of chromosome 20p. The results are
scored against the true alleles, with Beagle 5.5 alongside.

It is an example, not an imputation method to use: its purpose is to show
what the matrices are for, and what it takes to use them on a tree
sequence of this size. [What tsls lacks](#what-tsls-lacks) lists what it
had to work around.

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
site, so a decoded matrix of the 40,000 sites would be 141 GB. A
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

### Windows

The forward and backward algorithms have no `start` and `end`, and their
matrices for all 60,000 sites of one haplotype take about 8 GB. So the
sites are run in windows, each on a copy of the tree sequence cut down
with `keep_intervals` (which keeps the node IDs) and its own `tsls.Index`.
A window is run with a margin of extra sites on each side, whose results
are discarded. The haplotypes of a window run through a
`tsls.MatchingManager`.

## Data

`prepare.py` makes a dataset from the chr20p data of the benchmarks (see
`../../benchmarking/README.md`): tsinfer's tree sequence of the 3,202
individuals, `tgp_chr20p_inferred_samples_raw.trees`.

- **Targets:** 20 individuals from each superpopulation, chosen at random
  from those with no parent, child or other family member in the 1000
  Genomes pedigree. That is 200 haplotypes. Their alleles in the tree
  sequence are the genotypes that tsinfer was given (checked against the
  VCF Zarr store; none were missing).
- **Panel:** the tree sequence cut down to 40,000 sites (1.71 Mb, from
  site 260,000), with the edges above the targets' sample nodes removed.
  It has 6,204 sample haplotypes and 439,257 nodes.
- **Typed sites:** sites with a minor allele frequency of at least 5% in
  the panel, at least 3 kb apart: 497 sites, one per 3.5 kb. This is a
  stand-in for a genotyping array, not a real one.

**The panel leaks.** tsinfer built its ancestors from all 3,202
individuals, the targets included, and each target was then matched to
them with no mismatches. So every allele of a target is in an ancestor,
even one that no panel haplotype has, and the target's haplotype is an
exact mosaic of ancestors that are still in the panel. Beagle's panel is
the 6,204 haplotypes, with no such leak. The comparison with Beagle
therefore shows that the probabilities are sensible, and not which method
is better. The sites where the panel haplotypes have no copy of the minor
allele, or one copy, measure the leak. A panel inferred without the
targets is the proper test, and has not been done.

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
uv run python impute.py grid data/region $MAP results/region/grid.csv \
    --scales 1,100,10000,1000000 --threads 4
uv run python impute.py margins data/region $MAP --scale S --mismatch MU --threads 4
uv run python impute.py run data/region $MAP results/region/tsls.npz \
    --scale S --mismatch MU --threads 4
uv run python beagle.py data/region $MAP data/beagle/beagle.27Feb25.75f.jar \
    results/region/beagle results/region/beagle.npz --threads 2
uv run python evaluate.py data/region tsls=results/region/tsls.npz \
    beagle=results/region/beagle.npz
```
