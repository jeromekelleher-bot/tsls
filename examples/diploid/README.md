# Joint imputation and phasing with diploid copying

A diploid forward-backward calculation is feasible across a whole rice
chromosome arm with 37,870 donors. The promising representation is a
**small mixture of pairs of haploid probability vectors**. Keep recent
phase alternatives and merge older ones by averaging the donor probabilities
of each homolog. This worked better than keeping the highest-weight
complete phase histories in the matched human benchmark.

The [algorithm](METHOD.md) is exact until the first merge. This is a
research prototype in Python and C for a fixed panel of sample haplotypes.
It uses tsls for the haploid comparisons and path sampler. It makes no
change to the library API. It does not yet exploit tree compression within
each vector or model ancestry-dependent switches.

## Whole-arm result

We took the first eight masked WGS diploids from the rice chromosome 3
right-arm experiment, removed target phase and kept 18,910 HDRA-matched
genotypes per person. We scored **all 1,203,167 hidden sites** per target
across 17.0 Mb. All 37,870 reference haplotypes are available at every
marker. No donor selection uses the query.

| Panel and method | Dosage RMSE | Switch error | Mean seconds per target |
|---|---:|---:|---:|
| Rice, merge 2 | 0.08580 | 27.18% | 40.84 |
| Rice, unphased Beagle | 0.08345 | 29.52% | |
| Human, merge 4 | 0.05893 | 7.88% | 1.90 |
| Human, unphased Beagle | 0.06935 | 7.48% | |

The human run uses 4,992 donors and the first 100,000 biallelic SNPs of
1000 Genomes chromosome 22, with 2,504 exposed. Beagle processed eight
human targets together with default model settings. The rice Beagle
predictions come from the earlier tuned 50-target run, rescored on the
same eight. These are small descriptive comparisons. WGS phase is a
proxy for truth and may share information with the reference. The rice
sample with 3,166 typed heterozygotes contributes 3,165 of 3,462 links.
On the other 297 links, merge 2 missed 157 and Beagle missed 142.
Heterozygote counts
in the other seven range from 5 to 75. Beagle and the diploid model rank
differently for dosage and phase in each dataset.

One dense rice matrix has 1,434,136,900 doubles (10.69 GiB). With two
components one oriented message has 151,482 doubles (1.16 MiB), about
9,467 times smaller by element count. Measured mean peak process RSS
was **4.90 GiB**, including checkpoints, workspace, outputs and file-backed
inputs such as the 4 GB carrier index. The message ratio alone cannot
predict process memory or runtime.

For rice target 5 there are only five heterozygous markers. With 16
components the full arm can be processed **exactly** with no merges.
This took 131.16 seconds. With two components it took 34.84 seconds.
The RMS difference between the two dosage vectors was 3.62e−8 and the
largest absolute difference in a link probability was 2.21e−9. Both
methods missed two of four links. Agreement with the model and accuracy
against WGS are different questions. We have no exact full-panel result
for the highly heterozygous target.

## How much information does compression lose?

For each dataset we also ran the exact dense model and approximations
on identical 64-donor panels for eight targets. Restriction here means a
fixed subsample, with the same transition hazard across panel sizes.
The last two columns measure agreement with dense inference, independently
of WGS accuracy. They give the mean per-target RMS change in dosage and
mean absolute change in adjacent phase probability.

| Dataset | Method | RMSE | Switch error | Δ dosage | Δ phase |
|---|---|---:|---:|---:|---:|
| Human | Dense | 0.08788 | 10.34% | 0 | 0 |
| Human | Beam 16 | 0.08894 | 10.58% | 0.02197 | 0.03288 |
| Human | Merge 4 | 0.08774 | 10.27% | 0.00982 | 0.00759 |
| Human | Merge 16 | 0.08763 | 10.38% | 0.00741 | 0.00549 |
| Rice | Dense | 0.10799 | 28.11% | 0 | 0 |
| Rice | Beam 16 | 0.10797 | 29.61% | 0.00548 | 0.01944 |
| Rice | Merge 4 | 0.10804 | 28.34% | 0.00144 | 0.00061 |
| Simulated | Dense | 0.14963 | 0.93% | 0 | 0 |
| Simulated | Merge 4 | 0.14960 | 0.86% | 0.00311 | 0.00072 |

For humans, supplied phase followed by tsls gave RMSE 0.08792 and
Beagle phase followed by tsls gave 0.08755. The latter uses full-panel
information for prephasing. The path-sampling comparison gave 0.09121
and 14.36% switch error. It alternated conditional draws from
`tsls.PathSampler` with resampling both alleles of each heterozygote.
One chain with 16 burn-in and 64 retained draws is a feasibility check.
We did not establish mixing. For matched haploid comparisons we encode
the 64 donors as a star tree with one donor at its root, giving tsls
exactly the same copying states.

Density matters. On targets 0 and 3, keeping every fourth typed marker
raised dense switch error from 9.66% to 18.82% in humans and 26.70% to
39.51% in rice. We held the imputation scoring sites fixed. Phase links
span greater distances after thinning. Long-range phase is a limitation
even with all markers. The mean fraction of misoriented typed
heterozygotes after a global flip was 35.2% on the full human panel.

## What should tsls compress?

We inspected the symmetric dense forward matrix on 128 donors every 50th
typed site and separately at heterozygotes. The table gives medians over
the regular grid. Pair counts are out of 16,384. Clades are the number
of maximal subtrees of identical matrix rows in the local simplified
tree. Taking their Cartesian product gives one possible block partition.

| Target | Distinct rows | Clades | Pairs for 99% mass | Rank for 99% squared norm | Rank for 1e−6 relative error |
|---|---:|---:|---:|---:|---:|
| Rice 0 | 67 | 97 | 2,466 | 1 | 2 |
| Rice 3 | 98 | 118 | 8,773 | 2 | 19 |
| Human 0 | 106 | | 2,198 | 2 | 15 |
| Human 3 | 97 | | 1,473 | 2 | 11 |
| Simulated 0 | 56 | 73 | 2,376 | 2 | 9 |

The simple exact tree partition often leaves almost as many clades as
donors. Sparse truncation can discard appreciable mass. The singular
spectrum is much more concentrated. A small Frobenius error does not
guarantee accurate posteriors, and singular vectors can have negative
entries. The nonnegative mixture avoids signed probabilities. Even so,
human target 0 has median forward total variation distance 0.111 for
merge 4, reaching 0.331 at the 95th percentile. Further work should
compare adaptive mixture widths against dense posteriors and measure
tree compression of **individual factors** before implementing pair
operations in the library.

## Tables and reproducibility

* [Summary](results/summary.csv), [target scores](results/targets.csv),
  [baselines](results/baselines.csv) and [compression](results/compression.csv).
  RMSE pools equally sized hidden sets, switch rate pools adjacent
  heterozygote links, and other columns average targets. Supplied phase
  has zero switch error by construction. Check target counts before
  comparing rows. Extra full-panel beam runs use just targets 0 and 3.
* Genotype Brier is the sum over three classes, phase Brier scores the
  same-orientation event, and ECE bins maximum genotype probability
  into ten equal-width bins. GP TV is mean total variation from the dense
  posterior. The rank columns use Frobenius norm. Exact row equality
  is measured in floating point. The human VCF has no marginal trees.
* Runtime covers smoothing including checkpoint replay and hidden-site
  output. The carrier index validation added after timing is excluded. RSS is process high-water memory through smoothing. Input
  preparation, index building and scoring are outside the timer. Runs
  shared a four-CPU VM. Beagle timings are omitted.
* The human and simulated masks take every fourth donor SNP with minor
  frequency above 5%. Hazard is 1e−5 per bp, with 0.01 mismatch. Simulation
  uses msprime, 72 diploids and 2 Mb. Rice uses the NAM map with cumulative
  hazard 0.04 × 3,000,000 × cM / 37,870 and mismatch 0.08. All experiments
  use zero hidden-site mismatch. These are working settings.

Run from this directory using the repository's development environment.

```sh
gcc -O3 -march=native -ffast-math -shared -fPIC bridge.c -o bridge.so -lm
uv run pytest -q test_diploid.py
mkdir -p /tmp/dip/log
uv run python prepare.py /tmp/dip
uv run python run.py /tmp/dip sim 0 64 0
uv run python run.py /tmp/dip sim 0 64 4 --merge
```

For the [complete benchmark](benchmark.sh) use a fresh directory, Java,
Beagle 27Feb25.75f and the existing rice project caches. The second
argument contains sibling rice-data and rice-arg-prototype directories.
The latter was at a40cb367bceed5f2818b452081f952cae1a88641. Required inputs
are the chr3-right-t30 masked queries, carrier lists and offsets under
work/weights, the validated result.trees, panel.json, NAM map and
unphased Beagle VCF under rice-data/run/dev, and work/beagle.jar.
These inputs and individual predictions are excluded from this branch.

```sh
mkdir -p /tmp/dip
curl -fL https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz -o /tmp/dip/human.gz
echo 'a90c16c4ff2b3196476d506ae13cb3047fae8670163c7c932c4b0239aef3daf5  /tmp/dip/human.gz' | sha256sum -c
./benchmark.sh /tmp/dip ~/agents-work/jeromekelleher
```
