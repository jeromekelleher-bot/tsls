# ARG imputation scaling

## Reproduction

Use the simulated chromosome 20 archive from
[Zenodo 7702392](https://zenodo.org/records/7702392), file
`simulated_chrom_20.ts.tsz` (MD5 `39eedfd54371bcda567f16d2d9ee3a08`).
Place it in your home directory. To regenerate the inputs in an empty
scratch directory use the preparation script from PR 49, commit
`77ed074`. The solver and benchmark have no runtime dependency on that PR.

```bash
git fetch upstream pull/49/head
git show 77ed074:verification/chr20/prepare.py > "$SCRATCH/prepare.py"
(cd "$SCRATCH" && uv run --no-project --with numpy --with tskit --with zarr prepare.py)
```

Use separate clean worktrees for upstream `4a9a8d3` and this branch.
Set DRIVER to the absolute path to this branch's `verification/arg_scaling.py`
and OUT to a separate directory for each build. Run in each worktree.

```bash
git submodule update --init --recursive
uv sync
uv run python setup.py build_ext --inplace --force
export OPENBLAS_NUM_THREADS=1
for n in 10 100 1000 10000 100000; do
    for solver in phased diploid; do
        uv run python "$DRIVER" "$n" "$solver" "$OUT" --data "$SCRATCH"
    done
done
```

Use `--sites 512` for the short comparison and `--targets 1` for single
target timings. The prefix retains original node IDs. The driver reports
elapsed and process CPU seconds per target, process peak KiB including
setup, masked dosage RMSE and diploid switch counts. Each NPZ contains
the returned arrays. Compare each field by maximum absolute difference,
log likelihood by summing log normalisers, and hard calls by equality.
Use separate output directories for each experiment. The `--fixed` case
uses a binary tree and one random mutation per site (seed 42). Its
genotypes are synthetic so ignore its accuracy fields.

Use `CFLAGS="-O2 -DTSLS_ARG_STATS"` on the candidate build command
for diagnostic counters. To count guest instructions
within the solve, set fn to `tsls_diploid_run` or
`tsls_allele_probabilities_run` and run the matching solver.

```bash
uv run valgrind --tool=callgrind --instr-atstart=no --collect-atstart=no \
    --toggle-collect="$fn" "$PWD/.venv/bin/python" "$DRIVER" "$n" "$solver" \
    "$OUT" --data "$SCRATCH" --sites 128 --targets 1 --instrument
```

## Tuning the shared solver

Use `f4bae1f` (the same source as `0a3f667`) as the baseline for this
section. Both builds use GCC 13.3 at -O2 on an AMD EPYC 9R14. Each solve
runs on one thread. The VM also ran other CPU-intensive jobs, so use CPU
time alongside elapsed time to distinguish scheduling delays. Historical
measurements follow the tuning results.

### Inputs and measurement

Use the driver from this revision for both builds. Masking, indexing,
scoring and saving results are outside the solve timer. The phased time
covers two independent haploid solves. Throughput counts sites per pair.
The driver also reports index wall time separately and peak process RSS
including setup. Use separate output directories for each build and rank.

For example, run the following in each environment, alternating builds for
five repetitions. For a full chromosome omit `--sites`. For the eight-target
comparison use `--sites 512 --targets 8`.

```bash
export OPENBLAS_NUM_THREADS=1
for solver in phased diploid; do
    uv run python "$DRIVER" 100000 "$solver" "$OUT" --data "$SCRATCH" \
        --sites 2000 --targets 1
done
```

The rice inputs are local to the rice ARG project. The pilot uses the first
2,000 sites of the chromosome 2 pilot. The distal window starts 100,000
sites from the end of the left arm of chromosome 2. Keep all 37,870
haplotypes, original node IDs, recurrent mutations and their parents. Use
target 3 (zero-based), the HDRA mask and mismatch 0.04. For the independent
10,000-site checks use target 5. This target has no typed heterozygotes in
these windows, so the reachable rank stays at one.

To use the driver with prepared rice windows, supply `37870.trees` and
`test.npz` containing site positions `pos`, the boolean mask `typed`, and
site-by-haplotype `truth`. Include the archive's site-by-allele string
table `alleles`. The query codes use this order, which differs from
ancestral-first numbering at 2,085 typed sites on the complete arm.
At typed sites use the query haplotype pair. At hidden sites only the
WGS genotype sum is used for scoring. Interpolate
the NAM map and supply `rho` in place of `cm` in the archive. With
`h = cm * (3 * 0.04 * 3e6 / 37870)`, use
`rho = -np.expm1(-np.diff(h, prepend=h[0]))`. Pass
`37870 diploid "$OUT" --data "$WINDOW" --start 3 --targets 4 --mismatch 0.04`
with `--rank 2` or `--rank 4`. Substitute `phased` for the two haploid runs.

### Bottlenecks and experiments

Callgrind counted instructions within the C entry points. On the first
512 simulated sites, diploid cross products accounted for 31.3%,
composition 28.5% and applying maps 16.7%. The phased workload was more
distributed, with subtree aggregation at 12.7% and composition at 7.4%.
On the first 256 pilot sites at rank two, the corresponding diploid
fractions were 31.1%, 27.6% and 13.5%. Callgrind cache simulation estimated
a 9.0% L1 data miss rate for phased and 4.1% for rank two. These are
simulated counts. Hardware counters were unavailable.

Only heterozygotes can introduce off-diagonal entries. Track this state
independently for prefix and suffix maps, and restore it with the prefix
during replay. For diagonal maps, application and composition take O(w)
and the augmented cross product takes O(w²) at width w. Mixed maps retain
the general sparse loops. A leaf has no pending map, so update it directly,
accumulate its outer product on demand and log w values instead of w(w+3).
This can shift checkpoint boundaries. Forward updates visit children
before parents to rebuild sums in the same pass. Missing conserving
diploid calls have identity suffix emissions.

On the 2,000-site pilot, exploratory rank-four runs took 4.75 s
with diagonal handling, 2.59 s with direct leaf updates and skipped
identity emissions, and 2.24 s with compact logging. Combining the
forward traversals brought this to 2.14 s. These single runs guided
iteration. The repeated comparison below measures the final build.

### SIMD

On the intermediate build after combining the forward traversals, compare
-O2 with diagnostic -O3 builds using `-ffp-contract=off` and respectively
`-fno-tree-vectorize`, `-march=x86-64-v3 -mprefer-vector-width=256` or
`-march=native -mprefer-vector-width=512`. GCC's
`-fopt-info-vec-optimized` confirmed vectorisation of the inner loops.
The table shows median wall seconds over five interleaved runs.

| Workload | Portable -O2 | Scalar -O3 | AVX2 | AVX-512 |
|---|---:|---:|---:|---:|
| Simulated 512, phased | 1.200 | 1.099 | 1.152 | 1.147 |
| Simulated 512, rank 4 | 2.381 | 2.435 | 2.277 | 2.364 |
| Pilot 2,000, phased | 0.866 | 0.832 | 0.891 | 0.871 |
| Pilot 2,000, rank 2 | 0.965 | 0.964 | 0.951 | 1.041 |
| Pilot 2,000, rank 4 | 2.133 | 2.397 | 2.021 | 2.140 |

AVX2 reduced rank-four elapsed time by 4.4% on the simulated panel
and 5.2% on the pilot relative to the portable build. Changing compiler
optimisation and instruction set together means this comparison includes
effects beyond SIMD. Wider vectors did not consistently help. Specialising
widths 1, 4 and 8 alone, tracking pending identity maps separately and
pooling node allocations did not justify the added code.

A second five-run comparison used the final kernels at -O3 with
`-ffp-contract=off`, varying only `-march=x86-64-v3`. Median rank-four
CPU time went from 2.302 to 2.298 s on the simulated prefix and 2.111
to 2.031 s on the pilot. In a separate trial, manually unrolling scaled
row additions in groups of four generated packed multiply instructions
at -O2. That variant used 3.5% less CPU on the simulated prefix and
2.0% less on the pilot than the final portable implementation. These
gains did not justify maintaining more special cases or runtime dispatch.

### Repeated measurements

Each cell compares baseline / tuned medians over five interleaved runs
of 2,000 sites. The RSS high-water mark includes preceding solves in the
same process (phased, then ranks two and four on rice). Site throughput
uses tuned wall time. The simulations use the first target pair.

| Panel | Rank or solver | Wall s | CPU s | CPU reduction | Sites/s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| Simulated | phased | 7.356 / 7.705 | 7.092 / 6.678 | 5.8% | 260 | 514 / 490 |
| Simulated | 4 | 23.399 / 16.680 | 22.130 / 15.987 | 27.8% | 120 | 1,305 / 1,288 |
| Pilot | phased | 0.910 / 0.807 | 0.901 / 0.800 | 11.2% | 2,479 | 121 / 103 |
| Pilot | 2 | 2.022 / 1.023 | 2.013 / 0.998 | 50.4% | 1,956 | 341 / 219 |
| Pilot | 4 | 5.733 / 2.107 | 5.726 / 2.076 | 63.7% | 949 | 674 / 487 |
| Distal | phased | 1.609 / 1.406 | 1.585 / 1.404 | 11.4% | 1,422 | 251 / 210 |
| Distal | 2 | 2.804 / 1.431 | 2.775 / 1.428 | 48.5% | 1,397 | 507 / 379 |
| Distal | 4 | 6.734 / 2.915 | 6.642 / 2.907 | 56.2% | 686 | 794 / 779 |

The simulated phased wall and CPU changes had opposite signs. Five
additional pairs in reverse build order gave 6.465 / 6.251 wall seconds.
Across all ten repetitions the median wall time fell 3.8% and CPU time
fell 4.9%. This is a small effect relative to scheduling variability.

Callgrind instruction counts on the simulated prefix fell from 13.87 to
9.00 billion for rank four and from 2.30 to 2.27 billion for the pair.
Cross products still account for 34.2% of diploid instructions, followed
by composition at 25.6%. Subtree sums lead the phased profile at 13.2%.
On the 256-site pilot, rank two fell from 1.74 to 0.76 billion instructions
and phased from 629 to 614 million. The short pilot reaches only rank two
for target 3. Use the longer windows for comparing ranks.

All eight simulated pairs on 512 sites, the 2,000-site comparisons and
the two 10,000-site rice checks agreed with the baseline within 4.1e-14
in dosage, probabilities and normalisers. Hard phase calls agreed.
Compare each phased log likelihood separately by summing log normalisers
along its site axis.

### Long runs

These are single runs. Timing differences include changes in CPU
contention between runs on the shared VM. Baseline / tuned times are
seconds. Throughput counts sites per target pair per wall second.

| Panel | Solver | Wall | CPU | CPU reduction | Tuned sites/s |
|---|---|---:|---:|---:|---:|
| Simulated 141,504 | Phased | 245.70 / 201.70 | 227.96 / 201.67 | 11.5% | 702 |
| Simulated 141,504 | Rank 4 | 669.02 / 442.44 | 643.73 / 439.27 | 31.8% | 320 |
| Distal 100,000 | Phased | 86.69 / 56.54 | 67.27 / 56.40 | 16.2% | 1,769 |
| Distal 100,000 | Rank 2 | 144.62 / 57.90 | 133.84 / 57.84 | 56.8% | 1,727 |
| Distal 100,000 | Rank 4 | 328.41 / 98.34 | 325.55 / 98.33 | 69.8% | 1,017 |

Use the same targets as the repeated measurements. The distal interval
is the last 100,000 sites of the left arm of chromosome 2. Its baseline
ran under higher CPU contention, so the five-run window results are a
better estimate of typical speedups. Peak RSS across solvers fell from
5.18 to 5.02 GiB on the simulated chromosome and 1.74 to 1.63 GiB on
the distal interval. The largest absolute differences in probabilities,
normalisers or dosage were 2.2e-14 and 1.2e-13 respectively. Log likelihoods
and hard phase calls matched.

### Complete rice arm

For a capacity and correctness check, use target 3 on the full left arm
of chromosome 2 (964,303 sites, 15,262 typed). The tuned build loaded
one index and shared it across three single-threaded processes. Index
construction took 6.12 s. Runs overlapped, and each process's peak RSS
includes shared data. These are absolute measurements without a full-arm
baseline.

| Solver | Wall s | CPU s | Peak GiB | Hidden dosage RMSE | Switches |
|---|---:|---:|---:|---:|---:|
| Phased | 601.60 | 572.31 | 5.64 | 0.16262 | n/a |
| Rank 2 | 621.94 | 592.26 | 7.02 | 0.15913 | 599 |
| Rank 4 | 1,081.43 | 1,042.44 | 8.68 | 0.15872 | 602 |

All outputs were finite and probability sums were within 1e-10 of one.
Diploid hard calls reproduced the typed genotypes. Compare phase links
with the supplied query haplotypes at the 2,380 typed heterozygotes.
The rank-two switch count matched the rice project's earlier independent
run at tsls revision `e0e8f8e`. Its dosage sum of squared errors across
949,041 hidden sites agreed within 2.1e-10. The full arm still requires
substantial memory for the index, checkpoints and replay log.

## Single tree implementation

After removing the row solvers, the first pair on the same 512 sites
gave the following wall times in seconds. Both independent haplotypes
are included in the phased column. These are single runs with GCC -O2.

| Haplotypes | Phased | Diploid |
|---:|---:|---:|
| 10 | .00235 | .00634 |
| 100 | .00667 | .01811 |
| 1,000 | .02763 | .10531 |
| 10,000 | .15077 | .48349 |
| 100,000 | .94175 | 2.54006 |

The tree work adds overhead on small panels. At 100,000 haplotypes,
the same upstream runs took 2.069 and 11.293 seconds. Maximum absolute
differences from upstream across the five panels were below 8.4e-12
for all probability and normalisation arrays. Hard calls agreed.
A separate 2,200-site check of two pairs at 100 haplotypes crossed
two checkpoint boundaries and matched within 1.6e-14.

On all 141,504 sites for the first pair at 10 haplotypes, the maximum
absolute probability difference from the previous row solver was below
4.9e-14. Three hard phase decisions changed, each within 1.2e-16 of a
tie. The complete eight-target measurements below predate consolidation.

## Measurements before consolidation

The results below describe the initial implementation through commit
`6c598ae`. That revision selected between row and tree solvers. Its
diagnostic build used `-DTSLS_FORCE_ARG` for small panels. The current
implementation uses the tree solver for all panels and ranks.

### Prefix measurements

The panels share eight held-out diploids, typed mask and genetic map.
The conserving model uses mismatch 0.0005 and recombination
`-expm1(-400 * delta_cM / n)`. Phased times include both independent
haplotypes. Diploid rank is four. These are exploratory measurements
on a shared four-CPU Linux VM, GCC -O2. Each cell gives wall / CPU
seconds for the first target on 512 sites. RSS is process high water
in MiB, rounded, dominated here by loading and cropping the original
panel. Small timings are noisy. The first three rows use the existing
solver in both builds.

| Haplotypes | Phased upstream | Phased branch | Diploid upstream | Diploid branch | RSS |
|---:|---:|---:|---:|---:|---:|
| 10 | .00044 / .00043 | .00046 / .00046 | .00460 / .00460 | .00205 / .00157 | 134 |
| 100 | .00368 / .00185 | .00179 / .00179 | .00564 / .00566 | .00539 / .00539 | 221 |
| 1,000 | .0141 / .0141 | .0145 / .0145 | .0392 / .0392 | .0382 / .0377 | 476 |
| 10,000 | .181 / .181 | .194 / .191 | .509 / .509 | .650 / .607 | 1,137 |
| 100,000 | 2.069 / 2.068 | 1.437 / 1.411 | 11.293 / 11.289 | 3.218 / 3.173 | 2,552 |

The largest tenfold increase took 7.41× phased and 4.95× diploid
(exponents 0.87 and 0.69). Upstream ratios were 11.45× and 22.20×.
At 10,000 both solves slowed down. Matrix composition and replay have
a substantial fixed cost. The 100,000 panel speedups were 1.44× and
3.51×. These short runs include initialisation, replay and posterior
calculation but fit in one block. They predate adaptive checkpoint sizing.

| Haplotypes | Phased Ir (millions) | Diploid Ir (millions) | Donor updates | Mutation path nodes | Edge edits | Replay nodes | Overlap transforms | Fixed donor updates |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1.93 | 14.06 | 6,182 | 1,866 | 12,098 | 3,062 | 5,776 | 5,782 |
| 100 | 5.58 | 31.54 | 18,122 | 2,150 | 29,814 | 7,578 | 16,236 | 10,432 |
| 1,000 | 30.69 | 71.81 | 79,070 | 2,012 | 89,466 | 29,674 | 71,176 | 15,343 |
| 10,000 | 319.30 | 1,276.85 | 275,354 | 1,614 | 248,691 | 99,487 | 272,463 | 20,568 |
| 100,000 | 1,198.24 | 5,256.87 | 792,719 | 1,130 | 713,790 | 281,217 | 943,937 | 25,650 |

Callgrind 3.22 measured 128 sites with normal dispatch. The last
tenfold ratios were 3.75× and 4.12× (exponents 0.57 and 0.61).
The remaining columns use 512 sites with forced tree dispatch per
single solve of either width. Double these counts for a phased pair.
Donor updates count singleton applications across the two forward
passes and reverse pass. Mutation paths count additional opened nodes
after topology changes in both forward passes. Edge edits include
initial construction and rewinds. Replay nodes count opened nodes,
including virtual roots. Overlaps count transformed child summaries.
The fixed tree required only 1.25× as many singleton updates at the
last step versus 2.88× on the ARG. Edge maintenance dominates opening
mutation paths. Linear initialisation and block boundaries remain.

### Accuracy

Across all eight targets, 512 sites and five panels with forced tree
dispatch, the largest absolute differences from upstream were 4.24e-12
for allele probabilities, 1.30e-11 for genotypes, 8.41e-13 for phase
links, 8.34e-12 for normalisers and 2.56e-12 for log likelihood. All
hard haplotypes matched. No numerical fallback occurred. No donor
coalescing or additional numerical approximation was used.

| Haplotypes | Phased dosage RMSE | Diploid dosage RMSE | Switches |
|---:|---:|---:|---:|
| 10 | .32043 | .32528 | 18 |
| 100 | .21599 | .21699 | 12 |
| 1,000 | .14120 | .14059 | 8 |
| 10,000 | .09838 | .11244 | 2 |
| 100,000 | .07846 | .11681 | 2 |

A fixed 1,024-site replay block failed on the full 100,000 panel.
The operation log exceeded 1 GiB even though the 512-site prefix
needed only 468 MiB of reserved log capacity for rank four and 27 MiB
per phased solve. The first pass now counts edits and splits blocks
early at 512 MiB estimated log size. This leaves space for a dense
final batch of intervening edges.

### Full chromosome after adaptive checkpointing

All eight held-out pairs at each size, 141,504 sites per target, 28,402
typed. The table gives mean wall / CPU seconds per target, peak process
RSS in MiB, pooled masked dosage RMSE (904,816 genotypes) and diploid
switch count over 69,007 links. The first 100,000 target was instrumented
for operation counts. The remaining targets used normal dispatch. Runs
shared the VM, so wall time depends on other memory traffic.

| Haplotypes | Phased s | Diploid s | Phased / diploid MiB | Phased / diploid RMSE | Switches |
|---:|---:|---:|---:|---:|---:|
| 10 | .14 / .14 | .24 / .24 | 200 / 187 | .27862 / .28030 | 4,646 |
| 100 | .62 / .59 | 1.32 / 1.26 | 308 / 280 | .15330 / .15830 | 2,371 |
| 1,000 | 4.56 / 4.40 | 10.99 / 10.91 | 713 / 559 | .10175 / .10513 | 712 |
| 10,000 | 38.40 / 38.39 | 119.84 / 119.58 | 1,174 / 1,707 | .05362 / .05545 | 76 |
| 100,000 | 250.86 / 250.67 | 638.20 / 637.61 | 2,845 / 5,334 | .02695 / .02700 | 6 |

The final tenfold step took 6.53× phased and 5.33× diploid, corresponding
to empirical exponents of 0.82 and 0.73. This includes smoothing, block
replay and all checkpoint work. The previous tenfold step crossed the
dispatch threshold and took 8.42× and 10.90× respectively. The observed
sublinear growth on the largest panels is specific to these ARGs.

#### Matched comparisons with upstream

For full diploid comparisons use PR 49's measured solve times and saved
dosage and phase arrays at the same revision. The largest panel has four
upstream targets. For phased comparisons use the separate upstream build.
At 10,000, upstream averaged 66.53 s phased and 173.59 s diploid for the
eight pairs (speedups 1.73× and 1.45×). The largest phased probability
difference was 2.25e-12 and dosage differed by at most 1.97e-12.

At 100,000, the first pair took 284.06 s phased versus 859.60 s upstream
(3.03×). Peak RSS was 2,830 versus 4,930 MiB. The maximum absolute
differences were 1.82e-11 for probabilities and 1.13e-11 for normalisers.
The first four diploids averaged 662.65 versus 3,917.54 s (5.91×).
Maximum dosage drift was 1.40e-11. These comparisons cover the available
full-length reference subset. The shorter differential test covers every
target and all returned arrays.

Two phase links changed on the 10,000 panel (zero-based targets 2 and 5),
reducing switches from 78 to 76. Three changed on the 100,000 panel
(targets 0, 1 and 3). Every changed link had branch probability within
2.3e-16 of one half. One flipped decision reverses labels downstream,
so hard haplotypes can differ at many sites despite tiny probability
changes. The solver still uses the same decision threshold.

#### Replay costs

The first target at 100,000 required 166,662,137 singleton updates,
130,928,894 edge edits and 59,664,988 replay nodes per solve. Both
forward passes together opened 118,791,460 nodes for topology and
538,516 additional nodes for mutations. The rank-four run transformed
191,046,325 child overlap matrices and spent 158.46 CPU seconds moving
trees. The corresponding figures per phased haplotype were 184,535,117
and about 40 seconds. Checkpoint rows occupied 2,265,886,512 bytes for
diploid and 399,351,008 for phased. Reserved log space peaked at
735,427,816 and 145,217,104 bytes respectively. None of these three
instrumented full solves fell back. The measured edge costs and linear
checkpoint passes limit further scaling even when mutation paths are short.
