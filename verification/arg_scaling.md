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
