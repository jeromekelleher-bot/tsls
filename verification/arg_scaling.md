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

Use `CFLAGS="-O2 -DTSLS_ARG_STATS -DTSLS_FORCE_ARG"` on the candidate
build command for diagnostic counters including small panels. Remove
the force flag for production dispatch. To count guest instructions
within the solve, set fn to `tsls_diploid_run` or
`tsls_allele_probabilities_run` and run the matching solver.

```bash
uv run valgrind --tool=callgrind --instr-atstart=no --collect-atstart=no \
    --toggle-collect="$fn" "$PWD/.venv/bin/python" "$DRIVER" "$n" "$solver" \
    "$OUT" --data "$SCRATCH" --sites 128 --targets 1 --instrument
```

## Prefix measurements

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
