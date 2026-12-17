# Chromosome 20 reference panel scaling

The main analysis scores the **same four diploids** at every size. The
100,000-haplotype tsls run stopped after target four. Other batches
processed eight targets. Separate [eight-target results](summary_eight.csv)
retain all the smaller comparisons and the full Beagle results. For those
scores see also [paired differences](paired_eight.csv) and
[target counts](targets_eight.csv).

![Accuracy, wall time and peak resident memory](scaling.png)

See the [Linux perf analysis](PERF.md) for a breakdown of the tsls slowdown.

## Results

At 100,000 haplotypes both methods made 2 switches across 34,265 links.
Dosage RMSE was 0.03754 for tsls and 0.03871 for Beagle. The paired
95% interval for the difference spans zero (−0.00307 to +0.00033).
At 10,000 the corresponding switch counts were 69 and 70, and
RMSE was 0.06717 and 0.07162.

At 100,000 tsls averaged 65.3 minutes per target and peaked at 5.37 GiB.
Beagle averaged 90.6 seconds including export and peaked at 3.32 GiB.
The Beagle export took 210 s for the batch. The tsls checkpoint vectors
alone at one million haplotypes would likely exceed this host's RAM,
assuming similar active-node density and 239 slots.

## Experiment

* Input from [Zenodo 7702392](https://zenodo.org/records/7702392),
  `simulated_chrom_20.ts.tsz` (MD5 `39eedfd54371bcda567f16d2d9ee3a08`).
  The full 63,025,520 bp sequence has 2,853,498 sample nodes. The first
  simulation provenance record supplies the 108.27 cM map. Missing rates at
  the ends count as zero. VCF and PLINK positions both use the simulated
  coordinate plus one.
* Shuffle whole individuals with NumPy seed 7702392 after checking the
  node pairs. Hold out the first eight diploids. Use nested prefixes of
  the remaining pairs. Each x value counts haplotypes, so 10 means five
  diploid donors. Simplification removes all target samples from each
  reference. No interval cropping or tree inference is involved.
* Keep sites segregating among the first ten donors with a single mutation
  in the joint 100,000-haplotype panel plus targets. Select each site as
  typed with probability 0.2, using the same random stream. This fixes both
  tasks across sizes. Each target has 28,402 observed unphased genotypes and
  113,102 masked genotypes. This ascertainment favours common variants and
  excludes sites discovered only in larger panels. Neither the accuracy
  nor the resource curves estimate the cost of imputing every variant at
  each size.
* tsls at `4a9a8d3` uses the simulated reference trees, rank 4,
  the conserving model and per-homolog mismatch probability 0.0005.
  The switch probability is 1 − exp(−4 Ne d / n) for map distance d
  in Morgans, n reference haplotypes and a fixed Ne of 10,000.
  This is a modelling choice. No parameters were tuned on the targets.
  tsls reuses the index and workspace and handles each target independently.
  Beagle 5.5 (27Feb25.75f) uses the same phased reference haplotypes,
  unphased targets and map, with default estimation and joint target
  processing. The comparison includes the advantage of knowing the true
  reference ARG for tsls.
* Switch error counts changes in orientation between consecutive typed
  heterozygotes per individual, divided by 34,265 total links. A global
  reversal does not affect the score. Dosage RMSE uses all 452,408 hidden
  calls. Site-centred r² is the squared pooled correlation after subtracting
  each site's four-target mean separately from observed and predicted
  dosages. This weights variable sites and avoids credit for predicting
  only between-site frequency differences. Beagle DS uses its output precision.
* The shaded intervals and `paired.csv` use the 2.5th and 97.5th
  percentiles of 10,000 paired resamples of whole targets (seed 2026).
  The latter file reports tsls minus Beagle, with switch error in percentage
  points. Centring stays fixed for r². These are descriptive intervals
  conditional on one simulation, panel, marker mask and four targets.
  They do not measure variation between independent ARGs or panels.
* Each job runs in its own process on a four-vCPU AMD
  EPYC 9R14 host with 15 GiB RAM. Jobs could overlap. Both methods have
  one inference thread, with additional JVM and I/O threads possible.
  Timings include startup, input, index creation and prediction output.
  Beagle totals add VCF export from the simplified tree sequence and take
  the larger peak RSS of the two stages. The common extraction and
  simplification step (77 s, 7.34 GiB peak), validation and scoring are
  excluded. The plots divide time by the number of processed targets,
  including all eight in each joint Beagle job. This measures amortised
  throughput. Beagle spreads its fixed costs over twice as many targets
  at 100,000, so individual latency and equal-batch speedups cannot be
  inferred. Memory is the absolute job peak. Single timings are approximate, especially for short runs.
  GNU time supplies process CPU time, wall seconds and peak MiB in
  `summary.csv`. At 10,000 haplotypes the tsls timing wrapper exited
  early, so that row uses the final Linux /proc sample of process age,
  CPU and peak RSS at 0.5 s polling resolution. At 100,000, perf sampled
  target four. A temporary debugger breakpoint saved the four completed
  predictions before the fifth inference. The included script implements
  this limit directly.
  `targets.csv` contains the per-target counts and sums used for scoring.

## Reproduction

Use Linux with GNU time, OpenJDK 21, the built tsls extension and
Python 3.12. This run used NumPy 2.5.4, tskit 1.0.4, Zarr 3.4.2 and
Matplotlib 3.11.2. The preparation script reads this archive's Zarr
columns directly to avoid loading unused metadata. Put the archive in
your home directory and the Beagle jar in a separate scratch directory
as `beagle.jar` (SHA-256
`7319f4af9638be05c18dcc1bfb8fb41a58a09293507ebf0d54617d0e40df5a70`).
The largest uncompressed reference VCF alone requires about 28 GB.

Run from the repository root with SCRATCH set to that directory.
Review runtime and memory at successive sizes before extending a run.

```bash
uv pip install -e . zarr matplotlib
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1
D="$PWD/verification/chr20"
cd "$SCRATCH"
python "$D/prepare.py"
for n in 10 100 1000 10000 100000; do
    /usr/bin/time -f '%e %M %U %S' -o tsls$n.time timeout 10h python "$D/infer.py" "$n" >tsls$n.log
    bash "$D/beagle.sh" "$n"
done
python "$D/score.py" 10 100 1000 10000 100000
python "$D/plot.py"
```

To regenerate just the plots, run `plot.py` from the directory containing
`summary.csv`.
