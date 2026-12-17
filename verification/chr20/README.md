# French Canadian chromosome 20 scaling

These runs compare tsls at `f4bae1f` with Beagle 5.5. We simplified the
same simulated ARG to nested reference panels of 10, 100, 1,000, 10,000 and
100,000 haplotypes. The four targets, test sites and mask are identical
at every size and for both methods. We reran Beagle with four targets
throughout, including a separate phased run.

## Findings

At 100,000 reference haplotypes, the new diploid solve averaged
621 seconds across the same four targets, down from 3,918 seconds
at `4a9a8d3` (6.31× faster). It was slower at 10 through 1,000.
From 10,000 to 100,000 the new tsls batch time grew 5.32× for
diploid inference and 6.20× for haploid imputation.

| Task at 100,000 | Method | Masked RMSE | Time per target | With export | Peak RSS |
|---|---|---:|---:|---:|---:|
| Unphased diploid | tsls | 0.03754 | 623.1 s | 623.1 s | 5.20 GiB |
| Unphased diploid | Beagle | 0.03862 | 129.2 s | 181.9 s | 3.52 GiB |
| Phased haplotype | tsls | 0.02645 | 109.5 s | 109.5 s | 2.75 GiB |
| Phased haplotype | Beagle | 0.02725 | 28.9 s | 55.3 s | 2.69 GiB |

Table times include startup, I/O and index construction. Diploid
RMSE is for genotypes and haploid RMSE is for individual alleles.
Both point estimates favour tsls at all sizes. At 100,000 the paired
intervals for the differences include zero (diploid −0.00289 to
+0.00033, haploid −0.00202 to +0.00017). tsls made 3 switches and
Beagle 1 on 34,265 links. With so few errors and just four individuals,
the data do not establish an accuracy winner at this size.

## Joint phasing and imputation

![Diploid accuracy, time and memory](scaling.png)

## Haploid imputation

![Haploid accuracy, time and memory](haploid.png)

## Design

* The input is [Zenodo 7702392](https://zenodo.org/records/7702392),
  `simulated_chrom_20.ts.tsz` (local MD5 `39eedfd54371bcda567f16d2d9ee3a08`).
  The full 63,025,520 bp sequence has 2,853,498 sample nodes. The first
  simulation provenance record supplies the 108.27 cM map. Missing rates at
  the ends count as zero. VCF and PLINK positions both use the simulated
  coordinate plus one.
* We reused the first study's inputs. [prepare.py](prepare.py) shuffles
  whole individuals with NumPy seed 7702392 after checking the node pairs.
  It reserves eight diploids and simplifies nested prefixes of the remaining
  pairs. This run uses the first four reserved individuals. The other four
  stay excluded. Each x value counts reference haplotypes, so 10 means
  five diploid donors. No interval cropping or tree inference is involved.
* Sites must segregate among the first ten donors and have a single
  mutation in the joint 100,000-haplotype panel plus the reserved individuals.
  Each site is typed with probability 0.2 using the same random stream.
  Each target has 28,402 typed and 113,102 masked sites. This favours
  common variants and excludes sites discovered only in larger panels.
  The experiment does not estimate the cost of processing every variant
  in each panel.
* tsls uses the true reference ARG, the conserving model and per-homolog
  mismatch probability 0.0005. The switch probability is 1 − exp(−4 Ne d / n)
  for map distance d in Morgans, n reference haplotypes and a fixed Ne
  of 10,000. Beagle (27Feb25.75f) receives the same phased reference
  haplotypes and map, with default estimation. It receives the four target
  pairs jointly. tsls handles them independently with a shared index.
* For unphased calls, tsls uses the rank-four diploid model. Beagle
  receives unphased GTs and returns phased GTs and dosage DS. Switch error
  counts changes in orientation between consecutive typed heterozygotes
  per individual, divided by 34,265 total links. A global reversal has
  no effect. Dosage RMSE uses 452,408 masked genotypes.
* For known phase, tsls runs AlleleProbabilities independently on eight
  masked haplotypes. Beagle receives the same phased GTs with `ap=true`.
  Haplotype RMSE compares allele-1 probabilities with 904,816 hidden
  binary alleles, preserving homolog order. The extra diploid RMSE uses
  summed probabilities for tsls and DS for Beagle. Beagle prints rounded
  values. We check that AP1 + AP2 agrees with DS within 0.011 and that
  phased typed alleles are preserved. No phasing score applies here.
* Site-centred r² is the squared pooled correlation after subtracting
  each site's mean separately from observed and predicted values. This
  removes between-site frequency differences. Means use four diploid
  dosages or eight haploid alleles according to the task. Shading and
  [paired differences](paired.csv) show the 2.5th and 97.5th percentiles
  of 10,000 paired resamples of four whole individuals (seed 2026).
  Centring stays fixed. Differences are tsls minus Beagle. These intervals
  only describe variation across these four individuals, conditional
  on one simulation, reference panel and marker mask.
* GNU time measures process wall time, CPU time and peak resident memory
  for one batch per method, mode and panel. The host has four AMD EPYC
  9R14 vCPUs and 15 GiB RAM. Each job uses one inference thread. JVM
  and I/O threads can add CPU time. Jobs sometimes overlap.
  Inference includes startup, input, index construction and output.
  The export-inclusive figure adds the entire shared VCF export to each
  Beagle task as if run separately. Peak RSS is the larger stage peak.
  Time per target divides by four diploids or eight haplotypes. Memory
  is the full process peak. The common extraction and simplification,
  validation, and scoring are excluded. Single timings are approximate.
  Both long-running tsls launchers reported a shell parsing error after
  their final profilers finished because the script changed on disk.
  All 40 prediction archives, timing records and perf outputs were
  complete. The saved script passed shell parsing and reproduced all
  arrays exactly on a separate 10-haplotype replay in both modes.
  See [summary.csv](summary.csv), [target contributions](targets.csv)
  and the [CPU profiles](PERF.md).

## Reproduction

Use Linux with GNU time, OpenJDK 21, the built tsls extension and
Python 3.12. This run used GCC -O2, NumPy 2.5.4, tskit 1.0.4,
Zarr 3.4.2 and Matplotlib 3.11.2. Put the archive in your home directory
and Beagle in a separate scratch directory as `beagle.jar` (SHA-256
`7319f4af9638be05c18dcc1bfb8fb41a58a09293507ebf0d54617d0e40df5a70`).
The largest uncompressed reference VCF alone needs about 28 GB.

Run from the repository root with SCRATCH set to that directory. The
tsls batch script calls the [upstream driver](../arg_scaling.py).
Review projections before extending a run beyond the measured range.

```bash
uv pip install -e . zarr matplotlib
uv run --no-sync python setup.py build_ext --inplace --force
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1
D="$PWD/verification/chr20"
cd "$SCRATCH"
python "$D/prepare.py"
sizes="10 100 1000 10000 100000"
bash "$D/run.sh" diploid $sizes
bash "$D/run.sh" phased $sizes
bash "$D/beagle.sh" $sizes
python "$D/score.py" $sizes
python "$D/plot.py"
```

To regenerate just the plots, run `plot.py` from the directory containing
`summary.csv`. The two plots are also written as a single PDF.
