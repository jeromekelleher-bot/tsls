# Profiling the chromosome 20 solves

![CPU counters across reference panel sizes](profile.png)

## Revision comparison

The solver in `a8fa95e` skips redundant affine transformations during
subtree updates. Each profile uses the fourth individual from the
[main experiment](README.md). The diploid task uses rank four.
The phased task runs both haplotypes independently.

## Interpreting the files

* [profile.csv](profile.csv) reports user-mode counts per **pair**,
  the fourth target in both modes. Haploid counts cover two independent
  solves. The accuracy plots divide batch time by eight haplotypes, so
  they use a different denominator. These profiles exclude initial
  loading and index construction.
* [functions.csv](functions.csv) and [hotspots.csv](hotspots.csv) show
  exclusive cycle samples at or above 1% by symbol and by source line.
  Compiler inlining and sampling skid limit line-level attribution.
  CPU counters are generic perf events on this VM, not direct measures
  of memory bandwidth. Other jobs shared the host.
* [revision_comparison.csv](revision_comparison.csv) compares the new
  predictions with the stored arrays from `f4bae1f` for every individual.
  It records maximum absolute differences and counts changed phase links
  between consecutive typed heterozygotes. The distance from a tie is the
  largest absolute deviation of the new same-phase probability from 0.5
  on changed links. The new driver records indexing once per batch.
  That time is repeated in its four rows.
* Baseline [profiles](previous/f4bae1f/profile.csv) and
  [batch results](previous/f4bae1f/summary.csv) are preserved.
  See [speedup.csv](speedup.csv) for end-to-end comparisons with the
  same timing boundaries.

## Reproduction

Use the [benchmark environment](README.md#reproduction) and run from
scratch space. Linux perf 7.0.14 required elevated privileges to attach
on this host. The scripts use `sudo -n perf` for the profiler only.
They leave inference unprivileged.

For the measurements above, enable profiling in the main batches with
`PROFILE=1`. At 10,000 and 100,000, the script attaches after the third
prediction and samples until process exit, so the profile can include
final output and teardown and omit a fraction of a second at startup.
The reported solve time comes from the fourth target's log.
Smaller panels use separate replays of the same target. They pause
after index construction, attach perf stat and 199 Hz user-cycle
sampling, then resume. Measurements at 10 and 100 average six and
three solves respectively to collect enough samples.

```bash
for mode in diploid phased; do
    PROFILE=1 bash "$D/run.sh" "$mode" $sizes
    bash "$D/profile.sh" "$mode" 10 100 1000
done
python "$D/profile_summary.py" $sizes
python "$D/profile_plot.py"
```

With the earlier predictions directory and test.npz in
OLD, run `python "$D/compare.py" "$OLD" $sizes` to regenerate the
revision comparison. Raw perf recordings and large inputs stay local.
