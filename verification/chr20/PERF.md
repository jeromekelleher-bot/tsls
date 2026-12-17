# Profiling the chromosome 20 solves

![CPU counters across reference panel sizes](profile.png)

## What changed

The [tree solver](../../lib/hmm.c) at `f4bae1f` handles both modes.
It maintains sums and deferred transformations on subtrees, then
replays blocks to recover intermediate states. The older diploid code
at `4a9a8d3` repeatedly scanned active donors.

The overhead of the new approach matters for small panels. At 10
haplotypes, the diploid solve retired 22.8 billion instructions versus
2.35 billion for the earlier solver. At 10,000, it retired 943 billion
versus 1,170 billion. Cache misses per thousand instructions fell
from 19.07 to 5.91 at that size. The fourth diploid's solve time went
from 169 to 137 seconds. Across all four matched targets the means
were 182 and 116 seconds.

At 10,000 the new diploid profile spent 25.4% of cycles in
`arg_apply`, 20.5% in `arg_compose` and 18.4% in `arg_cross`.
The corresponding phased run spent 12.9% in `arg_move`, 12.5% in
`arg_apply` and 11.9% in `arg_open`. The phased computation uses
one column per donor instead of the eight columns required by rank
four diploid inference. The relative costs of moving through tree
changes and updating matrix products therefore differ.

## Results at 100,000

| Fourth target | Seconds | Instructions (billions) | IPC | Misses per 1,000 instructions |
|---|---:|---:|---:|---:|
| Diploid, earlier | 4,535 | 11,292 | 0.70 | 23.26 |
| Diploid, current | 760 | 3,399 | 1.35 | 7.92 |
| Phased pair, current | 220 | 411 | 0.55 | 47.66 |

The current diploid implementation retired 3.32× fewer instructions
and completed 1.92× as many instructions per cycle. The old posterior
hotspot has been replaced by [applying subtree maps](../../lib/hmm.c#L4772)
(29.5%), composing them (15.6%) and updating overlap matrices (14.9%).
Together these account for about 60% of sampled diploid cycles.
The fourth diploid overlapped other workloads and was slower than
the first three (534–616 s). The old profile also overlapped other
workloads. Across the four targets the mean solve time fell 6.31×.

For the phased pair the largest symbol was `arg_apply` (19.6%).
From 10,000 to 100,000, instruction count grew 3.19× and IPC fell from
1.09 to 0.55 as cache misses rose from 18.46 to 47.66 per thousand
instructions. This suggests checking memory locality around the subtree
updates and checkpoint copies. Despite the higher miss rate, the pair
incurred fewer total misses than the diploid solve (19.6 vs 26.9 billion).

Across the five sizes, the largest masked dosage difference between the
two diploid implementations was below 1.4e−11. Eleven phase links
changed across all sizes, including one at 100,000. All were within
1.2e−16 of a 50% same-phase probability in the new solver.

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
* [revision_comparison.csv](revision_comparison.csv) compares four
  individually timed diploid solves with the stored results from
  `4a9a8d3`. It counts differences in phase links between consecutive
  typed heterozygotes. The distance from a tie is the largest absolute
  deviation of the new same-phase probability from 0.5 on changed links.
  [Earlier profiles](previous/profile.csv) and [batch results](previous/summary.csv)
  are preserved. Earlier batch sizes differed and Beagle jointly processed
  eight targets, so use the new Beagle runs for within-study comparisons.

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

With the earlier prediction archives, test.npz and per-target logs in
OLD, run `python "$D/compare.py" "$OLD" $sizes` to regenerate the
revision comparison. Raw perf recordings and large inputs stay local.
