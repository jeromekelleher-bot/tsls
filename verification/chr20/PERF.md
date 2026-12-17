# Where tsls spends time on chromosome 20

![Per-target Linux perf counters](profile.png)

## Work per site and memory locality

Between 1,000 and 10,000 haplotypes the fourth target took 11.85 s and
169.21 s respectively, a 14.3× slowdown. The counters separate two effects.

* **9.41× more instructions.** The average number of active copying states
  per site grew from 1,988 to 19,034 (9.57×). The number of edges grew
  only 2.67×. The rank-four solver repeatedly scans active donors at
  observations and for posterior products. Even with the same markers
  and rank, each scan has nearly ten times as many rows to visit.
* **1.52× more cycles per instruction.** IPC fell from 2.97 to 1.95.
  Generic hardware cache misses per thousand instructions rose from
  2.60 to 19.07. Their product with instruction count gives 323 million
  and 22.3 billion misses respectively. The cycle ratio of 14.33×
  closely matches wall time. These counters support a locality problem.
  They cannot distinguish memory latency, bandwidth and other stalls.

Each rank-four direction has eight doubles per donor. The active forward
and backward rows alone occupy 0.24 MiB at 1,000, 2.32 MiB at 10,000 and
22.08 MiB at 100,000. Linux reports 1 MiB L2 and a shared 16 MiB L3
on this VM. These are footprint estimates. Rows are indexed by global
node ID and accessed in active-list or descendant order. A sparse subset
can touch many pages. At 100,000 the two arrays have space for 2,350,643
nodes in total per direction, with 180,867 active on average. The estimates
exclude trees, scratch space, checkpoints and cache-line alignment.

## Source locations

At 10,000, posterior evaluation accounted for 33.9% of sampled cycles,
observation updates 21.0%, transitions 12.6% and allele decoding 12.1%.
At 100,000 perf recorded 899,290 samples across the fourth target
with no lost samples. Posterior evaluation took 45.72% of sampled cycles,
observation updates 15.27%, decoding 14.05% and transitions 9.08%.
The backward load at line 6320 accounted for 26.22% and the direct
overlap at line 6391 for 9.51% of all samples.

From 10,000 to 100,000, work grew by 9.65× in instructions, while IPC
fell from 1.95 to 0.70. Together these explain the 26.8× increase in
cycles for this target. Misses per thousand instructions rose from 19.07
to 23.26. The fourth target took 4,535 s versus 3,561–3,976 s for the
first three. A concurrent workload shared the host for part of this
profile. The slowdown may include contention and profiling overhead.
Across all measured targets, amortised tsls time increased 22.5×.

In a **60 s reverse-pass window** on the running third target at 100,000,
45.9% of sampled cycles were in posterior evaluation. Of all cycle samples,
26.3% landed near the backward-row load inside the inlined
[`tsls_diploid_cross`](../../lib/hmm.c#L6320). Another 10.2% landed at
[allele lookup](../../lib/hmm.c#L283). A separate 60 s cache-miss sample
ranked the same backward-row load first (13.2%) and the
[direct overlap loop](../../lib/hmm.c#L6391) second (7.2%).
Sampling skid and compiler inlining limit instruction-level attribution.
The reverse pass includes the posterior calculation, so these percentages
apply only to this window.

**First experiments to try.** Benchmark packing live donor rows into
contiguous slots while preserving node-to-slot and checkpoint mappings.
Then test accumulating both homolog overlaps for all four components in
one donor traversal in the direct path. Check dosage, phase links and
normalisation against the current solver, and compare IPC and misses at
both 10,000 and 100,000. The profiles alone cannot predict the speedup.

## Measurement details

[profile.csv](profile.csv) reports user-mode counts per target. The last
six columns are percentages of sampled cycles by symbol, excluding callees.
[hotspots.csv](hotspots.csv) lists locations at or above 1% of each
profile. Numeric labels indicate whole-target cycles. The `live` and
`misses` labels identify the two windows described above. Source lines
refer to tsls commit `4a9a8d3`. Raw perf data stays on the measurement host.

Use the [benchmark environment](README.md#reproduction) and run from
scratch space. Linux perf 7.0.14 required elevated privileges to attach
on this host. The scripts use `sudo -n perf`. They attach to an existing
process and leave the inference process unprivileged.

* `bash "$D/profile.sh" 10 100 1000 10000` pauses each replay after
  constructing the index, attaches perf stat and 199 Hz user-cycle
  sampling, then resumes. The two smallest panels average 24 and 5
  runs on the same workspace to increase sample counts. Larger panels
  use one run. These profiling replays are separate from benchmark timings.
* For 100,000, redirect infer.py stdout to `tsls100000.log` and run
  `bash "$D/profile_live.sh" PID tsls100000.log` during the third target.
  It brackets target four using two successive log updates. Polling
  and attachment introduce approximately second-scale boundary uncertainty.
* The optional window profiles used
  `sudo -n perf record -e cycles:u -F 199 --call-graph dwarf,4096 -o perf/live.data -p PID -- sleep 60`
  and `sudo -n perf record -e cache-misses:u -c 100003 -o perf/misses.data -p PID -- sleep 60`.
* Run `python "$D/profile_summary.py" 10 100 1000 10000 100000` with
  the completed sizes, then `python "$D/profile_plot.py"`.
