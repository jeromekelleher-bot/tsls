# Grouping siblings in the ARG smoother

When a mutation or a topology change opens a path, the smoother pushes a
pending transform to every child and accumulates their contributions again.
A parent with hundreds of children can dominate this work even when only
one child changes. Can we bound that cost by grouping untouched children?

Compare the implementation with c3bcc60 on the same core using the same
compiler and inputs. Use fixed 100,000-site rice prefixes for validation,
with phased arrays, dense genotypes and unphased arrays. Keep tree_nodes,
the original donor states, marker masks, switch probabilities, mismatch
and rank four. Record CPU and wall time separately, peak memory and the
largest numerical differences. Check decoded phase, including near ties.
Use synthetic cases to exercise wide and narrow trees and changing edges.
These are development measurements, separate from report timings.

Any auxiliary groups must contribute zero copying states. They must not
change which nodes disappear between two sites, mutation inheritance,
the rank reduction order, or the checkpoint state seen by the backward
pass. Compare all returned arrays before interpreting speed.

## Prototype

The grouped smoother assigns edges to buckets in a single forward sweep
per solve. A parent has eight direct slots. Additional buckets hold up
to eight children each. When an edge ends its slot becomes available.
The assignment belongs to the edge for its entire lifetime, so walking
backwards restores the same partitions even when sibling order changes.

A closed bucket represents the sum and overlap of its descendants and
can carry lazy maps. An open bucket contributes no state to the allele
sums. Even a bucket holding one leaf is an internal node because its map
has to reach that leaf. The checkpoint stores only real nodes. Trees with
maximum incident degree at most eight skip the assignment sweep entirely.

The following counts come from walking the first 100,000 sites in the
forward direction. For each site, count entries in arg_order after
arg_move and arg_mark, excluding the virtual root. Open entries are
individual nodes or groups on affected paths. Closed entries are the
remaining children visited at the boundary of those paths. Mutations
and edge changes both contribute. This traversal is independent of the
observation vector. Counts are millions of entries per forward pass.

| Arm | Open before | Open grouped | Closed before | Closed grouped | Total reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2L | 9.01 | 11.72 | 57.87 | 38.12 | 25.5% |
| 2R | 9.59 | 12.90 | 80.86 | 44.59 | 36.4% |

Grouping reduces work at the boundary but increases work on the paths.
The extra open entries need pushing, saving and rebuilding. A closed
group can also cost more to update than a leaf. The change in visits
therefore gives only a partial account of runtime.

## Reproducing the paired checks

Use a separate process for each build. The driver accepts the private
cache directory under rice/cache, an arm, a task and an output path.
Use the same driver with the baseline installation first, then supply
its output to the grouped build. For example, with the respective
environments selected and the same CPU affinity on Linux, run

```sh
uv run --no-sync python benchmarking/siblings.py "$cache" chr2-right-t40 imputation base.npz
uv run --no-sync python benchmarking/siblings.py "$cache" chr2-right-t40 imputation grouped.npz --compare base.npz
```

The check requires identical decoded calls and compares the full arrays
of probabilities and normalisers at absolute and relative tolerance
1e-10. The output files contain private results and must stay local.

## Timing conditions

[Paired measurements](siblings.csv) compare c3bcc60 with 083f3d5 on
an AMD EPYC 9R14 running Linux, GCC 13.3 (-O2), Python 3.12.3, NumPy
2.5.4 and tskit 1.0.4. Both extensions use tskit submodule 143cd78.
The driver takes the first paired target in stored order, using the
first homologue for phased imputation. The timer surrounds solver.run
and includes assignment of sibling groups. Loading, indexing and saving
are outside the timer. Peak RSS covers the process. Speedup is the ratio
of original to grouped wall time.

* Baseline first used CPU 46. Other workers started during grouped 2R
  phasing, so the subsequent 2L comparisons have unequal contention.
* Grouped first used the same core within each pair. The 2R and 2L dense
  pairs used CPUs 41 and 42, 3R joint used 43, imputation used 44 and
  chromosome 2 joint used 45. These cores share last-level cache with
  CPU 46. Load changed as workers finished.
* Concurrent pairs started together on distinct cores sharing a cache.
  CPUs 26–29 ran dense phasing, 34–35 ran chromosome 2 imputation and
  joint inference and 36–37 ran 3R joint. This comparison aligns load
  over most of each solve. One process can finish before the other.

Each process used one core. Other jobs were running on the host. Use
the concurrent pairs to assess speed and retain the other orders to
show sensitivity to load. For example, 2L imputation was slower with
grouping in the baseline-first series but faster in the concurrent pair.
The rows are repeated development checks on the same inputs, not
independent targets or estimates for a cohort.
