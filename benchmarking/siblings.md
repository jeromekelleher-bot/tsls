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
