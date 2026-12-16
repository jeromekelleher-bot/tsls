# Make joint imputation and phasing practical on full rice ARGs

## Assignment

Implement and benchmark the changes in tsls. The goal is the best achievable
whole-arm throughput on this VM (four logical CPUs, 15 GiB RAM, no swap).
Measure how many target-arm solves fit concurrently, time to first result
and time for the cohort. There is no fixed time target. Completing one
arm, beating an earlier timing or beating Beagle does not end the search.

Benchmark the current models on simulations and full-reference rice
windows. Choose one validated model and rank for all 50 individuals on
four complete arms. First exploit the ARG structure, then tune the
implementation. **Reserve the 200 runs for final validation.** Do not
launch a full cohort for baseline measurements or during optimisation.
First pass the [feasibility check](#cohort-feasibility-check) below.

Start from freshly fetched upstream main in both repositories. Use separate
worktrees for the unchanged tsls baseline and candidate. The starting points
reviewed here are tsls `78b95a0` and rice-arg-prototype `2e63213`. Record
the actual commits and any changes since then. Keep production C, bindings,
unit tests and API documentation in tsls. Keep the study drivers, run
manifests, compact measurements and interpretation in rice-arg-prototype.
Use the existing local data and caches in the rice checkout. Keep private
genotypes, trees, binaries and large intermediates out of Git.

## Scope and numerical accuracy

Preserve the three existing models, the requested fixed rank, merge order,
phase convention, public API and error behaviour. Keep the original ARG
and all its eligible donors as the reference problem. No arbitrary donor
caps, target-specific shortlists, reduced marker sets, silent rank changes
or new transition models. Prefer lossless grouping. Explore a restriction
only if it follows directly from ARG topology. Isolate it as a separate
experiment, explain its effect on donor mass and compare with unrestricted
inference. It cannot stand in for the unrestricted benchmark.

Minor numerical approximations are acceptable when justified by measured
benefit. First establish a double-precision reference. Set and record
absolute and relative tolerances before comparing variants, using observed
roundoff and sequence length. Aim initially for maximum absolute probability
differences below 1e-10 on short differential tests. Investigate larger
errors, including rare large deviations hidden by pooled metrics. For any
deliberate approximation, show error versus cost, document its limits and
retain a way to reproduce the unapproximated comparison. Reject systematic
accuracy loss, unstable likelihoods or unexplained phase changes.

## Establish the baseline first

1. Build both extensions with the same compiler, dependencies, submodule
   versions and release flags. Run them in separate processes with explicit
   module paths. Record the imported Python and extension paths, revision,
   build flags, hardware, available memory and thread counts. Use uv for
   Python. Start with one worker and one BLAS thread.
2. Build one reproducible driver around `tsls.Index`, `tsls.Diploid` and
   `run`. Reuse the index across targets and one algorithm per worker.
   Explicitly select the model. The API defaults to `all_nodes`. Check
   one-shot and reused results. Store inputs and baseline outputs keyed
   by input hash, model, parameters, rank and revision outside Git.
3. Profile before modifying the solver. Use counters and stage timers in
   a separate build. Confirm costs in clean, uninstrumented builds. Separate
   input loading, index construction, shared preprocessing, per-query setup,
   forward pass, checkpoint writes, replay, tree repositioning, reverse
   pass, decoding, posterior contraction and output. Avoid double counting
   replay. Record scans, active nodes, changed edges, mutation counts,
   effective ranks, bytes allocated and copied, peak live storage and
   checkpoint occupancy. Find which costs scale with all active donors at
   every site and which scale with actual changes in the ARG.
4. Reproduce the baseline on small cases, both rice intervals and simulations
   before timing larger cases. Increase the site count progressively on
   full-donor inputs. Estimate memory from actual maximum active counts,
   total nodes, reachable rank, checkpoint slots, index and outputs. Measure
   resident memory too. If the original solver cannot fit a case, record
   the limiting allocation and compare on the largest common input. Keep
   the full-sized candidate run in scope.

## Where to start in the code

Read `docs/likelihood_model.md`, `lib/tsls.h` and both algorithms in
`lib/hmm.c` together. The diploid code already uses edge differences in
`tsls_diploid_move`. The expensive part to investigate is the work that
still follows each change. `transition` visits live donors, `decode` finds
alleles across the tree, `posterior` contracts forward and backward factors
over donors, and `snapshot` copies node IDs and rows. The current replay
reserves two sets of roughly square-root-of-site-count snapshots at maximum
donor width. It already limits allocation to reachable rank.

The closest working design is the haploid `tsls_allele_probabilities_*`
code. Trace its active slots, affine updates, subtree sums, mutation marking,
rounding safeguards and snapshots. Identify common invariants and reuse
the existing index, tree traversal and helpers where they fit. Extract
small shared primitives with tests when useful. Preserve haploid performance.
Avoid duplicating the tree sequence in a second permanent index or maintaining
a parallel C++ implementation.

## Explore compression before low-level tuning

For each idea below, write down the invariant, expected cost and a
measurement that could disprove the benefit. Prototype one change at a
time, check equivalence and benchmark it against the current best. Revisit
combinations when an earlier change alters the bottleneck.

### 1. Update only the affected parts of the tree

* Reuse the index edge orders, mutation lists and active node mapping.
  Try compact slots for live factor rows and generation tags or touched
  lists for temporary state. Avoid clearing all donors just to mark the
  small set that entered. Update membership after each complete tree
  boundary. A change of parent alone preserves continuity. A donor that
  leaves and returns between sites loses continuity even if it has the
  same ID at both endpoints.
* For each factor, derive the common scale and offset applied to surviving
  donors and keep them lazy across missing sites. Materialise exceptions
  for entries, exits, emissions and frame resets. Maintain column sums
  and departure mass incrementally. Derive and test the reverse adjoint
  separately. Check first-site transitions, non-conserving mass loss,
  zero and unit rates, missing-site normalisation and cancellation on long
  stretches. Rebase or recompute when the numerical error budget requires it.
* Start with a single unchanged tree, then changing forests and finally
  arbitrary off-site boundaries. Rice happens to have site-aligned changes.
  The library must also handle intervals containing several unseen trees.

### 2. Compute posteriors from mutation subtrees

At a hidden biallelic site the expensive quantities are sums of products
of forward and backward columns over donors carrying each allele. Extend
the haploid counts, forward sums, backward sums and cross-products to
the active factor pairs. For a region with lazy values F = a f + b and
G = c g + d, the overlap is

    sum(F G) = ac sum(f g) + ad sum(f) + bc sum(g) + bd count.

This identity preserves within-region variation. Multiplying region means
would discard it. Use mutation subtrees and the whole-tree total to recover
both allele contributions. Apply nested, recurrent and back mutations in
the correct order, counting active internal nodes as donors. Keep both
phase orientations and the original mixture contractions.

Measure how much of this state should persist. A dense matrix of pair
sums at every node can cost more than it saves. Compare incremental
ancestor updates with rebuilding just the needed sums at observation or
block boundaries. Check that the prefix and suffix agree on node identity
and tree position after replay. Test sparse and mutation-rich regions.

### 3. Compress snapshots and replay

Try root rows plus deviations from parents as in haploid snapshots.
Measure actual equality and encoding overhead. Store only live columns,
weights, orientation state and enough information to restore donor identity
and numerical frames. Compare compact active snapshots when equality is
rare. Ensure restoration is independent of traversal order.

Test checkpoints at informative events with exact reconstruction of
intervening sites. Compare the current square blocks with a decreasing
block schedule that reuses released checkpoint slots, as in the
[all-node replay experiment](https://github.com/jeromekelleher/rice-arg-prototype/blob/2e63213ad600597dcefd651161e5a3e0dd172f0f/results/allnodes/README.md#replay-memory).
Measure extra traversals against saved bytes. Include high-water memory
after switching ranks and reusing a workspace. Avoid retaining both
dense and compressed storage on the fast path.

### 4. Compare exact local grouping and shared work across queries

Study the historical `lib/joint.cpp` at tsls commit `7ce0fff` and the
[rice compression experiments](https://github.com/jeromekelleher/rice-arg-prototype/blob/2e63213ad600597dcefd651161e5a3e0dd172f0f/diploid/TREE.md).
Try bounded blocks of ARG events. Group nodes that share update rules
within a block, splitting where membership, mutations or continuity
require it. Preserve multiplicities, individual residuals and forward by
backward cross-products. Compare full vectors, incremental subtree
updates, block grouping and hybrids at equal model and rank. Measure
fragmentation, partition construction, replay and memory traffic. Test
whether a direct scan wins on small or highly fragmented trees.

Amortise query-independent work over a shared read-only index. Consider
sharing edge traversal, mutation partitions and block boundaries across
targets with compatible masks. The [earlier batching study](https://github.com/jeromekelleher/rice-arg-prototype/blob/2e63213ad600597dcefd651161e5a3e0dd172f0f/diploid/FOLLOWUP.md#runtime-and-compression-on-rice)
found little benefit from sharing the event schedule alone. Charge all
new cached data to construction time and peak memory. Verify reuse with
different masks, ranks and rates, including concurrent readers.

### 5. Tune the surviving implementation

Only after investigating the structural changes, profile again. Work down
the remaining costs. Compare row layouts, contiguous scratch buffers,
fusing traversals, avoiding redundant copies and allocations, compiler
vectorisation, cache-friendly loop order and small-rank specialisation.
Keep a general rank path. Check any threading against independent workers
sharing an index. Prefer portable release builds and simple code when a
more elaborate version gives no reproducible gain. Recheck the structural
choices if tuning shifts the bottleneck.

## Verify each change

* Use `tests/reference.py`, `tests/test_diploid.py` and `lib/tests/tests.c`.
  Compare tiny cases with enumeration or dense pairs before rank reduction,
  and fixed-rank cases with the factor reference and unmodified C solver.
  Randomise trees, rates, mutation patterns and block boundaries. Exercise
  both compressed and direct paths, including their handover.
* Cover all three models, ranks 1, 2, 4, 8 and larger reachable ranks,
  no sites, empty trees, isolated nodes, polytomies, unary paths, forests,
  long missing runs, changing allele encodings, few and many heterozygotes,
  impossible observations, failed calls followed by reuse and rank changes.
  Check allocation overflow, cleanup, forward and reverse boundary ordering.
* Compare every genotype probability, dosage, phase link, phased observation,
  normalisation factor and log likelihood on common inputs. Record maxima,
  quantiles and the worst site. Check probability sums and finite values.
  Report hard link flips separately at and away from numerical ties within
  1e-10 of 0.5. A single flipped link can reverse a whole haplotype suffix.
* Run targeted tests throughout and the full Python and Meson C suites
  before delivery. Run sanitizers and leak checks, lint, and regression
  benchmarks for shared haploid code. Investigate any baseline diagnostics
  separately. Test the final production build again without instrumentation.

## Benchmark protocol

Use the [rice experiment repository](https://github.com/jeromekelleher/rice-arg-prototype/tree/2e63213ad600597dcefd651161e5a3e0dd172f0f)
for the following paths. Adapt the data loading and scoring in
`scripts/hierarchy_*.py`. The old runner invokes experimental APIs.
Use the current `Diploid.run` with per-site probabilities. Never assume
a previous hierarchy timing is a baseline for conserving.

### Simulations

* Start with development panels, then replay the 90 frozen 250 kb panels
  from `diploid/results/joint/PROTOCOL.md`. Use pan, split and mix IDs
  70–99, 128 donors, 12 excluded diploids, both true and directly inferred
  donor trees, and 25 and 100 common markers. Follow `hierarchy_sim.py`
  for input checks, mismatch 0.0005 and hazard multipliers 1 and 4.
  Exercise each model at ranks two and four on matched development inputs.
* Reproduce the rank-four conserving controls on the frozen panels. Expect
  0.165840 RMSE and 680 switches on true trees, 0.167217 and 693 on
  inferred trees, versus tuned Beagle 5.5 at 0.173736 and 864 over 42,919
  links. Investigate discrepancies before drawing performance conclusions.
  These are replays of existing seeds. Add independent seeds for stress
  testing and keep those summaries separate.
* Extend to 2 Mb, 128 and 2,048 donors, sparse and dense masks and recent
  growth using `hierarchy_transfer.py` and `hierarchy_infer.py`. Include
  constant-size controls where available. Check the inference revision and
  tree hashes since breakpoint-refined caches can have identical genotypes.
  Vary donor count, sites, tree turnover and heterozygosity independently
  where possible to identify scaling limits.

### Rice

1. Verify the four original `result.trees` files under
   `../rice-data/run/dev/` against `results/rice-arms/trees.sha256`.
   Use `hierarchy_inputs.py` to check identities, positions, exclusions,
   map coverage and Beagle caches. Check REF/ALT coding and typed counts.
   All 37,870 reference haplotypes stay in the input. Supply unphased
   counts only at matching HDRA sites and missing values elsewhere.
2. Follow `hierarchy_projected.py` for the map and scoring **without**
   calling its panel projection. For cumulative NAM map positions in cM,
   use H = 3 × 0.04 × 3,000,000 × cM / 37,870, first rho zero and
   subsequent rho = −expm1(−ΔH). Mismatch is 0.04. Preserve per-cM units
   and the original site grid. Keep parameter settings fixed between builds.
3. Sweep 2,000, 10,000 and roughly 100,000 sites in the chromosome 2 pilot
   and distal intervals. Start with targets 3 and 5, then targets 0–7.
   Compare all models and ranks two and four, using identical boundaries
   and flanking data. Track the highly heterozygous target 3 separately.
   Use these cases for paired timings. Score cropped Beagle comparisons
   only with equivalent context or mark the extra flanking data explicitly.
4. Use window timings and memory estimates to decide when a single arm
   is affordable. Then test chromosome 3 right on contrasting targets,
   followed by the largest arm, chromosome 2 right. Limit these trials
   to a few targets per arm while optimising.
   Choose the best model and rank using development accuracy, CPU and peak
   memory. Start with conserving at rank four and check what rank two saves
   and loses. Document the choice before the cohort run. Keep predictions
   independent across chromosome arms and continuous within each arm.
5. Complete the feasibility check below for the selected build and setting.

### Cohort feasibility check

**Before launching any full cohort**, record the following in the run log.

* Measure whole-arm throughput on a small sample spanning typical and
  high heterozygosity. Include target 3 as a stress case. Check each arm
  and test the intended worker count on the largest arm. Measure combined
  peak memory with the shared index and all worker workspaces resident.
* Estimate total CPU hours and elapsed time for all 200 solves. For each
  arm, add setup time once to the time for 50 targets at the measured
  concurrent throughput. Include output and account for the actual mix
  of heterozygosity. Report expected and conservative estimates, the
  planned worker count and memory headroom. Do not assume linear scaling
  with CPU count.
* State whether the estimated runtime is practical on this VM and why.
  If the run would take days, memory is tight or the estimate is unreliable,
  defer the cohort. Profile and optimise further or refine the estimate
  with a small trial, then repeat this check. If no practical configuration
  remains after exhausting the optimisation options, report the measured
  limitation and leave the cohort pending.

### Final cohort validation

Once the check passes, **run the selected setting on all 50 individuals
on all four arms** (chromosomes 2 and 3, left and right). Compare actual
throughput and memory with the forecast after the first batch. Pause and
reassess if the forecast no longer holds. Expect 200 results, 252,855,800
hidden calls and 40,848 phase links. Validate counts and resume interrupted
work by input and build hash. Expand to additional full-cohort settings
only when they resolve a material tradeoff. If a case fails, locate the
bottleneck, improve the implementation and retry. Never replace a measured
arm with a slice extrapolation.

### Reporting and iteration

Compare each change with the baseline and the best version so far. Rotate
run order, warm up, repeat representative paired trials at least three
times and increase repetitions for noisy results. Report medians and
spread. Separate cold and reused runs, instrumented and release builds,
process CPU and elapsed time, per-worker and simultaneous whole-job memory.
Measure aggregate memory without double counting shared pages. Record
one-worker latency and throughput at feasible concurrency up to four CPUs.
Include setup, inference, output and total cost for one target and the cohort.

Compare accuracy with the original solver and matched tuned unphased
Beagle 5.5. Verify cached predictions before using them. For resource
comparisons time actual Beagle jobs with the same inputs and thread budget,
reporting reference preparation separately. Reading cached predictions
does not measure inference. Report pooled dosage RMSE from summed squared
errors, switch counts and denominators, link Brier score where available,
and results by arm, mask, frequency and heterozygosity. Use paired intervals
resampling whole simulation panels or rice accessions. Rice WGS phase is
a proxy. Include tie sensitivity and results excluding target 3.

Maintain an experiment table with revision, hypothesis, workload, correctness
delta, time, peak memory, decision and next bottleneck. Retain negative
results. After each substantial improvement, reprofile and review every
remaining structural and tuning opportunity, including interactions. Continue
until each plausible avenue has a measured outcome or a specific correctness
or resource argument ruling it out, and repeated trials show no further
useful improvement beyond noise. Record any unresolved limitation honestly.

Deliver tested tsls changes, updated complexity and usage documentation,
reproducible benchmark commands and compact results in the rice repository.
Push the branches to the bot forks and open linked draft PRs against the
respective upstream repositories. Report the fastest validated settings,
what fits on the VM, costs per arm and for the cohort, accuracy versus
Beagle, remaining bottlenecks and what was pushed.
