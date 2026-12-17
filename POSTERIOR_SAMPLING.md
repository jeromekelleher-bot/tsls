# Posterior path sampling for unphased genotypes

## Goal and scope

Given a fixed donor tree sequence and one unphased biallelic genotype
vector, return a coherent draw of the observed phase and two copying
paths. A caller should be able to draw repeatedly, append samples to a
tree sequence and weight alternative histories using later observations.

Start from [tsls a8fa95e](https://github.com/tskit-dev/tsls/tree/a8fa95e).
The [rice prototype](https://github.com/jeromekelleher-bot/rice-arg-prototype/blob/ec19a99/experiments/cohort_thread.py)
already does this with haploid calls. In the [50-target screen](https://github.com/jeromekelleher-bot/rice-arg-prototype/blob/ec19a99/results/threading/README.md)
one window with 16 particles averaged 9.24 seconds. Sampling conditional
paths took 6.26 seconds including their forward passes, computing phase
weights took 2.70 seconds including discarded draws, and building indexes
took 0.03 seconds. These timings apply to small donor panels. Profile
again on full panels before considering an incremental index.

Keep the C kernels, reusable workspaces, Python bindings, references and
API documentation in tsls. Keep arrival order, donor eligibility, graph
edits, resampling, persistence and cohort evaluation in rice-arg-prototype.
Separate the following changes so the first two are useful independently.
All interfaces below are proposals.

## Probability contract

For observed counts g, let h and k be compatible **labelled** haplotypes
at typed sites. Leave both missing elsewhere. Write L(h) for the haploid
sum of path weights under exactly the supplied model and rates. Define

    Z(g) = sum over compatible labelled pairs of L(h) L(k).

First draw a phase pair with probability L(h)L(k)/Z(g). Then draw one
path conditional on each haplotype, using independent random streams.
This gives an exact joint draw without a donor-by-donor matrix. It also
gives a way to use an approximate phase proposal q while keeping the
conditional paths exact. The incremental log importance weight is

    log L(h) + log L(k) - log q(h,k | g).

The two conditional path probabilities cancel. For exact phase sampling
this expression equals log Z(g) for every possible draw. After compression
a single importance weight is a noisy estimate of Z on the linear scale.
Do not report its logarithm as the genotype log likelihood.

Follow [the current model conventions](docs/likelihood_model.md).
Use conserving transitions in the cohort study. The other models can
lose mass when donors disappear, so their normalisers represent sums of
weights. In particular, preserve the existing match factor for a missing
observation. The rice caller sets mismatch to zero at missing sites for
unit emission. Apply the same arrays in every pass. A disagreement at a
typed site is between the sampled observed allele and the path's copied
allele. Return both so callers can decide how to encode it.

## 1. Compute log likelihood without sampling

Propose `tsls.LogLikelihood(index, model=...).run(h, r, mu, start=0, end=None)`
returning one float with the semantics of `PathSampler.run(...).log_likelihood`.

* In [lib/hmm.c](lib/hmm.c), separate deterministic cost updates and
  normalisation in `tsls_path_sampler_process_site` from random choices.
  Keep the log sum over departing donors in `tsls_path_sampler_left_node`
  even when skipping the random reservoir. Eliminate predecessor writes,
  final donor selection, traceback and matched-allele buffers in score
  mode. Retain the inheriting-node counts used by the sums.
* Add allocation, run and free functions in [lib/tsls.h](lib/tsls.h).
  Share the internal recurrence with the sampler. Bind through
  [_tslsmodule.c](_tslsmodule.c), [matching.py](tsls/matching.py) and
  [the package exports](tsls/__init__.py). Use existing rate validation,
  error mapping, index ownership and GIL release conventions.
* Compare to the sampler and independent dense sums for every model,
  subranges, multiallelic sites, zero rates, several tree changes between
  observations and extreme probabilities. Preserve exact zero support and
  raise `MatchImpossible` for zero total mass. Check seeded paths before
  and after refactoring. The floored Forward matrix is unsuitable as the
  only reference for this test.

Switch the rice phase enumeration to this method and verify identical
phase probabilities and graph weights. Measure time and peak allocations
against scoring by discarding a path.

## 2. Draw independent paths for one haplotype

Add `PathSampler.run_many(h, r, mu, *, num_draws, seed, ...)` returning
a collection of existing Path objects and one common log likelihood.
Keep `run` and its result unchanged. Specify that draw zero matches
`run` with that seed and that requesting more draws preserves the prefix.

The current forward pass samples a departing donor, a predecessor,
a switch decision and a terminal donor. Replaying its stored links
would reproduce the same draw. Prototype two approaches on the same
inputs before committing to a storage format.

1. Share the deterministic forward costs. Keep independent reservoirs,
   source draws, switch thresholds, last-switch annotations and terminal
   links for each draw. Check whether path-specific annotations prevent
   sharing the compressed node partition. Split or store annotations
   separately where equal costs hide different histories.
2. Save deterministic forward checkpoints and replay a block at a time
   while tracing a batch of paths backwards. Conditional on the current
   donor, sample the previous donor in proportion to its filtered weight
   times the transition into the current donor. Include redraws to the
   same donor and forced redraws on discontinuities. Measure the cost
   of sampling within compressed subtrees and restoring departed mass.

Key randomness by draw, site, purpose and node where needed. Check
independence via joint frequencies of two draws, including the probability
of matching each other on a symmetric two-donor panel. Verify the same
answers across chunk sizes and worker counts. Bound temporary storage by
processing draws in chunks. Report output bytes separately, since matched
haplotypes alone scale with sites times draws.

Benchmark 1, 4, 16 and 64 draws against a loop over `run`. Include sparse
and dense observations, frequent donor turnover and long identical
stretches. Choose the simplest implementation that improves repeated
draws within the measured memory budget. Keep a loop fallback if sharing
does not pay. Only group identical queries on the same snapshot with
identical rates and model. Different particle histories need separate
calculations.

## 3. Exact diploid draws before rank reduction

Start with `DiploidPathSampler(index, model=...).run(g, r, mu, *, seed, ...)`.
Return two Paths, two rows of phased observations and the exact genotype
log likelihood. Begin with full-range calls. Keep the existing Diploid
smoother's phase decision and marginal outputs unchanged.

1. Extend [the enumerator](tests/test_diploid.py) to return labelled
   phase probabilities. Build a tiny independent reference for complete
   path pairs, including repeated mutations, missing sites and changes
   of donor set. Use the likelihood-only API and conditional haploid
   samplers for a working Python baseline.
2. In the native diploid forward pass retain each unmerged history's
   final mass and its phase choices. Sample the terminal history by
   mass. Decode its relative orientations, then randomise the global
   label swap. Count the two labellings exactly once in Z when any
   heterozygote exists. Verify whether the existing normalisation
   already accounts for this before adding a factor. With no
   heterozygotes there is one phase pair. Still draw two independent
   paths, even when the observed haplotypes coincide.
3. For H heterozygotes the history count is 2 raised to max(H−1, 0).
   Check the required rank and allocation arithmetic before expanding.
   Give exact mode an explicit resource limit and fail clearly if a
   merge would be necessary. Never silently substitute approximate
   sampling. Group repeated draws by selected haplotype for step 2.

Require agreement with enumeration for Z, phase blocks, path pairs,
posterior genotypes, adjacent and distant phase probabilities and
shared-parent events. Check global swap symmetry, impossible observations
and the identity between the exact importance weight and Z. A direct
paired donor traceback is an optional optimisation if the two conditional
haploid passes dominate.

## 4. A tractable phase proposal after merging

A merged pair of averaged donor vectors loses dependence between the
older phase and current donor pair. Choosing a discarded history by
its old mass alone does not reconstruct the exact posterior. Make the
approximation explicit with a separate proposal operation returning
the phased observations, both paths, `log_phase_probability` and
`log_importance_weight`.

* First reproduce the rice baseline. Use the smoother's adjacent phase
  probabilities with a small uniform mixture per link. Accumulate the
  log probability of every sampled choice, including the first label.
  This baseline can miss dependence across distant heterozygotes.
* Prototype a richer proposal by logging each merge's incoming history
  IDs and conditional mass fractions before averaging. Draw a final
  component, then follow these choices backwards to recover a phase
  history. Record the probability of the entire labelled phase. Prove
  that each phase has one route through the recorded choices, or sum
  all routes that produce it. Test that the resulting q sums to one.
  Measure the extra storage per heterozygote. Reuse ARG checkpoint
  replay if storing the whole log becomes expensive.
* Ensure support for every feasible phase, including histories pruned
  by zero or rounded weights. One option is a mixture with a uniform
  draw over complete labelled phases. Evaluate the full mixture
  probability even when the uniform branch generated the draw. Define
  zero-weight outcomes for proposed impossible phases. Never silently
  retry until feasible, which would change q.
* Use the two exact conditional path draws and the correction above.
  Compare ranks 1, 2, 4, 8 and an unmerged control. On tiny panels sum
  q times the weights analytically and recover Z and joint event masses.
  On larger panels report effective sample size, largest weight,
  between-seed variation and error against exact short windows.
  If weights collapse, keep the exact interface and investigate shorter
  phase blocks before promoting the approximate operation.

## Integration and decision

For each change add C tests in [lib/tests/tests.c](lib/tests/tests.c)
and Python tests alongside the matching and diploid suites. Test repeated
workspace reuse after errors and concurrent workers sharing an immutable
index. Follow [development.md](docs/development.md) for the full Python
and C suites. Include API docs, examples and a changelog entry with
each public addition.

Record revisions, seeds, compiler, panel size, rank, marker density,
workers, peak memory, CPU and wall time. Compare to the unchanged
baseline on identical queries. Separate index construction, likelihood,
phase sampling, conditional paths, materialisation and graph edits.
Repeat the [rice checks](https://github.com/jeromekelleher-bot/rice-arg-prototype/blob/ec19a99/tests/test_cohort_thread.py),
including the one-site posterior mean of 13/9, replay after resampling
and frozen single-batch equivalence. Then compare common and complementary
masks, multiple orders and larger particle counts using paired panel
differences in genotype-pair and allele-count Brier scores.

Ship the validated exact primitives independently. Keep the compressed
proposal experimental until its probability is auditable and its
effective draws per second improve over the link baseline on held-out
windows. A faster kernel alone cannot establish that cohort weighting
improves prediction.
