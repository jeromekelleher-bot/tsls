# A diploid copying model

Each homolog starts uniformly on the same fixed panel of n donors. Over
cumulative hazard d it stays with probability s = exp(−d), otherwise it
redraws uniformly, including the previous donor. This is a sample-only
model with independent transitions and a coupled observation. Reference
phase is fixed. Targets are independent conditional on the panel.

At a typed marker let p be the vector of ALT probabilities, equal to ε on
REF donors and 1−ε on ALT donors. Write q = 1−p. For observed ALT counts
0, 1, 2 the three emission matrices are qqᵀ, qpᵀ + pqᵀ and ppᵀ.
A missing call supplies a factor of one. The experiments assume the
typed genotype is fixed, with ε describing mismatch to the copied donor.
Hidden alleles equal the copied alleles. The small reference also supports
adding independent hidden-site mismatch.

## Filtering and phase

[model.py](model.py) implements the dense recursion. Applying the
transition on each axis amounts to mixing every row and column with its
mean, costing O(n²). Rescale after each emission and sum log scales.
The independent oracle enumerates both labellings of every compatible
haplotype pair and uses explicit haploid transition matrices. Including
both labellings accounts for the factor of two in absolute likelihood
when there is at least one heterozygote.

Keep an oriented matrix A with the first homolog carrying REF at the last
heterozygote seen. The ordinary filter is (A+Aᵀ)/2. At the next heterozygote
the unnormalised update is (A+Aᵀ) ⊙ qpᵀ. This change of labels preserves
the likelihood and leaves an orientation available for the next link.

By reversibility the right filter uses the same updates. At a heterozygote
combine the oriented left filter including the site with the right filter
excluding it, transported back to that coordinate. The dot products with
the right matrix and its transpose give the masses for same and opposite
orientation at the next heterozygote. Normalise these two values. An
individual marker's absolute orientation has probability 1/2 by symmetry.
Thresholding the link probabilities minimises expected switch count.
The resulting sequence can have substantial long-range phase error.

## Nonnegative factorisation

Store A as Σ wᵢ uᵢ vᵢᵀ, where each vector and the weights sum to one.
Transition and homozygous observation act independently on the vectors.
Heterozygous observation branches each component into two orientations.
The initial identical factors need only one branch. Without reduction
this represents the exact diploid recursion. At most 2^(H−1) components
are needed for H ≥ 1 heterozygotes, and one when H is zero.

* **Beam K** retains the K heaviest components after each observation.
  Old phase alternatives can occupy every slot even after their donor
  distributions have become almost identical.
* **Merge K**, for K a power of two, retains the latest log₂ K relative
  orientation bits. Upon overflow, pair components differing in the oldest
  bit, sum their weights and replace each homolog's conditional distribution
  by its weighted mean within the pair. This preserves both marginal donor
  distributions at that update. It discards their residual dependence
  within each merged group. Subsequent observations can amplify the error.
  K counts oriented products. The corresponding symmetric matrix may
  have rank up to 2K.

Both directions are reduced independently. Once reduction occurs the
two-filter predictions and forward log likelihood are approximations.
The algorithm does not provide a bound on posterior error.

## Smoothing at chromosome scale

[smooth.py](smooth.py) stores a forward checkpoint every 128 typed markers,
then replays a block at a time during the backward pass. For M markers
and block width B this uses O((B + M/B)Kn) working storage for messages.
Each filter step costs O(Kn) for merging. The benchmark includes replay.

[bridge.c](bridge.c) computes all three hidden genotype probabilities
without constructing the donor-pair matrix. For each pair of flanking
components consider both alignments of their homologs. For one homolog
let u and p be the two normalised flanking vectors. Their overlap through
the gap is s(u·p) + (1−s)/n. At a hidden site, advance both vectors to
that site and sum their products over ALT donors. Subtract this from
the overlap to obtain the REF mass. Multiply the two homologs' masses,
sum with component weights, and normalise over alignments and components.
The common factor from exchanging both labels cancels. At the ends of
the arm use a uniform message on the missing side.

The overlap costs O(K²n) per gap. Each intervening site costs O(K²)
times one plus its number of minor-allele carriers. The rice cache stores
carrier IDs and a flag indicating which allele is minor. The dense
comparison kernel expands both transitions at every hidden site.

These prototypes operate on donor arrays. A future tree implementation
could compress each individual factor using the haploid operations in
tsls. Products between factors and carrier sums would also need efficient
tree operations. The cost of the online merges and of the K² smoothing
step should be measured separately.
