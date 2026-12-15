"""Experimental joint phasing and imputation on biallelic reference trees."""

from dataclasses import dataclass

import numpy as np


@dataclass
class DiploidResult:
    """Posterior probabilities and a minimum expected switch count phase.

    The columns of genotype_probabilities correspond to zero, one and two
    copies of allele 1. same_phase gives the probability that consecutive
    observed heterozygotes carry allele 1 on the same homolog. haplotypes
    contains two rows of phased observed calls, with missing calls left
    missing. The first heterozygote fixes the arbitrary homolog labels.
    log_likelihood is approximate when the mixture has been reduced.
    With adaptive merging, reductions has shape (heterozygotes, 2, 3).
    Each forward and reverse row gives retained rank, cumulative local L1
    merge cost and number of over-budget merges. A zero row means no reduction
    step was needed, e.g. at the first anchor in that direction.
    With fixed ranks reductions is None.
    """

    genotype_probabilities: np.ndarray
    same_phase: np.ndarray
    haplotypes: np.ndarray
    log_likelihood: float
    reductions: np.ndarray | None = None

    @property
    def dosage(self):
        """Expected number of copies of allele 1 at each site."""
        p = self.genotype_probabilities
        return p[:, 1] + 2 * p[:, 2]


def diploid(
    index,
    genotypes,
    cumulative_hazard,
    mismatch,
    *,
    positions=None,
    model="hierarchy",
    local_fraction=None,
    rank=4,
    block_size=64,
    merge_tolerance=None,
):
    """Jointly impute and phase an unphased diploid against a tsls.Index.

    Experimental. Use biallelic sites with genotype counts 0, 1, 2 or -1
    for missing. All nodes incident to an edge are copying states. Each
    homolog independently mismatches typed alleles with probability
    mismatch (strictly between zero and one). Imputed alleles copy directly.

    Supply a cumulative redraw hazard at each site, e.g. genetic distance
    in Morgans multiplied by 4 Ne / number of reference haplotypes.
    Alternatively supply strictly increasing map positions and a matching
    vector of cumulative hazards. Values are interpolated linearly at
    sites and tree boundaries and held constant beyond the map.

    With model="hierarchy", local_fraction (default 0.5) allocates part
    of the rate to subtree refreshes scaled to unit mean departure rate.
    The rest refreshes uniformly. A disappearing donor redraws at the
    boundary. With model="conserving", redraws are uniform at the next
    site and local_fraction must be zero. Both start uniformly.

    rank (2 or 4) limits the number of oriented products per direction.
    By default the oldest phase distinction is merged by matching both
    marginals. A finite, nonnegative merge_tolerance selects greedy merging
    with this local L1 budget per heterozygote and direction. The rank cap
    takes priority. The budget does not bound smoothed posterior error.
    block_size limits events in a tile (extended to the next site with
    conserving). It changes memory and time, not the model.

    A vector returns one DiploidResult. A nonempty matrix with one target
    per row returns a list in row order. The latter shares an event schedule
    across independent runs. Requires at least one site and a nonempty
    marginal tree throughout the interval spanning the sites.
    """
    y = np.asarray(genotypes)
    single = y.ndim == 1
    if single:
        y = y[None, :]
    if (
        y.ndim != 2
        or y.shape[1] != index.ts.num_sites
        or len(y) == 0
        or y.dtype.kind not in "iu"
        or not np.isin(y, [-1, 0, 1, 2]).all()
    ):
        raise ValueError("Expected one integer genotype (-1, 0, 1 or 2) per site")
    if model not in ("conserving", "hierarchy"):
        raise ValueError("Unknown diploid model")
    if local_fraction is None:
        local_fraction = 0 if model == "conserving" else 0.5
    if positions is None:
        positions = index.ts.sites_position
    if merge_tolerance is not None:
        merge_tolerance = float(merge_tolerance)
        if not np.isfinite(merge_tolerance) or merge_tolerance < 0:
            raise ValueError("Expected a finite nonnegative merge tolerance")
    gp, links, logp, stats = index._joint(
        y.astype(np.int8),
        np.asarray(positions, dtype=float),
        np.asarray(cumulative_hazard, dtype=float),
        mismatch,
        local_fraction,
        int(model == "conserving"),
        block_size,
        rank,
        -1.0 if merge_tolerance is None else merge_tolerance,
    )
    results = [
        _decode(
            row, gp[i], links[i], float(logp[i]), None if stats is None else stats[i]
        )
        for i, row in enumerate(y)
    ]
    return results[0] if single else results


def _decode(y, gp, links, logp, stats):
    het = np.flatnonzero(y == 1)
    same = links[het[:-1]]
    phased = np.full((2, len(y)), -1, dtype=np.int8)
    phased[:, y == 0] = 0
    phased[:, y == 2] = 1
    if len(het):
        phased[0, het] = np.cumsum(np.r_[0, same < 0.5]) % 2
        phased[1, het] = 1 - phased[0, het]
    reductions = None
    if stats is not None:
        reductions = stats[het].reshape(len(het), 2, 3)
    return DiploidResult(gp, same, phased, logp, reductions)
