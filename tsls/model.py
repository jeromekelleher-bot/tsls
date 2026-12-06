"""Parameter conversions and Viterbi pruning thresholds."""

import pathlib

import numpy as np

# Relative reduction applied to computed pruning thresholds.
THRESHOLD_TOLERANCE = 1e-9


def switch_odds(recombination, num_nodes):
    """
    Return the switch odds q of a recombination probability r, the odds of
    switching to a given node rather than staying on a node:
    q = (r / n) / (1 - r + r / n), with n = num_nodes.

    :param recombination: The recombination probability, or an array of
        them.
    :param int num_nodes: The number of nodes in the tree sequence.
    :return: The switch odds, of the same shape as ``recombination``.
    """
    r = np.asarray(recombination, dtype=float)
    return (r / num_nodes) / (1 - r + r / num_nodes)


def recombination_probability(switch_odds, num_nodes):
    """
    Return the recombination probability r that gives the switch odds q,
    the inverse of :func:`tsls.switch_odds`: r = q n / (1 - q + q n), with
    n = num_nodes.

    :param switch_odds: The switch odds, or an array of them. They must be
        between 0 and 1.
    :param int num_nodes: The number of nodes in the tree sequence.
    :return: The recombination probability, of the same shape as
        ``switch_odds``.
    """
    q = np.asarray(switch_odds, dtype=float)
    if np.any(q < 0) or np.any(q > 1):
        raise ValueError("Switch odds must be between 0 and 1")
    return q * num_nodes / (1 - q + q * num_nodes)


def mismatch_odds(mismatch, num_alleles):
    """
    Return the mismatch odds e of a mismatch probability mu, the odds of
    mismatching rather than matching: e = mu / (1 - (A - 1) mu), where
    A = num_alleles.

    :param mismatch: The mismatch probability, or an array of them.
    :param num_alleles: The number of alleles, or an array of them.
    :return: The mismatch odds.
    """
    mu = np.asarray(mismatch, dtype=float)
    return mu / (1 - (np.asarray(num_alleles) - 1) * mu)


def mismatch_probability(mismatch_odds, num_alleles):
    """
    Return the mismatch probability mu that gives the mismatch odds e with
    A = num_alleles alleles, the inverse of :func:`tsls.mismatch_odds`:
    mu = e / (1 + (A - 1) e).

    :param mismatch_odds: The mismatch odds, or an array of them. They must
        not be negative.
    :param num_alleles: The number of alleles, or an array of them.
    :return: The mismatch probability.
    """
    e = np.asarray(mismatch_odds, dtype=float)
    if np.any(e < 0):
        raise ValueError("Mismatch odds must be non-negative")
    return e / (1 + (np.asarray(num_alleles) - 1) * e)


def _largest_product(odds, k):
    """
    Return the smallest product of k of the specified odds, the odds of the
    k most costly events. Scalar odds are the same at every site.
    """
    if np.ndim(odds) == 0:
        return float(odds) ** k
    if k > len(odds):
        raise ValueError("More events than sites")
    return float(np.prod(np.sort(odds)[:k]))


def path_threshold(
    num_mismatches,
    mismatch,
    num_alleles,
    *,
    num_switches=0,
    recombination=None,
    num_nodes=None,
    tolerance=THRESHOLD_TOLERANCE,
):
    """
    Compute a Viterbi prune threshold for a mismatch and switch budget.
    For constant rates this is the mismatch odds raised to num_mismatches
    times the switch odds raised to num_switches, reduced by tolerance.
    With site-specific rates the smallest odds are used for each budget.
    See :ref:`sec_likelihood_model` for the conditions on this bound.

    :param int num_mismatches: The largest number of mismatches of an
        optimal path.
    :param mismatch: The mismatch probability, or an array of them for each
        site.
    :param num_alleles: The number of alleles, or an array of them for each
        site.
    :param int num_switches: The largest number of switches of an optimal
        path.
    :param recombination: The recombination probability, or an array of
        them for each site. Needed if ``num_switches`` is not 0.
    :param int num_nodes: The number of nodes in the tree sequence. Needed
        if ``num_switches`` is not 0.
    :param float tolerance: The relative amount to reduce the threshold by.
    :return: The threshold, for the ``prune_threshold`` of
        :class:`tsls.Hmm`.
    """
    if num_mismatches < 0 or num_switches < 0:
        raise ValueError("Numbers of mismatches and switches must be >= 0")
    t = _largest_product(mismatch_odds(mismatch, num_alleles), num_mismatches)
    if num_switches > 0:
        if recombination is None or num_nodes is None:
            raise ValueError("Switches need the recombination and num_nodes")
        t *= _largest_product(switch_odds(recombination, num_nodes), num_switches)
    return t * (1 - tolerance)


def lossless_threshold(recombination, num_nodes, *, tolerance=THRESHOLD_TOLERANCE):
    """
    Return the smallest switch odds times (1 - tolerance). A node below
    the next site's switch odds cannot improve on recombination at that
    next step. Pruning can change the stored value at the current site.

    :param recombination: The recombination probability, or an array of
        them for each site.
    :param int num_nodes: The number of nodes in the tree sequence.
    :param float tolerance: The relative amount to reduce the threshold by.
    :return: The threshold, for the ``prune_threshold`` of
        :class:`tsls.Hmm`.
    """
    return float(np.min(switch_odds(recombination, num_nodes))) * (1 - tolerance)


def read_genetic_map(path, positions):
    """
    Read a HapMap-format genetic map and return the genetic position (in
    Morgans) of each of the specified physical positions.

    The file has a single header line and whitespace-separated columns:
    chromosome, position (bp), rate (cM/Mb) and cumulative map position (cM).
    Only the position and map columns are used. Genetic positions are linearly
    interpolated between map entries, with an implicit entry of 0 cM at
    position 0. Beyond the last entry the recombination rate is zero.

    :param path: The path of the genetic map.
    :param positions: An array of physical positions.
    :return: An array of the genetic position of each one, in Morgans.
    """
    map_position, map_cm = np.loadtxt(
        path, skiprows=1, usecols=(1, 3), unpack=True, ndmin=2
    )
    if len(map_position) == 0:
        raise ValueError(f"Genetic map {path} is empty")
    if np.any(np.diff(map_position) <= 0):
        raise ValueError(f"Genetic map {path} positions are not strictly increasing")
    if np.any(np.diff(map_cm) < 0):
        raise ValueError(f"Genetic map {path} map positions (cM) decrease")
    map_morgans = map_cm / 100
    if map_position[0] > 0:
        map_position = np.insert(map_position, 0, 0)
        map_morgans = np.insert(map_morgans, 0, 0)
    return np.interp(positions, map_position, map_morgans)


def recombination_probabilities(recombination_rate, positions):
    """
    Return the probability of recombination between each site and the
    previous one, given either a constant rate per unit of sequence length or
    a HapMap genetic map (see :func:`tsls.read_genetic_map`). The genetic
    distance d (Morgans) between adjacent sites is converted to the
    probability of an odd number of crossovers using Haldane's map function,
    (1 - exp(-2d)) / 2. The first site has probability 0.

    :param recombination_rate: The recombination rate per unit of sequence
        length, or the path of a genetic map.
    :param positions: An array of the position of each site.
    :return: An array of the recombination probability at each site, for
        the ``recombination`` of :class:`tsls.Hmm`.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if isinstance(recombination_rate, (str, pathlib.Path)):
        genetic_position = read_genetic_map(recombination_rate, positions)
        distance = np.diff(genetic_position)
    else:
        if recombination_rate < 0:
            raise ValueError("Recombination rate must be non-negative")
        distance = np.diff(positions) * recombination_rate
    probability = np.zeros(len(positions))
    probability[1:] = (1 - np.exp(-2 * distance)) / 2
    return probability
