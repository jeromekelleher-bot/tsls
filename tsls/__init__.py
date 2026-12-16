"""
The Li and Stephens HMM on a tree sequence.
"""

from _tsls import MISSING_DATA, LibraryError, MatchImpossible

from ._version import __version__
from .matching import (
    AlleleProbabilities,
    Backward,
    CompressedMatrix,
    Diploid,
    DiploidResult,
    Forward,
    Index,
    Path,
    PathSampler,
    Viterbi,
    ViterbiManager,
    ViterbiStats,
    allele_probabilities,
    backward,
    diploid,
    diploid_map,
    forward,
    sample_path,
    viterbi,
    viterbi_matrix,
)
from .model import (
    THRESHOLD_TOLERANCE,
    mismatch_odds,
    mismatch_probability,
    path_threshold,
    read_genetic_map,
    recombination_probabilities,
    recombination_probability,
    switch_odds,
)

__all__ = [
    "MISSING_DATA",
    "THRESHOLD_TOLERANCE",
    "AlleleProbabilities",
    "Backward",
    "CompressedMatrix",
    "Diploid",
    "DiploidResult",
    "Forward",
    "Index",
    "LibraryError",
    "MatchImpossible",
    "Path",
    "PathSampler",
    "Viterbi",
    "ViterbiManager",
    "ViterbiStats",
    "__version__",
    "allele_probabilities",
    "backward",
    "diploid",
    "diploid_map",
    "forward",
    "mismatch_odds",
    "mismatch_probability",
    "path_threshold",
    "read_genetic_map",
    "recombination_probabilities",
    "recombination_probability",
    "sample_path",
    "switch_odds",
    "viterbi",
    "viterbi_matrix",
]
