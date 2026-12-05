"""
The Li and Stephens HMM on a tree sequence.
"""

from _tsls import MISSING_DATA, LibraryError, MatchImpossible

from ._version import __version__
from .matching import (
    CompressedMatrix,
    Hmm,
    Index,
    MatchingManager,
    ViterbiMatch,
    load_compressed_matrix,
)
from .model import (
    THRESHOLD_TOLERANCE,
    lossless_threshold,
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
    "CompressedMatrix",
    "Hmm",
    "Index",
    "LibraryError",
    "MatchImpossible",
    "MatchingManager",
    "ViterbiMatch",
    "__version__",
    "load_compressed_matrix",
    "lossless_threshold",
    "mismatch_odds",
    "mismatch_probability",
    "path_threshold",
    "read_genetic_map",
    "recombination_probabilities",
    "recombination_probability",
    "switch_odds",
]
