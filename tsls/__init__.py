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
    SampledPath,
    Sweep,
    ViterbiMatch,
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
    "CompressedMatrix",
    "Hmm",
    "Index",
    "LibraryError",
    "MatchImpossible",
    "MatchingManager",
    "SampledPath",
    "Sweep",
    "ViterbiMatch",
    "__version__",
    "mismatch_odds",
    "mismatch_probability",
    "path_threshold",
    "read_genetic_map",
    "recombination_probabilities",
    "recombination_probability",
    "switch_odds",
]
