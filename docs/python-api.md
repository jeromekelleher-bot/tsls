(sec_python_api)=

# Python API

This page documents the Python API of `tsls`. Everything is in the `tsls`
namespace.

```{eval-rst}
.. currentmodule:: tsls
```

## Summary

```{eval-rst}
.. autosummary::

    Index
    Hmm
    ViterbiMatch
    MatchingManager
    CompressedMatrix
    load_compressed_matrix
    recombination_probabilities
    read_genetic_map
    switch_odds
    recombination_probability
    mismatch_odds
    mismatch_probability
    path_threshold
    lossless_threshold
```

## Matching

```{eval-rst}
.. autoclass:: tsls.Index

.. autoclass:: tsls.Hmm
    :members: viterbi, viterbi_matrix, forward_matrix, backward_matrix

.. autoclass:: tsls.ViterbiMatch

.. autoclass:: tsls.MatchingManager
    :members: run, close

.. py:data:: MISSING_DATA
    :value: -1

    The value of missing data in a haplotype.
```

## Compressed matrices

```{eval-rst}
.. autoclass:: tsls.CompressedMatrix
    :members: log_likelihood, get_site, decode, dump

.. autofunction:: tsls.load_compressed_matrix
```

## Recombination probabilities

```{eval-rst}
.. autofunction:: tsls.recombination_probabilities

.. autofunction:: tsls.read_genetic_map
```

(sec_python_api_model)=

## The likelihood model

These functions convert between the probabilities that {class}`tsls.Hmm`
takes and the odds that the Viterbi algorithm depends on, and give
thresholds for pruning it. See {ref}`sec_likelihood_model` for the
derivations.

```{eval-rst}
.. autofunction:: tsls.switch_odds

.. autofunction:: tsls.recombination_probability

.. autofunction:: tsls.mismatch_odds

.. autofunction:: tsls.mismatch_probability

.. autofunction:: tsls.path_threshold

.. autofunction:: tsls.lossless_threshold

.. py:data:: THRESHOLD_TOLERANCE
    :value: 1e-9

    The relative error allowed in the Viterbi values, which are
    renormalised at every site, when comparing them with a threshold.
```

## Exceptions

```{eval-rst}
.. py:exception:: MatchImpossible

    No path through the tree sequence has a likelihood above zero for the
    haplotype, with the recombination and mismatch probabilities given.

.. py:exception:: LibraryError

    An error in the tsls or tskit C library.
```
