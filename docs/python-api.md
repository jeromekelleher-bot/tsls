(sec_python_api)=

# Python API

```{eval-rst}
.. currentmodule:: tsls
```

## Running an algorithm once

Each of these functions runs an algorithm on one haplotype against a tree
sequence. It builds the {class}`tsls.Index` of the tree sequence and the
working memory of the algorithm for the one run, so to run more than one
haplotype, use the classes below.

```{eval-rst}
.. autofunction:: tsls.viterbi

.. autofunction:: tsls.viterbi_matrix

.. autofunction:: tsls.sample_path

.. autofunction:: tsls.forward

.. autofunction:: tsls.backward

.. autofunction:: tsls.allele_probabilities
```

## Matching

```{eval-rst}
.. autoclass:: tsls.Index

.. autoclass:: tsls.Viterbi(index, *, model="all_nodes")
    :members: run, run_matrix

.. autoclass:: tsls.PathSampler(index, *, model="all_nodes")
    :members: run

.. autoclass:: tsls.Path

.. autoclass:: tsls.ViterbiStats
    :members:

.. autoclass:: tsls.Forward(index, *, model="all_nodes")
    :members: run

.. autoclass:: tsls.Backward(index, *, model="all_nodes")
    :members: run

.. autoclass:: tsls.AlleleProbabilities(index, *, model="all_nodes")
    :members: run

.. autoclass:: tsls.ViterbiManager
    :members: run, close

.. py:data:: MISSING_DATA
    :value: -1

    The value of missing data in a haplotype.
```

## Compressed matrices

```{eval-rst}
.. autoclass:: tsls.CompressedMatrix
    :members: log_likelihood, get_site, decode
```

## Recombination probabilities

```{eval-rst}
.. autofunction:: tsls.recombination_probabilities

.. autofunction:: tsls.read_genetic_map
```

(sec_python_api_model)=

## The likelihood model

See {ref}`sec_likelihood_model` for the models and pruning assumptions,
and for the number of nodes that goes with each model.

```{eval-rst}
.. autofunction:: tsls.switch_odds

.. autofunction:: tsls.recombination_probability

.. autofunction:: tsls.mismatch_odds

.. autofunction:: tsls.mismatch_probability

.. autofunction:: tsls.path_threshold

.. py:data:: THRESHOLD_TOLERANCE
    :value: 1e-9

    The default relative reduction that :func:`tsls.path_threshold` applies.
```

## Exceptions

```{eval-rst}
.. py:exception:: MatchImpossible

    No path through the tree sequence has a likelihood above zero for the
    haplotype, with the recombination and mismatch probabilities given.

.. py:exception:: LibraryError

    An error in the tsls or tskit C library.
```

## Joint diploid inference (experimental)

Build an index once with the same allele coding as the target. For a
binary reference using strings "0" and "1", and an example rate of
one expected global or local refresh per megabase, use

```python
index = tsls.Index(ts, alleles=["0", "1"])
hazard = ts.sites_position * 1e-6
result = tsls.diploid(index, genotypes, hazard, mismatch=0.01)
dosage = result.dosage
```

The two homologs copy independently conditional on the reference.
An observed heterozygote admits two orientations. The calculation
retains a mixture of pairs of haploid probability vectors, orienting
the first homolog to allele zero at the last heterozygote visited in
each direction. It sums over both label alignments at a hidden site.
There is no parental label information. The default fixed rank of four keeps all
alternatives through the first three heterozygotes. Later merges
preserve each marginal but can change the joint prediction. Comparing
ranks two and four can reveal sensitivity to the approximation.

For adaptive merging set `merge_tolerance=0.001`, for example. At each
subsequent heterozygote the solver greedily merges the least costly pair
of oriented products. The cost is the L1 change in their joint donor
distribution. It equals the product of the two marginal L1 distances
times the product of the two weights divided by their sum. The solver
stops when another merge would exceed the local budget, subject to the
hard rank cap. This local budget gives no guarantee on smoothed errors.
The default `None` uses the oldest phase distinction. A tolerance of zero
still permits zero-cost merges and uses the greedy rule at the cap.

`result.reductions` records the retained rank, sum of local costs and
number of forced merges for each typed heterozygote and direction.
Zero rows indicate no reduction step, including the first anchor seen
in either direction and the unused reverse update at site zero.
The kernel still allocates vectors for the full rank cap. Reducing the
number of live components can therefore cost extra time.

The hierarchical kernel uses one refresh clock per internal node.
When it rings, a path inside that subtree redraws uniformly among all
nodes in the subtree, including its root. The clocks share a rate
chosen so the mean rate of local donor changes over uniformly sampled
donors equals the local share of the hazard. A separate global clock
can reach any active node. At each breakpoint a disappearing lineage
redraws uniformly on the new tree.

The solver groups donors between observations using edge changes and
mutations. It retains within-group differences and includes their
cross-products in posterior calculations. Checkpoint replay avoids
saving every forward message. Pass a matrix with one target per row to
share the event schedule across the batch. The return value is then a
list of results in input order. Each target has independent solver state.
The solver processes rows serially and stores the outputs of the entire
batch. Use smaller batches to limit memory on long chromosomes.

```{eval-rst}
.. autofunction:: tsls.diploid

.. autoclass:: tsls.DiploidResult
   :members:
```
