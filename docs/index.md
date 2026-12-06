---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(sec_welcome)=

# Haplotype matching with tsls

tsls matches a haplotype against the nodes of a tskit tree sequence using
the Li and Stephens hidden Markov model. Internal nodes and samples can
both be copied wherever they have a parent or child.

Install from source with Python 3.12 or later and a C compiler:

```sh
git clone --recurse-submodules https://github.com/tskit-dev/tsls.git
cd tsls
python -m pip install .
```

This example creates a reference tree with a single A-to-G mutation.
The query has one integer per site, indexing the supplied allele list.
Use {data}`tsls.MISSING_DATA` for a missing allele.

```{code-cell}
import numpy as np
import tskit
import tsls

tables = tskit.Tree.generate_balanced(2).tree_sequence.dump_tables()
site = tables.sites.add_row(0.5, ancestral_state="A")
tables.mutations.add_row(site, node=0, derived_state="G")
hmm = tsls.Hmm(tables.tree_sequence(), alleles=["A", "G"])
h = np.array([1], dtype=np.int8)
match = hmm.viterbi(h, recombination=0, mismatch=0.01)
for left, right, parent in zip(match.left, match.right, match.parent):
    print(f"Copy node {parent} over [{left}, {right})")
```

Viterbi returns segments in right-to-left order. Here the query copies
node 0 over the entire interval. For likelihoods and copying probabilities,
see {ref}`sec_likelihood_model` and {ref}`sec_python_api`.
