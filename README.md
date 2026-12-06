# tsls

tsls runs the Li and Stephens hidden Markov model on the nodes of a tskit
tree sequence. It provides Viterbi, forward and backward algorithms for
haplotype matching. The alpha API may change.

To install from a checkout with Python 3.12 or later and a C compiler:

```sh
git submodule update --init
python -m pip install .
```

[Documentation](https://tskit.dev/tsls/docs/stable/) ·
[Development](CONTRIBUTING.md) · [MIT licence](LICENSE)
