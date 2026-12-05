(sec_installation)=

# Installation

Install tsls from [PyPI](https://pypi.org/project/tsls/) with pip:

```bash
python -m pip install tsls
```

or add it to a project with uv:

```bash
uv add tsls
```

There are binary wheels for Linux, macOS and Windows. tsls needs Python
3.11 or later, and depends on [numpy](https://numpy.org) and
[tskit](https://tskit.dev/tskit).

## Installing from source

tsls is a C extension, so installing from source needs a C compiler. It
builds against the tskit C library, which is a git submodule of the
repository:

```bash
git clone --recurse-submodules https://github.com/tskit-dev/tsls.git
cd tsls
python -m pip install .
```

To install the development version directly from GitHub:

```bash
python -m pip install git+https://github.com/tskit-dev/tsls
```

See {ref}`sec_development` for setting up a development environment.
