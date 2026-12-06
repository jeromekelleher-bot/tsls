(sec_development)=

# Development

All contributions, bug reports, documentation improvements and ideas are
welcome. If you think there is anything missing, please open an
[issue](https://github.com/tskit-dev/tsls/issues) or
[pull request](https://github.com/tskit-dev/tsls/pulls) on GitHub.

See the [tskit developer documentation](https://tskit.dev/tskit/docs/stable/development.html)
for the general development workflow (git, prek, testing, documentation).

## Getting the code

tsls builds against the tskit C library, which is a git submodule:

```bash
git clone --recurse-submodules https://github.com/tskit-dev/tsls.git
```

In an existing clone, run `git submodule update --init`.

## Python tests

```bash
uv sync --group test
uv run pytest -n 4
```

`uv sync` builds the C extension. After changing C code, rebuild it with
`uv sync --group test --reinstall-package tsls`.

`tests/test_python_c.py` tests the C extension module (`_tslsmodule.c`)
through `_tsls`, without the classes in `tsls`. It runs every line of the
module apart from failures to allocate memory or to set up the module, and
the handling of a library error that is not one of those the library
returns. The "Python-C tests" job reports the coverage to Codecov with the
`c-python` flag. To see it:

```bash
CFLAGS=--coverage uv run python setup.py build_ext --inplace --force
uv run pytest tests/test_python_c.py
uvx gcovr -f _tslsmodule.c
```

Then rebuild the extension without the coverage, as above.

## C tests

The C library in `lib/` has unit tests, which need
[CUnit](https://cunit.sourceforge.net/):

```bash
uvx meson setup build lib
ninja -C build
uvx meson test -C build
```

The tests run every case in the library apart from failures to allocate
memory, and check the results against a dense implementation of the model.
To see the coverage:

```bash
uvx meson setup -Db_coverage=true build-cov lib
ninja -C build-cov test
uvx gcovr -r lib --object-directory build-cov -f 'lib/(hmm|blockalloc|err)\.c'
```

## Lint

```bash
uv run --only-group lint prek -c prek.toml run --all-files
```

## Documentation

```bash
cd docs
make
```

This writes the HTML to `docs/_build/html`. The build fails on any warning.

## Benchmarks and verification

`benchmarking/` compares the speed and memory of tsls between versions on
tsinfer and sc2ts data, and `verification/` runs statistical validations
on simulated ARGs (plots, not pass or fail tests). Each has its own
README.

## Releasing

1. Set the version and date of the release in `CHANGELOG.md`.
2. Push `main` to the `test-publish` branch, which builds the wheels and
   uploads them to [TestPyPI](https://test.pypi.org/project/tsls/). Check
   that one installs and imports in a clean environment.
3. Tag the release (for example `0.1.0a1`) and publish a GitHub release
   for the tag, which uploads the same build to PyPI.
