(sec_development)=

# Development

Clone with `--recurse-submodules` to include the tskit C library.

## Python tests

```sh
uv sync --group test
uv run pytest -n 4
```

After changing C code, rebuild with `uv sync --group test --reinstall-package tsls`.

## C tests

With CUnit installed, run:

```sh
uvx meson setup build lib
ninja -C build
uvx meson test -C build
```

## Documentation

Run `make -C docs` to build the manual in `docs/_build/html`.
