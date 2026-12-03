# Agent guide

## Scope

This repository provides a small pandas-first library for assigning population
values to hazard rows, vector features, and raster cells. Keep runtime
dependencies limited to the current assignment stack plus narrowly justified
catalog support.

Do not add command-line tools, coordinate conversion beyond assignment,
parallel processing, plugins, or compatibility layers without a clear project
decision.

## Development

Use the `src/population_exposure/` package layout. Keep the public API limited
to the symbols exported from `population_exposure.__init__`.

```sh
make bootstrap
make check
make test
make verify
```

Add tests for behavior changes, including property tests when they express a
general rule more clearly than examples. Keep documentation and
`CHANGELOG.md` aligned with public behavior.

Use Ruff for linting and formatting, ty for static type checks, and uv for
dependency management. Do not commit build output, virtual environments,
environment files, credentials, or agent scratch files.

Never publish a package, create a tag, or create a GitHub Release without
explicit human approval.

Immediately after opening every pull request, request a GitHub Copilot code
review. Address every review comment in its thread, resolve each answered
thread, and fix all CI failures before reporting completion.

## Change Guidelines

- Write Google-style docstrings for every function, including private ones.
  Ruff checks the style and requires `Returns` and `Raises` sections when the
  code returns or raises. Also list every argument under `Args` and add an
  `Examples` section. Ruff cannot require `Examples`, but pytest runs them as
  doctests (it searches `src/`), so write them to pass. Mark ones that need
  data files or a network connection with `# doctest: +SKIP`.
