# Contributing

Clone the repository, move into the new folder, and install the development
tools at the exact versions the project uses:

```sh
make bootstrap
```

Run all the checks on your own computer before you open a pull request:

```sh
make verify
```

This runs the Ruff and ty code checkers, checks on dependencies and workflows,
the tests (and how much code they cover), checks on the package files, and an
example run against the built package. To run only the tests, which is faster,
use `make test`.

Before a trial release, check that the project works with the oldest versions
of its dependencies that it says it supports:

```sh
make minimum-dependency-check
```

This check uses Python 3.11. It installs the oldest allowed version of each
library the project uses directly. Then uv picks working versions of the
libraries those libraries need. The tools used only for testing are installed
separately, at their newest versions that work with Python 3.11. That way the
check tests this project and not out-of-date test tools.

Install the Git hooks that come with the project. They run checks each time you
commit:

```sh
uv run pre-commit install
```

Describe anything users can see or do in the README and in `docs/`. For changes
users will notice, add a short entry under `Unreleased` in `CHANGELOG.md`.

Right after you open a pull request, ask GitHub Copilot to review the code.
Reply to every review comment in its own thread, then mark each answered thread
as resolved. Fix every failed CI check before you call the pull request done.
