# Releasing

This project follows Semantic Versioning (a standard way to number versions) and
Keep a Changelog (a standard way to write a list of changes).

## Preparing a trial release

You can do these steps in a branch or a Git worktree (a separate working copy
of the project) without needing anyone's approval:

1. Install the development tools at the project's exact versions, then run the
   checks:

   ```sh
   make bootstrap
   make verify
   ```

   A new clone or worktree does not come with the test tools that
   `make verify` needs, such as `pytest-cov`.
2. Check for new population releases. The catalog lists each source's years
   by hand, so a new release is not picked up on its own. Look at each
   publisher's download page, especially [LandScan](https://landscan.ornl.gov/)
   (ORNL releases a new year about every year, and does not always release
   every year), and add any new year to `populations/_sources.py` with its
   grid, DOI and citation, plus a test. Then download it into a cache folder
   and run `uv run python scripts/update_checksums.py <cache folder>` to add
   its fingerprint to the known list.
3. Move the appropriate `Unreleased` entries in `CHANGELOG.md` into a
   section with the candidate version and date. Choose a fresh version that
   has no Git tag and is unused on PyPI and TestPyPI. Set it in
   `pyproject.toml` and run `uv lock` to update `uv.lock`.
4. Open the release pull request, get it reviewed, and merge it. Record the
   full commit SHA on `main` that contains the approved release changes.

## Validate the exact candidate

Get explicit approval to create and push the version tag. Tag the recorded
commit as `v` followed by the version in `pyproject.toml`. Fetch the tag
from GitHub and compare its commit to the recorded SHA:

```sh
git fetch origin tag "$TAG"
test "$(git rev-parse "$TAG^{commit}")" = "$RELEASE_COMMIT"
```

Run **Actions > Publish package > Run workflow** with the tag selected and
the `check` target. The workflow checks the event commit against the tag,
compares the source, wheel and source archive versions with the tag, checks
the manifest, and runs the vector and raster examples in a clean environment
using the built wheel. Review the candidate docs artifact from the same run.
Branch and pull request documentation builds also produce preview artifacts.

From a working copy at the exact tag, run the real-file check against an
already populated local cache:

```sh
test "$(git rev-parse HEAD)" = "$RELEASE_COMMIT"
make bootstrap
make release-check CACHE=/path/to/population-cache
```

The check counts the world and the United States in seven files with
[recorded totals](tests/data/release_population/README.md): one per source,
plus the grids most unlike the rest. They are GHS-POP 1975 and 2020, GPWv4
2020, LandScan 2000, 2024 and 2026, and WorldPop 2020. It takes a few minutes.
Every year of a source goes through the same code, and quick tests on the
recorded totals for every year run with the ordinary tests.

If you need to fill the cache, use `populations.download(..., cache_dir=...)`
with your own LandScan email, primary use and sector where applicable. GPWv4
needs an Earthdata token. When you add a source or year, record its totals with
`uv run python scripts/update_release_totals.py <cache folder>`, then count
every recorded file once with `make release-check-all CACHE=<cache folder>`.
Record the release data check result with the same commit SHA in the release
pull request. GitHub Actions runs the package and docs checks. The real-file
check uses the local cache.

The source archive includes the globe's HTML, JSON and binary data, the
notebook's cached UTCI table, and the three boundary archives under
`scripts/data/`. You can unpack the candidate source archive and check those
paths before publication. Install dependencies separately when following
the reproduction steps from the unpacked archive.

## Publish the validated candidate

Get explicit approval before dispatching an upload to TestPyPI, creating a
GitHub Release, publishing to PyPI, or deploying production documentation.
Confirm that the candidate tag can use the `testpypi` or `pypi` environment
before using its publish target. The `check` target validates the artifacts
without entering a publishing environment.

### TestPyPI

In **Actions > Publish package > Run workflow**, choose the validated version
tag and the `testpypi` target. After the upload succeeds, open the exact published
version on [TestPyPI](https://test.pypi.org/project/population-exposure/#history)
and set `WHEEL_URL` to the wheel link under **Download files**. Install the
candidate from that link and resolve its dependencies from PyPI:

```sh
uv venv /tmp/population-exposure-candidate
uv pip install \
  --python /tmp/population-exposure-candidate/bin/python \
  "population-exposure @ ${WHEEL_URL}"
```

### PyPI and production documentation

After approval, publish the GitHub Release for the existing tag and confirm
that the release is public, that it is neither a draft nor a prerelease, and
that its tag still resolves to the recorded commit. The workflow runs the
candidate checks again and publishes to PyPI. Production documentation uses
the exact artifact ID recorded by the successful publishing job. The
deployment runs from `main`, verifies that job and artifact ID, and uses
the existing `docs-production` environment when `DOCS_DEPLOY_ENABLED=true`.

#### Documentation-only fixes between releases

When a documentation fix cannot wait for the next release, a maintainer can
publish the current `main` branch by hand. Only do this for text, styling or
globe changes that do not describe behavior the released package lacks. Get
approval first, as for any production deployment:

```sh
gh workflow run docs.yaml --ref main -f deploy_main=true
```

The run builds `main`, then waits for approval in the `docs-production`
environment before it uploads.
