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
3. Check the population totals in real files. Download every source and year
   into one cache folder (`populations.download(..., cache_dir=...)`), then run
   `make release-check CACHE=<cache folder>`. It counts the world and the
   United States in every file through the package's own functions, about 30
   minutes in all. A new year needs its totals recorded first with
   `uv run python scripts/update_release_totals.py <cache folder>`.
4. Read through `CHANGELOG.md`. Move the right `Unreleased` entries into a new
   section with the version number and date.
5. Set the trial version number in `pyproject.toml`, such as `0.1.0rc2`.
6. Open a pull request for the trial release, get it reviewed, and merge it.

## Steps that need a person's clear approval

Do not do any of these without a person clearly approving them first:

1. Create a version tag or push one to GitHub.
2. Run the **Publish package** workflow to put the package on TestPyPI (a
   practice copy of the main package site).
3. Publish to PyPI (the main package site) or create a GitHub Release.

### Putting 0.1.0rc2 on TestPyPI

Once a person approves, tag the merged code as `v0.1.0rc2` and push the tag.
Then go to **Actions > Publish package > Run workflow**. Choose the `testpypi`
target and the `v0.1.0rc2` tag you just pushed. The workflow builds the package
from exactly that tag and puts it on TestPyPI.

To install the trial version, give its full version number. Do not ask for the
package by name alone:

```sh
uv venv /tmp/population-exposure-0.1.0rc2
uv pip install \
  --python /tmp/population-exposure-0.1.0rc2/bin/python \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  "population-exposure==0.1.0rc2"
```

TestPyPI already has older `population-exposure` releases. Adding `==0.1.0rc2`
makes sure you get the trial version and not one of those.
