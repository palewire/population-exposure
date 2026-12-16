"""Record the world and United States totals used by the release checks.

Counts every checked file in a cache folder through the package's public
functions and writes ``tests/data/release_population/expected_totals.json``.
Run it after adding a new source or year to the catalog::

    uv run python scripts/update_release_totals.py ~/path/to/cache

It never replaces the record for a file it has already counted. A file with
the same fingerprint keeps its first record, and a different number for it
stops the script, since that would mean the package now counts differently.
"""

from __future__ import annotations

import sys
from pathlib import Path

import click

ROOT = Path(__file__).resolve().parents[1]
_TOLERANCE = 1e-6


@click.command()
@click.argument("cache", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--only", multiple=True, help="Count only these selections.")
def main(cache: Path, only: tuple[str, ...]) -> None:
    """Count the files in CACHE and record their totals.

    Args:
        cache: A cache folder made by ``populations.download()``.
        only: Selections to count, or none to count every cached file.

    Raises:
        click.ClickException: If a recorded total for the same file changed.
    """
    # The counting code lives with the tests, so the script and the checks
    # always count the same way.
    sys.path.insert(0, str(ROOT))
    from tests.release_population import (
        cached_selections,
        count,
        read_expected,
        write_expected,
    )

    existing = read_expected()
    selections = list(only) or cached_selections(cache)
    counted = []
    for selection in selections:
        totals = count(selection, cache)
        old = existing.get(selection)
        if old is not None and old["sha256"] == totals.sha256:
            for field in ("world", "united_states"):
                before, after = float(old[field]), getattr(totals, field)
                if abs(after - before) > _TOLERANCE * max(abs(before), 1.0):
                    raise click.ClickException(
                        f"{selection} {field} changed from {before:,.0f} to {after:,.0f} "
                        "for the same file. Find out why before recording it."
                    )
            # The same file keeps its first record, so small changes cannot
            # add up across many runs.
            click.echo(f"{selection}: unchanged, kept the existing record")
            continue
        counted.append(totals)
        click.echo(
            f"{selection}: world {totals.world:,.0f}, "
            f"United States {totals.united_states:,.0f}"
        )
    write_expected(counted)
    click.echo(f"Recorded {len(counted)} files.")


if __name__ == "__main__":
    main()
