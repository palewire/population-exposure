"""Read a catalog choice such as ``worldpop-global-1km:2020``."""

from __future__ import annotations

import re

from population_exposure.populations._sources import SOURCES, SourceSpec

_SELECTION_PATTERN = re.compile(
    r"(?P<source>[a-z0-9]+(?:-[a-z0-9]+)*):(?P<year>[0-9]{4}|latest)"
)


def looks_like_selection(value: str) -> bool:
    """Return True if the text looks like a catalog choice.

    Args:
        value: The text to check.

    Returns:
        True if the text is a known source name or has the form
        ``source-id:YYYY``. False otherwise.

    Examples:
        >>> looks_like_selection("worldpop-global-1km:2020")
        True
        >>> looks_like_selection("population.tif")
        False
    """
    return value in SOURCES or _SELECTION_PATTERN.fullmatch(value) is not None


def parse_selection(selection: str) -> tuple[SourceSpec, int]:
    """Read and check one ``source:year`` choice.

    Args:
        selection: Text such as ``"worldpop-global-1km:2020"``.

    Returns:
        The matching source and the year asked for.

    Raises:
        TypeError: If ``selection`` is not text.
        ValueError: If the text is not exactly in the form ``source-id:YYYY``, uses
            ``latest``, names a source that does not exist, or asks for a
            year the source does not have.

    Examples:
        >>> source, year = parse_selection("worldpop-global-1km:2020")
        >>> year
        2020
        >>> parse_selection("worldpop-global-1km:latest")
        Traceback (most recent call last):
            ...
        ValueError: Population selections never use 'latest'; choose an explicit year, for example 'worldpop-global-1km:2020'.
    """
    if not isinstance(selection, str):
        raise TypeError("The population choice must be text.")
    if selection.endswith(":latest"):
        raise ValueError(
            "Population selections never use 'latest'; choose an explicit year, "
            "for example 'worldpop-global-1km:2020'."
        )
    if selection in SOURCES:
        raise ValueError(
            f"Population source {selection!r} needs a year. For example, "
            f"{selection!r} + ':2020'."
        )

    match = _SELECTION_PATTERN.fullmatch(selection)
    if match is None:
        raise ValueError(
            "A population choice must look exactly like 'source-id:YYYY'. Use "
            "populations.list() to see the supported source IDs and years."
        )

    source_id = match.group("source")
    source = SOURCES.get(source_id)
    if source is None:
        available = ", ".join(sorted(SOURCES))
        raise ValueError(
            f"Unknown population source {source_id!r}. Available sources: {available}."
        )

    year = int(match.group("year"))
    if year not in source.years:
        if source.years == tuple(range(source.years[0], source.years[-1] + 1)):
            supported = f"{source.years[0]}-{source.years[-1]}"
        else:
            supported = ", ".join(str(value) for value in source.years)
        raise ValueError(
            f"{source_id!r} does not support {year}. Supported years: {supported}."
        )
    return source, year
