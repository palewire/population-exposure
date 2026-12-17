"""Read a catalog choice such as ``worldpop-global-1km:2020``."""

from __future__ import annotations

import re

from population_exposure.populations._sources import SOURCES, SourceSpec

_SELECTION_PATTERN = re.compile(
    r"(?P<source>[a-z0-9]+(?:-[a-z0-9]+)*):(?P<year>[0-9]{4}|latest)"
)
_YEAR_LIKE = re.compile(r"[a-zA-Z0-9_-]*")


def looks_like_selection(value: str) -> bool:
    """Return True if the text looks like a catalog choice.

    Args:
        value: The text to check.

    Returns:
        True for a known source name, a known source with a year-like suffix,
        or text in the form ``source-id:YYYY``. False otherwise.

    Examples:
        >>> looks_like_selection("worldpop-global-1km:2020")
        True
        >>> looks_like_selection("population.tif")
        False
    """
    source, separator, year = value.partition(":")
    if source in SOURCES and (not separator or _YEAR_LIKE.fullmatch(year)):
        return True
    return _SELECTION_PATTERN.fullmatch(value) is not None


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
        supported = _describe_years(source.years)
        raise ValueError(
            f"{source_id!r} does not support {year}. Supported years: {supported}."
        )
    return source, year


def _describe_years(years: tuple[int, ...]) -> str:
    """Write a list of years briefly, joining runs of yearly releases.

    Runs of three or more back-to-back years become a range. Other years are
    listed one by one, so five-year epochs stay readable.

    Args:
        years: The supported years, in order.

    Returns:
        A short description, such as ``"2000-2024, 2026"``.

    Examples:
        >>> _describe_years((*range(2000, 2025), 2026))
        '2000-2024, 2026'
        >>> _describe_years((2000, 2005, 2010))
        '2000, 2005, 2010'
        >>> _describe_years((2019, 2020))
        '2019, 2020'
    """
    parts: list[str] = []
    start = previous = years[0]
    for year in (*years[1:], None):
        if year is not None and year == previous + 1:
            previous = year
            continue
        if previous - start >= 2:
            parts.append(f"{start}-{previous}")
        else:
            parts.extend(str(value) for value in range(start, previous + 1))
        if year is not None:
            start = previous = year
    return ", ".join(parts)
