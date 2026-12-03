"""Plain records that describe the population sources in the catalog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Acquisition = Literal["automatic", "earthdata", "manual"]
PopulationMeaning = Literal["residential", "ambient"]


@dataclass(frozen=True, slots=True)
class SourceInfo:
    """Facts about one built-in population source that do not change."""

    source_id: str
    release: str
    title: str
    publisher: str
    supported_years: tuple[int, ...]
    acquisition: Acquisition
    landing_page: str
    doi: str | None
    license: str
    citation: str
    units: str
    meaning: PopulationMeaning
    crs: str
    resolution: str
    format: str
    download_size: str
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SelectionInfo:
    """Facts about one choice of source and year, such as ``worldpop-global-1km:2020``."""

    selection: str
    source_id: str
    release: str
    year: int
    title: str
    publisher: str
    acquisition: Acquisition
    landing_page: str
    official_url: str
    doi: str | None
    license: str
    citation: str
    units: str
    meaning: PopulationMeaning
    crs: str
    resolution: str
    format: str
    download_size: str
    expected_filename: str
    notes: tuple[str, ...]
