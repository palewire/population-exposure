"""Check world and United States population totals for every catalog file.

The ``release`` tests count real files and are skipped unless
``POPULATION_EXPOSURE_RELEASE_CACHE`` names a cache folder of downloaded files.
Run them before each release with ``make release-check``. The other tests here
check the recorded totals themselves and run with the ordinary tests.
"""

from __future__ import annotations

import pytest

from population_exposure.populations._sources import SOURCES
from tests.release_population import cache_folder, count, read_expected

EXPECTED = read_expected()
# How far a world total may drift from the file's own total. The counting is
# simple addition, so only rounding is allowed.
WORLD_TOLERANCE = 1e-9
# How far a United States total may drift from its recorded value.
US_TOLERANCE = 1e-6
# The United States has held between 3.5% and 6% of the world's people since
# 1975, in every source.
US_SHARE = (0.035, 0.06)
# Sources estimate the same year a little differently, but not by more than this.
US_AGREEMENT = 0.05
# ORNL's stated world total for LandScan Global 2024.
LANDSCAN_2024_TOTAL = 8_057_445_205


@pytest.mark.release
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("selection", sorted(EXPECTED))
def test_counts_match_the_file_and_the_record(selection: str) -> None:
    cache = cache_folder()
    if cache is None:
        pytest.skip("Set POPULATION_EXPOSURE_RELEASE_CACHE to a cache folder.")
    expected = EXPECTED[selection]
    try:
        counted = count(selection, cache)
    except ValueError as error:
        pytest.skip(f"{selection} is not in the cache: {error}")

    assert counted.sha256 == expected["sha256"], (
        f"{selection}: the cached file is not the one the totals were recorded from."
    )
    assert counted.world == pytest.approx(counted.file_total, rel=WORLD_TOLERANCE), (
        f"{selection}: {counted.world_method} counted {counted.world:,.0f} people, "
        f"but the file holds {counted.file_total:,.0f}."
    )
    assert counted.file_total == pytest.approx(
        expected["file_total"], rel=WORLD_TOLERANCE
    )
    assert counted.world_method == expected["world_method"]
    assert counted.united_states == pytest.approx(
        expected["united_states"], rel=US_TOLERANCE
    ), (
        f"{selection}: {counted.united_states:,.0f} people inside the US outline, "
        f"recorded {expected['united_states']:,.0f}."
    )


def test_every_downloadable_year_has_recorded_totals() -> None:
    recorded = {selection.split(":")[0] for selection in EXPECTED}
    for source in SOURCES.values():
        if source.source_id == "worldpop-global-1km":
            continue  # Not yet downloadable from our network; see issue #112.
        assert source.source_id in recorded, source.source_id
        missing = [
            year
            for year in source.years
            if f"{source.source_id}:{year}" not in EXPECTED
        ]
        assert not missing, f"{source.source_id} has no recorded totals for {missing}."


def test_recorded_totals_belong_to_the_known_files() -> None:
    for selection, expected in EXPECTED.items():
        source_id, year = selection.split(":")
        known = SOURCES[source_id].known_sha256_for(int(year))
        assert known == expected["sha256"], selection


def test_recorded_world_totals_match_the_counted_world() -> None:
    for selection, expected in EXPECTED.items():
        assert expected["world"] == pytest.approx(
            expected["file_total"], rel=WORLD_TOLERANCE
        ), selection


def test_landscan_2024_matches_ornl_stated_total() -> None:
    assert round(EXPECTED["landscan-global:2024"]["file_total"]) == LANDSCAN_2024_TOTAL


def test_united_states_share_of_the_world_is_plausible() -> None:
    for selection, expected in EXPECTED.items():
        share = expected["united_states"] / expected["file_total"]
        assert US_SHARE[0] <= share <= US_SHARE[1], f"{selection}: {share:.2%}"


def test_sources_agree_on_the_united_states_in_shared_years() -> None:
    by_year: dict[int, dict[str, float]] = {}
    for selection, expected in EXPECTED.items():
        source_id, year = selection.split(":")
        by_year.setdefault(int(year), {})[source_id] = expected["united_states"]
    compared = 0
    for year, totals in by_year.items():
        if len(totals) < 2:
            continue
        compared += 1
        low, high = min(totals.values()), max(totals.values())
        assert (high - low) / high <= US_AGREEMENT, f"{year}: {totals}"
    assert compared >= 5
