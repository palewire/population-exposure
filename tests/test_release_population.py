"""Check world and United States population totals for every catalog file.

The ``release`` tests count real files and are skipped unless
``POPULATION_EXPOSURE_RELEASE_CACHE`` names a cache folder of downloaded files.
Run them before each release with ``make release-check``. The other tests here
check the recorded totals themselves and run with the ordinary tests.
"""

from __future__ import annotations

import pytest

from population_exposure.populations._sources import SOURCES
from tests.release_population import (
    RELEASE_SET,
    cache_folder,
    count,
    read_expected,
    release_selections,
)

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
@pytest.mark.parametrize("selection", release_selections(EXPECTED))
def test_counts_match_the_file_and_the_record(selection: str) -> None:
    cache = cache_folder()
    if cache is None:
        pytest.skip("Set POPULATION_EXPOSURE_RELEASE_CACHE to a cache folder.")
    expected = EXPECTED[selection]
    # Once a cache is named, every recorded file must be in it and must count
    # cleanly. A missing file or a counting error fails the check, so the
    # release gate never passes without looking at the files.
    counted = count(selection, cache)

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


def test_the_release_set_is_recorded_and_covers_every_source() -> None:
    assert set(RELEASE_SET) <= set(EXPECTED)
    recorded_sources = {selection.split(":")[0] for selection in EXPECTED}
    assert {selection.split(":")[0] for selection in RELEASE_SET} == recorded_sources


def test_every_catalog_year_is_recorded_or_explicitly_deferred() -> None:
    # Only the 2020 WorldPop artifact has been verified for the release checks.
    deferred = {f"worldpop-global-1km:{year}" for year in range(2000, 2020)}
    catalog = {
        f"{source.source_id}:{year}"
        for source in SOURCES.values()
        for year in source.years
    }
    assert deferred <= catalog
    assert set(EXPECTED) == catalog - deferred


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


def _load_script():
    """Load scripts/update_release_totals.py as a module."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "update_release_totals.py"
    spec = importlib.util.spec_from_file_location("update_release_totals", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_recording_keeps_the_first_record_for_an_unchanged_file(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Small shifts cannot add up across runs, because the first record stays."""
    import json
    from dataclasses import asdict, replace

    from click.testing import CliRunner

    from tests import release_population

    record = tmp_path / "expected_totals.json"
    first = release_population.Totals(
        selection="landscan-global:2024",
        sha256="a" * 64,
        file_total=1_000_000.0,
        world=1_000_000.0,
        world_method="sum_population_to_grid",
        united_states=100_000.0,
    )
    record.write_text(json.dumps({first.selection: asdict(first)}))
    monkeypatch.setattr(release_population, "EXPECTED", record)
    shifted = replace(first, united_states=100_000.05)
    monkeypatch.setattr(release_population, "count", lambda selection, cache: shifted)
    script = _load_script()

    result = CliRunner().invoke(
        script.main, [str(tmp_path), "--only", "landscan-global:2024"]
    )

    assert result.exit_code == 0, result.output
    assert "kept the existing record" in result.output
    assert (
        json.loads(record.read_text())["landscan-global:2024"]["united_states"]
        == 100_000.0
    )

    moved = replace(first, united_states=100_500.0)
    monkeypatch.setattr(release_population, "count", lambda selection, cache: moved)
    result = CliRunner().invoke(
        script.main, [str(tmp_path), "--only", "landscan-global:2024"]
    )
    assert result.exit_code != 0
    assert "changed from 100,000 to 100,500" in result.output


def test_a_named_cache_without_the_files_fails_instead_of_skipping(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POPULATION_EXPOSURE_RELEASE_CACHE", str(tmp_path))

    try:
        with pytest.raises(ValueError, match="Offline mode"):
            test_counts_match_the_file_and_the_record("landscan-global:2024")
    except pytest.skip.Exception:
        pytest.fail("A named cache without the file was skipped instead of failing.")
