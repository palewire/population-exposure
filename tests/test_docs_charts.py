"""Tests for the homepage chart data."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from scripts import docs_charts
from scripts.docs_charts import check_counts, globe_cells


@pytest.mark.unit
def test_globe_cells_keeps_heat_threshold_zero_and_missing_distinct():
    data = pd.DataFrame(
        {
            "longitude": [0.0, 0.25, 0.5, 0.75],
            "latitude": [0.0] * 4,
            "population": [100.0, 0.0, 25.0, 5.0],
            "utci_max_c": [45.99, 46.0, np.nan, 50.0],
        }
    )
    cells = globe_cells(data, heat=True)
    assert cells[360, 720] == -1
    assert cells[360, 721] == 0
    assert np.isnan(cells[360, 722])
    assert cells[360, 723] == 5
    assert np.isnan(cells[360, 724])


@pytest.mark.unit
def test_globe_cells_keeps_missing_population_missing_at_any_heat():
    data = pd.DataFrame(
        {
            "longitude": [0.0, 0.25],
            "latitude": [0.0] * 2,
            "population": [np.nan, np.nan],
            "utci_max_c": [45.0, 50.0],
        }
    )
    cells = globe_cells(data, heat=True)
    assert np.isnan(cells[360, 720])
    assert np.isnan(cells[360, 721])


@pytest.mark.unit
@pytest.mark.parametrize("longitude", [0.1, 180.0, np.nan])
def test_globe_cells_rejects_bad_coordinates(longitude):
    data = pd.DataFrame(
        {"longitude": [longitude], "latitude": [0.0], "population": [1.0]}
    )
    with pytest.raises(ValueError, match="quarter-degree"):
        globe_cells(data)


@pytest.mark.unit
def test_globe_cells_rejects_duplicate_coordinates():
    data = pd.DataFrame(
        {"longitude": [0.0, 0.0], "latitude": [0.0, 0.0], "population": [1, 2]}
    )
    with pytest.raises(ValueError, match="duplicate"):
        globe_cells(data)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("counts", "message"),
    [
        ([1.0, -1.0], "must not be negative"),
        ([1.0, float("inf")], "must be finite"),
        (["a", 1.0], "must be numbers"),
    ],
)
def test_check_counts_rejects_bad_population_counts(
    counts: list[object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        check_counts(pd.DataFrame({"population": counts}))


@pytest.mark.unit
def test_check_counts_allows_missing_values() -> None:
    frame = pd.DataFrame({"population": [1.0, None, 0.0]})

    assert check_counts(frame) is frame


@pytest.mark.unit
def test_check_counts_rejects_true_and_false_even_with_missing_values() -> None:
    frame = pd.DataFrame({"population": [True, False, None]})

    with pytest.raises(ValueError, match="not True or False"):
        check_counts(frame)


def _run_heat_chart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    utci: pd.DataFrame,
    grid: pd.DataFrame,
    drawn: list[pd.DataFrame],
) -> None:
    """Run the heat chart command with the drawing step replaced by a recorder.

    Args:
        monkeypatch: Pytest's monkeypatch helper.
        tmp_path: Temporary folder for the CSV files.
        utci: Peak UTCI table with longitude and latitude columns.
        grid: Population grid table.
        drawn: List that receives each table the command hands to the drawing
            step. The caller owns it, so it can be read even if the command
            exits early.

    Returns:
        None.
    """
    utci.to_csv(tmp_path / "utci.csv", index=False)
    grid.to_csv(tmp_path / "grid.csv", index=False)
    monkeypatch.setattr(
        docs_charts, "globe_chart", lambda data, *a, **k: drawn.append(data)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "docs_charts",
            "heat",
            "--coast",
            str(tmp_path / "coast.zip"),
            "--utci",
            str(tmp_path / "utci.csv"),
            "--grid",
            str(tmp_path / "grid.csv"),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    docs_charts.main()


@pytest.mark.unit
def test_heat_chart_stops_before_drawing_when_a_utci_cell_has_no_population_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    utci = pd.DataFrame(
        {"longitude": [0.0, 0.25], "latitude": [0.0, 0.0], "utci_max_c": [30.0, 47.0]}
    )
    grid = pd.DataFrame({"longitude": [0.0], "latitude": [0.0], "population": [5.0]})
    drawn: list[pd.DataFrame] = []

    with pytest.raises(SystemExit):
        _run_heat_chart(monkeypatch, tmp_path, utci, grid, drawn)

    assert drawn == []
    assert "1 cells in --utci have no match" in capsys.readouterr().err


@pytest.mark.unit
def test_heat_chart_accepts_a_matched_cell_with_a_missing_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    utci = pd.DataFrame(
        {"longitude": [0.0, 0.25], "latitude": [0.0, 0.0], "utci_max_c": [30.0, 47.0]}
    )
    grid = pd.DataFrame(
        {"longitude": [0.0, 0.25], "latitude": [0.0, 0.0], "population": [5.0, None]}
    )

    drawn: list[pd.DataFrame] = []

    _run_heat_chart(monkeypatch, tmp_path, utci, grid, drawn)

    assert len(drawn) == 1
    assert drawn[0]["population"].isna().tolist() == [False, True]
    assert "_merge" not in drawn[0].columns


@pytest.mark.unit
def test_states_chart_requires_landscan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject a state chart command without a LandScan path.

    Args:
        monkeypatch: Pytest's monkeypatch helper.
        tmp_path: Temporary folder for command paths.
        capsys: Pytest's terminal output capture.
    """
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "docs_charts",
            "states",
            "--census",
            str(tmp_path / "states.zip"),
            "--output",
            str(tmp_path / "charts"),
        ],
    )

    with pytest.raises(SystemExit) as error:
        docs_charts.main()

    assert error.value.code == 2
    assert "states requires --landscan" in capsys.readouterr().err


@pytest.mark.unit
def test_states_chart_passes_landscan_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Forward the LandScan, Census, and output paths to the state charts.

    Args:
        monkeypatch: Pytest's monkeypatch helper.
        tmp_path: Temporary folder for command paths.
    """
    census = tmp_path / "states.zip"
    landscan = tmp_path / "landscan.tif"
    output = tmp_path / "charts"
    calls: list[tuple[Path, Path, Path]] = []
    monkeypatch.setattr(
        docs_charts,
        "states_charts",
        lambda census, landscan, output: calls.append((census, landscan, output)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "docs_charts",
            "states",
            "--census",
            str(census),
            "--landscan",
            str(landscan),
            "--output",
            str(output),
        ],
    )

    docs_charts.main()

    assert calls == [(census, landscan, output)]
