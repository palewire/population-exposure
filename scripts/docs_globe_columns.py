"""Build the data for the rotating heat-stress globe on the home page.

Each half-degree cell with an ambient population above 10,000 becomes one
column. Its height represents the estimate and its color shows the heat
category for each UTC day.

Two files are written. The ``.bin`` file holds the numbers the browser hands
straight to the graphics card, with no parsing: the longitude and latitude of
each column (whole numbers, in hundredths of a degree, so they take half the
space), its number of people (whole numbers rounded to three significant
digits, which compresses well), then one byte per column per day for the heat
category (255 means no value). The
``.json`` file next to it describes the layout and holds the bar chart numbers.
The bars use the same quarter-degree population grid, checked pandas merge
and heat cutoffs as the hottest day notebook. Run
``scripts/docs_globe_weather.py`` first to make the daily grids.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import population_exposure as pe

MINIMUM_PEOPLE = 10000
CELL_SIZE = 0.5
MISSING = 255
DEGREE_SCALE = 100


# Cutoffs and wording follow the Reuters Climate Monitor, as in the notebook.
# The page uses its own stronger colors; these ride along in the data file.
CATEGORIES = [
    {"label": "Little or none", "low": -np.inf, "high": 26},
    {"label": "Moderate", "low": 26, "high": 32},
    {"label": "Strong", "low": 32, "high": 38},
    {"label": "Very strong", "low": 38, "high": 46},
    {"label": "Extreme", "low": 46, "high": np.inf},
]
LEVELS = [category["high"] for category in CATEGORIES[:-1]]
COLORS = ["#fed1a8", "#fda265", "#fa6400", "#b84a00", "#5c2500"]


def category_shares(utci: pd.Series, population: pd.Series) -> list[float]:
    """Count the people in each heat category.

    Args:
        utci: Peak UTCI for each cell, in degrees Celsius.
        population: People in each cell. Missing counts add nothing.

    Returns:
        The number of people in each category, in the order of ``CATEGORIES``.

    Examples:
        >>> category_shares(pd.Series([20.0, 30.0, 50.0]), pd.Series([1.0, 2.0, 3.0]))
        [1.0, 2.0, 0.0, 0.0, 3.0]
    """
    people = []
    for category in CATEGORIES:
        inside = (utci >= category["low"]) & (utci < category["high"])
        people.append(float(population[inside].sum()))
    return people


def classify(
    utci: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, cells: pd.DataFrame
) -> np.ndarray:
    """Find each column's heat category from one day's grid.

    Args:
        utci: Latitude by longitude peak UTCI, in degrees Celsius.
        latitude: Latitude of each row of ``utci``.
        longitude: Longitude of each column of ``utci``.
        cells: The columns, with ``longitude`` and ``latitude``. They may be in
            any order and need not touch every grid cell.

    Returns:
        One byte per column: 0 to 4 for the heat category, in the order of
        ``CATEGORIES``, or 255 where the grid has no value.

    Examples:
        >>> grid = np.array([[20.0, 30.0], [np.nan, 46.0]])
        >>> cells = pd.DataFrame({"longitude": [0.5, 0.0], "latitude": [0.0, 1.0]})
        >>> classify(grid, np.array([1.0, 0.0]), np.array([0.0, 0.5]), cells).tolist()
        [4, 0]
    """
    lon_index = pd.Series(np.arange(len(longitude)), index=longitude.round(2))
    lat_index = pd.Series(np.arange(len(latitude)), index=latitude.round(2))
    values = utci[
        lat_index.reindex(cells["latitude"].round(2)).to_numpy(),
        lon_index.reindex(cells["longitude"].round(2)).to_numpy(),
    ]
    # Cells with no heat value get the missing marker.
    return np.where(
        np.isnan(values),
        MISSING,
        np.searchsorted(LEVELS, values, side="right"),
    ).astype(np.uint8)


def round_people(people: np.ndarray) -> np.ndarray:
    """Round people counts to three significant digits.

    Args:
        people: Number of people in each cell.

    Returns:
        The counts rounded to three significant digits. Counts under 1,000 are
        rounded to whole people.

    Examples:
        >>> round_people(np.array([13_849.0, 28_526_556.0, 412.0])).tolist()
        [13800.0, 28500000.0, 412.0]
    """
    exponent = 10 ** np.maximum(np.floor(np.log10(people)) - 2, 0)
    return np.round(people / exponent) * exponent


def pack(cells: pd.DataFrame, categories: list[np.ndarray]) -> np.ndarray:
    """Lay out the columns as bytes for the browser.

    Args:
        cells: One row per column, with ``longitude`` (0 to 360 or -180 to 180),
            ``latitude`` and ``population``.
        categories: One array of heat category numbers per day, one entry per
            column, with 255 for no value.

    Returns:
        Bytes in this order: longitude and latitude of every column as whole
        hundredths of a degree (16-bit, longitude wrapped to -180 to 180),
        people (32-bit, rounded to three significant digits), then each day's
        category bytes.

    Examples:
        >>> cells = pd.DataFrame(
        ...     {"longitude": [190.0], "latitude": [10.5], "population": [12_345.0]}
        ... )
        >>> packed = pack(cells, [np.array([2], dtype=np.uint8)])
        >>> packed.tobytes()[:4] == np.array([-17000, 1050], "<i2").tobytes()
        True
        >>> len(packed)
        9
    """
    longitude = np.where(
        cells["longitude"] > 180, cells["longitude"] - 360, cells["longitude"]
    )
    positions = np.round(np.column_stack([longitude, cells["latitude"]]) * DEGREE_SCALE)
    rounded = round_people(cells["population"].to_numpy())
    return np.concatenate(
        [
            positions.astype("<i2").ravel().view(np.uint8),
            rounded.astype("<u4").view(np.uint8),
            *categories,
        ]
    )


def main() -> None:
    """Write the columns file.

    Raises:
        FileNotFoundError: If the folder has no daily UTCI grids.
        ValueError: If a weather cell has no population grid match or the
            day has no population in any heat category.

    Examples:
        >>> main()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weather", type=Path, help="Folder from docs_globe_weather.py")
    parser.add_argument("output", type=Path, help="Name of the .json file to write")
    args = parser.parse_args()
    files = sorted(args.weather.glob("utci-*.npz"))
    if not files:
        raise FileNotFoundError(f"No utci-*.npz files in {args.weather}")
    landscan = pe.populations.download("landscan-global:2024", offline=True)
    people = pe.sum_population_to_grid(
        landscan,
        cell_size=CELL_SIZE,
        longitude_range=pe.LongitudeRange.STARTS_AT_ZERO,
    )
    fine = pe.sum_population_to_grid(
        landscan,
        cell_size=0.25,
        longitude_range=pe.LongitudeRange.STARTS_AT_ZERO,
    )
    cells = people[people["population"] > MINIMUM_PEOPLE][
        ["longitude", "latitude", "population"]
    ].reset_index(drop=True)
    categories = []
    dates = []
    day_people = []
    day_shares = []
    for path in files:
        with np.load(path) as grid:
            utci = grid["utci"]
            latitude = grid["latitude"]
            longitude = grid["longitude"]
        dates.append(path.stem.removeprefix("utci-"))
        # The bars use the finer grid, with the notebook's cutoffs.
        lon, lat = np.meshgrid(longitude, latitude)
        heat = pd.DataFrame(
            {
                "longitude": lon.ravel(),
                "latitude": lat.ravel(),
                "utci_max_c": utci.ravel(),
            }
        )
        exposed = heat.merge(
            fine,
            on=["longitude", "latitude"],
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        if (exposed["_merge"] != "both").any():
            raise ValueError(
                f"{path.name}: Some weather cells have no population grid match."
            )
        categories.append(classify(utci, latitude, longitude, cells))
        counts = category_shares(exposed["utci_max_c"], exposed["population"])
        total = sum(counts)
        if total == 0:
            raise ValueError(f"{path.name}: No population in any heat category.")
        day_people.append(counts)
        day_shares.append([count / total for count in counts])
    count = len(cells)
    binary = pack(cells, categories)
    payload = {
        "cell_count": count,
        "missing": MISSING,
        "degree_scale": DEGREE_SCALE,
        "dates": dates,
        "categories": [
            {"label": c["label"], "color": color}
            for c, color in zip(CATEGORIES, COLORS, strict=True)
        ],
        "people": day_people,
        "shares": day_shares,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    binary_path = args.output.with_suffix(".bin")
    binary_path.write_bytes(binary.tobytes())
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    print(
        f"{count} columns; wrote {binary_path} ({binary_path.stat().st_size / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
