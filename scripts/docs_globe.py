"""Build the data for the rotating heat-stress globe on the home page.

For each day it makes shaded heat bands (GeoJSON) from that day's peak UTCI
grid and counts the share of LandScan 2024 people in each heat category, with
the same cutoffs and the same ``assign_population`` call as the hottest day
notebook. Run ``scripts/docs_globe_weather.py`` first to make the daily grids.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import xarray as xr

import population_exposure as pe

# Cutoffs and wording follow the Reuters Climate Monitor, as in the notebook.
# Colors are the shared orange scale from scripts/docs_charts.py.
CATEGORIES = [
    {"label": "Little or none", "low": -np.inf, "high": 26},
    {"label": "Moderate", "low": 26, "high": 32},
    {"label": "Strong", "low": 32, "high": 38},
    {"label": "Very strong", "low": 38, "high": 46},
    {"label": "Extreme", "low": 46, "high": np.inf},
]
LEVELS = [category["high"] for category in CATEGORIES[:-1]]
COLORS = ["#fed1a8", "#fda265", "#fa6400", "#b84a00", "#5c2500"]
SIMPLIFY_DEGREES = 0.1
DECIMALS = 2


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


def contour_bands(
    utci: np.ndarray, latitude: np.ndarray, longitude: np.ndarray
) -> dict:
    """Turn a global UTCI grid into shaded heat bands with isobands.

    Args:
        utci: Latitude by longitude peak UTCI, with ERA5's longitudes from 0
            to 360.
        latitude: Latitude of each row.
        longitude: Longitude of each column, from 0 up to 360.

    Returns:
        A GeoJSON feature collection with one shape per category present and
        the category's index and color in each feature's properties.

    Examples:
        >>> grid = np.array([[20.0, 20.0], [50.0, 50.0]])
        >>> bands = contour_bands(grid, np.array([1.0, 0.0]), np.array([0.0, 180.0]))
        >>> [f["properties"]["category"] for f in bands["features"]]
        [0, 1, 2, 3, 4]
    """
    # Imported here because isobands needs the GDAL Python bindings.
    import isobands

    # Put longitudes in order from -180, and repeat the first column at 180 so
    # the bands reach the edge of the map.
    wrapped = np.where(longitude >= 180, longitude - 360, longitude)
    order = np.argsort(wrapped)
    columns = utci[:, order]
    grid = xr.DataArray(
        np.concatenate([columns, columns[:, :1]], axis=1),
        dims=("y", "x"),
        coords={"x": np.append(wrapped[order], 180.0), "y": latitude},
    )
    features = []
    if not np.isfinite(utci).any():
        return {"type": "FeatureCollection", "features": features}
    bands = isobands.from_raster(grid, levels=LEVELS, crs="EPSG:4326")
    for _, band in bands.iterrows():
        index = sum(band["min_value"] >= level for level in LEVELS)
        # Each cell is drawn half a cell past its center, so trim to the world.
        shape = shapely.clip_by_rect(band.geometry, -180, -90, 180, 90)
        shape = shape.simplify(SIMPLIFY_DEGREES)
        shape = shapely.set_precision(shape, 10**-DECIMALS)
        features.append(
            {
                "type": "Feature",
                "properties": {"category": index, "color": COLORS[index]},
                "geometry": json.loads(shapely.to_geojson(shape)),
            }
        )
    return {"type": "FeatureCollection", "features": features}


def main() -> None:
    """Write the globe's data file.

    Raises:
        FileNotFoundError: If the folder has no daily UTCI grids.

    Examples:
        >>> main()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weather", type=Path, help="Folder from docs_globe_weather.py")
    parser.add_argument("output", type=Path, help="JSON file to write")
    args = parser.parse_args()
    files = sorted(args.weather.glob("utci-*.npz"))
    if not files:
        raise FileNotFoundError(f"No utci-*.npz files in {args.weather}")
    landscan = pe.populations.download("landscan-global:2024", offline=True)
    people = pe.sum_population_to_grid(
        landscan,
        cell_size=0.25,
        longitude_range=pe.LongitudeRange.STARTS_AT_ZERO,
    )
    days = []
    for path in files:
        grid = np.load(path)
        utci, latitude, longitude = grid["utci"], grid["latitude"], grid["longitude"]
        lon, lat = np.meshgrid(longitude, latitude)
        heat = pd.DataFrame(
            {
                "longitude": lon.ravel().round(2),
                "latitude": lat.ravel().round(2),
                "utci_max_c": utci.ravel(),
            }
        )
        exposed = pe.assign_population(heat, people, allow_missing_population_data=True)
        counts = category_shares(exposed["utci_max_c"], exposed["population"])
        total = sum(counts)
        date = path.stem.removeprefix("utci-")
        shares = [count / total for count in counts]
        print(date, " ".join(f"{share:.1%}" for share in shares))
        days.append(
            {
                "date": date,
                "people": counts,
                "shares": shares,
                "data": contour_bands(utci, latitude, longitude),
            }
        )
    categories = [
        {"label": c["label"], "color": color}
        for c, color in zip(CATEGORIES, COLORS, strict=True)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"categories": categories, "days": days}, separators=(",", ":"))
    )
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
