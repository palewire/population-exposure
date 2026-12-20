"""Recreate the homepage maps from their original data and plotting methods."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import numpy as np
import pandas as pd
import rasterio
import shapely
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from rasterio.plot import plotting_extent
from rasterio.transform import from_bounds

import population_exposure as pe

mpl.use("Agg")
import matplotlib.pyplot as plt

# The peak heat-stress grid saved by notebooks/hottest-day-heat-stress.py, so
# the homepage and the notebook start from the same numbers.
UTCI = Path(__file__).parent.parent / "notebooks" / "data" / "utci-2024-07-22.csv.gz"

# Shared look for every homepage map. Change a value here and all maps follow.
# Colors match notebooks/style.py: grey for context, one orange for the thing
# to look at.
ORANGE_RAMP = ["#fff1e6", "#fed1a8", "#fda265", "#fa6400", "#b84a00", "#5c2500"]
OUTLINE = "#a3a3a3"
NO_DATA = "#f2f2f2"
CONTEXT = "#d9d9d9"
TEXT = "#555555"
POPULATION_CMAP = LinearSegmentedColormap.from_list("population", ORANGE_RAMP)

# Every image is the same width, so they line up and scale together when the
# page shrinks. The figure is small in inches and sharp in pixels (6.4 x 400 =
# 2560 wide), so text stays readable when a phone shrinks the image.
WIDTH = 6.4
DPI = 400
MARGIN = 0.02
LEGEND_HEIGHT = 0.8

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "axes.edgecolor": TEXT,
    }
)


def new_map(
    height: float, *, legend: bool = False
) -> tuple[plt.Figure, plt.Axes, plt.Axes | None]:
    """Start a map on the shared canvas.

    The map area has the same width in every chart. A chart with a legend is
    taller by the legend's height, so the map itself stays the same size.

    Args:
        height: Height of the map area, in inches.
        legend: Whether to leave room for a legend under the map.

    Returns:
        The figure, the map axes and the legend axes, or None without a legend.

    Examples:
        >>> fig, ax, cax = new_map(4, legend=True)
        >>> round(fig.get_figheight(), 1), cax is not None
        (4.8, True)
        >>> plt.close(fig)
    """
    extra = LEGEND_HEIGHT if legend else 0
    total = height + extra
    fig = plt.figure(figsize=(WIDTH, total), facecolor="white")
    ax = fig.add_axes((MARGIN, extra / total, 1 - 2 * MARGIN, height / total))
    ax.set_axis_off()
    cax = None
    if legend:
        cax = fig.add_axes((0.2, 0.42 / total, 0.6, 0.14 / total))
    return fig, ax, cax


def small_colorbar(
    fig: plt.Figure,
    cax: plt.Axes,
    mappable: mpl.cm.ScalarMappable,
    label: str,
    ticks: list[float] | None = None,
    tick_labels: list[str] | None = None,
) -> None:
    """Draw the small legend bar shared by every chart.

    Args:
        fig: The figure that holds the legend.
        cax: The axes to draw the legend in.
        mappable: The colors and scale to show.
        label: Text under the bar.
        ticks: Where to put tick marks. Uses automatic ticks when omitted.
        tick_labels: Text for each tick. Uses the numbers when omitted.

    Examples:
        >>> fig, ax, cax = new_map(4, legend=True)
        >>> small_colorbar(
        ...     fig,
        ...     cax,
        ...     mpl.cm.ScalarMappable(cmap=POPULATION_CMAP),
        ...     "Example",
        ... )
        >>> plt.close(fig)
    """
    bar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    if ticks is not None:
        bar.set_ticks(ticks)
    if tick_labels is not None:
        bar.set_ticklabels(tick_labels)
    bar.outline.set_visible(False)
    bar.ax.minorticks_off()
    bar.ax.tick_params(labelsize=10, length=2, pad=2)
    bar.set_label(label, fontsize=11, labelpad=3)


def save(fig: plt.Figure, path: Path) -> None:
    """Save a finished chart at the shared resolution.

    Args:
        fig: The figure to write.
        path: Image file to write.

    Examples:
        >>> save(plt.figure(), Path("chart.png"))  # doctest: +SKIP
    """
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


def states_charts(states_path: Path, ghs_pop: Path, output: Path) -> None:
    """Draw the contiguous states and their GHS-POP population estimates.

    Args:
        states_path: Census 2023 state boundary archive.
        ghs_pop: GHS-POP 2020 one-kilometer Mollweide raster.
        output: Directory for the resulting images.

    Raises:
        ValueError: If the input does not contain 48 unique contiguous states.

    Examples:
        >>> states_charts(
        ...     Path("states.zip"), Path("ghs-pop.tif"), Path(".")
        ... )  # doctest: +SKIP
    """
    states = (
        gpd.read_file(states_path)
        .query("STUSPS not in ['DC', 'PR', 'AK', 'HI']")
        .to_crs("EPSG:4326")
    )
    if len(states) != 48 or not states["NAME"].is_unique:
        raise ValueError("Expected 48 unique contiguous Census states.")
    projected = states.to_crs("EPSG:5070")
    fig, ax, _ = new_map(4.0)
    projected.plot(ax=ax, color="white", edgecolor=OUTLINE, linewidth=0.5)
    save(fig, output / "us-states-outline.png")
    # GHS-POP is stored in Mollweide, so convert the outlines to match it.
    exposed = pe.assign_population(states.to_crs("ESRI:54009"), ghs_pop)
    exposed = exposed.assign(millions=exposed.population / 1_000_000)
    fig, ax, cax = new_map(4.0, legend=True)
    norm = mpl.colors.Normalize(0, exposed.millions.max())
    exposed.to_crs("EPSG:5070").plot(
        ax=ax,
        column="millions",
        cmap=POPULATION_CMAP,
        vmin=norm.vmin,
        vmax=norm.vmax,
        edgecolor=OUTLINE,
        linewidth=0.5,
    )
    small_colorbar(
        fig,
        cax,
        mpl.cm.ScalarMappable(norm=norm, cmap=POPULATION_CMAP),
        "Population (millions)",
    )
    save(fig, output / "us-states-population.png")


def flood_charts(states_path: Path, worldpop: Path, output: Path) -> None:
    """Recreate the fictional flood and its WorldPop overlay.

    Args:
        states_path: Census 2023 state boundary archive.
        worldpop: WorldPop Global 2020 one-kilometer raster.
        output: Directory for the resulting images.

    Examples:
        >>> flood_charts(
        ...     Path("census.zip"), Path("worldpop.tif"), Path(".")
        ... )  # doctest: +SKIP
    """
    louisiana = (
        gpd.read_file(states_path).query("NAME == 'Louisiana'").to_crs("EPSG:4326")
    )
    geometry = louisiana.geometry.iloc[0]
    west, south, east, north = geometry.bounds
    longitude, latitude = np.meshgrid(
        np.linspace(west, east, 500), np.linspace(north, south, 500)
    )
    rows, columns = np.indices(longitude.shape)
    x, y = columns / 499, rows / 499
    center = 0.72 + 0.08 * np.sin(2 * np.pi * (x - 0.1)) + 0.07 * (x - 0.55)
    width = 0.035 + 0.015 * (0.5 + 0.5 * np.cos(4 * np.pi * x))
    length = np.exp(-(((x - 0.55) / 0.34) ** 8))
    depth = np.where(
        shapely.contains_xy(geometry, longitude, latitude),
        16 * np.exp(-0.5 * ((y - center) / width) ** 2) * length,
        -9999,
    ).astype("float32")
    dx, dy = (east - west) / 499, (north - south) / 499
    transform = from_bounds(
        west - dx / 2, south - dy / 2, east + dx / 2, north + dy / 2, 500, 500
    )
    with tempfile.TemporaryDirectory() as directory:
        raster_path = Path(directory) / "louisiana-flood-depth.tif"
        with rasterio.open(
            raster_path,
            "w",
            driver="GTiff",
            width=500,
            height=500,
            count=1,
            dtype="float32",
            nodata=-9999,
            crs="EPSG:4326",
            transform=transform,
        ) as raster:
            raster.write(depth, 1)
        with rasterio.open(raster_path) as raster:
            fig, ax, cax = new_map(4.8, legend=True)
            image = ax.imshow(
                raster.read(1, masked=True),
                extent=plotting_extent(raster),
                cmap=POPULATION_CMAP,
                vmin=0,
            )
        louisiana.boundary.plot(ax=ax, color=OUTLINE, linewidth=0.5, aspect=None)
        small_colorbar(fig, cax, image, "Flood depth (inches)")
        save(fig, output / "louisiana-flood-depth.png")
        exposed = pe.assign_population(raster_path, worldpop)
    fig, ax, _ = new_map(4.8)
    exposed.population.plot(
        ax=ax,
        cmap=LinearSegmentedColormap.from_list("context", [NO_DATA, OUTLINE]),
        robust=True,
        add_labels=False,
        add_colorbar=False,
    )
    exposed.population.where(exposed.footprint > 6).plot(
        ax=ax,
        cmap=LinearSegmentedColormap.from_list("flooded", ORANGE_RAMP[2:5]),
        robust=True,
        add_labels=False,
        add_colorbar=False,
    )
    louisiana.boundary.plot(ax=ax, color=OUTLINE, linewidth=0.5, aspect=None)
    ax.set_aspect("equal")
    ax.set_axis_off()
    save(fig, output / "louisiana-population.png")


def coastlines(path: Path) -> gpd.GeoSeries:
    """Load and subdivide the Natural Earth coastlines.

    Args:
        path: Natural Earth 1:110m coastline archive.

    Returns:
        Coastline geometries subdivided at one degree.

    Examples:
        >>> coastlines(Path("coastlines.zip"))  # doctest: +SKIP
    """
    return gpd.read_file(path).geometry.explode(index_parts=False).segmentize(1)


def grid_points_chart(coast_path: Path, output: Path) -> None:
    """Draw the five-degree grid on the original three-dimensional globe.

    Args:
        coast_path: Natural Earth coastline archive.
        output: Directory for the resulting image.

    Examples:
        >>> grid_points_chart(Path("coastlines.zip"), Path("."))  # doctest: +SKIP
    """
    longitude, latitude = np.meshgrid(
        np.radians(np.arange(-180, 180, 5)), np.radians(np.arange(-85, 90, 5))
    )
    x, y, z = (
        np.cos(latitude) * np.cos(longitude),
        np.cos(latitude) * np.sin(longitude),
        np.sin(latitude),
    )
    lon, lat = np.meshgrid(
        np.linspace(-np.pi, np.pi, 100), np.linspace(-np.pi / 2, np.pi / 2, 50)
    )
    fig = plt.figure(figsize=(WIDTH, WIDTH), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), projection="3d", computed_zorder=False)
    ax.plot_surface(
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
        color="white",
        edgecolor="none",
        shade=False,
        zorder=1,
    )
    for coast in coastlines(coast_path):
        coords = np.radians(np.asarray(coast.coords))
        cx = np.cos(coords[:, 1]) * np.cos(coords[:, 0])
        cy = np.cos(coords[:, 1]) * np.sin(coords[:, 0])
        cz = np.sin(coords[:, 1])
        front = cx * np.cos(np.radians(20)) + cz * np.sin(np.radians(20)) > 0
        ax.plot(
            np.where(front, cx, np.nan),
            np.where(front, cy, np.nan),
            np.where(front, cz, np.nan),
            color=OUTLINE,
            linewidth=0.6,
            zorder=2,
        )
    visible = x * np.cos(np.radians(20)) + z * np.sin(np.radians(20)) > 0
    ax.scatter(
        x[visible],
        y[visible],
        z[visible],
        color=ORANGE_RAMP[3],
        s=4,
        linewidths=0,
        depthshade=False,
        zorder=3,
    )
    ax.set_proj_type("ortho")
    ax.view_init(elev=20, azim=0)
    ax.set_box_aspect((1, 1, 1), zoom=1.55)
    ax.set_axis_off()
    save(fig, output / "grid-points.png")


def globe_cells(data: pd.DataFrame, *, heat: bool = False) -> np.ndarray:
    """Put quarter-degree values into the globe's latitude-longitude grid.

    Args:
        data: Quarter-degree population table, including UTCI when heat is true.
        heat: Whether to highlight cells with peak UTCI at least 46 degrees C.

    Returns:
        Grid of population values, with -1 for cells below the heat threshold.

    Raises:
        ValueError: If coordinates are duplicated or are not quarter-degree centers.

    Examples:
        >>> grid = globe_cells(
        ...     pd.DataFrame(
        ...         {"longitude": [0.0], "latitude": [0.0], "population": [42.0]}
        ...     )
        ... )
        >>> grid[360, 720]
        np.float64(42.0)
    """
    if data.duplicated(["longitude", "latitude"]).any():
        raise ValueError("Grid contains duplicate coordinates.")
    longitude = data.longitude.to_numpy()
    latitude = data.latitude.to_numpy()
    if (
        not np.isfinite(longitude).all()
        or not np.isfinite(latitude).all()
        or (longitude < -180).any()
        or (longitude >= 180).any()
        or (latitude < -90).any()
        or (latitude > 90).any()
        or not np.equal(longitude * 4, np.rint(longitude * 4)).all()
        or not np.equal(latitude * 4, np.rint(latitude * 4)).all()
    ):
        raise ValueError(
            "Expected quarter-degree grid centers in -180..180 and -90..90."
        )
    cells = np.full((721, 1440), np.nan)
    columns = (np.rint(longitude * 4).astype(int) + 720) % 1440
    rows = 360 - np.rint(latitude * 4).astype(int)
    values = data.population.to_numpy()
    if heat:
        no_data = data.utci_max_c.isna() | data.population.isna()
        values = np.where(no_data, np.nan, np.where(data.utci_max_c >= 46, values, -1))
    cells[rows, columns] = values
    return cells


def globe_chart(
    data: pd.DataFrame, coast_path: Path, output: Path, *, heat: bool = False
) -> None:
    """Draw population, optionally restricted to cells with extreme heat.

    Args:
        data: Quarter-degree population table, including UTCI when heat is true.
        coast_path: Natural Earth coastline archive.
        output: Image file to write.
        heat: Whether to highlight cells with peak UTCI at least 46 degrees C.

    Examples:
        >>> globe_chart(
        ...     pd.DataFrame(), Path("coast.zip"), Path("globe.png")
        ... )  # doctest: +SKIP
    """
    cells = globe_cells(data, heat=heat)
    elevation = np.radians(20)
    axis = (np.arange(2400) + 0.5) * 2 / 2400 - 1
    u, v = np.meshgrid(axis, axis)
    inside = u**2 + v**2 < 1
    depth = np.sqrt(np.maximum(0, 1 - u**2 - v**2))
    x = depth * np.cos(elevation) - v * np.sin(elevation)
    z = depth * np.sin(elevation) + v * np.cos(elevation)
    longitude = np.degrees(np.arctan2(u, x))
    latitude = np.degrees(np.arcsin(np.clip(z, -1, 1)))
    people = cells[
        360 - np.rint(latitude * 4).astype(int),
        (np.rint(longitude * 4).astype(int) + 720) % 1440,
    ]
    cmap = POPULATION_CMAP
    norm = LogNorm(vmin=101, vmax=10_000_001, clip=True)
    rgba = cmap(norm(np.maximum(np.nan_to_num(people, nan=0), 0) + 1))
    rgba[people == -1] = mpl.colors.to_rgba(CONTEXT)
    rgba[np.isnan(people)] = mpl.colors.to_rgba(NO_DATA)
    rgba[~inside, 3] = 0
    fig, ax, cax = new_map(6.1, legend=True)
    ax.imshow(rgba, origin="lower", extent=(-1, 1, -1, 1), interpolation="nearest")
    for coast in coastlines(coast_path):
        coords = np.radians(np.asarray(coast.coords))
        cx = np.cos(coords[:, 1]) * np.cos(coords[:, 0])
        cy = np.cos(coords[:, 1]) * np.sin(coords[:, 0])
        cz = np.sin(coords[:, 1])
        front = cx * np.cos(elevation) + cz * np.sin(elevation) > 0
        ax.plot(
            np.where(front, cy, np.nan),
            np.where(front, -cx * np.sin(elevation) + cz * np.cos(elevation), np.nan),
            color=OUTLINE,
            linewidth=0.6,
        )
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal")
    small_colorbar(
        fig,
        cax,
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        "Estimated people per cell",
        [101, 1_001, 10_001, 100_001, 1_000_001, 10_000_001],
        ["0-100", "1k", "10k", "100k", "1m", "10m+"],
    )
    save(fig, output)


def check_counts(data: pd.DataFrame) -> pd.DataFrame:
    """Make sure the population counts in a grid file can be trusted.

    Missing values are allowed, because a cell can have no data. Counts that are
    not numbers, are negative, or are infinite are not.

    Args:
        data: A grid table with a ``population`` column.

    Returns:
        The same table, unchanged.

    Raises:
        ValueError: If a count is not a number, is true or false, is negative,
            or is infinite.

    Examples:
        >>> frame = pd.DataFrame({"population": [1.0, None, 0.0]})
        >>> check_counts(frame) is frame
        True
        >>> check_counts(pd.DataFrame({"population": [1.0, -1.0]}))
        Traceback (most recent call last):
        ...
        ValueError: Population counts must not be negative.
    """
    if data["population"].map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Population counts must be numbers, not True or False.")
    counts = pd.to_numeric(data["population"], errors="coerce")
    if (counts.isna() & data["population"].notna()).any():
        raise ValueError("Population counts must be numbers.")
    if np.isinf(counts).any():
        raise ValueError("Population counts must be finite.")
    if (counts < 0).any():
        raise ValueError("Population counts must not be negative.")
    return data


def main() -> None:
    """Run the selected chart generators.

    Examples:
        >>> main()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "chart", choices=["states", "flood", "grid", "population", "heat"]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--census", type=Path)
    parser.add_argument("--coast", type=Path)
    parser.add_argument("--worldpop", type=Path)
    parser.add_argument("--ghs-pop", type=Path, help="GHS-POP 2020 1 km raster")
    parser.add_argument(
        "--grid", type=Path, help="Precomputed WorldPop quarter-degree CSV"
    )
    parser.add_argument(
        "--utci",
        type=Path,
        default=UTCI,
        help="Peak UTCI CSV shared with the hottest day notebook",
    )
    args = parser.parse_args()
    required = {
        "states": ["census", "ghs_pop"],
        "flood": ["census", "worldpop"],
        "grid": ["coast"],
        "population": ["coast"],
        "heat": ["coast"],
    }[args.chart]
    if args.chart in {"population", "heat"} and not (args.grid or args.worldpop):
        parser.error("population and heat require --grid or --worldpop")
    for name in required:
        if getattr(args, name) is None:
            parser.error(f"{args.chart} requires --{name.replace('_', '-')}")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.chart == "states":
        states_charts(args.census, args.ghs_pop, args.output)
    elif args.chart == "flood":
        flood_charts(args.census, args.worldpop, args.output)
    elif args.chart == "grid":
        grid_points_chart(args.coast, args.output)
    else:
        population = (
            check_counts(pd.read_csv(args.grid))
            if args.grid
            else pe.sum_population_to_grid(args.worldpop, cell_size=0.25)
        )
        if args.chart == "heat":
            heat = pd.read_csv(args.utci)
            heat["longitude"] = (heat["longitude"] + 180) % 360 - 180
            population = heat.merge(
                population,
                on=["longitude", "latitude"],
                how="left",
                validate="one_to_one",
                indicator=True,
            )
            unmatched = int((population["_merge"] != "both").sum())
            if unmatched:
                parser.error(
                    f"{unmatched} cells in --utci have no match in the population "
                    "grid. Check that both files use the same cell centers and "
                    "longitude range."
                )
            population = population.drop(columns="_merge")
        globe_chart(
            population,
            args.coast,
            args.output
            / f"worldpop-{'extreme-heat' if args.chart == 'heat' else 'quarter-degree'}.png",
            heat=args.chart == "heat",
        )


if __name__ == "__main__":
    main()
