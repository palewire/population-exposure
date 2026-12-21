"""Checks that a downloaded population raster matches its catalog source."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError

from population_exposure._raster_checks import RasterChecks

if TYPE_CHECKING:
    from rasterio.io import DatasetReader

    from population_exposure.populations._sources import SourceSpec


def validate_catalog_raster(
    path: Path,
    source: SourceSpec,
    year: int,
    *,
    require_year_marker: bool,
) -> dict[str, object]:
    """Check one catalog raster and return facts read from it.

    Args:
        path: Path to the GeoTIFF to check.
        source: The catalog source the raster should come from.
        year: The year the raster should describe.
        require_year_marker: Whether the file must name the year in its tags or
            its file name.

    Returns:
        Facts read straight from the raster, ready to store in a
        receipt (the saved record of what was used).

    Raises:
        ValueError: If the file is not a GeoTIFF that can be read, or its total
            falls outside the documented range. Helper functions also raise it
            when the grid, the year or the population values do not match the
            source.

    Examples:
        >>> validate_catalog_raster(
        ...     Path("pop-2020.tif"), source, 2020, require_year_marker=True
        ... )  # doctest: +SKIP
    """
    try:
        with rasterio.open(path) as dataset:
            _require_self_contained(dataset, path)
            total = RasterChecks(dataset).validate_population()
            _validate_source_structure(dataset, source, year)
            if require_year_marker:
                _validate_registered_year(dataset, path, year)
            if source.plausible_total is not None:
                minimum, maximum = source.plausible_total
                if not minimum <= total <= maximum:
                    raise ValueError(
                        f"The population total {total:.12g} is outside the range the "
                        f"catalog documents as safe: {minimum:.12g} to {maximum:.12g}."
                    )
            return observed_raster_facts(dataset, total=total)
    except RasterioIOError as error:
        raise ValueError(
            f"The population file is not a GeoTIFF that can be read: {path}."
        ) from error


def require_self_contained_file(path: Path) -> None:
    """Refuse a cached raster that GDAL reads together with other files.

    Args:
        path: Path to the cached GeoTIFF.

    Raises:
        ValueError: If GDAL opens the raster together with other files, or the
            file cannot be read.

    Examples:
        >>> require_self_contained_file(Path("pop.tif"))  # doctest: +SKIP
    """
    try:
        with rasterio.open(path) as dataset:
            _require_self_contained(dataset, path)
    except RasterioIOError as error:
        raise ValueError(
            f"The population file is not a GeoTIFF that can be read: {path}."
        ) from error


def _require_self_contained(dataset: DatasetReader, path: Path) -> None:
    """Refuse a raster that GDAL reads together with other files.

    The catalog checks one file by its SHA-256 fingerprint. A mask or other
    companion file beside it could change the population without changing that
    fingerprint.

    Args:
        dataset: The open raster.
        path: Path to the raster, used in the message.

    Raises:
        ValueError: If GDAL opened the raster together with other files.

    Examples:
        >>> _require_self_contained(dataset, Path("pop.tif"))  # doctest: +SKIP
    """
    main_file = path.resolve()
    extras = sorted(
        name
        for name in {str(Path(filename).absolute()) for filename in dataset.files}
        if Path(name).resolve() != main_file
    )
    if extras:
        raise ValueError(
            "The catalog only accepts the publisher's single GeoTIFF, but GDAL "
            f"also reads these files with {path}: {', '.join(extras)}. Delete "
            "them, or merge them into the GeoTIFF, and try again."
        )


def observed_raster_facts(
    dataset: DatasetReader,
    *,
    total: float,
) -> dict[str, object]:
    """Return facts read straight from an open raster.

    Args:
        dataset: The open raster.
        total: The sum of all population values in the raster.

    Returns:
        A dictionary of facts, such as size, coordinate system and total.

    Examples:
        >>> observed_raster_facts(dataset, total=10.0)  # doctest: +SKIP
    """
    units = dataset.units[0] if dataset.units else None
    return {
        "width": dataset.width,
        "height": dataset.height,
        "band_count": dataset.count,
        "dtype": dataset.dtypes[0],
        "crs": dataset.crs.to_string() if dataset.crs is not None else None,
        "transform": list(dataset.transform)[:6],
        "bounds": [
            dataset.bounds.left,
            dataset.bounds.bottom,
            dataset.bounds.right,
            dataset.bounds.top,
        ],
        "nodata": dataset.nodata,
        "units": units,
        "population_total": total,
    }


def _validate_source_structure(
    dataset: DatasetReader,
    source: SourceSpec,
    year: int,
) -> None:
    """Check that the raster grid matches what the source published.

    Args:
        dataset: Open raster to check.
        source: Catalog source describing the expected grid.
        year: The year, used to look up the edges and no-data values for
            that year.

    Raises:
        ValueError: If the coordinate system, size, cell size, direction, edges or
            no-data value differs from what the source published for that year.

    Examples:
        >>> _validate_source_structure(dataset, source, 2020)  # doctest: +SKIP
    """
    expected_crs = rasterio.CRS.from_user_input(source.crs)
    if dataset.crs != expected_crs:
        observed = dataset.crs.to_string() if dataset.crs is not None else None
        raise ValueError(
            f"{source.source_id!r} requires CRS {source.crs} but this file has {observed!r}."
        )
    if source.expected_width is not None and dataset.width != source.expected_width:
        raise ValueError(
            f"{source.source_id!r} requires width {source.expected_width} but this "
            f"file has {dataset.width}."
        )
    expected_height = source.expected_height_for(year)
    if expected_height is not None and dataset.height != expected_height:
        raise ValueError(
            f"{source.source_id!r} requires height {expected_height} for {year} but "
            f"this file has {dataset.height}."
        )
    if source.expected_resolution is not None:
        observed_resolution = (
            abs(float(dataset.transform.a)),
            abs(float(dataset.transform.e)),
        )
        if not np.allclose(
            observed_resolution,
            source.expected_resolution,
            rtol=0,
            atol=max(source.expected_resolution) * 1e-8,
        ):
            raise ValueError(
                f"{source.source_id!r} requires cell size "
                f"{source.expected_resolution} but this file has {observed_resolution}."
            )
        if not np.allclose(
            (dataset.transform.b, dataset.transform.d),
            (0.0, 0.0),
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError(
                f"{source.source_id!r} requires a grid with north at the top."
            )
    expected_bounds = source.expected_bounds_for(year)
    if expected_bounds is not None:
        observed_bounds = tuple(float(value) for value in dataset.bounds)
        tolerance = (
            max(source.expected_resolution) * 1e-6
            if source.expected_resolution is not None
            else 1e-9
        )
        if not np.allclose(
            observed_bounds,
            expected_bounds,
            rtol=0,
            atol=tolerance,
        ):
            raise ValueError(
                f"{source.source_id!r} requires edges {expected_bounds} but this "
                f"file has {observed_bounds}."
            )
    expected_nodata = source.expected_nodata_for(year)
    if expected_nodata is not None and not _nodata_matches(
        dataset.nodata,
        expected_nodata,
    ):
        raise ValueError(
            f"{source.source_id!r} requires no-data value {expected_nodata} but this "
            f"file has {dataset.nodata!r}."
        )


def _nodata_matches(
    observed: float | None,
    expected_values: tuple[float, ...],
) -> bool:
    """Return True if the no-data value matches one the source documents.

    Args:
        observed: The no-data value found in the file, or None.
        expected_values: The no-data values the source documents.

    Returns:
        True if the value matches one of the documented values.

    Examples:
        >>> _nodata_matches(-1.0, (-1.0,))
        True
    """
    if observed is None:
        return False
    for expected in expected_values:
        if np.isnan(expected) and np.isnan(observed):
            return True
        if np.isclose(observed, expected, rtol=1e-6, atol=0):
            return True
    return False


def _validate_registered_year(
    dataset: DatasetReader,
    path: Path,
    year: int,
) -> None:
    """Check that the year asked for appears in the file labels or file name.

    Args:
        dataset: The open raster. Its labels (tags) may name a year.
        path: Local path. The file name may contain the year.
        year: The year the raster must show.

    Raises:
        ValueError: If the labels name a different year, or if neither the labels
            nor the file name mention the year asked for.

    Examples:
        >>> _validate_registered_year(
        ...     dataset, Path("pop-2020.tif"), 2020
        ... )  # doctest: +SKIP
    """
    tags = {
        str(key).lower(): str(value)
        for mapping in (dataset.tags(), dataset.tags(1))
        for key, value in mapping.items()
    }
    declared = next(
        (tags[key] for key in ("year", "population_year", "time") if key in tags),
        None,
    )
    if declared is not None:
        if str(year) not in declared:
            raise ValueError(
                f"The population raster says its year is {declared!r}, not the year "
                f"you asked for ({year})."
            )
        return
    if str(year) not in path.name:
        raise ValueError(
            "The population file name or raster metadata must show the year "
            f"you asked for ({year})."
        )
