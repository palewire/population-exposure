"""Catalog-specific population raster checks and observed metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError

from population_exposure.raster import validate_population_raster

if TYPE_CHECKING:
    from pathlib import Path

    from rasterio.io import DatasetReader

    from population_exposure.populations._sources import SourceSpec


def validate_catalog_raster(
    path: Path,
    source: SourceSpec,
    year: int,
    *,
    require_year_marker: bool,
) -> dict[str, object]:
    """Validate one catalog raster and return receipt-ready observed facts.

    Args:
        path: Path to the GeoTIFF to check.
        source: Catalog source the raster is supposed to come from.
        year: Year the raster is supposed to describe.
        require_year_marker: Whether the file must name the year in its tags or
            its filename.

    Returns:
        Facts read directly from the raster, ready to store in a receipt.

    Raises:
        ValueError: If the file is not a readable GeoTIFF, or its total falls
            outside the documented range. Helpers also raise it when the grid,
            year, or population values do not match the source.

    Examples:
        >>> validate_catalog_raster(
        ...     Path("pop-2020.tif"), source, 2020, require_year_marker=True
        ... )  # doctest: +SKIP
    """
    try:
        with rasterio.open(path) as dataset:
            total = validate_population_raster(dataset)
            _validate_source_structure(dataset, source, year)
            if require_year_marker:
                _validate_registered_year(dataset, path, year)
            if source.plausible_total is not None:
                minimum, maximum = source.plausible_total
                if not minimum <= total <= maximum:
                    raise ValueError(
                        f"Population total {total:.12g} is outside the documented "
                        f"catalog safety range {minimum:.12g}-{maximum:.12g}."
                    )
            return observed_raster_facts(dataset, total=total)
    except RasterioIOError as error:
        raise ValueError(
            f"Population file is not a readable GeoTIFF: {path}."
        ) from error


def observed_raster_facts(
    dataset: DatasetReader,
    *,
    total: float,
) -> dict[str, object]:
    """Return stable facts observed directly from an open raster."""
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
    """Require the source's stable published grid properties.

    Args:
        dataset: Open raster to check.
        source: Catalog source describing the expected grid.
        year: Year used to look up year-specific bounds and nodata values.

    Raises:
        ValueError: If the projection, size, pixel size, orientation, bounds, or
            nodata value differs from the published source.

    Examples:
        >>> _validate_source_structure(dataset, source, 2020)  # doctest: +SKIP
    """
    expected_crs = rasterio.CRS.from_user_input(source.crs)
    if dataset.crs != expected_crs:
        observed = dataset.crs.to_string() if dataset.crs is not None else None
        raise ValueError(
            f"{source.source_id!r} requires CRS {source.crs}; found {observed!r}."
        )
    if source.expected_width is not None and dataset.width != source.expected_width:
        raise ValueError(
            f"{source.source_id!r} requires width {source.expected_width}; "
            f"found {dataset.width}."
        )
    if source.expected_height is not None and dataset.height != source.expected_height:
        raise ValueError(
            f"{source.source_id!r} requires height {source.expected_height}; "
            f"found {dataset.height}."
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
                f"{source.source_id!r} requires pixel size "
                f"{source.expected_resolution}; found {observed_resolution}."
            )
        if not np.allclose(
            (dataset.transform.b, dataset.transform.d),
            (0.0, 0.0),
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError(f"{source.source_id!r} requires a north-up grid.")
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
                f"{source.source_id!r} requires bounds {expected_bounds}; "
                f"found {observed_bounds}."
            )
    expected_nodata = source.expected_nodata_for(year)
    if expected_nodata is not None and not _nodata_matches(
        dataset.nodata,
        expected_nodata,
    ):
        raise ValueError(
            f"{source.source_id!r} requires nodata {expected_nodata}; "
            f"found {dataset.nodata!r}."
        )


def _nodata_matches(
    observed: float | None,
    expected_values: tuple[float, ...],
) -> bool:
    """Return whether nodata matches one documented source value."""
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
    """Require a requested year in source metadata or the local filename.

    Args:
        dataset: Open raster whose tags may declare a year.
        path: Local path whose filename may contain the year.
        year: Year the raster must identify.

    Raises:
        ValueError: If the tags declare a different year, or if neither the tags
            nor the filename mention the requested year.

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
                f"Population raster declares year {declared!r}, not requested year "
                f"{year}."
            )
        return
    if str(year) not in path.name:
        raise ValueError(
            "Registered population filename or raster metadata must identify the "
            f"requested year {year}."
        )
