"""Check an xarray DataArray footprint and turn it into an in-memory GeoTIFF.

Climate and weather data often arrives as an xarray ``DataArray``. To use one
as a raster footprint, it is checked here, written to a GeoTIFF held in memory,
and opened with Rasterio. The usual raster path then runs unchanged, so every
check it makes (coverage, data support, conservation, reprojection) applies, and
the result is the same ``Dataset`` a GeoTIFF footprint gives.

The rules are strict on purpose:

* The array must have exactly two dimensions, named ``y`` and ``x``,
  ``latitude`` and ``longitude``, or ``lat`` and ``lon``.
* The coordinate system must be given in a ``spatial_ref`` coordinate. It is
  never guessed from the coordinate names.
* The cell centers must be evenly spaced, with ``x`` growing from left to right
  and ``y`` shrinking from top to bottom (north at the top).
* ``NaN`` means no data.
* CF-packed values are decoded using the scale and offset in the attributes.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import xarray as xr
from affine import Affine
from rasterio import CRS
from rasterio.errors import CRSError
from rasterio.io import MemoryFile

if TYPE_CHECKING:
    from collections.abc import Generator, Hashable

    from rasterio.io import DatasetReader

_SPATIAL_REF = "spatial_ref"

# Accepted names for the dimension that runs down the rows, and across the columns.
_Y_NAMES = ("y", "latitude", "lat")
_X_NAMES = ("x", "longitude", "lon")

# How far a cell center may sit from where an evenly spaced grid puts it, as a
# share of one cell. This allows for rounding in coordinates stored as float32,
# and still catches grids whose spacing really changes, such as Gaussian grids.
_LARGEST_EXACT_FLOAT64 = 2**53
_SPACING_TOLERANCE = 1e-3

# Ignore rounding noise in stored rotation and shear coefficients relative to
# the cell size in the same map direction.
_AFFINE_ROUNDING_TOLERANCE = 1e-12
# How many of the smallest steps the stored number type can take, at the size of
# the coordinates, a center may also be off by. A float32 center far from zero,
# such as 150.005, can be rounded by more than a thousandth of a small cell.
# Storing a center rounds it by at most half a step. Working out the grid from
# the first and last centers, which are rounded too, adds at most another half.
# _Axis.matches gives a center half a step against an exact stored grid and
# less than one step against a worked-out one. Anything further off is a gap.
_ROUNDING_STEPS = 1

_ADD_CRS_EXAMPLE = (
    "For example, for longitude and latitude in WGS 84:\n\n"
    "    import xarray as xr\n"
    "    from rasterio.crs import CRS\n\n"
    "    footprint = footprint.assign_coords(\n"
    "        spatial_ref=xr.DataArray(\n"
    '            0, attrs={"crs_wkt": CRS.from_epsg(4326).to_wkt()}\n'
    "        )\n"
    "    )\n\n"
    'With rioxarray installed, footprint.rio.write_crs("EPSG:4326") does the '
    "same."
)


@dataclass(frozen=True, slots=True)
class _Axis:
    """The evenly spaced cell centers along one dimension of the footprint.

    Attributes:
        name: The name of the dimension, such as ``"latitude"``.
        centers: The cell centers, as float64.
        rounding: One of the smallest steps the number type the centers were
            stored in can take at their size, such as float32. Zero for whole
            numbers.
    """

    name: Hashable
    centers: np.ndarray
    rounding: float = 0.0

    def step(self) -> float | None:
        """Work out the distance between neighboring cell centers.

        Returns:
            The average distance from one center to the next, or None when the
            axis has only one cell.

        Examples:
            >>> _Axis("x", np.array([0.5, 1.5, 2.5])).step()
            1.0
            >>> _Axis("x", np.array([0.5])).step() is None
            True
        """
        if self.centers.size < 2:
            return None
        return float((self.centers[-1] - self.centers[0]) / (self.centers.size - 1))

    def matches(self, origin: float, step: float, *, exact: bool = False) -> bool:
        """Tell whether every cell center sits where an even grid puts it.

        Storing a center rounds it by at most half of ``rounding``. When the
        grid is exact, as one read from a ``GeoTransform`` is, that is all the
        room a center gets. When the grid was worked out from centers that were
        rounded too, its own error can add up to another half, so a center
        gets less than one whole ``rounding``. Reaching a whole one would take
        two rounding errors of the largest size pulling in opposite
        directions, and a center that far off could just as well belong to
        another grid.

        Args:
            origin: The outer edge of the first cell.
            step: The width of one cell, negative when values shrink.
            exact: True if ``origin`` and ``step`` were not worked out from
                the centers.

        Returns:
            True if the centers run strictly in the direction of ``step`` and
            each is within a small share of a cell of
            ``origin + (i + 0.5) * step``, or within the rounding room above.

        Examples:
            >>> _Axis("x", np.array([0.5, 1.5, 2.5])).matches(0.0, 1.0)
            True
            >>> _Axis("x", np.array([0.5, 1.5, 3.5])).matches(0.0, 1.0)
            False
            >>> _Axis("x", np.array([0.5, 1.5, 2.6]), rounding=0.2).matches(0.0, 1.0)
            True
            >>> _Axis("x", np.array([0.5, 1.5, 1.5]), rounding=0.6).matches(0.0, 1.0)
            False
            >>> axis = _Axis("x", np.array([0.5, 1.5, 2.8]), rounding=0.4)
            >>> axis.matches(0.0, 1.0), axis.matches(0.0, 1.0, exact=True)
            (True, False)
        """
        if step == 0:
            return False
        # Each center must move past the last one in the step's direction.
        # Otherwise the rounding allowance could accept a repeated or
        # reversed center and put its cell in the wrong place.
        if not np.all(np.diff(self.centers) * np.sign(step) > 0):
            return False
        expected = origin + (np.arange(self.centers.size) + 0.5) * step
        largest_gap = float(np.max(np.abs(self.centers - expected)))
        if largest_gap <= _SPACING_TOLERANCE * abs(step):
            return True
        if exact:
            return largest_gap <= self.rounding / 2
        return largest_gap < self.rounding


@dataclass(frozen=True, slots=True)
class DataArrayFootprint:
    """A footprint DataArray that passed the checks, ready to write as a GeoTIFF.

    Attributes:
        values: The footprint values as rows from top to bottom and columns
            from left to right.
        crs: The coordinate system read from the ``spatial_ref`` coordinate.
        transform: The rule that turns row and column positions into map
            coordinates. It has no rotation.

    Examples:
        >>> import xarray as xr
        >>> footprint = xr.DataArray(
        ...     [[1.0, 2.0], [3.0, 4.0]],
        ...     dims=("y", "x"),
        ...     coords={
        ...         "y": [1.5, 0.5],
        ...         "x": [0.5, 1.5],
        ...         "spatial_ref": xr.DataArray(
        ...             0, attrs={"crs_wkt": CRS.from_epsg(4326).to_wkt()}
        ...         ),
        ...     },
        ... )
        >>> DataArrayFootprint.from_data_array(footprint).transform
        Affine(1.0, 0.0, 0.0,
               0.0, -1.0, 2.0)
    """

    values: np.ndarray
    crs: CRS
    transform: Affine

    @classmethod
    def from_data_array(cls, array: xr.DataArray) -> DataArrayFootprint:
        """Check a DataArray and work out its grid.

        Args:
            array: A two-dimensional DataArray with a ``spatial_ref``
                coordinate.

        Returns:
            The footprint values, with ``NaN`` in place of any ``_FillValue``,
            decoded where packed, along with the coordinate system and grid transform.
            The helpers this calls raise a ``TypeError`` if the values are
            not numbers, and a ``ValueError`` if the array does not
            have two dimensions with known names, has no usable ``spatial_ref``
            coordinate, has a ``_FillValue`` its values cannot hold, or its
            cell centers are not evenly spaced with north at the top. Invalid
            or unsupported CF packing also raises a ``ValueError``.

        Examples:
            >>> import xarray as xr
            >>> DataArrayFootprint.from_data_array(
            ...     xr.DataArray(np.zeros((2, 2, 2)), dims=("time", "y", "x"))
            ... )
            Traceback (most recent call last):
            ...
            ValueError: The footprint DataArray must have two dimensions, one for rows and one for columns. It has 3: 'time', 'y', 'x'. Choose one step of the others first, for example with footprint.sel(time=...) or footprint.isel(time=0).
        """
        y_name, x_name = _grid_dimensions(array)
        crs = _read_crs(array)
        array = array.transpose(y_name, x_name)
        y_axis = _axis(array, y_name)
        x_axis = _axis(array, x_name)
        transform = _transform(x_axis, y_axis, _stored_transform(array))
        packing = _packing(array)
        # Read the values once. For a Dask-backed array, each read runs the
        # whole computation again, remote reads included.
        source = array.to_numpy()
        values = _numeric_values(source)
        # Look for the fill value in the values as they were stored, so a
        # float16 fill value is rounded the same way as the cells that hold it.
        stored = source if source.dtype.kind in "iuf" else values
        fill = _fill_value(array, stored.dtype)
        missing = None if fill is None else stored == stored.dtype.type(fill)
        if missing is not None and not missing.any():
            missing = None
        if packing or missing is not None:
            _check_exact_integers(stored, missing)
        if packing:
            # xarray keeps the stored dtype when NaN is the declared fill.
            # NaN cells need no comparison against a finite sentinel.
            if isinstance(fill, float) and np.isnan(fill):
                packing["_FillValue"] = fill
            values = _decode_packed(stored, packing, missing)
        elif missing is not None:
            # A copy keeps the caller's DataArray unchanged.
            values = values.astype(np.result_type(values.dtype, np.float32))
            values[missing] = np.nan
        return cls(values, crs, transform)

    @contextmanager
    def open(self) -> Generator[DatasetReader]:
        """Write the footprint to a GeoTIFF in memory and open it.

        ``NaN`` cells are written as no-data, so they read back as no-data.

        Yields:
            rasterio.io.DatasetReader: An open reader for the in-memory GeoTIFF.
            It is closed, and the memory freed, when the block ends.

        Examples:
            >>> footprint = DataArrayFootprint(
            ...     np.array([[1.0, np.nan]]),
            ...     CRS.from_epsg(4326),
            ...     Affine(1, 0, 0, 0, -1, 1),
            ... )
            >>> with footprint.open() as reader:
            ...     reader.read(1, masked=True).mask.tolist()
            [[False, True]]
        """
        nodata = float("nan") if self.values.dtype.kind == "f" else None
        with MemoryFile() as memory:
            with memory.open(
                driver="GTiff",
                height=self.values.shape[0],
                width=self.values.shape[1],
                count=1,
                dtype=self.values.dtype,
                crs=self.crs,
                transform=self.transform,
                nodata=nodata,
            ) as writer:
                writer.write(self.values, 1)
            with memory.open() as reader:
                yield reader


def reject_footprint_band(footprint_band: int | None) -> None:
    """Refuse a band number for a DataArray footprint, which has one layer.

    Args:
        footprint_band: The ``footprint_band`` given to ``assign_population``.

    Raises:
        ValueError: If a band number was given.

    Examples:
        >>> reject_footprint_band(None)
        >>> reject_footprint_band(1)
        Traceback (most recent call last):
        ...
        ValueError: footprint_band does not apply to an xarray DataArray footprint, which has one layer. Leave footprint_band out.
    """
    if footprint_band is not None:
        raise ValueError(
            "footprint_band does not apply to an xarray DataArray footprint, "
            "which has one layer. Leave footprint_band out."
        )


def _grid_dimensions(array: xr.DataArray) -> tuple[Hashable, Hashable]:
    """Find the dimension that runs down the rows and the one that runs across.

    Args:
        array: The footprint DataArray.

    Returns:
        The names of the row dimension and the column dimension.

    Raises:
        ValueError: If the array does not have exactly two dimensions, or their
            names are not a known pair.

    Examples:
        >>> import xarray as xr
        >>> _grid_dimensions(xr.DataArray(np.zeros((1, 1)), dims=("lon", "lat")))
        ('lat', 'lon')
    """
    dims = array.dims
    listed = ", ".join(repr(dim) for dim in dims)
    if len(dims) != 2:
        extra = [dim for dim in dims if dim not in _Y_NAMES + _X_NAMES]
        example = str(extra[0]) if extra else "time"
        hint = (
            f" Choose one step of the others first, for example with "
            f"footprint.sel({example}=...) or footprint.isel({example}=0)."
            if len(dims) > 2
            else ""
        )
        raise ValueError(
            "The footprint DataArray must have two dimensions, one for rows and "
            f"one for columns. It has {len(dims)}: {listed}.{hint}"
        )
    y_names = [dim for dim in dims if dim in _Y_NAMES]
    x_names = [dim for dim in dims if dim in _X_NAMES]
    if len(y_names) != 1 or len(x_names) != 1:
        raise ValueError(
            "The footprint DataArray's dimensions must be named 'y' and 'x', "
            "'latitude' and 'longitude', or 'lat' and 'lon'. "
            f"It has {listed}. Rename them first, for example with "
            "footprint.rename({...})."
        )
    return y_names[0], x_names[0]


def _read_crs(array: xr.DataArray) -> CRS:
    """Read the coordinate system from the ``spatial_ref`` coordinate.

    Args:
        array: The footprint DataArray.

    Returns:
        The coordinate system written as WKT text in the ``crs_wkt`` or
        ``spatial_ref`` attribute of that coordinate.

    Raises:
        ValueError: If the coordinate is missing, holds no WKT text, or the
            text is not a coordinate system Rasterio can read.

    Examples:
        >>> import xarray as xr
        >>> _read_crs(xr.DataArray(np.zeros((1, 1)), dims=("y", "x")))
        Traceback (most recent call last):
        ...
        ValueError: The footprint DataArray has no 'spatial_ref' coordinate, so its map system (CRS) is unknown. The package does not guess it from the coordinate names. Add one. For example, for longitude and latitude in WGS 84:
        <BLANKLINE>
            import xarray as xr
            from rasterio.crs import CRS
        <BLANKLINE>
            footprint = footprint.assign_coords(
                spatial_ref=xr.DataArray(
                    0, attrs={"crs_wkt": CRS.from_epsg(4326).to_wkt()}
                )
            )
        <BLANKLINE>
        With rioxarray installed, footprint.rio.write_crs("EPSG:4326") does the same.
    """
    if _SPATIAL_REF not in array.coords:
        raise ValueError(
            "The footprint DataArray has no 'spatial_ref' coordinate, so its map "
            "system (CRS) is unknown. The package does not guess it from the "
            f"coordinate names. Add one. {_ADD_CRS_EXAMPLE}"
        )
    attrs = array.coords[_SPATIAL_REF].attrs
    wkt = attrs.get("crs_wkt") or attrs.get(_SPATIAL_REF)
    if not isinstance(wkt, str) or not wkt:
        raise ValueError(
            "The footprint DataArray's 'spatial_ref' coordinate has no 'crs_wkt' "
            "or 'spatial_ref' attribute holding the map system (CRS) as WKT text. "
            f"{_ADD_CRS_EXAMPLE}"
        )
    try:
        return CRS.from_wkt(wkt)
    except CRSError as error:
        raise ValueError(
            "The footprint DataArray's 'spatial_ref' coordinate holds WKT text "
            f"that is not a map system (CRS) Rasterio can read: {error}"
        ) from error


def _axis(array: xr.DataArray, name: Hashable) -> _Axis:
    """Read the cell centers along one dimension.

    Args:
        array: The footprint DataArray.
        name: The name of the dimension.

    Returns:
        The cell centers along that dimension.

    Raises:
        ValueError: If the dimension has no cells, has no coordinate values,
            has coordinate values laid along another dimension, or they are
            not finite numbers.

    Examples:
        >>> import xarray as xr
        >>> array = xr.DataArray([0.0, 0.0], dims=("x",), coords={"x": [1, 2]})
        >>> _axis(array, "x").centers
        array([1., 2.])
    """
    if name not in array.coords:
        raise ValueError(
            f"The footprint DataArray has no coordinate values for its {name!r} "
            "dimension. Each dimension needs the map position of each cell "
            "center."
        )
    coordinate = array.coords[name]
    if coordinate.dims != (name,):
        laid_along = ", ".join(repr(dim) for dim in coordinate.dims) or "none"
        raise ValueError(
            f"The footprint DataArray's {name!r} coordinate must run along the "
            f"{name!r} dimension, but it runs along {laid_along}. Rebuild the "
            "array so each coordinate labels its own dimension."
        )
    if array.sizes[name] == 0:
        raise ValueError(
            f"The footprint DataArray has no cells along {name!r}. Check the "
            "selection that made it, for example a .sel() range that missed "
            "the grid."
        )
    raw = coordinate.to_numpy()
    if raw.dtype.kind not in "iuf":
        raise ValueError(
            f"The footprint DataArray's {name!r} coordinate must hold numbers, "
            f"not {raw.dtype}."
        )
    centers = raw.astype("float64")
    if not np.isfinite(centers).all():
        raise ValueError(
            f"The footprint DataArray's {name!r} coordinate must hold finite "
            "numbers, with no NaN or infinity."
        )
    rounding = 0.0
    if raw.dtype.kind == "f":
        largest = raw.dtype.type(np.max(np.abs(raw)))
        rounding = _ROUNDING_STEPS * float(np.spacing(largest))
    return _Axis(name, centers, rounding)


def _stored_transform(array: xr.DataArray) -> Affine | None:
    """Read the grid stored in the ``GeoTransform`` attribute of ``spatial_ref``.

    Results of ``assign_population`` and files written by rioxarray store the
    grid there. A finite grid with north at the top provides cell sizes.
    Whether it still fits the cell centers is checked later, axis by axis,
    because slicing an array keeps the old attribute.

    Args:
        array: The footprint DataArray.

    Returns:
        The stored transform, or None when there is none or it cannot be used.

    Raises:
        ValueError: If the stored grid is rotated or sheared.

    Examples:
        >>> import xarray as xr
        >>> array = xr.DataArray(
        ...     np.zeros((1, 1)),
        ...     dims=("y", "x"),
        ...     coords={
        ...         "spatial_ref": xr.DataArray(
        ...             0, attrs={"GeoTransform": "0 1 0 1 0 -1"}
        ...         ),
        ...     },
        ... )
        >>> _stored_transform(array)
        Affine(1.0, 0.0, 0.0,
               0.0, -1.0, 1.0)
    """
    text = array.coords[_SPATIAL_REF].attrs.get("GeoTransform")
    if not isinstance(text, str):
        return None
    try:
        numbers = [float(part) for part in text.split()]
        transform = Affine.from_gdal(*numbers)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(numbers)):
        return None
    if (
        abs(transform.b) > abs(transform.a) * _AFFINE_ROUNDING_TOLERANCE
        or abs(transform.d) > abs(transform.e) * _AFFINE_ROUNDING_TOLERANCE
    ):
        raise ValueError(
            "The footprint DataArray's 'GeoTransform' describes a rotated or "
            "sheared grid. Warp it to a north-up grid first, for example with "
            "gdalwarp or rasterio.warp.reproject."
        )
    if transform.a <= 0 or transform.e >= 0:
        return None
    return transform


def _transform(x_axis: _Axis, y_axis: _Axis, stored: Affine | None) -> Affine:
    """Work out the grid from the cell centers, using the stored grid where it fits.

    Args:
        x_axis: The column centers, which must grow from left to right.
        y_axis: The row centers, which must shrink from top to bottom.
        stored: The grid stored in ``spatial_ref``, or None.

    Returns:
        A transform with no rotation whose cells are centered on the
        coordinates. The helpers this calls raise a ``ValueError`` if an axis
        runs the wrong way, is not evenly spaced, or has only one cell and no
        stored grid gives its size.

    Examples:
        >>> _transform(
        ...     _Axis("x", np.array([0.5, 1.5])),
        ...     _Axis("y", np.array([1.5, 0.5])),
        ...     None,
        ... )
        Affine(1.0, 0.0, 0.0,
               0.0, -1.0, 2.0)
    """
    x_origin, x_step = _axis_grid(
        x_axis,
        None if stored is None else (stored.c, stored.a),
        grows=True,
    )
    y_origin, y_step = _axis_grid(
        y_axis,
        None if stored is None else (stored.f, stored.e),
        grows=False,
    )
    return Affine(x_step, 0.0, x_origin, 0.0, y_step, y_origin)


def _axis_grid(
    axis: _Axis, stored: tuple[float, float] | None, *, grows: bool
) -> tuple[float, float]:
    """Work out where one axis starts and how wide its cells are.

    The stored grid is tried first. If it fits the centers as it is, its exact
    numbers are kept, so a result passed back in lands on the same grid. If
    only its cell size fits, as after slicing a result, the size is kept and
    the start is moved to the first center. Otherwise both come from the
    centers.

    Args:
        axis: The cell centers along one dimension.
        stored: The start and cell size the stored grid gives this axis, or
            None.
        grows: True if values must grow along the axis, False if they must
            shrink.

    Returns:
        The outer edge of the first cell and the signed width of one cell.

    Raises:
        ValueError: If the values run the wrong way.

    Examples:
        >>> _axis_grid(_Axis("y", np.array([2.5])), (5.0, -1.0), grows=False)
        (3.0, -1.0)
        >>> _axis_grid(_Axis("x", np.array([0.5, 1.5])), None, grows=True)
        (0.0, 1.0)
    """
    first = float(axis.centers[0])
    if stored is not None:
        origin, step = stored
        if axis.matches(origin, step, exact=True):
            return origin, step
        if axis.matches(first - step / 2, step):
            return first - step / 2, step
    step = _even_step(axis)
    if grows and step < 0:
        raise ValueError(
            f"The footprint DataArray's {axis.name!r} values must grow from the "
            "first column to the last. Sort them first, for example with "
            f"footprint.sortby({axis.name!r})."
        )
    if not grows and step > 0:
        raise ValueError(
            f"The footprint DataArray's {axis.name!r} values must shrink from "
            "the first row to the last, so north is at the top. Sort them first, "
            f"for example with footprint.sortby({axis.name!r}, ascending=False)."
        )
    return first - step / 2, step


def _even_step(axis: _Axis) -> float:
    """Check that the cell centers along an axis are evenly spaced.

    Args:
        axis: The cell centers along one dimension.

    Returns:
        The distance from one center to the next, negative when values shrink.

    Raises:
        ValueError: If the axis has one cell, repeats a value, or is not evenly
            spaced.

    Examples:
        >>> _even_step(_Axis("x", np.array([0.0, 0.25, 0.5])))
        0.25
        >>> _even_step(_Axis("x", np.array([0.0, 0.25, 1.0])))
        Traceback (most recent call last):
        ...
        ValueError: The footprint DataArray's 'x' values are not evenly spaced. A raster footprint needs a regular grid. Steps range from 0.25 to 0.75. Resample it to a regular grid first, or merge a table of its cells with the output of sum_population_to_grid using pandas.
    """
    step = axis.step()
    if step is None:
        raise ValueError(
            f"The footprint DataArray has only one cell along {axis.name!r}, so "
            "its cell size cannot be worked out from the coordinates. Give it at "
            "least two cells, or add a 'GeoTransform' attribute to its "
            "'spatial_ref' coordinate."
        )
    if step == 0 or not axis.matches(float(axis.centers[0]) - step / 2, step):
        gaps = np.diff(axis.centers)
        raise ValueError(
            f"The footprint DataArray's {axis.name!r} values are not evenly "
            "spaced. A raster footprint needs a regular grid. Steps range from "
            f"{gaps.min():.6g} to {gaps.max():.6g}. Resample it to a regular grid "
            "first, or merge a table of its cells with the output of "
            "sum_population_to_grid using pandas."
        )
    return step


def _numeric_values(values: np.ndarray) -> np.ndarray:
    """Put the footprint values in a type a GeoTIFF can hold.

    True and false become 1 and 0, and 16-bit decimals become 32-bit ones.
    Other numbers are kept as they are, without a copy.

    Args:
        values: The footprint values, with rows first.

    Returns:
        The values as a NumPy array.

    Raises:
        TypeError: If the values are not numbers or true-or-false values.

    Examples:
        >>> _numeric_values(np.array([[True]])).dtype
        dtype('uint8')
    """
    kind = values.dtype.kind
    if kind == "b":
        return values.astype("uint8")
    if kind == "f" and values.dtype.itemsize < 4:
        return values.astype("float32")
    if kind in "iuf":
        return values
    raise TypeError(f"The footprint DataArray must hold numbers, not {values.dtype}.")


def _packing(array: xr.DataArray) -> dict[str, float | np.number]:
    """Read CF scale and offset for values still stored in their packed form.

    xarray moves the coefficients to ``encoding`` after decoding. Only
    coefficients in ``attrs`` are used for assignment.

    Args:
        array: The footprint DataArray.

    Returns:
        The coefficients found in the attributes, with floating types
        preserved so xarray can choose the decoding precision.

    Raises:
        ValueError: If a coefficient is not a finite real scalar, or the
            values carry ``missing_value`` or ``_Unsigned`` metadata, packed
            or not.

    Examples:
        >>> import xarray as xr
        >>> _packing(xr.DataArray([30], attrs={"scale_factor": 0.1})) == {
        ...     "scale_factor": 0.1
        ... }
        True
    """
    attrs = array.attrs
    # xarray moves these into ``encoding`` when it decodes, so finding them in
    # ``attrs`` means the values are still raw, packed or not.
    for name in ("missing_value", "_Unsigned"):
        if name in attrs:
            raise ValueError(
                f"The footprint DataArray uses {name}, so its values are not "
                "decoded yet. Decode it with xarray.decode_cf before "
                "assigning population."
            )
    if "scale_factor" not in attrs and "add_offset" not in attrs:
        return {}
    coefficients = {}
    for name in ("scale_factor", "add_offset"):
        if name not in attrs:
            continue
        raw = attrs[name]
        number = np.asarray(raw)
        if (
            number.shape != ()
            or number.dtype.kind not in "iuf"
            or not np.isfinite(float(number.item()))
        ):
            raise ValueError(
                f"The footprint DataArray's {name} must be one finite real "
                f"number, not {raw!r}. Fix or remove the {name} attribute."
            )
        # Keep Python scalars as such so NumPy uses their normal promotion.
        coefficients[name] = cast(
            "float | np.number", raw if np.isscalar(raw) else number[()]
        )
    return coefficients


def _fill_value(array: xr.DataArray, dtype: np.dtype) -> int | float | None:
    """Read the value that marks no data from the ``_FillValue`` attribute.

    xarray moves ``_FillValue`` out of ``attrs`` and turns those cells into
    ``NaN`` when it decodes a file, so the attribute is only there when the
    values were not decoded, or when rioxarray's ``write_nodata`` set it.
    Whole numbers are kept as whole numbers, so even the largest 64-bit ones
    keep their exact value.

    Args:
        array: The footprint DataArray.
        dtype: The type of the footprint values.

    Returns:
        The no-data value, or None when there is no ``_FillValue``.

    Raises:
        ValueError: If ``_FillValue`` is not one number, or the values
            cannot hold it.

    Examples:
        >>> import xarray as xr
        >>> footprint = xr.DataArray([[1, -32768]], attrs={"_FillValue": -32768})
        >>> _fill_value(footprint, np.dtype("int16"))
        -32768
        >>> _fill_value(footprint, np.dtype("uint8"))
        Traceback (most recent call last):
        ...
        ValueError: The footprint DataArray's _FillValue, -32768, does not fit its uint8 values. Fix or remove the _FillValue attribute.
    """
    if "_FillValue" not in array.attrs:
        return None
    raw = array.attrs["_FillValue"]
    fix = "Fix or remove the _FillValue attribute."
    number = np.asarray(raw)
    if number.shape != () or number.dtype.kind not in "iuf":
        raise ValueError(
            f"The footprint DataArray's _FillValue must be one number, not {raw!r}. {fix}"
        )
    value = number.item()
    if dtype.kind == "f":
        if np.isnan(value) or np.isfinite(dtype.type(value)):
            return float(value)
    elif isinstance(value, float) and np.isnan(value):
        raise ValueError(
            f"The footprint DataArray's _FillValue is NaN, but its values are "
            f"whole numbers ({dtype}). {fix}"
        )
    elif isinstance(value, int) or value.is_integer():
        whole = int(value)
        limits = np.iinfo(dtype)
        if int(limits.min) <= whole <= int(limits.max):
            return whole
    raise ValueError(
        f"The footprint DataArray's _FillValue, {raw!r}, does not fit its "
        f"{dtype} values. {fix}"
    )


def _decode_packed(
    stored: np.ndarray,
    packing: dict[str, float | np.number],
    missing: np.ndarray | None,
) -> np.ndarray:
    """Decode stored values with xarray and put NaN in the stored fill cells.

    Only valid cells reach the decoder. If rounding yields the same number as
    the fill value, the stored mask still keeps that cell valid.

    Args:
        stored: The footprint values before decoding.
        packing: The CF scale, offset, and any NaN fill declaration.
        missing: A mask of cells holding the stored fill value, or None.

    Returns:
        The decoded values in the original shape, with fill cells set to NaN.

    Examples:
        >>> stored = np.array([[30, -9999]], dtype="int16")
        >>> _decode_packed(stored, {"scale_factor": 0.5}, stored == -9999).tolist()
        [[15.0, nan]]
    """
    valid_cells = None if missing is None else ~missing
    valid = stored if valid_cells is None else stored[valid_cells]
    scale = packing.get("scale_factor")
    # A lone integer scale makes xarray decode into integers unless a
    # declared NaN fill keeps the stored floating dtype.
    if isinstance(scale, (int, np.integer)) and len(packing) == 1:
        packing = {"scale_factor": float(scale)}
    # Pass only cell values and packing attributes to the decoder.
    dataset = xr.DataArray(valid, attrs=packing).to_dataset(name="footprint")
    decoded = _numeric_values(xr.decode_cf(dataset)["footprint"].to_numpy())
    if valid_cells is None:
        return decoded
    values = np.full(stored.shape, np.nan, dtype=decoded.dtype)
    values[valid_cells] = decoded
    return values


def _check_exact_integers(stored: np.ndarray, missing: np.ndarray | None) -> None:
    """Refuse 64-bit integers outside the range float64 holds exactly.

    Args:
        stored: The footprint values before conversion to floating point.
        missing: A mask of cells holding the stored fill value, or None.

    Raises:
        ValueError: If a non-fill integer is outside the supported range.

    Examples:
        >>> _check_exact_integers(np.array([[2**53]], dtype="int64"), None)
    """
    if stored.dtype.kind not in "iu" or stored.dtype.itemsize != 8:
        return
    kept = np.ma.masked_array(stored, mask=np.ma.nomask if missing is None else missing)
    if not kept.count():
        return
    largest = max(abs(int(kept.min())), abs(int(kept.max())))
    if largest > _LARGEST_EXACT_FLOAT64:
        raise ValueError(
            f"The footprint DataArray holds the whole number {largest:,}, "
            "which is too large to keep exactly in the result. The result "
            "stores footprint values as decimal numbers, which hold whole "
            f"numbers exactly only up to {_LARGEST_EXACT_FLOAT64:,}. Use "
            "smaller values, for example codes that point to a lookup table."
        )
