"""Check how a footprint sits on a population raster, and how much of it has data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import shapely
from exactextract import exact_extract
from exactextract.raster import RasterioRasterSource
from shapely.geometry import Polygon

from population_exposure._errors import PartialCoverageError

# Most of the population cells exactextract may hold in memory at one time. Its
# own default is 30 million, which can take a few gigabytes on a world file.
MAX_CELLS_IN_MEMORY = 1_000_000

if TYPE_CHECKING:
    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry

# A footprint counts as fully inside the population raster when it reaches past the
# raster's outer edge by no more than this share of the shorter side of one population cell.
# Real world files stop a hair short of the edge of the world because of
# rounding in how they were made. For example, the LandScan file stops 1.4e-8
# degrees short of 180 degrees, which is 0.0017 percent of one of its cells.
# One ten-thousandth of a cell (under 10 centimeters on a one kilometer cell)
# forgives that, and is far too small to hide a real sliver of missing ground.
COVERAGE_TOLERANCE = 1e-4

# Allow rounding noise up to this share of both a source pixel and the area
# the footprint is expected to have data for. The pixel limit protects large
# footprints, and the footprint limit protects shapes smaller than a pixel.
DATA_COMPLETE_TOLERANCE = 0.001

# The largest number just below 1. It stops a share that is not complete from
# rounding up to a complete-looking 1.0.
_JUST_BELOW_ONE = float(np.nextafter(1.0, 0.0))


class MaskedPopulationSource(RasterioRasterSource):
    """Pass Rasterio's window masks to both exactextract processing strategies."""

    def nodata_value(self) -> float:
        """Return the sentinel used to pass masked cells to exactextract.

        Returns:
            NaN, so a valid value equal to the band no-data tag stays valid
            when an explicit mask overrides that tag.

        Examples:
            >>> np.isnan(source.nodata_value())  # doctest: +SKIP
            True
        """
        return np.nan

    def read_window(self, x0: int, y0: int, nx: int, ny: int) -> np.ndarray:
        """Read a window and put NaN at every cell masked by Rasterio.

        The raster-sequential strategy in exactextract 0.3.0 ignores NumPy's
        separate mask when it takes subsets of a source window.

        Args:
            x0: The first source column.
            y0: The first source row.
            nx: The number of columns to read.
            ny: The number of rows to read.

        Returns:
            A float64 array with NaN wherever there was no data.

        Examples:
            >>> source.read_window(0, 0, 5, 2).shape  # doctest: +SKIP
            (2, 5)
        """
        values = super().read_window(x0, y0, nx, ny)
        return np.ma.asarray(values, dtype="float64").filled(np.nan)


@dataclass(frozen=True, slots=True)
class RasterCoverage:
    """How footprints sit on one population raster.

    Attributes:
        dataset: The open population raster.
    """

    dataset: DatasetReader

    def gap_distance(self) -> float:
        """Return how far a footprint may reach past the raster edge and still count as covered.

        Returns:
            float: A distance in the units of the raster's coordinate system. It is
            ``COVERAGE_TOLERANCE`` times the shorter side of one cell.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterCoverage(raster).gap_distance()
            8.3e-07
        """
        transform = self.dataset.transform
        width = float(np.hypot(transform.a, transform.d))
        height = float(np.hypot(transform.b, transform.e))
        return COVERAGE_TOLERANCE * min(width, height)

    def outline(self) -> Polygon:
        """Return the outer edge of the raster grid, even if the grid is tilted.

        Returns:
            shapely.geometry.Polygon: The outer edge of the grid, in the coordinate
            system of the raster.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterCoverage(raster).outline().geom_type
            'Polygon'
        """
        transform = self.dataset.transform
        return Polygon(
            [
                transform @ (0, 0),
                transform @ (self.dataset.width, 0),
                transform @ (self.dataset.width, self.dataset.height),
                transform @ (0, self.dataset.height),
            ]
        )

    def covered(
        self,
        geometries: np.ndarray,
    ) -> np.ndarray:
        """Say which shapes sit inside the raster, forgiving a tiny gap at the edge.

        A shape counts as inside when every part of it is within
        ``coverage_gap_distance`` of the raster's outer edge. The gap is a
        distance, not a share of the shape's area, so a huge shape is not forgiven
        more than a small one. A shape with no area on the raster at all, even one
        just past the edge, never counts as inside.

        Args:
            geometries: An array of shapes in the raster's coordinate system.

        Returns:
            numpy.ndarray: True for each shape that counts as inside.

        Examples:
            >>> import numpy as np
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterCoverage(raster).covered(
            ...         np.asarray([box(0, 0, 1, 1)], dtype=object)
            ...     )
            array([ True])
        """
        allowed = self.outline().buffer(self.gap_distance(), join_style="mitre")
        inside_allowance = np.asarray(shapely.covers(allowed, geometries), dtype=bool)
        # A shape that sits wholly outside the raster, even by a hair, is not
        # forgiven. Some of its area must lie on the raster itself.
        shares_area = (
            shapely.area(shapely.intersection(self.outline(), geometries)) > 0.0
        )
        return inside_allowance & shares_area

    def required_data_areas(
        self,
        geometries: np.ndarray,
    ) -> np.ndarray:
        """Return the area of each shape that should have population data.

        This is the whole area of the shape, except that a tiny gap at the raster's
        edge (see ``covered_by_raster``) is not counted as missing.

        Args:
            geometries: An array of shapes in the raster's coordinate system.

        Returns:
            numpy.ndarray: One area per shape, in squared units of the raster's
            coordinate system.

        Examples:
            >>> import numpy as np
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterCoverage(raster).required_data_areas(
            ...         np.asarray([box(0, 0, 1, 1)], dtype=object)
            ...     )
            array([1.])
        """
        areas = np.asarray(shapely.area(geometries), dtype=float)
        covered = self.covered(geometries)
        if not covered.any():
            return areas
        inside = shapely.area(shapely.intersection(geometries, self.outline()))
        return np.where(covered, inside, areas)

    def describe_overhang(
        self,
        bounds: tuple[float, float, float, float],
    ) -> str:
        """Say how far a shape reaches past each side of an upright raster.

        Args:
            bounds: The shape's ``(left, bottom, right, top)`` edges in the
                raster's coordinate system.

        Returns:
            str: A sentence such as ``"It reaches 1.2e-04 degrees past the east
            edge. "``. It is empty when the raster is tilted or the shape does not
            reach past any side.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterCoverage(raster).describe_overhang((0, 0, 181, 1))
            'It reaches 1 degrees past the east edge. '
        """
        transform = self.dataset.transform
        if transform.b != 0 or transform.d != 0:
            return ""
        left, bottom, right, top = self.dataset.bounds
        crs = self.dataset.crs
        unit = "degrees" if crs is not None and crs.is_geographic else "map units"
        sides = (
            ("west", left - bounds[0]),
            ("south", bottom - bounds[1]),
            ("east", bounds[2] - right),
            ("north", bounds[3] - top),
        )
        parts = [
            f"{amount:.3g} {unit} past the {name} edge"
            for name, amount in sides
            if amount > 0
        ]
        if not parts:
            return ""
        return f"It reaches {', '.join(parts)}. "

    def describe_date_line(
        self,
        bounds: tuple[float, float, float, float],
    ) -> str:
        """Point a grid that crosses the date line to the route that handles it.

        The raster route does not wrap cells around the date line. A whole-globe
        grid, such as a weather grid numbered from 0 to 360 or one with a column
        of cells centered on 180 degrees, then hangs off a population raster that
        runs from -180 to 180. ``pe.sum_population_to_grid()`` counts those cells
        correctly.

        Args:
            bounds: The shape's ``(left, bottom, right, top)`` edges in the
                raster's coordinate system.

        Returns:
            str: A short note naming ``pe.sum_population_to_grid()``. It is empty
            unless the population raster uses longitude and latitude, runs from
            -180 to 180, and the shape reaches past one of those edges.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("global.tif") as raster:  # doctest: +SKIP
            ...     RasterCoverage(raster).describe_date_line((0, -90, 360, 90))
            'It crosses the date line, ...'
        """
        crs = self.dataset.crs
        if crs is None or not crs.is_geographic:
            return ""
        left, _, right, _ = self.dataset.bounds
        if not (np.isclose(left, -180.0) and np.isclose(right, 180.0)):
            return ""
        if bounds[0] >= left and bounds[2] <= right:
            return ""
        return (
            "It crosses the date line, at 180 degrees, and the raster route does "
            "not wrap cells around it. For a regional grid, renumber the "
            "longitudes to run from -180 to 180. For a whole-globe grid, use "
            "pe.sum_population_to_grid() and merge the result with your cells on "
            "longitude and latitude. "
        )

    def data_complete(
        self,
        valid_cells: np.ndarray,
        geometries: np.ndarray,
    ) -> np.ndarray:
        """Say which shapes have population values everywhere they should.

        Args:
            valid_cells: The count of cells with values under each shape, in whole
                and partial cells.
            geometries: An array of shapes in the raster's coordinate system.

        Returns:
            numpy.ndarray: True for each shape whose cells with values add up to
            its required area. A tiny gap at the raster edge is forgiven (see
            ``covered``). Rounding noise up to one thousandth of both the required
            area and a source cell is also forgiven. A shape with no cells that
            have values is never complete.

        Examples:
            >>> import numpy as np
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterCoverage(raster).data_complete(
            ...         np.array([1.0]),
            ...         np.asarray([box(0, 0, 1, 1)], dtype=object),
            ...     )
            array([ True])
        """
        cell_area = abs(self.dataset.transform.determinant)
        supported = np.asarray(valid_cells, dtype=float) * cell_area
        needed = self.required_data_areas(geometries)
        tolerance = DATA_COMPLETE_TOLERANCE * np.minimum(cell_area, needed)
        return (supported > 0) & (needed - supported <= tolerance)

    def data_fractions(
        self,
        valid_cells: np.ndarray,
        geometries: np.ndarray,
    ) -> np.ndarray:
        """Return the share of each shape's area that has real population values.

        This is the one place that measures data support, so the grid, vector
        and raster paths agree. No-data cells and area outside the raster both
        count as having no data. The share is measured on the flat map of the
        raster, not on the ground, and it is not a share of the population.

        Args:
            valid_cells: The count of cells with values under each shape, in
                whole and partial cells, from exactextract.
            geometries: An array of shapes in the raster's coordinate system.

        Returns:
            numpy.ndarray: One share from 0 to 1 per shape. It is exactly 1
            when ``population_data_complete`` says so, and just under 1 otherwise, so the
            share and the "complete" flag can never disagree.

        Examples:
            >>> import numpy as np
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterCoverage(raster).data_fractions(
            ...         np.array([1.0]),
            ...         np.asarray([box(0, 0, 1, 1)], dtype=object),
            ...     )
            array([1.])
        """
        cell_area = abs(self.dataset.transform.determinant)
        areas = np.asarray(shapely.area(geometries), dtype=float)
        supported = np.asarray(valid_cells, dtype=float) * cell_area
        fractions = np.clip(
            np.divide(
                supported,
                areas,
                out=np.zeros(len(areas), dtype=float),
                where=areas > 0,
            ),
            0.0,
            1.0,
        )
        complete = self.data_complete(valid_cells, geometries)
        return np.where(complete, 1.0, np.minimum(fractions, _JUST_BELOW_ONE))

    def require_covered(
        self,
        footprint: BaseGeometry,
        *,
        allow_partial_coverage: bool,
    ) -> float:
        """Check that the footprint grid sits inside the outer edge of the population raster.

        Coverage is measured against the outer edge of the population raster.
        No-data cells inside that edge, such as ocean or empty land, still count as
        covered. So an ordinary coastal footprint grid is not rejected here.

        Args:
            footprint: The footprint, in the population coordinate system.
            allow_partial_coverage: True when the caller accepted a footprint grid
                that reaches outside the population raster.

        Returns:
            float: The share of the footprint's area that sits inside the
            population raster, from 0 to 1.

        Raises:
            PartialCoverageError: If the footprint reaches outside the population raster and
                partial coverage was not allowed. When partial coverage is allowed
                and the two footprints share no area, it returns 0.0 instead.

        Examples:
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterCoverage(raster).require_covered(
            ...         box(0, 0, 1, 1),
            ...         allow_partial_coverage=False,
            ...     )
            1.0
        """
        overlap = footprint.intersection(self.outline())
        area = footprint.area
        inside = 0.0 if overlap.is_empty else overlap.area
        fraction = float(np.clip(inside / area, 0.0, 1.0)) if area > 0 else 0.0
        footprint_bounds = ", ".join(f"{value:g}" for value in footprint.bounds)
        population_bounds = ", ".join(f"{value:g}" for value in self.dataset.bounds)
        if fraction <= 0.0 and allow_partial_coverage:
            return 0.0
        if fraction <= 0.0:
            raise PartialCoverageError(
                "The footprint raster lies entirely outside the population raster. "
                f"Footprint edges on the population grid: ({footprint_bounds}). "
                f"Population edges: ({population_bounds}). "
                f"{self.describe_date_line(footprint.bounds)}Use a population raster "
                "that overlaps the footprint raster, or allow partial coverage with "
                "pe.assign_population(footprint, population, "
                "allow_partial_coverage=True). That records a coverage fraction "
                "of 0 and leaves every cell without population."
            )
        # A footprint within a tiny distance of the raster edge counts as complete and
        # is reported as exactly 1, so the share and the "complete" flag agree.
        if self.covered(np.asarray([footprint], dtype=object))[0]:
            return 1.0
        # Rounding can push a nearly complete share up to exactly 1. It is known to
        # be incomplete here, so keep it just below 1 for the message and the result.
        fraction = min(fraction, _JUST_BELOW_ONE)
        if allow_partial_coverage:
            return fraction
        raise PartialCoverageError(
            f"The footprint raster reaches outside the population raster. Only "
            f"{RasterCoverage.format_percent(fraction)} of its grid sits inside. "
            f"{self.describe_overhang(footprint.bounds)}"
            f"{self.describe_date_line(footprint.bounds)}By default, coverage "
            "must be complete, because cells beyond the population raster would "
            "come back as NaN, the same as cells with no data. Footprint edges on "
            f"the population grid: ({footprint_bounds}). Population edges: "
            f"({population_bounds}). Use a population raster that reaches past the "
            "footprint grid, clip the footprint raster, or allow partial coverage with "
            "pe.assign_population(footprint, population, allow_partial_coverage=True). "
            "That records 'population_coverage_fraction' and 'population_coverage_complete' in "
            "attrs['population_assignment'] of the result."
        )

    def population_in(
        self,
        footprint: BaseGeometry,
    ) -> tuple[float, float]:
        """Measure the population under the footprint, and how much of it has data.

        The share is worked out from the cells of the population raster itself, not
        from the grid after population is moved onto the footprint grid. That moving
        step marks an output cell as valid if any part of it had a value. A cell
        that is half missing would then look complete.

        The share is the area of source cells that have values, measured on the flat
        map of the population raster. It is not real surface area on the Earth, and
        it is not a share of the population. Never use it to scale up or guess a
        partial total.

        Args:
            footprint: The outer edge of the footprint grid, in the population
                coordinate system.

        Returns:
            tuple[float, float]: The population under the footprint, and the
            share of the footprint's area that has real population values, from 0
            to 1. No-data cells and area outside the raster both lower the share.

        Examples:
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterCoverage(raster).population_in(box(0, 0, 1, 1))
            (10.0, 1.0)
        """
        feature = gpd.GeoDataFrame(geometry=[footprint], crs=self.dataset.crs)
        summary = exact_extract(
            MaskedPopulationSource(self.dataset),
            feature,
            ["sum", "count"],
            output="pandas",
            max_cells_in_memory=MAX_CELLS_IN_MEMORY,
        )
        total = float(summary.loc[0, "sum"])
        valid_cells = float(summary.loc[0, "count"])
        if not np.isfinite(valid_cells) or valid_cells <= 0:
            return 0.0, 0.0
        if not np.isfinite(total):  # pragma: no cover
            total = 0.0
        cell_area = abs(self.dataset.transform.determinant)
        area = footprint.area
        if area <= 0:  # pragma: no cover
            return total, 0.0
        shapes = np.asarray([footprint], dtype=object)
        if self.data_complete(np.array([valid_cells]), shapes)[0]:
            return total, 1.0
        supported = valid_cells * cell_area
        # Stay just below 1, so the share and the "complete" flag agree.
        return total, min(float(np.clip(supported / area, 0.0, 1.0)), _JUST_BELOW_ONE)

    @staticmethod
    def format_percent(share: float) -> str:
        """Write a share as a percent, with enough digits to show it is not 100.

        Args:
            share: A share from 0 to 1.

        Returns:
            str: The percent with one decimal place. A share just under 1 gets more
            decimal places, so it never reads as ``100.0%``.

        Examples:
            >>> RasterCoverage.format_percent(0.5)
            '50.0%'
            >>> RasterCoverage.format_percent(1 - 1e-7)
            '99.99999%'
        """
        for places in range(1, 16):
            text = f"{share * 100:.{places}f}"
            if share >= 1.0 or float(text) < 100.0:
                return f"{text}%"
        return f"{share * 100!r}%"
