"""Checks on how footprint features line up with the population raster."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import shapely

from population_exposure._coverage import _JUST_BELOW_ONE, RasterCoverage
from population_exposure._errors import MissingPopulationDataError, PartialCoverageError

if TYPE_CHECKING:
    import pandas as pd
    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry

COVERAGE_FRACTION_COLUMN = "population_coverage_fraction"
COVERAGE_COMPLETE_COLUMN = "population_coverage_complete"
DATA_FRACTION_COLUMN = "population_data_fraction"
DATA_COMPLETE_COLUMN = "population_data_complete"
_ROW_ID = "__population_exposure_row__"
_REPORTED_ROWS = 5
# A 64-bit float keeps about 16 digits. A shared piece thinner than this many
# of those steps, at the size of its coordinates, and lying along both shapes'
# edges, is rounding along a shared edge, not a real overlap.
ROUNDING_STEPS = 100 * np.finfo(float).eps


@dataclass(frozen=True, slots=True)
class OverlapCheck:
    """Find two features that share a real piece of area, not just an edge.

    Two shapes overlap when they share any area, with one exception: a sliver
    left by rounding along an edge they both draw. A piece counts as that kind
    of sliver only when it is thinner than ``ROUNDING_STEPS`` of the size of
    its coordinates and every corner of it lies on both shapes' edges, within
    that width. A shape, or a part of one, that holds all of the other's, such
    as a duplicate, always overlaps, however small or far from the origin.

    Attributes:
        shapes: One shape per feature, all in one coordinate system.
        touching: The pairs of row positions, smaller first, that may share a
            rounding sliver. Any other pair overlaps if it shares any area at
            all. None lets every pair share one.
    """

    shapes: list[BaseGeometry]
    touching: frozenset[tuple[int, int]] | None = None

    @staticmethod
    def touching_pairs(shapes: list[BaseGeometry]) -> frozenset[tuple[int, int]]:
        """Return the pairs of shapes that touch or overlap.

        Args:
            shapes: One shape per feature.

        Returns:
            frozenset[tuple[int, int]]: Pairs of row positions, smaller first.

        Examples:
            >>> from shapely.geometry import box
            >>> sorted(
            ...     OverlapCheck.touching_pairs(
            ...         [box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 5, 6, 6)]
            ...     )
            ... )
            [(0, 1)]
        """
        values = np.asarray(shapes, dtype=object)
        pairs = shapely.STRtree(values).query(values, predicate="intersects")
        return frozenset(
            (int(left), int(right))
            for left, right in zip(pairs[0], pairs[1], strict=True)
            if left < right
        )

    def reject(self) -> None:
        """Raise an error if any two features overlap.

        Raises:
            ValueError: If any two features overlap.

        Examples:
            >>> from shapely.geometry import box
            >>> OverlapCheck([box(0, 0, 1, 1), box(1, 0, 2, 1)]).reject()
            >>> OverlapCheck([box(0, 0, 2, 2), box(1, 1, 3, 3)]).reject()
            Traceback (most recent call last):
            ...
            ValueError: footprint vector contains overlapping polygons at row positions 0 and 1; pass allow_overlaps=True to calculate independent, non-additive feature totals.
        """
        found = self.first_overlap()
        if found is not None:
            left, right = found
            raise ValueError(
                "footprint vector contains overlapping polygons at row positions "
                f"{left} and {right}; pass allow_overlaps=True to calculate "
                "independent, non-additive feature totals."
            )

    def first_overlap(self) -> tuple[int, int] | None:
        """Return the row positions of the first two overlapping features.

        Returns:
            tuple[int, int] | None: The two row positions, smaller first, or
            None when no two features overlap.

        Examples:
            >>> from shapely.geometry import box
            >>> OverlapCheck([box(0, 0, 1, 1), box(1, 0, 2, 1)]).first_overlap()
            >>> OverlapCheck([box(0, 0, 2, 2), box(1, 1, 3, 3)]).first_overlap()
            (0, 1)
        """
        values = np.asarray(self.shapes, dtype=object)
        pairs = shapely.STRtree(values).query(values, predicate="intersects")
        order = np.lexsort((pairs[1], pairs[0]))
        for left, right in zip(pairs[0][order], pairs[1][order], strict=True):
            if left >= right:
                continue
            pair = (int(left), int(right))
            if self.touching is not None and pair not in self.touching:
                shared = shapely.intersection(values[left], values[right])
                if shapely.area(shared) > 0:
                    return pair
            elif self.overlap(values[left], values[right]):
                return pair
        return None

    @staticmethod
    def overlap(first: BaseGeometry, second: BaseGeometry) -> bool:
        """Say whether two shapes share a piece thicker than rounding error.

        Args:
            first: One shape.
            second: Another shape.

        Returns:
            bool: True when some piece of what they share survives being shrunk
            inward by its rounding width.

        Examples:
            >>> from shapely.geometry import box
            >>> OverlapCheck.overlap(box(0, 0, 2, 2), box(1, 1, 3, 3))
            True
            >>> OverlapCheck.overlap(box(0, 0, 1, 1), box(1, 0, 2, 1))
            False
            >>> OverlapCheck.overlap(
            ...     box(1e7, 0, 1e7 + 1e-5, 1e-5), box(1e7, 0, 1e7 + 1e-5, 1e-5)
            ... )
            True
        """
        shared = shapely.intersection(first, second)
        if shapely.area(shared) <= 0:
            return False
        if OverlapCheck.part_holds_part(first, second):
            return True
        return any(
            not OverlapCheck.rounding_sliver(piece, first, second)
            for piece in shapely.get_parts(shared)
            if shapely.area(piece) > 0
        )

    @staticmethod
    def part_holds_part(first: BaseGeometry, second: BaseGeometry) -> bool:
        """Say whether a part of one shape holds all of a part of the other.

        Rounding never makes one part a copy of another, so this is always a
        real overlap, such as a part duplicated in two features.

        Args:
            first: One shape.
            second: Another shape.

        Returns:
            bool: True when either shape, or any part of it, covers a part of
            the other that shares area with it.

        Examples:
            >>> from shapely.geometry import MultiPolygon, box
            >>> small = box(0, 0, 1, 1)
            >>> OverlapCheck.part_holds_part(
            ...     MultiPolygon([small, box(5, 5, 6, 6)]),
            ...     MultiPolygon([small, box(8, 8, 9, 9)]),
            ... )
            True
            >>> OverlapCheck.part_holds_part(box(0, 0, 1, 1), box(1, 0, 2, 1))
            False
        """
        if shapely.covers(first, second) or shapely.covers(second, first):
            return True
        firsts = shapely.get_parts(first)
        seconds = shapely.get_parts(second)
        pairs = shapely.STRtree(seconds).query(firsts, predicate="intersects")
        for left, right in zip(pairs[0], pairs[1], strict=True):
            one, other = firsts[left], seconds[right]
            if shapely.area(shapely.intersection(one, other)) <= 0:
                continue
            if shapely.covers(one, other) or shapely.covers(other, one):
                return True
        return False

    @staticmethod
    def rounding_sliver(
        piece: BaseGeometry, first: BaseGeometry, second: BaseGeometry
    ) -> bool:
        """Say whether a shared piece is only rounding along a common edge.

        Args:
            piece: One piece of area the two shapes share.
            first: One shape.
            second: Another shape.

        Returns:
            bool: True when the piece is thinner than the rounding width of its
            coordinates and all its corners lie on both shapes' edges.

        Examples:
            >>> from shapely.geometry import Polygon, box
            >>> left = Polygon([(0, 0), (1, 0), (1 + 1e-15, 1), (0, 1)])
            >>> right = box(1, 0, 2, 1)
            >>> OverlapCheck.rounding_sliver(left & right, left, right)
            True
            >>> strip = box(0, 0.99, 1e6, 1)
            >>> OverlapCheck.rounding_sliver(strip, box(0, 0, 1e6, 1), strip)
            False
        """
        west, south, east, north = piece.bounds
        size = max(abs(west), abs(south), abs(east), abs(north), 1.0)
        width = ROUNDING_STEPS * size
        # Erosion removes this distance from both sides of a strip.
        if not shapely.is_empty(shapely.buffer(piece, -0.5 * width)):
            return False
        corners = shapely.points(shapely.get_coordinates(piece))
        return all(
            bool(np.all(shapely.dwithin(corners, shapely.boundary(shape), width)))
            for shape in (first, second)
        )


@dataclass(frozen=True, slots=True)
class FeatureAudit:
    """The footprint features, the population raster, and the row labels to report.

    Attributes:
        geometries: The footprint shapes, on the population grid.
        population: The open population raster.
        index: The row labels of the footprint, used in error messages.
    """

    geometries: list[BaseGeometry]
    population: DatasetReader
    index: pd.Index

    def coverage_fractions(
        self,
    ) -> np.ndarray:
        """Return each feature's share of area inside the population raster.

        The share is measured on the flat map of the population raster, after any
        conversion between coordinate systems. So it matches the area the raster can
        actually supply. It is not a share of real surface area on the Earth.

        Returns:
            numpy.ndarray: One share between 0 and 1 for each feature, in the
            same order as the footprint rows.

        Examples:
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     FeatureAudit([box(0, 0, 1, 1)], raster, None).coverage_fractions()
            array([1.])
        """
        footprint = RasterCoverage(self.population).outline()
        values = np.asarray(self.geometries, dtype=object)
        areas = shapely.area(values)
        inside = shapely.area(shapely.intersection(values, footprint))
        fractions = np.divide(
            inside,
            areas,
            out=np.zeros(len(values), dtype=float),
            where=areas > 0,
        )
        fractions = np.clip(fractions, 0.0, 1.0)
        # A shape within a tiny distance of the raster edge counts as fully
        # covered and reports exactly 1. Any other shape stays just below 1, so a
        # share of 1 always means complete.
        covered = RasterCoverage(self.population).covered(values)
        return np.where(covered, 1.0, np.minimum(fractions, _JUST_BELOW_ONE))

    def require_coverage(
        self,
        coverage: np.ndarray,
        *,
        allow_partial_coverage: bool,
    ) -> None:
        """Check that every feature sits inside the outer edge of the population raster.

        Coverage is measured against the outer edge of the raster. No-data cells
        inside that edge, such as ocean or empty land, still count as covered. So
        ordinary coastal polygons are not rejected.

        Args:
            coverage: Each feature's share of area inside the raster.
            allow_partial_coverage: True when the caller accepts partial results.

        Returns:
            None.

        Raises:
            PartialCoverageError: If a feature is partly or entirely outside the raster and
                partial coverage was not allowed. When partial coverage is allowed, a
                feature entirely outside the raster does not raise. It is reported with
                zero coverage and no population.

        Examples:
            >>> import numpy as np
            >>> import pandas as pd
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     FeatureAudit(
            ...         [box(0, 0, 1, 1)], raster, pd.Index([0])
            ...     ).require_coverage(np.array([1.0]), allow_partial_coverage=False)
        """
        outside = coverage <= 0.0
        if outside.any() and not allow_partial_coverage:
            count = int(outside.sum())
            noun = "feature" if count == 1 else "features"
            verb = "falls" if count == 1 else "fall"
            raise PartialCoverageError(
                f"{count} footprint {noun} {verb} entirely outside the population "
                f"raster: {self.describe_rows(outside, coverage)}. "
                f"{self.wrapping_note(outside)}"
                "Use a population raster that covers the footprint, fix the "
                "geometry, or allow partial coverage with "
                "pe.assign_population(footprint, population, "
                "allow_partial_coverage=True). That returns NaN population and "
                "zero coverage for those features."
            )
        if allow_partial_coverage:
            return
        partial = coverage < 1.0
        if not partial.any():
            return
        count = int(partial.sum())
        noun = "feature" if count == 1 else "features"
        verb = "reaches" if count == 1 else "reach"
        # With one feature, say how far it reaches past each side, so the message
        # explains why a share that looks like 100 percent is still refused.
        overhang = (
            RasterCoverage(self.population).describe_overhang(
                self.geometries[int(np.flatnonzero(partial)[0])].bounds
            )
            if count == 1
            else ""
        )
        raise PartialCoverageError(
            f"{count} footprint {noun} {verb} outside the population raster: "
            f"{self.describe_rows(partial, coverage)}. By default, coverage "
            "must be complete, because otherwise the population returned would "
            "leave out everyone in the part of the feature that the raster does "
            f"not reach. {overhang}{self.wrapping_note(partial)}"
            "Clip or fix the geometry so it fits inside the raster, or allow "
            "partial coverage with pe.assign_population(footprint, population, "
            "allow_partial_coverage=True). That returns the partial total plus "
            f"the {COVERAGE_FRACTION_COLUMN!r} and {COVERAGE_COMPLETE_COLUMN!r} "
            "columns."
        )

    def describe_rows(
        self,
        selected: np.ndarray,
        coverage: np.ndarray,
        *,
        measure: str = "covered",
    ) -> str:
        """Name the affected footprint rows and how much of each was covered.

        Args:
            selected: A True or False mask of the affected rows.
            coverage: Each feature's share of area inside the raster.
            measure: The word used to describe the share, such as
                ``"covered"``.

        Returns:
            str: A readable list of row labels and shares. It is shortened when many
            rows are affected.

        Examples:
            >>> import numpy as np
            >>> import pandas as pd
            >>> audit = FeatureAudit([], None, pd.Index(["a", "b"]))
            >>> audit.describe_rows(
            ...     np.array([False, True]),
            ...     np.array([1.0, 0.5]),
            ... )
            "'b' covered 50.0%"
        """
        positions = np.flatnonzero(selected)
        shown = positions[:_REPORTED_ROWS]
        described = ", ".join(
            f"{self.index[position]!r} {measure} {RasterCoverage.format_percent(coverage[position])}"
            for position in shown
        )
        remaining = len(positions) - len(shown)
        if remaining > 0:
            described = f"{described}, and {remaining} more"
        return described

    def wrapping_note(
        self,
        selected: np.ndarray,
    ) -> str:
        """Explain longitude wrapping when shapes sit outside a longitude and latitude raster.

        Args:
            selected: A True or False mask of the affected rows.

        Returns:
            str: A sentence about longitude wrapping, or an empty string when the
            population raster does not use longitude and latitude, or when the
            affected shapes stay inside its range of longitude.

        Examples:
            >>> import numpy as np
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     FeatureAudit([box(0, 0, 1, 1)], raster, None).wrapping_note(
            ...         np.array([True])
            ...     )
            ''
        """
        crs = self.population.crs
        if crs is None or not crs.is_geographic:  # pragma: no cover
            return ""
        left = self.population.bounds.left
        right = self.population.bounds.right
        for position in np.flatnonzero(selected):
            minimum, _, maximum, _ = self.geometries[position].bounds
            if minimum < left or maximum > right:
                return (
                    "Some longitudes fall outside the "
                    f"{left:g} to {right:g} range of the raster. Longitudes are never "
                    "wrapped automatically, so shift them into that range or split "
                    "the geometry at the antimeridian. "
                )
        return ""

    def reject_overlaps(
        self, touching: frozenset[tuple[int, int]] | None = None
    ) -> None:
        """Reject any two features that overlap and share some area.

        Neighbors that only share an edge are allowed, even when rounding leaves
        a hair-thin sliver between them. ``OverlapCheck.reject`` raises a
        ``ValueError`` naming the first two overlapping rows.

        Args:
            touching: The pairs of row positions that touched before
                conversion. Only they may share a rounding sliver. None lets
                every pair share one.

        Examples:
            >>> from shapely.geometry import box
            >>> FeatureAudit(
            ...     [box(0, 0, 1, 1), box(1, 0, 2, 1)], None, None
            ... ).reject_overlaps()
            >>> FeatureAudit(
            ...     [box(0, 0, 2, 2), box(1, 1, 3, 3)], None, None
            ... ).reject_overlaps()
            Traceback (most recent call last):
            ...
            ValueError: footprint vector contains overlapping polygons at row positions 0 and 1; pass allow_overlaps=True to calculate independent, non-additive feature totals.
        """
        OverlapCheck(list(self.geometries), touching).reject()

    def data_fractions(
        self,
        valid_cells: np.ndarray,
        shapes: list[BaseGeometry] | None = None,
    ) -> np.ndarray:
        """Return the share of each feature's area that has real population values.

        No-data cells and area outside the raster both count as having no data.
        The share is the area of source cells that have values, measured on the flat
        map of the population raster. So it can be compared directly with the
        coverage that the strict default checks, which is measured the same way. It
        is not real surface area on the Earth, unlike
        ``population_coverage_fraction``. On a raster in longitude and latitude, the
        two differ a lot away from the equator. It is also not a share of the
        population. Never use it to scale up or guess a partial total.

        Args:
            valid_cells: The count of cells with values for each feature, from exactextract,
                measured in whole and partial cells.
            shapes: The shapes ``valid_cells`` was measured from, when they
                differ from the features, such as after rounding. None means
                the features.

        Returns:
            numpy.ndarray: One share between 0 and 1 for each feature, in the
            same order as the footprint rows. It is exactly 1 when every part of the
            feature has values.

        Examples:
            >>> import numpy as np
            >>> import rasterio
            >>> from shapely.geometry import box
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     FeatureAudit([box(0, 0, 1, 1)], raster, None).data_fractions(
            ...         np.array([1.0])
            ...     )
            array([1.])
        """
        measured = np.asarray(
            self.geometries if shapes is None else shapes, dtype=object
        )
        return RasterCoverage(self.population).data_fractions(valid_cells, measured)

    def require_population_data(
        self,
        data: np.ndarray,
        *,
        allow_missing_population_data: bool,
        outside: np.ndarray,
    ) -> None:
        """Check that the population raster has values under every feature.

        Args:
            data: The share of each feature's area that has real population
                values.
            allow_missing_population_data: True when the caller accepts ``NaN`` for features that
                have no population values.
            outside: True for each feature entirely outside the raster. These
                were already allowed by partial coverage, so they are not
                checked here.

        Returns:
            None.

        Raises:
            MissingPopulationDataError: If the raster has no values under a feature that sits
                inside it and missing data was not allowed.

        Examples:
            >>> import numpy as np
            >>> import pandas as pd
            >>> audit = FeatureAudit([], None, pd.Index([0]))
            >>> audit.require_population_data(
            ...     np.array([1.0]),
            ...     allow_missing_population_data=False,
            ...     outside=np.array([False]),
            ... )
        """
        if allow_missing_population_data:
            return
        missing = (data <= 0.0) & ~outside
        if not missing.any():
            return
        count = int(missing.sum())
        noun = "feature" if count == 1 else "features"
        verb = "has" if count == 1 else "have"
        raise MissingPopulationDataError(
            f"{count} footprint {noun} {verb} no population values anywhere the raster "
            f"covers {'it' if count == 1 else 'them'}: "
            f"{self.describe_rows(missing, data, measure='has population data for')}. "
            "Every cell the raster has there is no-data. No-data means the "
            "population source has nothing to say about that place. It is not "
            "proof that nobody lives there, so it is not reported as zero. Use a "
            "population raster that has values there, or allow missing data with "
            "pe.assign_population(footprint, population, "
            "allow_missing_population_data=True). That returns NaN for those "
            f"features, along with the {DATA_FRACTION_COLUMN!r} and "
            f"{DATA_COMPLETE_COLUMN!r} columns."
        )

    @staticmethod
    def ordered_totals(
        summary: pd.DataFrame,
        *,
        expected_rows: int,
        spatial_coverage: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return population totals and counts of cells with values, in feature order.

        The numbers come from exactextract, the tool that adds up raster cells under
        each shape. A feature with no cells that have values gets ``NaN`` instead of
        zero. No-data means the source has nothing to say about that place, so it
        cannot stand in for a count of zero people.

        Args:
            summary: The exactextract output, with one row for each footprint
                feature.
            expected_rows: The number of footprint features asked for.
            spatial_coverage: The share of each feature inside the raster, already
                checked. A feature entirely outside the raster has a share of zero
                and gets ``NaN``.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: One population total (zero or more)
            for each feature, which is ``NaN`` where no cells with values were
            found, and the matching count of cells with values, counting whole
            and partial cells.

        Raises:
            RuntimeError: If exactextract returns a result that is incomplete or cannot be
                used.

        Examples:
            >>> import numpy as np
            >>> import pandas as pd
            >>> FeatureAudit.ordered_totals(
            ...     pd.DataFrame(
            ...         {
            ...             _ROW_ID: [0],
            ...             "sum": [2.0],
            ...             "count": [1.0],
            ...         }
            ...     ),
            ...     expected_rows=1,
            ...     spatial_coverage=np.array([1.0]),
            ... )
            (array([2.]), array([1.]))
        """
        required = {_ROW_ID, "sum", "count"}
        if not required.issubset(summary.columns) or len(summary) != expected_rows:
            raise RuntimeError(
                "Exactextract returned a result that does not look right."
            )
        if (
            spatial_coverage.shape != (expected_rows,)
            or not np.isfinite(spatial_coverage).all()
            or (spatial_coverage < 0).any()
        ):
            raise RuntimeError(
                "Coverage must be checked before population totals are worked out."
            )
        ordered = summary.sort_values(_ROW_ID, kind="stable")
        row_ids = ordered[_ROW_ID].to_numpy(dtype=np.int64)
        if not np.array_equal(row_ids, np.arange(expected_rows, dtype=np.int64)):
            raise RuntimeError(
                "Exactextract did not return every feature exactly once."
            )
        valid_cell_count = ordered["count"].to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(valid_cell_count).all() or (valid_cell_count < 0).any():
            raise RuntimeError(
                "Exactextract returned a count of cells with values that is not valid."
            )
        totals = ordered["sum"].to_numpy(dtype=float, na_value=np.nan)
        no_valid_cells = valid_cell_count <= 0
        totals = np.where(no_valid_cells, np.nan, totals)
        if not np.isfinite(totals[~no_valid_cells]).all():
            raise RuntimeError(
                "Exactextract returned a population total that is not a real number."
            )
        if (totals[~no_valid_cells] < 0).any():
            raise RuntimeError("Exactextract returned a negative population total.")
        return totals, valid_cell_count
