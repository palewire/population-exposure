"""Checks on how footprint features line up with the population raster."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import shapely

from population_exposure._coverage import _JUST_BELOW_ONE, RasterCoverage
from population_exposure._errors import MissingPopulationDataError, PartialCoverageError

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd
    from rasterio.io import DatasetReader
    from shapely.geometry.base import BaseGeometry

COVERAGE_FRACTION_COLUMN = "population_coverage_fraction"
COVERAGE_COMPLETE_COLUMN = "population_coverage_complete"
DATA_FRACTION_COLUMN = "population_data_fraction"
DATA_COMPLETE_COLUMN = "population_data_complete"
_ROW_ID = "__population_exposure_row__"
_REPORTED_ROWS = 5
# Rounding moves a point by about this share of the size of its coordinates. A
# shared piece no wider than that, on average, is rounding along a shared edge.
ROUNDING_SHARE = 1e-9
# A conversion sliver between neighbors is forgiven only while it stays below
# this share of the smaller neighbor's area.
SLIVER_SHARE = 0.01


@dataclass(frozen=True, slots=True)
class OverlapCheck:
    """Find two shapes that share a real piece of area, not just an edge.

    Each piece the two shapes share is measured by its average width: its area
    divided by half its perimeter. A thin sliver along a shared edge is very
    narrow however long it is, while a real overlap is wide somewhere. Each piece
    is judged on its own, so a small real overlap is caught even when the shapes
    are huge.

    Attributes:
        shapes: One shape per feature, all in the same coordinate system.
        allowed_width: The widest a shared piece may be, on average, in the units
            of the coordinate system, before it counts as an overlap. It applies
            only to the pairs in ``neighbors``, and only while all they share is
            below ``SLIVER_SHARE`` of the smaller shape. Rounding error is
            always allowed for every pair.
        neighbors: The pairs of row positions, smaller first, that may use
            ``allowed_width``.
    """

    shapes: list[BaseGeometry]
    allowed_width: float = 0.0
    neighbors: frozenset[tuple[int, int]] = frozenset()

    @staticmethod
    def touching_pairs(shapes: Sequence[BaseGeometry]) -> frozenset[tuple[int, int]]:
        """Return the pairs of shapes that touch or share an edge.

        Args:
            shapes: One shape per feature.

        Returns:
            frozenset[tuple[int, int]]: The row positions of each touching pair,
            smaller first.

        Examples:
            >>> from shapely.geometry import box
            >>> sorted(
            ...     OverlapCheck.touching_pairs(
            ...         [box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 5, 6, 6)]
            ...     )
            ... )
            [(0, 1)]
        """
        values = np.asarray(list(shapes), dtype=object)
        pairs = shapely.STRtree(values).query(values, predicate="intersects")
        return frozenset(
            (int(left), int(right))
            for left, right in zip(pairs[0], pairs[1], strict=True)
            if left < right
        )

    def first_overlap(self) -> tuple[int, int] | None:
        """Return the row positions of the first two overlapping shapes.

        Returns:
            tuple[int, int] | None: The two row positions, smaller first, or
            None when no two shapes overlap.

        Examples:
            >>> from shapely.geometry import box
            >>> OverlapCheck([box(0, 0, 1, 1), box(1, 0, 2, 1)]).first_overlap()
            >>> OverlapCheck([box(0, 0, 2, 2), box(1, 1, 3, 3)]).first_overlap()
            (0, 1)
            >>> OverlapCheck(
            ...     [box(0, 0, 1, 1), box(0.999, 0, 2, 1)],
            ...     allowed_width=0.1,
            ...     neighbors=frozenset({(0, 1)}),
            ... ).first_overlap()
            >>> OverlapCheck(
            ...     [box(0, 0, 1, 1), box(0.999, 0, 2, 1)], allowed_width=0.1
            ... ).first_overlap()
            (0, 1)
        """
        values = np.asarray(self.shapes, dtype=object)
        pairs = shapely.STRtree(values).query(values, predicate="intersects")
        for left, right in zip(pairs[0], pairs[1], strict=True):
            if left >= right:
                continue
            allowed = (
                self.allowed_width if (int(left), int(right)) in self.neighbors else 0.0
            )
            if self._overlap(values[left], values[right], allowed):
                return int(left), int(right)
        return None

    @staticmethod
    def _overlap(first: BaseGeometry, second: BaseGeometry, allowed: float) -> bool:
        """Say whether two shapes share more than a sliver.

        Args:
            first: One shape.
            second: Another shape.
            allowed: The widest a shared piece may be, on average, on top of
                rounding error. When it is above 0, all the pair shares must also
                stay below ``SLIVER_SHARE`` of the smaller shape.

        Returns:
            bool: True when the shapes share more than the allowance.

        Examples:
            >>> from shapely.geometry import box
            >>> OverlapCheck._overlap(box(0, 0, 2, 2), box(1, 1, 3, 3), 0.0)
            True
            >>> OverlapCheck._overlap(box(0, 0, 1, 1), box(1, 0, 2, 1), 0.0)
            False
            >>> OverlapCheck._overlap(box(0, 0, 1, 1), box(0.5, 0, 0.6, 1), 1.0)
            True
        """
        shared = shapely.intersection(first, second)
        shared_area = shapely.area(shared)
        if shared_area <= 0:
            return False
        smaller = min(shapely.area(first), shapely.area(second))
        if allowed > 0 and shared_area > SLIVER_SHARE * smaller:
            return True
        bounds = np.abs(np.concatenate([first.bounds, second.bounds]))
        rounding = ROUNDING_SHARE * max(float(bounds.max()), 1.0)
        limit = allowed + rounding
        for piece in shapely.get_parts(shared):
            area = shapely.area(piece)
            if area > 0 and 2 * area / shapely.length(piece) > limit:
                return True
        return False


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
        self,
        prepared: Sequence[BaseGeometry] | None = None,
        *,
        conversion_allowance: float = 0.0,
    ) -> None:
        """Reject any two features that overlap and share some area.

        Neighbors that only share an edge are allowed, even when rounding or a
        change of coordinate system leaves a thin sliver between them. The shapes
        are checked twice:

        1. As drawn (``prepared``), where only rounding error is forgiven. This
           catches every real overlap, however narrow.
        2. On the population grid (``geometries``). For shapes that already
           touched as drawn, a sliver up to ``conversion_allowance`` wide is
           also forgiven, because converting two neighbors can bend their shared
           edge differently. It must stay below ``SLIVER_SHARE`` of the smaller
           shape. Shapes that did not touch get no allowance, so shapes that land
           on the same place only after conversion, such as longitudes 350 and
           -10, are refused however small they are.

        Args:
            prepared: The shapes before any change of coordinate system, one per
                feature. Defaults to ``geometries``.
            conversion_allowance: How far a conversion may move an edge, in the
                units of the population grid. Use 0 when nothing was converted.

        Raises:
            ValueError: If any two features overlap.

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
        if prepared is None:
            checks = [OverlapCheck(list(self.geometries))]
        else:
            checks = [
                OverlapCheck(list(prepared)),
                OverlapCheck(
                    list(self.geometries),
                    conversion_allowance,
                    OverlapCheck.touching_pairs(prepared),
                ),
            ]
        for check in checks:
            found = check.first_overlap()
            if found is not None:
                left, right = found
                raise ValueError(
                    "footprint vector contains overlapping polygons at row positions "
                    f"{left} and {right}; pass allow_overlaps=True to calculate "
                    "independent, non-additive feature totals."
                )

    def data_fractions(
        self,
        valid_cells: np.ndarray,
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
        shapes = np.asarray(self.geometries, dtype=object)
        return RasterCoverage(self.population).data_fractions(valid_cells, shapes)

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
