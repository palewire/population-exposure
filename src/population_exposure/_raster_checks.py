"""Check that a raster is usable, and choose how strictly to compare population totals."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rasterio.io import DatasetReader

# Lining up two rasters that already share a coordinate system is plain math, so
# only tiny rounding errors are expected. Converting between coordinate systems
# adds a small difference of its own from GDAL, the mapping software. It has
# been measured at about 1e-4.
SAME_CRS_CONSERVATION_TOLERANCE = 1e-6
CROSS_CRS_CONSERVATION_TOLERANCE = 1e-3


# Match whole labels or units so that prose about a count raster's source
# does not get mistaken for the units of the values actually in the band.
_LENGTH_UNIT = r"(?:km|m|mi|kilomet(?:er|re)s?|met(?:er|re)s?|miles?)"
_AREA_UNIT = rf"(?:{_LENGTH_UNIT}\s*(?:\^|\*\*)?2|(?:square\s+|sq\.?\s*){_LENGTH_UNIT}|ha|hectares?|acres?)"
_AREA_DENOMINATOR = rf"(?:[0-9]+(?:\.[0-9]+)?\s*)?{_AREA_UNIT}"
_POPULATION_UNIT = r"(?:(?:number\s+of\s+)?(?:people|persons?|population|inhabitants?|capita|residents?|individuals?))"
_DENSITY_UNIT = (
    rf"(?:(?:{_POPULATION_UNIT}|1)?\s*/\s*{_AREA_DENOMINATOR}"
    rf"|(?:{_POPULATION_UNIT}\s+)?per\s+{_AREA_DENOMINATOR}"
    rf"|(?:{_POPULATION_UNIT}(?:\s+|\s*[.*·×]\s*))?"
    rf"{_LENGTH_UNIT}\s*(?:\^|\*\*)?\s*-\s*2"
    r"|density)"
)
# Recognize common date and estimate qualifiers without consuming free-form
# descriptions of how the raster was made.
_DENSITY_QUALIFIER = (
    r"(?:[0-9]{4}(?:\s+(?:estimates?|est\.?))?|estimates?(?:\s+[0-9]{4})?)"
)
_DENSITY_SUFFIX = (
    rf"(?:\s+{_DENSITY_QUALIFIER}|\s*[,;:]\s*{_DENSITY_QUALIFIER}"
    rf"|\s*\(\s*{_DENSITY_QUALIFIER}\s*\))"
)
_QUALIFIED_DENSITY_UNIT = rf"{_DENSITY_UNIT}(?:{_DENSITY_SUFFIX})?"
_WRAPPED_DENSITY_UNIT = (
    rf"(?:\(\s*{_QUALIFIED_DENSITY_UNIT}\s*\)|\[\s*{_QUALIFIED_DENSITY_UNIT}\s*\])"
)
# Limit leading qualifiers to years and recognizable product names so an
# arbitrary phrase ending in "population density" cannot match.
_YEAR_PREFIX = r"(?:[0-9]{4}\s+)"
_PROVIDER_PREFIX = r"(?:(?:worldpop|landscan|ghs[- ]pop|ghsl|gpw(?:v4)?|hrsl)\s+)"
_DENSITY_PREFIX = (
    rf"(?:{_YEAR_PREFIX}(?:{_PROVIDER_PREFIX})?|{_PROVIDER_PREFIX}(?:{_YEAR_PREFIX})?)"
)
_DENSITY_LABEL = re.compile(
    rf"(?:(?:{_DENSITY_UNIT}|{_WRAPPED_DENSITY_UNIT}|"
    rf"(?:{_DENSITY_PREFIX})?(?:(?:estimated|gridded|residential|ambient)\s+)*(?:population(?:\s+|-))?density)"
    rf"(?:{_DENSITY_SUFFIX})?"
    rf"(?:(?:\s*[,;:–—-]\s*|\s+)(?:{_DENSITY_UNIT}|{_WRAPPED_DENSITY_UNIT})"
    rf"|{_WRAPPED_DENSITY_UNIT})?"
    rf"(?:{_DENSITY_SUFFIX})?)\.?"
)


def _describes_density(label: str) -> bool:
    """Tell if a band label names density or gives units per area.

    Args:
        label: A band description, long name, or unit string.

    Returns:
        Whether the label identifies values as density.

    Examples:
        >>> _describes_density("Population density, persons per square kilometer")
        True
        >>> _describes_density(
        ...     "Population count derived from a layer in persons per km²"
        ... )
        False
    """
    normalized = (
        unicodedata.normalize("NFKC", label)
        .casefold()
        .replace("−", "-")
        .replace("_", " ")
    )
    return _DENSITY_LABEL.fullmatch(normalized.strip()) is not None


@dataclass(frozen=True, slots=True)
class RasterChecks:
    """Checks on one open raster.

    Attributes:
        dataset: The open raster.
    """

    dataset: DatasetReader

    def validate_grid(self, *, name: str) -> None:
        """Check that a raster knows where it is on the map and has a usable size.

        Args:
            name: The name of the input, used in error messages, such as
                ``"footprint"``.

        Returns:
            None.

        Raises:
            ValueError: If the raster has no coordinate system, no transform that places
                it on the map, or a size or edges that cannot be used.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterChecks(raster).validate_grid(name="population")
        """
        if self.dataset.crs is None:
            raise ValueError(f"{name} raster must define a CRS.")
        if self.dataset.width <= 0 or self.dataset.height <= 0:  # pragma: no cover
            raise ValueError(
                f"The {name} raster width and height must be greater than zero."
            )
        coefficients = np.asarray(tuple(self.dataset.transform)[:6], dtype=float)
        if (  # pragma: no cover
            not np.isfinite(coefficients).all()
            or self.dataset.transform.determinant == 0
        ):
            raise ValueError(
                f"The {name} raster must have a transform made of real numbers that can be reversed."
            )
        if self.dataset.transform.is_identity:
            raise ValueError(
                f"The {name} raster must have a georeferencing transform (a rule that places it on the map)."
            )
        bounds = np.asarray(self.dataset.bounds, dtype=float)
        if not np.isfinite(bounds).all():  # pragma: no cover
            raise ValueError(f"The {name} raster edges must be real numbers.")
        if self.dataset.bounds.left >= self.dataset.bounds.right:  # pragma: no cover
            raise ValueError(f"The {name} raster must have a width greater than zero.")
        if self.dataset.bounds.bottom >= self.dataset.bounds.top:  # pragma: no cover
            raise ValueError(f"The {name} raster must have a height greater than zero.")

    def require_north_up(self, *, name: str) -> None:
        """Check that a raster has north at the top, with no rotation or shear.

        A raster result labels its cells with one ``x`` value for each column
        and one ``y`` value for each row. That only works when the grid is not
        tilted.

        Args:
            name: The name of the input, used in error messages, such as
                ``"footprint"``.

        Returns:
            None.

        Raises:
            ValueError: If the raster is rotated or sheared.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("footprint.tif") as raster:  # doctest: +SKIP
            ...     RasterChecks(raster).require_north_up(name="footprint")
        """
        transform = self.dataset.transform
        if transform.b != 0 or transform.d != 0:
            raise ValueError(
                f"The {name} raster is rotated or sheared. Its grid must have north "
                "at the top. Warp it to a north-up grid first, for example with "
                "gdalwarp or rasterio.warp.reproject."
            )

    def check_structure(self) -> None:
        """Check the parts of a population raster that can be read without its cells.

        Returns:
            None.

        Raises:
            ValueError: If the raster has no usable grid, has more than one band,
                has a no-data value that cannot be used, stores counts with a scale
                or offset, or describes density instead of counts.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterChecks(raster).check_structure()
        """
        self.validate_grid(name="population")
        if self.dataset.count != 1:
            raise ValueError(
                "The population raster must have exactly one band of counts; "
                f"found {self.dataset.count}."
            )
        if self.dataset.scales[0] != 1.0 or self.dataset.offsets[0] != 0.0:
            raise ValueError(
                "The population raster stores its values with a scale or offset. "
                "Write the actual population counts to a new raster with a band "
                "scale of 1 and an offset of 0."
            )
        nodata = self.dataset.nodata
        if nodata is not None and not (np.isfinite(nodata) or np.isnan(nodata)):
            raise ValueError(
                "The population raster no-data value must be a real number or NaN."
            )
        self._validate_count_metadata()

    def scan_values(self) -> float:
        """Read every cell of a population raster, check the values, and total them.

        Returns:
            float: The sum of all the population values that are not no-data.

        Raises:
            ValueError: If any value is negative or not a real number, or if no
                cell has a valid count.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterChecks(raster).scan_values()
            10.0
        """
        total = 0.0
        valid_cells = 0
        for _, window in self.dataset.block_windows(1):
            values = self.dataset.read(1, window=window, masked=True)
            valid = np.asarray(values.compressed(), dtype=float)
            if not np.isfinite(valid).all():
                raise ValueError(
                    "Population raster values must be real numbers, except for no-data."
                )
            if (valid < 0).any():
                raise ValueError("Population raster values cannot be negative.")
            total += float(valid.sum(dtype=np.float64))
            valid_cells += valid.size
        if valid_cells == 0:
            raise ValueError(
                "The population raster must have at least one cell with a valid count."
            )
        return total

    def validate_population(self) -> float:
        """Check a population raster that has one band of counts, and return its total.

        Every cell is read, every time. A ``ValueError`` is raised if the raster has
        more than one band, has a no-data value that cannot be used, stores counts
        with a scale or offset, describes density instead of counts, holds negative
        values or values that are not real numbers, or has no valid cells.

        Returns:
            float: The sum of all the population values that are not no-data.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterChecks(raster).validate_population()
            10.0
        """
        self.check_structure()
        return self.scan_values()

    def _validate_count_metadata(self) -> None:
        """Reject a raster whose labels say it holds density instead of counts.

        Labels on the band and on the whole file are both read, so a
        single-band file labeled at the file level is checked too.

        Raises:
            ValueError: If the labels on the raster say it holds density
                (people per area) instead of counts of people.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("population.tif") as raster:  # doctest: +SKIP
            ...     RasterChecks(raster)._validate_count_metadata()
        """
        levels = [
            {str(key).lower(): str(value).lower() for key, value in tags.items()}
            for tags in (self.dataset.tags(1), self.dataset.tags())
        ]
        for tags in levels:
            semantics = tags.get("population_semantics")
            if semantics is not None and semantics != "count":
                raise ValueError(
                    "The population raster metadata must say "
                    "population_semantics=count."
                )
        labels = (
            *(
                tags.get(name)
                for tags in levels
                for name in ("description", "long_name", "unit", "units")
            ),
            *self.dataset.descriptions,
            *self.dataset.units,
        )
        if any(label and _describes_density(label) for label in labels):
            raise ValueError(
                "The population raster metadata describes density. Provide counts of people instead."
            )

    def select_footprint_band(
        self,
        requested: int | None,
    ) -> int:
        """Pick one footprint band. Never guess when there are several bands.

        Args:
            requested: A band number, starting at 1, or None for a raster with one band.

        Returns:
            int: The band number to use, starting at 1.

        Raises:
            ValueError: If the raster has no bands, has several bands and none was
                requested, or the requested band does not exist.

        Examples:
            >>> import rasterio
            >>> with rasterio.open("footprint.tif") as raster:  # doctest: +SKIP
            ...     RasterChecks(raster).select_footprint_band(None)
            1
        """
        if self.dataset.count < 1:  # pragma: no cover
            raise ValueError("The footprint raster must have at least one band.")
        if requested is None:
            if self.dataset.count != 1:
                raise ValueError(
                    "The footprint raster has more than one band. Pick one with footprint_band."
                )
            return 1
        if requested < 1 or requested > self.dataset.count:
            raise ValueError(
                f"footprint_band must be between 1 and {self.dataset.count}. Got {requested}."
            )
        return requested


class ConservationTolerance:
    """How far apart the two population totals may be."""

    @staticmethod
    def resolve(
        conservation_tolerance: float | None,
        *,
        reprojecting: bool,
    ) -> float:
        """Return how far apart the two population totals may be.

        The allowed difference is a share of the total. When both rasters use the
        same coordinate system, lining them up is plain math, so the difference
        stays very small. When coordinate systems differ, the grid outline
        and cell edges are converted separately. The default of ``1e-3`` allows
        for small differences in how those boundaries follow curves.

        Args:
            conservation_tolerance: The allowed difference you chose, or None to use
                the default.
            reprojecting: True when the footprint is converted to the population
                coordinate system for the calculation.

        Returns:
            float: The allowed difference, as a share of the total.

        Examples:
            >>> ConservationTolerance.resolve(None, reprojecting=False)
            1e-06
            >>> ConservationTolerance.resolve(None, reprojecting=True)
            0.001
            >>> ConservationTolerance.resolve(0.5, reprojecting=True)
            0.5
        """
        if conservation_tolerance is not None:
            return float(conservation_tolerance)
        if reprojecting:
            return CROSS_CRS_CONSERVATION_TOLERANCE
        return SAME_CRS_CONSERVATION_TOLERANCE
