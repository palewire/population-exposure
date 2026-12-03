"""Tests for moving points through a grid transform."""

from __future__ import annotations

import pytest
from affine import Affine
from rasterio.transform import from_origin

from population_exposure.raster import _apply_transform

TRANSFORMS = {
    "north_up": from_origin(100.0, 500.0, 10.0, 10.0),
    "rotated": Affine.rotation(30) * Affine.translation(5, 7) * Affine.scale(2, -3),
    "sheared": Affine(2.0, 0.5, 10.0, 0.25, -3.0, 40.0),
    "flipped": Affine(-1.5, 0.0, 20.0, 0.0, 1.5, -20.0),
}
POINTS = [(0, 0), (4, 0), (4, 6), (0, 6), (2.5, -1.25)]


@pytest.mark.parametrize("name", TRANSFORMS)
@pytest.mark.parametrize("point", POINTS)
def test_matches_the_affine_operator_when_it_exists(
    name: str, point: tuple[float, float]
) -> None:
    """The helper agrees with the `@` operator on newer affine releases."""
    transform = TRANSFORMS[name]
    try:
        expected = transform @ point
    except TypeError:
        pytest.skip("This affine release cannot multiply a transform by a point.")
    assert _apply_transform(transform, *point) == pytest.approx(expected, abs=1e-12)


def test_north_up_corners() -> None:
    """A north-up grid places its corners where expected."""
    transform = TRANSFORMS["north_up"]
    assert _apply_transform(transform, 0, 0) == (100.0, 500.0)
    assert _apply_transform(transform, 4, 6) == (140.0, 440.0)


def test_rotated_grid_by_hand() -> None:
    """A quarter turn swaps the axes."""
    transform = Affine(0.0, -1.0, 0.0, 1.0, 0.0, 0.0)
    assert _apply_transform(transform, 3, 5) == (-5.0, 3.0)


def test_sheared_grid_by_hand() -> None:
    """Shear mixes the row position into the first coordinate."""
    assert _apply_transform(TRANSFORMS["sheared"], 4, 6) == (
        2 * 4 + 0.5 * 6 + 10,
        0.25 * 4 - 3 * 6 + 40,
    )
