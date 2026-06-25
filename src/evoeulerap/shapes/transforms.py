"""Shape transformation functions."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from evoeulerap.config import CHAIKIN_DEFAULT_ITERS


def chaikin(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Apply one iteration of Chaikin's corner-cutting algorithm.

    Args:
        coords: A list of tuples of two floats representing the coordinates of
        vertices forming a closed polygon.

    Returns:
        A list of tuples of two floats representing the coordinates of vertices
        forming a smoothed, closed polygon.

    Raises:
        ValueError: If len(coords) < 4.
        ValueError: If coords[0] != coords[-1].
    """
    if len(coords) < 4:
        raise ValueError("len(coords) must be >= 4")
    if coords[0] != coords[-1]:
        raise ValueError(
            "first and last coordinates must match to form a closed polygon"
        )
    new_coords = []
    for i in range(len(coords) - 1):
        coords_a = np.array(coords[i], dtype=float)
        coords_b = np.array(coords[i + 1], dtype=float)
        q = 0.75 * coords_a + 0.25 * coords_b
        r = 0.25 * coords_a + 0.75 * coords_b
        new_coords.append((float(q[0]), float(q[1])))
        new_coords.append((float(r[0]), float(r[1])))
    # Close the polygon by adding the first coords.
    new_coords.append(new_coords[0])
    return new_coords


def smooth_polygon(
    polygon: Polygon, iterations: int = CHAIKIN_DEFAULT_ITERS
) -> BaseGeometry:
    """Smooth a polygon.

    Apply Chaikin's corner-cutting algorithm with the specified number of
    iterations.

    Args:
        polygon: A Shapely Polygon.
        iterations: An integer representing the number of iterations.

    Returns:
        A Shapely BaseGeometry representing the smoothed geometry.

    Raises:
        ValueError: If iterations <= 0.
        ValueError: If polygon is not a simple polygon.
    """
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if (
        polygon is None
        or polygon.is_empty
        or polygon.area == 0.0
        or not isinstance(polygon, Polygon)
        or not polygon.is_valid
    ):
        raise ValueError("input of Chaikin's must be a simple polygon")
    coords = list(zip(*polygon.exterior.coords.xy))
    for _ in range(iterations):
        coords = chaikin(coords)
    return Polygon(coords)
