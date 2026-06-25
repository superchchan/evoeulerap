"""Shape creation functions."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from shapely import set_precision
from shapely.affinity import rotate, scale, translate
from shapely.geometry import MultiPoint, Point, Polygon

from evoeulerap.config import GRID_SIZE, RESOLUTION
from evoeulerap.shapes.transforms import smooth_polygon


def create_ellipse(
    cx: float, cy: float, rx: float, ry: float, angle: float
) -> Polygon:
    """Create an ellipse.

    Args:
        cx: A float representing the x-coordinate of the center.
        cy: A float representing the y-coordinate of the center.
        rx: A float representing the radius along the x-axis.
        ry: A float representing the radius along the y-axis.
        angle: A float representing the rotation angle in degrees.

    Returns:
        A Shapely Polygon representing the ellipse.

    Raises:
        ValueError: If rx <= 0.
        ValueError: If ry <= 0.
    """
    if rx <= 0:
        raise ValueError("rx must be positive")
    if ry <= 0:
        raise ValueError("ry must be positive")
    ellipse = Point(0, 0).buffer(1.0, resolution=RESOLUTION)
    ellipse = scale(ellipse, xfact=rx, yfact=ry)
    ellipse = rotate(ellipse, angle)
    ellipse = translate(ellipse, xoff=cx, yoff=cy)
    return ellipse


def create_shape(
    shape: str,
    params: NDArray[np.float64],
) -> Polygon:
    """Create a shape based on shape name and parameters.

    Create an ellipse or an arbitrary curve using the provided parameters.

    Args:
        shape: A string representing the shape name.
        params: A NDArray[np.float64] representing the parameters for the
        shape.

    Returns:
        A Shapely Polygon representing the created shape.

    Raises:
        ValueError: If setting precision on an ellipse does not return a
        valid polygon.
        ValueError: If convex hull does not return a valid polygon.
        ValueError: If setting precision on a convex polygon does not return a
        valid polygon.
        ValueError: If the shape name is unsupported.
    """
    if shape == "ellipse":
        ellipse = create_ellipse(*params)
        snapped_ellipse = set_precision(ellipse, GRID_SIZE)
        if (
            snapped_ellipse is None
            or not isinstance(snapped_ellipse, Polygon)
            or snapped_ellipse.is_empty
            or not snapped_ellipse.is_valid
            or snapped_ellipse.area == 0.0
        ):
            cx = params[0]
            cy = params[1]
            rx = params[2]
            ry = params[3]
            angle = params[4]
            print(
                f"ERROR: setting precision on an {shape} does not return a "
                f"valid polygon\n"
                f"{shape} params: cx={cx}, cy={cy}, rx={rx}, ry={ry}, "
                f"angle={angle}\n"
                f"geometry before setting precision on an {shape}: {ellipse}\n"
                f"geometry after setting precision on an {shape}: "
                f"{snapped_ellipse}"
            )
            raise ValueError(
                f"setting precision on an {shape} does not return a valid "
                f"polygon"
            )
        return snapped_ellipse
    elif shape == "arbitrary_shape":
        vertex_count = int(round(params[-1]))
        coords_flat = params[:-1]
        points = []
        for i in range(0, vertex_count * 2, 2):
            points.append((coords_flat[i], coords_flat[i + 1]))
        # Apply the convex hull to ensure a simple, convex polygon.
        hull = MultiPoint(points).convex_hull
        if (
            hull is None
            or not isinstance(hull, Polygon)
            or hull.is_empty
            or not hull.is_valid
            or hull.area == 0.0
        ):
            print(
                f"ERROR: convex hull does not return a valid polygon\n"
                f"geometry before applying convex hull on an {shape}: "
                f"{Polygon(points)}\n"
                f"geometry after applying convex hull on an {shape}: {hull}"
            )
            raise ValueError("convex hull does not return a valid polygon")
        snapped_hull = set_precision(hull, GRID_SIZE)
        if (
            snapped_hull is None
            or not isinstance(snapped_hull, Polygon)
            or snapped_hull.is_empty
            or not snapped_hull.is_valid
            or snapped_hull.area == 0.0
        ):
            print(
                f"ERROR: setting precision on a convex polygon does not "
                f"return a valid polygon\n"
                f"geometry before setting precision on a convex polygon: "
                f"{hull}\n"
                f"geometry after setting precision on a convex polygon: "
                f"{snapped_hull}"
            )
            raise ValueError(
                "setting precision on a convex polygon does not return a "
                "valid polygon"
            )
        # Apply the Chaikin smoothing.
        smoothed_polygon = smooth_polygon(snapped_hull)
        if (
            smoothed_polygon is None
            or not isinstance(smoothed_polygon, Polygon)
            or smoothed_polygon.is_empty
            or not smoothed_polygon.is_valid
            or smoothed_polygon.area == 0.0
        ):
            return snapped_hull
        snapped_smoothed_polygon = set_precision(smoothed_polygon, GRID_SIZE)
        if (
            snapped_smoothed_polygon is None
            or not isinstance(snapped_smoothed_polygon, Polygon)
            or snapped_smoothed_polygon.is_empty
            or not snapped_smoothed_polygon.is_valid
            or snapped_smoothed_polygon.area == 0.0
        ):
            return snapped_hull
        return snapped_smoothed_polygon
    else:
        raise ValueError(f"unsupported shape: {shape}")
