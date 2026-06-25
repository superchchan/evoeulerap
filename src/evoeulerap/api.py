"""Public APIs."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
from matplotlib.figure import Figure as PltFigure
from plotly.graph_objects import Figure as GoFigure
from shapely.geometry import MultiPolygon, Polygon

from evoeulerap.config import (
    DEFAULT_N_GEN,
    DEFAULT_N_PROCESS,
    DIAGRAM_FIGSIZE,
    DIAGRAM_LINEWIDTH,
    FILL_COLOR,
    LEGEND_BBOX_TO_ANCHOR,
    LEGEND_LOC,
    OBJECTIVE_NAMES,
    PCP_BOTTOM_MARGIN,
    PCP_FONT_COLOR,
    PCP_FONT_SIZE,
    PCP_HEIGHT,
    PCP_LEFT_MARGIN,
    PCP_RIGHT_MARGIN,
    PCP_TEMPLATE,
    SHADE_COLOR,
    ZONE_LABEL_FONTSIZE,
)
from evoeulerap.optimization import compute_diag_error, compute_stress
from evoeulerap.optimization import optimize as _optimize
from evoeulerap.optimization import split_params
from evoeulerap.result import Result
from evoeulerap.shapes.creation import create_shape
from evoeulerap.solution import Solution
from evoeulerap.utils import get_colors
from evoeulerap.zone import (
    all_zone_labels,
    compute_zone_geoms,
    format_connectivity_status,
)


def optimize(
    area_spec: dict[str, float],
    shape: str,
    algorithm: str,
    n_gen: int = DEFAULT_N_GEN,
    n_process: int = DEFAULT_N_PROCESS,
    time: int | None = None,
) -> Result:
    """Start an optimization.

    Args:
        area_spec: A dictionary mapping zone labels to target areas.
        shape: A string representing the shape type for all curves.
        algorithm: A string representing the optimization algorithm.
        n_gen: An integer representing the number of generations.
        n_process: An integer representing the number of processes for
        parallelization.
        time: An optional integer representing the time in seconds.

    Returns:
        A Result.
    """
    return _optimize(
        area_spec,
        shape,
        algorithm,
        n_gen=n_gen,
        n_process=n_process,
        time=time,
    )


def pcp(result: Result) -> GoFigure:
    """Create a parallel coordinates plot visualizing the solutions.

    Args:
        result: A Result.

    Returns:
        A Plotly Figure showing the parallel coordinates plot.
    """
    # Create a DataFrame containing objective values for all solutions from the
    # set of non-dominated solutions.
    df = pd.DataFrame(data=result.res.F, columns=OBJECTIVE_NAMES)
    # Add an "Index" column so each solution can be traced.
    df["Index"] = df.index
    dimensions = ["Index"] + OBJECTIVE_NAMES
    fig = px.parallel_coordinates(
        data_frame=df,
        dimensions=dimensions,
        labels={col: col for col in dimensions},
    )
    for i, col in enumerate(dimensions):
        if col == "Stress":
            range_max = max(df[col].max(), 1.0)
            fig.data[0].dimensions[i].range = [0, range_max]
        else:
            if col == "Index":
                range_max = df[col].max()
            else:
                range_max = max(df[col].max(), 1)
            fig.data[0].dimensions[i].range = [0, range_max]
            if range_max <= 10:
                tickvals = list(range(0, int(range_max) + 1))
                ticktext = list(map(str, tickvals))
                fig.data[0].dimensions[i].tickvals = tickvals
                fig.data[0].dimensions[i].ticktext = ticktext
    fig.update_layout(
        template=PCP_TEMPLATE,
        font=dict(size=PCP_FONT_SIZE, color=PCP_FONT_COLOR),
        margin=dict(l=PCP_LEFT_MARGIN, r=PCP_RIGHT_MARGIN, b=PCP_BOTTOM_MARGIN),
        height=PCP_HEIGHT,
    )
    return fig


def obj_values(solution: Solution) -> dict[str, float]:
    """Extract objective function values from a solution.

    Args:
        solution: A Solution from the set of non-dominated solutions.

    Returns:
        A dictionary mapping objective names to their values.
    """
    result: dict[str, float] = {}
    for name, value in zip(OBJECTIVE_NAMES, solution.f):
        result[name] = float(value)
    return result


def shape_params(solution: Solution) -> pd.DataFrame:
    """Extract shape parameters from a solution as a pandas DataFrame.

    Args:
        solution: A Solution from the set of non-dominated solutions.

    Returns:
        A pandas DataFrame with each row showing shape parameters for a set.
    """
    set_labels = solution.set_labels
    shape = solution.shape
    n_set = len(set_labels)
    # Get original shape parameters per set.
    params_per_set = split_params(
        solution.x, shape, solution.param_counts, n_set
    )
    # Each row describes the shape type and shape parameters for a set.
    rows = []
    sorted_set_labels = sorted(set_labels)
    for set_label, params in zip(sorted_set_labels, params_per_set):
        row: dict[str, Any] = {"Set": set_label, "Shape": shape}
        if shape == "ellipse":
            row.update(
                {
                    "Center X": params[0],
                    "Center Y": params[1],
                    "Radius X": params[2],
                    "Radius Y": params[3],
                    "Rotation Angle (in degree)": params[4],
                }
            )
        elif shape == "arbitrary_shape":
            polygon = create_shape(shape, params)
            coords = list(polygon.exterior.coords)
            row.update({"Coordinates": coords})
        rows.append(row)
    return pd.DataFrame(rows)


def zone_info(solution: Solution) -> pd.DataFrame:
    """Extract zone information from a solution as a pandas DataFrame.

    Args:
        solution: A Solution from the set of non-dominated solutions.

    Returns:
        A pandas DataFrame containing zone information.
    """
    set_labels = solution.set_labels
    shape = solution.shape
    n_set = len(set_labels)
    # Get original shape parameters per set.
    params_per_set = split_params(
        solution.x, shape, solution.param_counts, n_set
    )
    # Create shapes.
    shapes = {}
    sorted_set_labels = sorted(set_labels)
    for set_label, params in zip(sorted_set_labels, params_per_set):
        shapes[set_label] = create_shape(shape, params)
    # Compute geometry of zones.
    zone_geoms = compute_zone_geoms(shapes, all_zone_labels(set_labels))
    # Compute actual areas and normalize them.
    actual_areas = {}
    for zone_label, zone_geom in zone_geoms.items():
        actual_areas[zone_label] = zone_geom.area
    actual_total = sum(actual_areas.values())
    target_total = sum(solution.area_spec.values())
    normalized_actual_areas = {}
    for zone_label, area in actual_areas.items():
        normalized_actual_areas[zone_label] = (
            area / actual_total
        ) * target_total
    # Each row describes the zone information.
    rows = []
    for zone_label in sorted(
        all_zone_labels(set_labels),
        key=lambda zone_label: (len(zone_label.split()), zone_label),
    ):
        geom = zone_geoms.get(zone_label)
        if geom is not None:
            connectivity = format_connectivity_status(geom)
        else:
            connectivity = "N/A"
        target = solution.area_spec[zone_label]
        actual = normalized_actual_areas[zone_label]
        diff = abs(target - actual)
        target_prop = target / target_total * 100
        actual_prop = actual_areas[zone_label] / actual_total * 100
        diff_prop = abs(target_prop - actual_prop)
        rows.append(
            {
                "Zone": zone_label,
                "Target Area": target,
                "Target % Area": target_prop,
                "Actual Area": actual,
                "Actual % Area": actual_prop,
                "Area Difference": diff,
                "% Area Difference": diff_prop,
                "Connectivity": connectivity,
            }
        )
    return pd.DataFrame(rows)


def diagram(
    solution: Solution,
    show_target_areas: bool = False,
    shade_unwanted_zones: bool = True,
) -> PltFigure:
    """Generate a Matplotlib figure of the diagram.

    Args:
        solution: A Solution from the set of non-dominated solutions.
        show_target_areas: A boolean indicating whether to display target areas
        on the diagram.
        shade_unwanted_zones: A boolean indicating whether to shade unwanted
        zones on the diagram.

    Returns:
        A Matplotlib Figure showing the diagram.
    """
    set_labels = solution.set_labels
    shape = solution.shape
    n_set = len(set_labels)
    # Get original shape parameters per set.
    params_per_set = split_params(
        solution.x, shape, solution.param_counts, n_set
    )
    # Create shapes.
    shapes = {}
    sorted_set_labels = sorted(set_labels)
    for set_label, params in zip(sorted_set_labels, params_per_set):
        shapes[set_label] = create_shape(shape, params)
    # Compute geometry of zones.
    zone_geoms = compute_zone_geoms(shapes, all_zone_labels(set_labels))
    # Set up the plot.
    fig, ax = plt.subplots(figsize=DIAGRAM_FIGSIZE)
    # Get the colors for each shape.
    colors = get_colors(len(shapes))
    # Plot shapes.
    for (set_label, shape_geom), color in zip(shapes.items(), colors):
        ax.plot(
            *shape_geom.exterior.xy,
            color=color,
            linewidth=DIAGRAM_LINEWIDTH,
            label=set_label,
        )
    # Shade unwanted zones if enabled.
    if shade_unwanted_zones:
        for zone_label, zone_geom in zone_geoms.items():
            if zone_geom.is_empty:
                continue
            is_unwanted = (
                solution.area_spec[zone_label] == 0.0 and zone_geom.area > 0.0
            )
            if is_unwanted:
                if isinstance(zone_geom, Polygon):
                    x, y = zone_geom.exterior.xy
                    ax.fill(x, y, color=SHADE_COLOR)
                    for hole in zone_geom.interiors:
                        hole_x, hole_y = hole.xy
                        ax.fill(hole_x, hole_y, color=FILL_COLOR)
                elif isinstance(zone_geom, MultiPolygon):
                    for region_geom in zone_geom.geoms:
                        x, y = region_geom.exterior.xy
                        ax.fill(x, y, color=SHADE_COLOR)
                        for hole in region_geom.interiors:
                            hole_x, hole_y = hole.xy
                            ax.fill(hole_x, hole_y, color=FILL_COLOR)
    # Plot target areas if enabled.
    if show_target_areas:
        for zone_label, zone_geom in zone_geoms.items():
            if zone_geom.is_empty or zone_geom.area == 0:
                continue
            target_area = solution.area_spec[zone_label]
            if target_area == 0.0 and zone_geom.area > 0.0:
                continue
            representative_point = zone_geom.representative_point()
            ax.text(
                representative_point.x,
                representative_point.y,
                str(target_area),
                ha="center",
                va="center",
                fontsize=ZONE_LABEL_FONTSIZE,
            )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc=LEGEND_LOC, bbox_to_anchor=LEGEND_BBOX_TO_ANCHOR)
    return fig


def metrics(solution: Solution) -> pd.DataFrame:
    """Extract diagram metrics from a solution as a pandas DataFrame.

    Args:
        solution: A Solution from the set of non-dominated solutions.

    Returns:
        A pandas DataFrame containing Stress, diagError, Total Area
        Difference, and Total % Area Difference.
    """
    set_labels = solution.set_labels
    shape = solution.shape
    n_set = len(set_labels)
    params_per_set = split_params(
        solution.x, shape, solution.param_counts, n_set
    )
    # Create shapes.
    shapes = {}
    sorted_set_labels = sorted(set_labels)
    for set_label, params in zip(sorted_set_labels, params_per_set):
        shapes[set_label] = create_shape(shape, params)
    # Compute actual areas.
    zone_geoms = compute_zone_geoms(shapes, all_zone_labels(set_labels))
    actual_areas = {}
    for zone_label, zone_geom in zone_geoms.items():
        actual_areas[zone_label] = zone_geom.area
    actual_total = sum(actual_areas.values())
    target_total = sum(solution.area_spec.values())
    normalized_actual_areas = {}
    for zone_label, area in actual_areas.items():
        normalized_actual_areas[zone_label] = (
            area / actual_total
        ) * target_total
    # Compute metrics.
    total_area_diff = 0.0
    for zone_label in solution.area_spec:
        total_area_diff += abs(
            solution.area_spec[zone_label] - normalized_actual_areas[zone_label]
        )
    sorted_zone_labels = sorted(solution.area_spec.keys())
    actuals = []
    for sorted_zone_label in sorted_zone_labels:
        actuals.append(actual_areas[sorted_zone_label])
    targets = []
    for sorted_zone_label in sorted_zone_labels:
        targets.append(solution.area_spec[sorted_zone_label])
    stress = compute_stress(actuals, targets)
    diag_error = compute_diag_error(actuals, targets)
    total_area_diff_prop = 0.0
    for zone_label in solution.area_spec:
        target_prop = solution.area_spec[zone_label] / target_total
        actual_prop = actual_areas[zone_label] / actual_total
        total_area_diff_prop += abs(target_prop - actual_prop) * 100
    return pd.DataFrame(
        {
            "Metric": [
                "Stress",
                "diagError",
                "Total Area Difference",
                "Total % Area Difference",
            ],
            "Value": [
                stress,
                diag_error,
                total_area_diff,
                total_area_diff_prop,
            ],
        }
    )
