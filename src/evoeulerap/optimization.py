"""Optimization-related functions."""

from __future__ import annotations

import multiprocessing
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.problem import ElementwiseProblem, StarmapParallelization
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.termination.collection import TerminationCollection
from pymoo.util.ref_dirs import get_reference_directions
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPoint,
    Point,
    Polygon,
)

from evoeulerap.config import (
    ANGLE_LB,
    ANGLE_UB,
    ARBITRARY_X_LB,
    ARBITRARY_X_UB,
    ARBITRARY_Y_LB,
    ARBITRARY_Y_UB,
    CX_LB,
    CX_UB,
    CY_LB,
    CY_UB,
    DEFAULT_N_GEN,
    DEFAULT_N_PROCESS,
    MAX_VERTICES,
    MIN_VERTICES,
    N_OBJ,
    NSGA_III_N_PARTITIONS,
    NSGA_III_REF_DIR_GEN_ALG,
    POP_SIZE,
    RX_LB,
    RX_UB,
    RY_LB,
    RY_UB,
    VERTEX_DIM,
)
from evoeulerap.enums import Algorithm
from evoeulerap.result import Result
from evoeulerap.shapes.creation import create_shape
from evoeulerap.utils import seconds_to_time
from evoeulerap.zone import (
    all_zone_labels,
    compute_zone_geoms,
    extract_set_labels_from_zones,
    get_connectivity_status,
)

# Number of parameters per set for each shape.
SHAPE_PARAM_COUNTS: dict[str, int] = {
    "ellipse": 5,
    "arbitrary_shape": VERTEX_DIM,
}


def get_param_counts(shape: str) -> dict[str, int]:
    """Return the number of parameters required for a shape.

    Args:
        shape: A string representing the shape type for all curves.

    Returns:
        A dictionary mapping the shape name to its parameter count.

    Raises:
        ValueError: If the shape is unsupported.
    """
    if shape not in SHAPE_PARAM_COUNTS:
        raise ValueError(f"unsupported shape: {shape}")
    return {shape: SHAPE_PARAM_COUNTS[shape]}


def get_bounds(
    shape: str,
    n_set: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute lower and upper bounds for the genotype.

    Args:
        shape: A string representing the shape type for all curves.
        n_set: An integer representing the number of sets.

    Returns:
        A tuple of two NDArray[np.float64] representing lower and upper bounds.

    Raises:
        ValueError: If the shape is unsupported.
    """
    lb: list[float] = []
    ub: list[float] = []
    for _ in range(n_set):
        if shape == "ellipse":
            lb += [CX_LB, CY_LB, RX_LB, RY_LB, ANGLE_LB]
            ub += [CX_UB, CY_UB, RX_UB, RY_UB, ANGLE_UB]
        elif shape == "arbitrary_shape":
            for _ in range(MAX_VERTICES):
                lb += [ARBITRARY_X_LB, ARBITRARY_Y_LB]
                ub += [ARBITRARY_X_UB, ARBITRARY_Y_UB]
            lb += [float(MIN_VERTICES)]
            ub += [float(MAX_VERTICES)]
        else:
            raise ValueError(f"unsupported shape: {shape}")
    return np.array(lb, dtype=float), np.array(ub, dtype=float)


def split_params(
    x: NDArray[np.float64],
    shape: str,
    param_counts: dict[str, int],
    n_set: int,
) -> list[NDArray[np.float64]]:
    """Split the genotype into shape parameter arrays for each set.

    Args:
        x: An NDArray[np.float64] representing the genotype parameters.
        shape: A string representing the shape type for all curves.
        param_counts: A dictionary mapping shape names to parameter counts.
        n_set: An integer representing the number of sets.

    Returns:
        A list of NDArray[np.float64], where each NDArray[np.float64]
        represents shape parameters for one set.
    """
    params_per_set = []
    param_count = param_counts[shape]
    for i in range(n_set):
        start_idx = i * param_count
        params_per_set.append(x[start_idx : start_idx + param_count].copy())
    return params_per_set


def compute_stress(
    actuals: list[float],
    targets: list[float],
) -> float:
    """Compute the stress.

    Args:
        actuals: A list of floats representing actual zone areas.
        targets: A list of floats representing target zone areas.

    Returns:
        A float representing the stress.
    """
    beta_hat_denominator = 0.0
    for c in targets:
        beta_hat_denominator += c ** 2
    beta_hat_numerator = 0.0
    for a, c in zip(actuals, targets):
        beta_hat_numerator += a * c
    beta_hat = beta_hat_numerator / beta_hat_denominator
    sse = 0.0
    for a, c in zip(actuals, targets):
        sse += (a - beta_hat * c) ** 2
    sst = 0.0
    for a in actuals:
        sst += a ** 2
    return sse / sst


def compute_diag_error(actuals: list[float], targets: list[float]) -> float:
    """Compute the diagError.

    Args:
        actuals: A list of floats representing actual zone areas.
        targets: A list of floats representing target zone areas.

    Returns:
        A float representing the diagError.
    """
    a_s = sum(actuals)
    t_s = sum(targets)
    region_errors = []
    for a_r, t_r in zip(actuals, targets):
        region_errors.append(abs((t_r / t_s) - (a_r / a_s)))
    return max(region_errors)


class APEulerProblem(ElementwiseProblem):
    """Optimization problem for area-proportional Euler diagram generation.

    Attributes:
        set_labels: A set of strings representing the set labels.
        n_set: An integer representing the number of sets.
        param_counts: A dictionary mapping shape names to parameter counts.
        area_spec: A dictionary mapping zone labels to target areas.
        shape: A string representing the shape type for all curves.
    """

    def __init__(
        self,
        lb: NDArray[np.float64],
        ub: NDArray[np.float64],
        set_labels: set[str],
        param_counts: dict[str, int],
        area_spec: dict[str, float],
        shape: str,
        runner: StarmapParallelization,
    ) -> None:
        """Initialize the optimization problem.

        Args:
            lb: A NDArray[np.float64] representing lower bounds for genotype
            parameters.
            ub: A NDArray[np.float64] representing upper bounds for genotype
            parameters.
            set_labels: A set of strings representing the set labels.
            param_counts: A dictionary mapping shape names to parameter counts.
            area_spec: A dictionary mapping zone labels to target areas.
            shape: A string representing the shape type for all curves.
            runner: A StarmapParallelization.
        """
        super().__init__(
            n_var=len(lb),
            n_obj=N_OBJ,
            n_constr=0,
            xl=lb,
            xu=ub,
            elementwise_runner=runner,
        )
        self.set_labels = set_labels
        self.n_set = len(set_labels)
        self.param_counts = param_counts
        self.area_spec = area_spec
        self.shape = shape

    def _evaluate(
        self,
        x: NDArray[np.float64],
        out: dict[str, NDArray[np.float64]],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Evaluate a solution by computing objective function values.

        Args:
            x: An NDArray[np.float64] representing the genotype parameters.
            out: A dictionary mapping "F" to objective function values.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        params_per_set = split_params(
            x, self.shape, self.param_counts, self.n_set
        )
        out["F"] = evaluate(
            self.set_labels,
            params_per_set,
            self.shape,
            self.area_spec,
        )


def create_nsga2() -> NSGA2:
    """Create an NSGA2.

    Returns:
        An NSGA2.
    """
    return NSGA2(pop_size=POP_SIZE)


def create_nsga3() -> NSGA3:
    """Create an NSGA3.

    Returns:
        An NSGA3.
    """
    ref_dirs = get_reference_directions(
        NSGA_III_REF_DIR_GEN_ALG, N_OBJ, n_partitions=NSGA_III_N_PARTITIONS
    )
    return NSGA3(pop_size=POP_SIZE, ref_dirs=ref_dirs)


algorithm_dispatch = {
    Algorithm.NSGA_II: create_nsga2,
    Algorithm.NSGA_III: create_nsga3,
}


def create_algorithm(algorithm: str) -> NSGA2 | NSGA3:
    """Create an optimization algorithm.

    Args:
        algorithm: A string representing the algorithm name.

    Returns:
        An NSGA2 or an NSGA3.

    Raises:
        ValueError: If the algorithm is unsupported.
    """
    try:
        algorithm_enum = Algorithm(algorithm)
    except ValueError:
        raise ValueError(f"unsupported algorithm: {algorithm}")
    create_algorithm_function = algorithm_dispatch.get(algorithm_enum)
    if create_algorithm_function is None:
        raise ValueError(f"unsupported algorithm: {algorithm}")
    return create_algorithm_function()


def evaluate(
    set_labels: set[str],
    params_per_set: list[NDArray[np.float64]],
    shape: str,
    area_spec: dict[str, float],
) -> NDArray[np.float64]:
    """Evaluate a solution by computing all objective function values.

    Computes 6 objectives:
    - Stress.
    - Missing zones.
    - Unwanted zones.
    - Triple points.
    - Concurrency.
    - Disconnected zones.

    Args:
        set_labels: A set of strings representing set labels.
        params_per_set: A list of NDArray[np.float64], where each
        NDArray[np.float64] represents shape parameters for one set.
        shape: A string representing the shape type for all curves.
        area_spec: A dictionary mapping zone labels to target areas.

    Returns:
        A NDArray[np.float64] of 6 floats representing the objective values.
    """
    # Create shapes.
    shapes: dict[str, Polygon] = {}
    sorted_set_labels = sorted(set_labels)
    for set_label, params in zip(sorted_set_labels, params_per_set):
        shapes[set_label] = create_shape(shape, params)
    # Compute the geometry of all possible zones.
    zone_labels = all_zone_labels(set_labels)
    zone_geoms = compute_zone_geoms(shapes, zone_labels)
    # Align actual and target areas by sorted zone label for stress computation.
    sorted_zone_labels = sorted(zone_labels)
    actuals = []
    for sorted_zone_label in sorted_zone_labels:
        if sorted_zone_label in zone_geoms:
            actuals.append(zone_geoms[sorted_zone_label].area)
        else:
            actuals.append(0.0)
    targets = []
    for sorted_zone_label in sorted_zone_labels:
        targets.append(area_spec[sorted_zone_label])
    stress = compute_stress(actuals, targets)
    # Compute missing_zone, unwanted_zone, and disconnected_zone.
    missing_zone = 0
    unwanted_zone = 0
    disconnected_zone = 0
    for zone_label in zone_labels:
        zone_geom = zone_geoms.get(zone_label)
        is_empty = (
            zone_geom is None or zone_geom.is_empty or zone_geom.area == 0.0
        )
        target = area_spec[zone_label]
        if target > 0.0 and is_empty:
            missing_zone += 1
        if target == 0.0 and not is_empty:
            unwanted_zone += 1
        if zone_geom is not None:
            connectivity_status = get_connectivity_status(zone_geom)
            if connectivity_status is False:
                disconnected_zone += 1
    # Compute triple_point and concurrency.
    triple_point = 0
    concurrency = 0
    shared_points: dict[Point, set[str]] = {}
    # Loop through all pairs of curves.
    for set_label_a, set_label_b in combinations(shapes.keys(), 2):
        shape_a = shapes[set_label_a]
        shape_b = shapes[set_label_b]
        boundary_intersection = shape_a.boundary.intersection(shape_b.boundary)
        if (
            isinstance(boundary_intersection, LineString)
            and not boundary_intersection.is_empty
        ):
            concurrency += 1
        elif (
            isinstance(boundary_intersection, MultiLineString)
            and not boundary_intersection.is_empty
        ):
            for line_string in boundary_intersection.geoms:
                if (
                    isinstance(line_string, LineString)
                    and not line_string.is_empty
                ):
                    concurrency += 1
        elif (
            isinstance(boundary_intersection, Point)
            and not boundary_intersection.is_empty
        ):
            shared_points.setdefault(boundary_intersection, set()).update(
                [set_label_a, set_label_b]
            )
        elif (
            isinstance(boundary_intersection, MultiPoint)
            and not boundary_intersection.is_empty
        ):
            for point in boundary_intersection.geoms:
                if isinstance(point, Point) and not point.is_empty:
                    shared_points.setdefault(point, set()).update(
                        [set_label_a, set_label_b]
                    )
        elif (
            isinstance(boundary_intersection, GeometryCollection)
            and not boundary_intersection.is_empty
        ):
            for geom in boundary_intersection.geoms:
                if isinstance(geom, LineString) and not geom.is_empty:
                    concurrency += 1
                elif isinstance(geom, MultiLineString) and not geom.is_empty:
                    for line_string in geom.geoms:
                        if (
                            isinstance(line_string, LineString)
                            and not line_string.is_empty
                        ):
                            concurrency += 1
                elif isinstance(geom, Point) and not geom.is_empty:
                    shared_points.setdefault(geom, set()).update(
                        [set_label_a, set_label_b]
                    )
                elif isinstance(geom, MultiPoint) and not geom.is_empty:
                    for point in geom.geoms:
                        if isinstance(point, Point) and not point.is_empty:
                            shared_points.setdefault(point, set()).update(
                                [set_label_a, set_label_b]
                            )
    for _, sets in shared_points.items():
        if len(sets) >= 3:
            triple_point += 1
    return np.array(
        [
            stress,
            float(missing_zone),
            float(unwanted_zone),
            float(triple_point),
            float(concurrency),
            float(disconnected_zone),
        ],
        dtype=float,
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

    Raises:
        ValueError: If area_spec is empty.
        ValueError: If any area in area_spec is negative.
        ValueError: If all areas in area_spec are zero.
        ValueError: If zone_label is an empty string.
        ValueError: If area_spec contains an isomorphic zone label.
        ValueError: If n_gen <= 0.
        ValueError: If n_process <= 0.
        ValueError: If time is not None and time <= 0.
        ValueError: If the shape is unsupported.
        ValueError: If the algorithm is unsupported.
    """
    if not area_spec:
        raise ValueError("area_spec cannot be empty")
    if any(area < 0.0 for area in area_spec.values()):
        raise ValueError("all areas in area_spec must be non-negative")
    if all(area == 0.0 for area in area_spec.values()):
        raise ValueError("at least one area in area_spec must be positive")
    # Sort the tokens in each zone label alphabetically.
    sorted_area_spec: dict[str, float] = {}
    for zone_label, area in area_spec.items():
        sorted_zone_label = " ".join(sorted(zone_label.strip().split()))
        if not sorted_zone_label:
            raise ValueError(
                f"zone label cannot be an empty string in area_spec"
            )
        if sorted_zone_label in sorted_area_spec:
            raise ValueError(
                f"isomorphic zone label ({sorted_zone_label}) in area_spec"
            )
        sorted_area_spec[sorted_zone_label] = area
    area_spec = sorted_area_spec
    set_labels = extract_set_labels_from_zones(set(area_spec.keys()))
    for zone_label in all_zone_labels(set_labels):
        area_spec.setdefault(zone_label, 0.0)
    if n_gen <= 0:
        raise ValueError("n_gen must be positive")
    if n_process <= 0:
        raise ValueError("n_process must be positive")
    if time is not None and time <= 0:
        raise ValueError("time must be positive or None")
    # Extract attributes for initializing an APEulerProblem.
    n_set = len(set_labels)
    param_counts = get_param_counts(shape)
    lb, ub = get_bounds(shape, n_set)
    algo = create_algorithm(algorithm)
    pool = multiprocessing.Pool(n_process)
    try:
        runner = StarmapParallelization(pool.starmap)
        problem = APEulerProblem(
            lb,
            ub,
            set_labels,
            param_counts,
            area_spec,
            shape,
            runner,
        )
        # Set up termination criteria (based on generations and/or time).
        n_gen_termination = get_termination("n_gen", n_gen)
        if time is None:
            termination = n_gen_termination
        else:
            time_str = seconds_to_time(time)
            time_termination = get_termination("time", time_str)
            termination = TerminationCollection(
                n_gen_termination,
                time_termination,
            )
        # Run optimization.
        res = minimize(problem, algo, termination=termination, verbose=False)
    finally:
        pool.close()
        pool.join()
    return Result(
        res,
        set_labels,
        param_counts,
        area_spec,
        shape,
        algorithm,
        n_gen=n_gen,
        n_process=n_process,
        time=time,
    )
