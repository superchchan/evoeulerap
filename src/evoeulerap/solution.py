"""A non-dominated solution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class Solution:
    """A non-dominated solution.

    Attributes:
        idx: An integer representing the index of the non-dominated solution.
        x: An NDArray[np.float64] representing the genotype parameters.
        f: An NDArray[np.float64] representing the objective function values.
        set_labels: A set of strings representing the set labels.
        param_counts: A dictionary mapping shape names to parameter counts.
        area_spec: A dictionary mapping zone labels to target areas.
        shape: A string representing the shape type for all curves.
    """

    idx: int
    x: NDArray[np.float64]
    f: NDArray[np.float64]
    set_labels: set[str]
    param_counts: dict[str, int]
    area_spec: dict[str, float]
    shape: str
