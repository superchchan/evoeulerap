"""EvoEulerAP: Evolving Area-Proportional Euler and Venn Diagrams with Specific Properties."""

from __future__ import annotations

from evoeulerap.__version__ import __version__
from evoeulerap.api import (
    diagram,
    metrics,
    obj_values,
    optimize,
    pcp,
    shape_params,
    zone_info,
)

__all__ = [
    "__version__",
    "optimize",
    "pcp",
    "diagram",
    "zone_info",
    "obj_values",
    "shape_params",
    "metrics",
]
