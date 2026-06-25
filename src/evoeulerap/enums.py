"""Enums."""

from __future__ import annotations

from enum import Enum


class Algorithm(Enum):
    """Available algorithms."""

    NSGA_II = "NSGA-II"
    NSGA_III = "NSGA-III"


class Shape(Enum):
    """Available shapes."""

    ELLIPSE = "ellipse"
    ARBITRARY_SHAPE = "arbitrary_shape"
