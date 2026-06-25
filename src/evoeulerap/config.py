"""Constants."""

from __future__ import annotations

import multiprocessing

import matplotlib.pyplot as plt

from evoeulerap.enums import Algorithm, Shape

# Precision grid size
GRID_SIZE = 1e-3

# Objective names
OBJECTIVE_NAMES = [
    "Stress",
    "Missing Zone",
    "Unwanted Zone",
    "Triple Point",
    "Concurrency",
    "Disconnected Zone",
]

# General algorithm hyperparameters
DEFAULT_N_GEN = 100
DEFAULT_N_PROCESS = multiprocessing.cpu_count()
POP_SIZE = 100
N_OBJ = 6

# NSGA-III hyperparameters
NSGA_III_N_PARTITIONS = 3
NSGA_III_REF_DIR_GEN_ALG = "das-dennis"

# Shape parameter bounds for optimization
ANGLE_LB = 0.0
ANGLE_UB = 360.0
CX_LB = -2.0
CX_UB = 2.0
CY_LB = -2.0
CY_UB = 2.0
RX_LB = 0.1
RX_UB = 2.0
RY_LB = 0.1
RY_UB = 2.0
ARBITRARY_X_LB = -2.0
ARBITRARY_X_UB = 2.0
ARBITRARY_Y_LB = -2.0
ARBITRARY_Y_UB = 2.0

# Arbitrary shape settings
MIN_VERTICES = 10
MAX_VERTICES = 15
VERTEX_DIM = MAX_VERTICES * 2 + 1

# Resolution for creating ellipses
RESOLUTION = 128

# General figure settings
DPI = 300

# Smooth shape settings
CHAIKIN_DEFAULT_ITERS = 5

# Area specification settings
AP_ZONE_INPUT_EXAMPLE = """A 0.205
B 0.116
A C 0.104
B C 0.146"""
TEXT_AREA_HEIGHT = 145

# Available algorithms
ALGORITHM_CHOICES = [algorithm.value for algorithm in Algorithm]

# Available shapes
SHAPE_CHOICES = [shape.value for shape in Shape]

# PCP settings
PCP_BOTTOM_MARGIN = 20
PCP_FONT_COLOR = "black"
PCP_FONT_SIZE = 12
PCP_HEIGHT = 250
PCP_LEFT_MARGIN = 45
PCP_RIGHT_MARGIN = 45
PCP_TEMPLATE = "plotly_white"

# Diagram visualization settings
DIAGRAM_FIGSIZE = (6, 6)
DIAGRAM_HEIGHT = 250
DIAGRAM_LINEWIDTH = 1
FILL_COLOR = "white"
LEGEND_BBOX_TO_ANCHOR = (1.0, 0.5)
LEGEND_LOC = "center left"
PNG_DIAGRAM_NAME = "diagram.png"
SVG_DIAGRAM_NAME = "diagram.svg"
SHADE_COLOR = "gray"
ZONE_LABEL_FONTSIZE = 10

# Curve colors for diagram visualization
tab10 = plt.get_cmap("tab10")
TAB10 = [tab10(i) for i in range(10)]
tab20 = plt.get_cmap("tab20")
TAB20_DARK = [tab20(2 * i) for i in range(10)]
TAB20_LIGHT = [tab20(2 * i + 1) for i in range(10)]
TAB20 = TAB20_DARK + TAB20_LIGHT

# Zone and metric table settings
ZONE_TABLE_HEIGHT = 175
METRIC_TABLE_HEIGHT = 175
