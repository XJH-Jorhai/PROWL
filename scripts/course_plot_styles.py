"""Shared visual keys for the course figures. Keys name estimators, not panel order."""

from typing import NamedTuple

NAVY = "#1B365D"
TEAL = "#00776B"
PURPLE = "#745293"
RUST = "#B65123"
GRID = "#D5DEE6"


class Series(NamedTuple):
    label: str
    color: str
    ls: str | tuple


POSITION = {
    "truth": Series("真值", NAVY, "-"),
    "raw": Series("里程计", RUST, (0, (3, 1.3))),
    "off": Series("无功率 PF", "#376EA1", (0, (4, 1.4, 1, 1.4))),
    "old": Series("功率 PF", TEAL, "-"),
    "matched": Series("仅运动", "#546B80", (0, (1.1, 1.1))),
    "guard": Series("联合修正", PURPLE, "-"),
}


def line_style(key):
    spec = POSITION[key]
    return {"label": spec.label, "color": spec.color, "ls": spec.ls}


# Material and point symbols are shared across the plans and their legends.
MATERIALS = ("#FAFBFD", "#637C93", "#C2874A")
SIM_AP = {"marker": "^", "fc": NAVY, "ec": "white"}
LAB_REFERENCE = "#006F71"
SOURCE_ESTIMATE = {"marker": "*", "fc": "#F7BE44", "ec": "#142635"}
CABINET = "#A54C26"
CABINET_DASH = (0, (3, 1.8))
WALL_DASH = (0, (2, 1.5))

# Named methods and scene groups encode separate dimensions. Heatmap colors
# represent attenuation in dB/m, never the identity of the estimator.
METHOD_COLORS = {"Pixel-TV": NAVY, "INR": RUST, "RTI": LAB_REFERENCE}
SCENE_COLORS = ("#31577E", "#AD5C2E", TEAL)
ATTENUATION = "magma"
DENSITY_MAX = 20
DENSITY_TICKS = (0, 5, 10, 15, DENSITY_MAX)
DENSITY_LABELS = ("0", "5", "10", "15", "≥20")
LAB_RTI_MAX = 4
LAB_RTI_TICKS = (0, 2, LAB_RTI_MAX)


def legend_marker(spec):
    """Line2D uses marker-specific names for the two scatter colors."""
    return {"marker": spec["marker"], "mfc": spec["fc"], "mec": spec["ec"]}
