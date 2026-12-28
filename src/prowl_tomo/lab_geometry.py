"""WO-04b ceiling grid. All ranges are inclusive and indices start at one."""

from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
import re

CONFIG = "configs/lab_geometry_wo04b.yaml"
DEFAULT = Path(__file__).resolve().parents[2] / CONFIG
Tile = tuple[int, int]


def _read_spec(path):
    """Read only this spec's indented maps, lists of maps and JSON literals."""
    root = {}
    stack = [(-1, root)]
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = re.fullmatch(r"( *)(- )?(\w+): *(.*)", line)
        if not match:
            raise ValueError(f"Unsupported geometry syntax at line {number}")
        spaces, item, key, value = match.groups()
        indent = len(spaces)
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if item:
            if not isinstance(parent, list):
                raise ValueError(f"Unexpected list at line {number}")
            parent.append({})
            parent = parent[-1]
            stack.append((indent, parent))
        if not isinstance(parent, dict) or key in parent:
            raise ValueError(f"Invalid or duplicate field at line {number}")
        if not value:
            parent[key] = [] if key in ("access_points", "metal_cabinets", "furniture") else {}
            stack.append((indent, parent[key]))
        elif re.fullmatch(r"[A-Za-z][\w-]*", value) and value != "null":
            parent[key] = value
        else:
            parent[key] = json.loads(value)
    return root


@dataclass(frozen=True)
class Area:
    name: str
    x: Tile
    y: Tile
    height: float = 0.0

    def contains(self, tile):
        ix, iy = tile
        return self.x[0] <= ix <= self.x[1] and self.y[0] <= iy <= self.y[1]


class LabGeometry:
    def __init__(self, path=DEFAULT):
        spec = _read_spec(path)
        grid = spec["coordinate_system"]
        self.mode = grid["mode"]
        self.cols, self.rows = grid["grid_cols"], grid["grid_rows"]
        self.size = grid["tile_size_m"]
        self.margin = spec["room_envelope"]["wall_margin_m"]
        self.aps = {a["id"]: tuple(a["tile"]) for a in spec["access_points"]}
        self.host = tuple(spec["capture_setup"]["host_pc_tile"])
        self.initial = tuple(spec["capture_setup"]["initial_antenna_tile"])
        self.obstacles = [
            Area(r["id"], tuple(r["ix_range"]), tuple(r["iy_range"]), r["height_m_approx"])
            for group in spec["obstacles"].values() for r in group
        ]
        self.zones = [
            Area(name, tuple(r["ix_range"]), tuple(r["iy_range"]))
            for name, r in spec["walkable_zones"].items()
        ]
        if self.mode != "ceiling_tile_1based" or set(self.aps) != {"AP-1", "AP-2"}:
            raise ValueError("Unexpected grid or access point convention")
        for area in self.obstacles + self.zones:
            self.center((area.x[0], area.y[0]))
            self.center((area.x[1], area.y[1]))
        for tile in (*self.aps.values(), self.host, self.initial):
            self.center(tile)

    def center(self, tile: Tile):
        x, y = tile
        if type(x) != int or type(y) != int or not (1 <= x <= self.cols and 1 <= y <= self.rows):
            raise ValueError(f"Invalid tile {tile}")
        return (x - 0.5) * self.size, (y - 0.5) * self.size

    def tile_at(self, x_m, y_m):
        """Half-open tile footprints. The outside wall margin is not selectable."""
        # Keep exact decimal edges such as 6.60 m out of the preceding tile.
        size = Decimal(str(self.size))
        x, y = (math.floor(Decimal(str(v)) / size) + 1 for v in (x_m, y_m))
        self.center((x, y))
        return x, y

    def obstacle(self, tile):
        return next((area for area in self.obstacles if area.contains(tile)), None)

    def label(self, tile):
        """Planning hint only. Unlisted cells use the side of the central cabinets."""
        for zone in self.zones:
            if zone.contains(tile):
                return next(k for k in ("gap", "shadow", "los") if k in zone.name)
        divider = next(o for o in self.obstacles if o.name == "cabinet_center_vertical")
        return "shadow" if tile[0] > divider.x[1] else "los"

    def recommended(self):
        reserved = {*self.aps.values(), self.host}
        return [
            (x, y)
            for y in range(1, self.rows + 1)
            for x in range(1, self.cols + 1)
            if (x, y) not in reserved and not self.obstacle((x, y))
            and any(zone.contains((x, y)) for zone in self.zones)
        ]
