"""Shared metric geometry for the WO-02 ray tracer, rasters and paired probes."""
import json
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/simulation_scenes.yaml"


def specifications():
    # JSON is a YAML 1.2 subset and can be read in the pinned WO-01 environment.
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def shell(spec, physics):
    width, depth, _ = spec["size_m"]
    t = physics["shell_thickness_m"]
    lo, right, top = t / 2, width - t / 2, depth - t / 2
    return [("concrete", t, lo, lo, right, lo), ("concrete", t, right, lo, right, top),
            ("concrete", t, lo, top, right, top), ("concrete", t, lo, lo, lo, top)]


def footprint(wall):
    mat, t, x0, y0, x1, y1 = wall
    if x0 == x1 and y0 < y1:
        return mat, x0 - t/2, y0, x1 + t/2, y1
    if y0 == y1 and x0 < x1:
        return mat, x0, y0 - t/2, x1, y1 + t/2
    raise ValueError(f"Expected an increasing axis-aligned segment: {wall}")


def raster(spec, physics, ids):
    width, depth, _ = spec["size_m"]
    step = physics["step_m"]
    x = np.arange(step/2, width, step)
    y = np.arange(step/2, depth, step)
    xx, yy = np.meshgrid(x, y)
    internal = np.zeros(xx.shape, bool)
    material = np.zeros(xx.shape, np.uint8)
    clear = np.ones(xx.shape, bool)
    outer = [footprint(wall) for wall in shell(spec, physics)]
    inner = [footprint(wall) for wall in spec["walls"]] + spec["blocks"]
    for i, (mat, left, bottom, right, top) in enumerate(outer + inner):
        dx = np.maximum(np.maximum(left - xx, xx - right), 0)
        dy = np.maximum(np.maximum(bottom - yy, yy - top), 0)
        distance = np.hypot(dx, dy)
        occupied = distance == 0
        if label(occupied)[1] != 1 or occupied.sum() < 2:
            raise ValueError(f"Empty or broken obstacle at {left}, {bottom}")
        material[occupied] = ids[mat]
        if i >= len(outer):
            internal |= occupied
        clear &= distance >= physics["clearance_m"]
    for px, py in spec["ap_xy_m"]:
        if not (0 < px < width and 0 < py < depth) or any(
            left <= px <= right and bottom <= py <= top for _, left, bottom, right, top in outer + inner
        ):
            raise ValueError(f"Invalid AP location: {px}, {py}")
    return dict(grid_x_m=x, grid_y_m=y, obstacle_mask=material != 0,
                internal_obstacle_mask=internal, free_space_mask=clear, material_id_grid=material,
                ap_xyz_m=np.array([[*xy, physics["ap_z_m"]] for xy in spec["ap_xy_m"]]))


def make_scene(rt, folder, spec, physics, aps):
    width, depth, height = spec["size_m"]
    faces = {}

    def vertical(wall):
        mat, t, x0, y0, x1, y1 = wall
        faces.setdefault((mat, t), []).append([(x0, y0, 0), (x1, y1, 0),
                                               (x1, y1, height), (x0, y0, height)])

    for wall in shell(spec, physics) + spec["walls"]:
        vertical(wall)
    for mat, x0, y0, x1, y1 in spec["blocks"]:
        # Two slab interactions on a through-block path. Assign half the
        # normal-axis width per face (the limitation at corners is documented).
        for x in (x0, x1):
            vertical((mat, (x1-x0)/2, x, y0, x, y1))
        for y in (y0, y1):
            vertical((mat, (y1-y0)/2, x0, y, x1, y))
    for z in (0, height):
        faces.setdefault(("concrete", physics["shell_thickness_m"]), []).append(
            [(0, 0, z), (width, 0, z), (width, depth, z), (0, depth, z)])
    xml = ['<scene version="3.0.0">']
    for i, ((material, thickness), quads) in enumerate(faces.items()):
        mesh = folder / f"surfaces_{i}.obj"
        lines = []
        for j, quad in enumerate(quads):
            lines.extend(f"v {x} {y} {z}" for x, y, z in quad)
            k = 4*j + 1
            lines.extend([f"f {k} {k+1} {k+2}", f"f {k} {k+2} {k+3}"])
        mesh.write_text("\n".join(lines) + "\n", encoding="ascii")
        xml.append(f'<bsdf type="itu-radio-material" id="mat{i}"><string name="type" '
                   f'value="{material}"/><float name="thickness" value="{thickness}"/></bsdf>'
                   f'<shape type="obj" id="walls{i}"><string name="filename" '
                   f'value={quoteattr(mesh.as_posix())}/><ref name="bsdf" id="mat{i}"/></shape>')
    scene = rt.load_scene_from_string("".join(xml) + "</scene>", merge_shapes=False)
    scene.frequency = physics["frequency_hz"]
    scene.bandwidth = physics["bandwidth_hz"]
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = scene.tx_array
    for i, pos in enumerate(aps.tolist()):
        scene.add(rt.Transmitter(f"ap{i}", position=pos, power_dbm=physics["tx_power_dbm"]))
    return scene


def wall_pairs(spec, data):
    """All predeclared symmetric, normal-to-wall pairs, oriented toward/away from AP."""
    result = {}
    for probe in spec["probes"]:
        mat, _, x0, y0, x1, _ = spec["walls"][probe["wall"]]
        vertical = x0 == x1
        normal, along = (data["grid_x_m"], data["grid_y_m"]) if vertical else (
            data["grid_y_m"], data["grid_x_m"])
        center = x0 if vertical else y0
        ap = probe["ap"]
        sign = np.sign(data["ap_xyz_m"][ap, 0 if vertical else 1] - center)
        rows = np.flatnonzero((along >= probe["span_m"][0]) & (along <= probe["span_m"][1]))
        for offset in (0.50, 0.75):
            near = normal.tolist().index(center + sign * offset)
            far = normal.tolist().index(center - sign * offset)
            for row in rows:
                a, b = ((row, near), (row, far)) if vertical else ((near, row), (far, row))
                if not (data["free_space_mask"][a] and data["free_space_mask"][b]):
                    raise ValueError("Paired measurement outside flight mask")
                delta = float(data["rssi_dbm"][(ap, *a)] - data["rssi_dbm"][(ap, *b)])
                result.setdefault(mat, []).append(delta)
    return {mat: dict(n=len(v), median_db=float(np.median(v)), q25_db=float(np.percentile(v, 25)),
                      q75_db=float(np.percentile(v, 75)), samples_db=v) for mat, v in result.items()}
