"""Generate WO-02 on CUDA, or independently audit the published cache with --verify."""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from scene_specs import CONFIG, ROOT, make_scene, raster, specifications, wall_pairs

OUT = ROOT / "outputs/sim_scenes"
MANIFEST = ROOT / "data/manifests/sim_scenes_v1.json"
SIGNALS = ("cfr_complex", "rssi_dbm", "cfr_freq_std_db", "rms_delay_spread_ns")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def config_digest():
    # Git may restore YAML with platform-specific line endings.
    return hashlib.sha256(CONFIG.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def environment(mi):
    packages = {name: version(name) for name in ("sionna-rt", "mitsuba", "drjit", "numpy", "scipy")}
    if [packages[k] for k in ("sionna-rt", "mitsuba", "drjit")] != ["2.2.1", "3.9.1", "1.5.0"]:
        raise RuntimeError(f"Unexpected RT stack: {packages}")
    device = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=name,driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    api = ctypes.c_int()
    if driver.cuDriverGetVersion(ctypes.byref(api)) != 0:
        raise RuntimeError("CUDA driver API unavailable")
    return dict(packages=packages, backend=mi.variant(), gpu_and_driver=device,
                cuda_driver_api=f"{api.value//1000}.{api.value%1000//10}", python=platform.python_version())


def trace(rt, scene, data, physics):
    x, y = data["grid_x_m"], data["grid_y_m"]
    air = ~data["obstacle_mask"]
    iy, ix = np.where(air)
    shape = (len(data["ap_xyz_m"]), len(y), len(x))
    n_freq = physics["subcarriers"]
    freq = np.arange(-n_freq//2, n_freq//2) * (physics["bandwidth_hz"]/n_freq)
    h = np.full((*shape, n_freq), np.nan + 1j*np.nan, np.complex64)
    counts = np.zeros(shape, np.int32)
    spread = np.full(shape, np.nan, np.float32)
    solver = rt.PathSolver()
    batch = physics["batch_rx"]
    for start in range(0, len(ix), batch):
        rows, cols = iy[start:start+batch], ix[start:start+batch]
        names = []
        for i, (row, col) in enumerate(zip(rows, cols)):
            names.append(f"rx{i}")
            pos = [float(x[col]), float(y[row]), physics["rx_z_m"]]
            scene.add(rt.Receiver(names[-1], position=pos))
        paths = solver(scene, **physics["solver"])
        channel = paths.cfr(frequencies=freq, normalize=False, normalize_delays=False,
                            out_type="numpy")[:, 0, :, 0, 0, :]
        h[:, rows, cols, :] = channel.transpose(1, 0, 2)
        valid = paths.valid.numpy()
        re, im = (a.numpy()[:, 0, :, 0, :].astype(np.float64) for a in paths.a)
        weights = np.where(valid, re**2 + im**2, 0)
        delay = np.where(valid, paths.tau.numpy().astype(np.float64) * 1e9, 0)
        total = weights.sum(axis=-1)
        if not np.all(total > 0):
            raise ValueError(f"Unpowered link in batch starting at RX {start}")
        mean = (weights*delay).sum(axis=-1) / total
        spread[:, rows, cols] = np.sqrt((weights*(delay-mean[..., None])**2).sum(axis=-1)/total).T
        counts[:, rows, cols] = (valid & (weights > 0)).sum(axis=-1).T
        scene.remove(names)
    amplitude = np.abs(h.astype(np.complex128))
    data.update(cfr_complex=h, subcarrier_offsets_hz=freq, valid_path_count=counts,
                rms_delay_spread_ns=spread, cfr_freq_std_db=(20*np.log10(amplitude)).std(axis=-1).astype(np.float32),
                rssi_dbm=(physics["tx_power_dbm"] + 10*np.log10((amplitude**2).mean(axis=-1))).astype(np.float32))


def audit(npz, spec, config):
    physics = config["physics"]
    expected = raster(spec, physics, config["material_ids"])
    with np.load(npz, allow_pickle=False) as data:
        for key, values in expected.items():
            np.testing.assert_array_equal(data[key], values)
        mask = data["free_space_mask"]
        air = ~data["obstacle_mask"]
        shape = (len(spec["ap_xy_m"]), *mask.shape)
        n_freq = physics["subcarriers"]
        np.testing.assert_array_equal(data["subcarrier_offsets_hz"], np.fft.fftshift(
            np.fft.fftfreq(n_freq, d=1/physics["bandwidth_hz"])))
        bad = {}
        for key in SIGNALS:
            arr = data[key]
            if arr.shape != ((*shape, n_freq) if key == "cfr_complex" else shape):
                raise ValueError(f"Wrong shape for {key}")
            bad[key] = dict(nan=int(np.isnan(arr[:, mask]).sum()), inf=int(np.isinf(arr[:, mask]).sum()))
            if not np.isfinite(arr[:, air]).all() or not np.isnan(arr[:, ~air]).all():
                raise ValueError(f"Invalid air or obstacle values in {key}")
        h = data["cfr_complex"][:, air].astype(np.complex128)
        power = (h.real**2 + h.imag**2).sum(axis=-1) / n_freq
        error = np.abs(10*np.log10(power) + physics["tx_power_dbm"] - data["rssi_dbm"][:, air]).max()
        std = (10*np.log10(h.real**2 + h.imag**2)).std(axis=-1)
        np.testing.assert_allclose(std, data["cfr_freq_std_db"][:, air], atol=1e-5)
        paths = data["valid_path_count"]
        if paths.shape != shape or np.any(paths[:, air] < 1) or np.any(data["rms_delay_spread_ns"][:, air] < 0):
            raise ValueError("Invalid paths or delay spread")
        pairs = wall_pairs(spec, {k: data[k] for k in (*expected, "rssi_dbm")})
        components = label(mask)[1]
        mean_paths = float(paths[:, mask].mean())
        concrete = pairs["concrete"]["median_db"]
        gap = concrete - pairs["wood"]["median_db"] if "wood" in pairs else None
        gates = dict(G1=True, G2=components == 1 and concrete >= 5 and (gap is None or gap >= 3),
                     G3=bool(error < 1e-3 and mean_paths >= 5))
        return dict(flyable_cells=int(mask.sum()), connected_components=components, wall_pairs=pairs,
                    concrete_minus_wood_db=gap, mean_paths_flyable=mean_paths,
                    mean_paths_all_air=float(paths[:, air].mean()), max_rssi_error_db=float(error),
                    nonfinite_flyable=bad, gates=gates)


def preview(path, name, spec, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    aps = data["ap_xyz_m"]
    width, depth, _ = spec["size_m"]
    fig, axes = plt.subplots(2, (len(aps)+4)//2, figsize=(4.3*((len(aps)+4)//2), 6.9),
                             layout="constrained", squeeze=False)
    axes = list(axes.flat)

    def panel(ax, field, title, cmap, **limits):
        im = ax.imshow(field, origin="lower", extent=(0, width, 0, depth), interpolation="nearest",
                       cmap=cmap, **limits)
        ax.set(title=title, xlabel="x (m)", ylabel="y (m)")
        return im

    mat = np.where(data["internal_obstacle_mask"], data["material_id_grid"], 0)
    im = panel(axes[0], mat, "Internal material truth", ListedColormap(["#f4f1e6", "#3e506b", "#db994a"]),
               vmin=-0.5, vmax=2.5)
    fig.colorbar(im, ax=axes[0], ticks=[0, 1, 2], shrink=0.75).ax.set_yticklabels(["Other", "Concrete", "Wood"])
    panel(axes[1], data["free_space_mask"], "Flyable cell centers", ListedColormap(["#273448", "#b4dfbe"]))
    for j, (px, py, _) in enumerate(aps):
        axes[1].text(px, py, str(j+1), ha="center", va="center", weight="bold")
    rssi = data["rssi_dbm"]
    limits = dict(vmin=np.nanmin(rssi), vmax=np.nanmax(rssi))
    for i, (px, py, _) in enumerate(aps):
        ax = axes[i+2]
        im = panel(ax, rssi[i], f"AP {i+1} received power", "viridis", **limits)
        ax.scatter(px, py, marker="*", color="tomato", edgecolor="black", s=80)
        fig.colorbar(im, ax=ax, label="dBm", shrink=0.75)
    ax = axes[len(aps)+2]
    im = panel(ax, data["cfr_freq_std_db"].mean(axis=0), "Frequency selectivity · AP mean", "magma")
    fig.colorbar(im, ax=ax, label="dB", shrink=0.75)
    for ax in axes[len(aps)+3:]:
        ax.remove()
    fig.suptitle(name.replace("_", " ").title())
    fig.savefig(path, dpi=190)
    plt.close(fig)


def verify():
    config = specifications()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    if manifest["config_sha256"] != config_digest() or set(manifest["scenes"]) != set(config["scenes"]):
        raise ValueError("Configuration or scene inventory mismatch")
    if manifest["physics"] != config["physics"] or manifest["material_ids"] != config["material_ids"]:
        raise ValueError("Manifest physical parameters or material IDs differ from configuration")
    passed = True
    for name, spec in config["scenes"].items():
        entry = manifest["scenes"][name]
        path = ROOT / entry["npz"]
        if path != OUT / name / "scene_data.npz":
            raise ValueError(f"Unexpected scene path: {name}")
        if sha(path) != entry["sha256"]:
            raise ValueError(f"SHA256 mismatch: {name}")
        measured = audit(path, spec, config)
        for key, val in measured.items():
            if metrics["scenes"][name][key] != val:
                raise ValueError(f"Stored metric mismatch: {name}/{key}")
        meta = json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))
        if meta["artifact"] != entry or entry["generation_commit"] != manifest["generation_commit"]:
            raise ValueError(f"Provenance mismatch: {name}")
        if (meta["geometry"] != spec or meta["physics"] != config["physics"]
                or meta["material_ids"] != config["material_ids"] or meta["environment"] != manifest["environment"]):
            raise ValueError(f"Metadata differs from the configuration or environment: {name}")
        with np.load(path, allow_pickle=False) as data:
            present = set(np.unique(data["material_id_grid"])) - {config["material_ids"]["air"]}
            materials = sorted(k for k, v in config["material_ids"].items() if v in present)
            if (list(data["obstacle_mask"].shape) != entry["grid_shape_yx"]
                    or len(data["ap_xyz_m"]) != entry["ap_count"] or materials != entry["materials"]):
                raise ValueError(f"Manifest dimensions or material inventory mismatch: {name}")
        print(name, measured["gates"], flush=True)
        passed &= all(measured["gates"].values())
    return passed


def generate():
    import mitsuba as mi
    mi.set_variant("cuda_ad_mono_polarized")
    import sionna.rt as rt

    if git("status", "--porcelain"):
        raise RuntimeError("Commit generation inputs and start from a clean checkout.")
    commit = git("rev-parse", "HEAD")
    config = specifications()
    physics = config["physics"]
    env = environment(mi)
    manifest = dict(schema_version=1, generation_commit=commit, config_sha256=config_digest(),
                    physics=physics, material_ids=config["material_ids"], environment=env, scenes={})
    metrics = dict(generation_commit=commit, scenes={})
    OUT.mkdir(parents=True, exist_ok=True)
    summary = ["# WO-02 · 离线 CUDA 仿真", "", f"生成提交 `{commit}`。各列依次使用四邻域、配对 RSSI 和可飞链路统计。",
               "", "| 场景 | 可飞分量 | 混凝土 dB | 木隔断 dB | 平均路径 | RSSI 误差 dB | 生成秒 |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    with tempfile.TemporaryDirectory(dir=OUT) as staging:
        stage = Path(staging)
        for name, spec in config["scenes"].items():
            print("Solving", name, flush=True)
            start = time.perf_counter()
            folder = stage / name
            folder.mkdir()
            data = raster(spec, physics, config["material_ids"])
            with tempfile.TemporaryDirectory(dir=folder) as meshes:
                scene = make_scene(rt, Path(meshes), spec, physics, data["ap_xyz_m"])
                trace(rt, scene, data, physics)
                del scene
            npz = folder / "scene_data.npz"
            np.savez_compressed(npz, **data)
            stats = audit(npz, spec, config)
            preview(folder / "preview.png", name, spec, data)
            artifact = dict(npz=(OUT / name / npz.name).relative_to(ROOT).as_posix(), sha256=sha(npz),
                            generation_commit=commit, grid_shape_yx=list(data["obstacle_mask"].shape),
                            ap_count=len(data["ap_xyz_m"]), materials=sorted({w[0] for w in spec["walls"]} | {"concrete"}))
            write_json(folder / "metadata.json", dict(artifact=artifact, geometry=spec, physics=physics,
                       material_ids=config["material_ids"], environment=env))
            stats["generation_seconds"] = time.perf_counter()-start
            metrics["scenes"][name] = stats
            manifest["scenes"][name] = artifact
            walls = stats["wall_pairs"]
            wood = f'{walls["wood"]["median_db"]:.2f}' if "wood" in walls else "—"
            summary.append(f'| {name} | {stats["connected_components"]} | {walls["concrete"]["median_db"]:.2f} '
                           f'| {wood} | {stats["mean_paths_flyable"]:.2f} | {stats["max_rssi_error_db"]:.2g} '
                           f'| {stats["generation_seconds"]:.2f} |')
            print(name, stats["gates"], {k: round(v["median_db"], 3) for k, v in walls.items()}, flush=True)
        write_json(stage / "metrics.json", metrics)
        (stage / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
        write_json(stage / MANIFEST.name, manifest)
        # Publish complete files only; the manifest is the final inventory marker.
        for name in config["scenes"]:
            (OUT / name).mkdir(exist_ok=True)
            for path in (stage / name).iterdir():
                path.replace(OUT / name / path.name)
        for name in ("metrics.json", "summary.md"):
            (stage / name).replace(OUT / name)
        (stage / MANIFEST.name).replace(MANIFEST)
    return verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Read and audit the existing cache")
    args = parser.parse_args()
    raise SystemExit(0 if (verify() if args.verify else generate()) else 1)
