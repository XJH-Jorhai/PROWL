"""WO-03d companion cache. Never write to a WO-02 file."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from generate_scene_bank import (OUT, ROOT, MANIFEST, config_digest, environment, git,
                                 make_scene, raster, sha, specifications, trace, write_json)

TARGET = MANIFEST.with_name("sim_scenes_5ghz_v1.json")


def audit(path, low, spec, cfg):
    expected = raster(spec, cfg["physics"], cfg["material_ids"])
    with np.load(path) as d, np.load(low) as base:
        for k, v in expected.items():
            np.testing.assert_array_equal(d[k], v)
            np.testing.assert_array_equal(d[k], base[k])
        np.testing.assert_array_equal(d["subcarrier_offsets_hz"], base["subcarrier_offsets_hz"])
        np.testing.assert_array_equal(d["valid_rx"], ~d["obstacle_mask"])
        if any(not np.isfinite(d[k]).all() for k in d.files):
            raise ValueError("nonfinite cache")
        h = np.abs(d["cfr_complex"].astype(np.complex128))
        if h.shape != base["cfr_complex"].shape or h.shape[-1] != 64:
            raise ValueError("CFR shape")
        if not (d["valid_path_count"][:, d["valid_rx"]] > 0).all():
            raise ValueError("unpowered air link")
        np.testing.assert_allclose((20*np.log10(h)).std(-1), d["cfr_freq_std_db"], atol=1e-5)
        error = float(np.max(np.abs(15+10*np.log10((h*h).mean(-1))-d["rssi_dbm"])))
        if not error < 1e-3:
            raise ValueError(error)
        return dict(sha256=sha(path), source_sha256=sha(low), max_error_db=error, nonfinite=0,
                    npz=path.relative_to(ROOT).as_posix())


def run(verify):
    cfg = specifications()
    p = cfg["physics"]
    p["frequency_hz"] = 5200000000
    frozen = json.loads(MANIFEST.read_text())
    if verify:
        manifest = json.loads(TARGET.read_text())
    else:
        if git("status", "--porcelain"):
            raise RuntimeError("Commit inputs first")
        import mitsuba as mi
        mi.set_variant("cuda_ad_mono_polarized")
        import sionna.rt as rt
        env = environment(mi)
        if "5080" not in env["gpu_and_driver"] or not env["backend"].startswith("cuda"):
            raise RuntimeError(env)
        manifest = dict(generation_commit=git("rev-parse", "HEAD"), environment=env,
                        config_sha256=config_digest(), physics=p, scenes={},
                        padding="Excluded solids only: H=1e-12, RSSI=-225 dBm, spread=0. Use valid_rx.")
    if manifest["physics"] != p or manifest["config_sha256"] != config_digest():
        raise ValueError("configuration mismatch")
    for name, spec in cfg["scenes"].items():
        low = OUT / name / "scene_data.npz"
        path = low.with_name("scene_data_5ghz.npz")
        if sha(low) != frozen["scenes"][name]["sha256"]:
            raise ValueError(name)
        if not verify:
            data = raster(spec, p, cfg["material_ids"])
            with tempfile.TemporaryDirectory() as tmp:
                scene = make_scene(rt, Path(tmp), spec, p, data["ap_xyz_m"])
                trace(rt, scene, data, p)
                del scene
            solid = data["obstacle_mask"]
            data["valid_rx"] = ~solid
            for k, v in zip(("cfr_complex", "rssi_dbm", "cfr_freq_std_db", "rms_delay_spread_ns"),
                            (1e-12, -225, 0, 0)):
                data[k][:, solid] = v
            np.savez_compressed(path, **data)
        entry = audit(path, low, spec, cfg)
        print(name, entry, flush=True)
        if verify and manifest["scenes"][name] != entry:
            raise ValueError("manifest mismatch")
        manifest["scenes"][name] = entry
    if not verify:
        write_json(TARGET, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
