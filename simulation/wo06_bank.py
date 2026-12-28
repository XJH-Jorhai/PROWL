"""Fully new indoor RT channels. Do not condition layout inclusion on reconstruction."""

import generate_scene_bank as gen
import numpy as np
from scipy.ndimage import label
from wo06_evidence import PLAN, ROOT, cli, evidence, save


def run(dest):
    import mitsuba as mi

    mi.set_variant("cuda_ad_mono_polarized")
    from sionna import rt

    cfg = gen.specifications()
    info = {}
    for k, spec in PLAN["scenes"].items():
        for band, freq in enumerate([2400000000, 5200000000]):
            key = f"{k}{band}"
            p = dict(cfg["physics"], frequency_hz=freq)
            a = gen.raster(spec, p, cfg["material_ids"])
            assert label(a["free_space_mask"])[1] == 1
            folder = dest / key
            folder.mkdir()
            scene = gen.make_scene(rt, folder, spec, p, a["ap_xyz_m"])
            fallback = None
            try:
                gen.trace(rt, scene, a, p)
            except ValueError as err:
                if "Unpowered link" not in str(err):
                    raise
                fallback = str(err)
                p["solver"] = dict(p["solver"], max_depth=5, samples_per_src=131072)
                scene = gen.make_scene(rt, folder, spec, p, a["ap_xyz_m"])
                gen.trace(rt, scene, a, p)
            air = ~a["obstacle_mask"]
            h = a["cfr_complex"][:, air, :].astype("complex128")
            y = p["tx_power_dbm"] + 10 * np.log10(np.mean(np.abs(h) ** 2, axis=-1))
            err = float(np.max(np.abs(y - a["rssi_dbm"][:, air])))
            assert err < 1e-5 and np.isfinite(a["cfr_freq_std_db"][:, air]).all()
            np.savez(dest / (key + ".npz"), **a)
            info[key] = {
                "physics": p,
                "retry": fallback,
                "links": int(y.size),
                "clear": int(a["free_space_mask"].sum()),
                "error_db": err,
                "mean_paths": float(a["valid_path_count"][:, air].mean()),
            }
            print(key, info[key]["links"], err, fallback)
            save(dest / "metrics.json", info)


if __name__ == "__main__":
    args = cli().parse_args()
    with evidence(
        "bank",
        args.attempt,
        [
            gen.CONFIG,
            ROOT / "simulation/scene_specs.py",
            ROOT / "simulation/generate_scene_bank.py",
        ],
        rt=True,
    ) as dest:
        run(dest)
