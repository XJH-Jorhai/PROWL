"""WO-06. Recompute 5.2 GHz 1024-bin CFRs and retain them before perturbing."""

import json

import generate_scaling_bank as old
import numpy as np
from wo06_evidence import ROOT, cli, evidence, save, sha


def trace(rt, folder, p, spec, a, n):
    y, x = np.where(~a["obstacle_mask"])
    h = np.empty((len(y), 6, 1024), np.complex64)
    ref = np.empty((len(y), 6), float)
    retry = np.zeros((len(y), 6), bool)
    solver = rt.PathSolver()
    high = dict(p, frequency_hz=5200000000, bandwidth_hz=320000000, subcarriers=1024)
    offsets = np.arange(-512, 512) * old.SPACING_HZ

    def cfr(paths):
        return paths.cfr(
            frequencies=offsets,
            normalize=False,
            normalize_delays=False,
            out_type="numpy",
        )[:, 0, :, 0, 0, :]

    for i, j in ((0, n), (n, 6)):
        here = folder / str(i)
        here.mkdir(parents=True)
        scene = old.make_scene(rt, here, spec, high, a["ap_xyz_m"][i:j])
        batch = p["batch_rx"]
        for t in range(0, len(x), batch):
            rows, cols = y[t : t + batch], x[t : t + batch]
            names = []
            for r, c in zip(rows, cols):
                names.append(f"rx{len(names)}")
                scene.add(
                    rt.Receiver(
                        names[-1],
                        position=[
                            float(a["grid_x_m"][c]),
                            float(a["grid_y_m"][r]),
                            p["rx_z_m"],
                        ],
                    )
                )
            paths = solver(scene, **p["solver"])
            channel = cfr(paths)
            power = old.reference_only(paths)
            miss = ~np.any(channel != 0, axis=-1)
            if miss.any():
                back = solver(
                    scene, **dict(p["solver"], max_depth=5, samples_per_src=131072)
                )
                channel = np.where(miss[..., None], cfr(back), channel)
                power = np.where(miss, old.reference_only(back), power)
            h[t : t + batch, i:j] = channel
            ref[t : t + batch, i:j] = power
            retry[t : t + batch, i:j] = miss
            scene.remove(names)
    assert np.isfinite(h).all() and np.any(h != 0, axis=-1).all()
    np.savez(folder / "channels.npz", h=h, ref=ref, retry=retry, y=y, x=x, f=offsets)
    print(folder.name, ref.shape, int(retry.sum()))
    return h, ref, y, x, retry


def evaluate(folder, h, ref, y, x, retry, entry, seed):
    # One independent complex-noise and phase draw per link/bin, one delay per link.
    a = np.random.default_rng(seed)
    freq = np.arange(-512, 512) * old.SPACING_HZ
    variants = ["ideal", "snr20", "phase01", "time8", "all"]
    fp = np.empty((len(variants), 3, *ref.shape), np.float32)
    total = np.empty_like(fp)
    spread = np.empty_like(fp)
    for t in range(0, len(h), 48):
        b = h[t : t + 48].astype(complex)
        std = np.sqrt(np.mean(np.abs(b) ** 2, axis=-1, keepdims=True) / 200)
        noise = std * (a.normal(size=b.shape) + 1j * a.normal(size=b.shape))
        phase = np.exp(1j * a.normal(0, 0.10, b.shape))
        clock = np.exp(-2j * np.pi * freq * a.normal(0, 8e-9, (*b.shape[:2], 1)))
        for idx, c in enumerate(
            [b, b + noise, b * phase, b * clock, b * phase * clock + noise]
        ):
            for j, bw in enumerate([20, 160, 320]):
                m = int(bw * 1e6 / old.SPACING_HZ) // 2
                for out, arr in zip(
                    [fp, total, spread], old.extract(c[..., 512 - m : 512 + m])
                ):
                    out[idx, j, t : t + len(b)] = arr
    np.savez(
        folder / "estimates.npz",
        fp=fp,
        total=total,
        spread=spread,
        variants=variants,
        bw=[20, 160, 320],
    )
    present = ref > 0
    refdb = 15 + 10 * np.log10(ref[present])
    info = {
        "n": ref.size,
        "present": int(present.sum()),
        "retry": int(retry.sum()),
        "seed": seed,
        "errors": {},
        "compare": {},
    }
    with np.load(ROOT / entry["npz"]) as z:
        for j, bw in enumerate([20, 160, 320]):
            for key, out in zip(["fp", "total", "spread"], [fp, total, spread]):
                name = f"{key}_{bw}"
                diff = abs(out[0, j] - z[name][:, y, x].T)
                info["compare"][name] = {
                    "max": float(diff.max()),
                    "mae": float(diff.mean()),
                    "gt1e5": int((diff > 1e-5).sum()),
                }
            for i, method in enumerate(variants):
                diff = fp[i, j][present] - refdb
                info["errors"][f"{method}_{bw}"] = {
                    "mae": float(abs(diff).mean()),
                    "bias": float(diff.mean()),
                    "p95": float(np.percentile(abs(diff), 95)),
                    "high": int((diff > 6).sum()),
                    "low": int((diff < -6).sum()),
                    "missing": int((~np.isfinite(fp[i, j])).sum()),
                }
    return info


def main():
    import mitsuba as mi

    mi.set_variant("cuda_ad_mono_polarized")
    from sionna import rt

    cfg = old.specifications()
    man = json.loads(old.TARGET.read_bytes())
    extra = [
        old.TARGET,
        ROOT / "configs/experiments_wo03i.yaml",
        ROOT / "configs/simulation_scenes.yaml",
        ROOT / "src/prowl_tomo/wideband.py",
    ] + [
        ROOT / "simulation" / q
        for q in [
            "scene_specs.py",
            "generate_scaling_bank.py",
            "generate_scene_bank.py",
        ]
    ]
    for entry in man["scenes"].values():
        assert sha(ROOT / entry["npz"]) == entry["sha256"]
        extra.append(ROOT / entry["npz"])
    with evidence("wide", cli().parse_args().attempt, extra, rt=True) as dest:
        out = {}
        for index, (key, s) in enumerate(cfg["scenes"].items()):
            n = len(s["ap_xy_m"])
            spec = dict(s, ap_xy_m=s["ap_xy_m"] + old.CFG["extra_xy_m"][key])
            a = old.raster(spec, cfg["physics"], cfg["material_ids"])
            folder = dest / "ABC"[index]
            values = trace(rt, folder, cfg["physics"], spec, a, n)
            out[folder.name] = evaluate(
                folder, *values, man["scenes"][key], 260627 + index
            )
            save(dest / "metrics.json", out)
            print(key, "done")


if __name__ == "__main__":
    main()
