"""WO-06 preregistered dual-band transfer. Selection is external to these rooms."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import run_wo03f_arena as arena
import run_wo03g_external_baselines as base
import run_wo03h_los_carving as carve
import torch
import wo06_trials as nav
from wo06_evidence import HOME, PLAN, ROOT, cli, evidence, save, sha, verified

from prowl_tomo.metrics import binary_auc, rmse

SURVEY = HOME / "wo06_trials/attempt1"
FRESH = HOME / "wo06_replications/f1"
W = [arena.WEIGHTS, FRESH / "pnp_prior.pt"]
LOS = {"tau_los": 12, "s_los": 2, "lambda_los": 5, "beta_asym": 1.25}
WEIGHTS = None


def networks(data):
    global WEIGHTS
    if WEIGHTS is None:
        WEIGHTS = []
        for p in W:
            q = torch.load(p, map_location="cpu", weights_only=True)
            net = arena.SmallUNet()
            net.load_state_dict(q["state"])
            WEIGHTS.append(
                (
                    net.cuda().eval().requires_grad_(False),
                    {r["sha256"] for r in q["training"]["geometry"]},
                )
            )
    h = hashlib.sha256(data[0]["internal_obstacle_mask"].tobytes()).hexdigest()
    assert all(h not in keys for _, keys in WEIGHTS)
    return [net for net, _ in WEIGHTS]


def reconstruct(data, run, seed):
    old, new = networks(data)
    links, spread, identity = arena.replay(run, data, seed, nav.CFG)
    fits = carve.reconstruct(links, run["path"], spread, nav.CFG, seed, old, 2.0, LOS)
    px = fits["pixel_tv"]
    cfg = arena.CFG["pnp"]
    fits["first"] = arena.refine(links, px[0], px[1], old, cfg)
    fits["new_fixed"] = arena.refine(links, px[0], px[1], new, cfg, soft_threshold=2.0)
    fits["new_cal"] = arena.refine(links, px[0], px[1], new, cfg, soft_threshold=2.5)
    px = arena.pixel_tv(links, run["path"], np.zeros_like(spread), nav.CFG, seed)
    fits["tv_plain"] = px
    fits["pnp_plain"] = arena.refine(links, px[0], px[1], old, cfg, soft_threshold=2.0)
    return fits, links, identity


def external(links, seed, xy, data, mask, test, arrays):
    rx, ap, y, visited = [
        v.cpu().numpy() for v in (links.xy, links.ap, links.observed, links.visited)
    ]
    survey = base.Survey(
        rx.astype(float),
        ap.astype(float),
        y.reshape(len(rx), 2, -1).transpose(0, 2, 1).astype(float),
        visited,
        links.step,
        links.dz,
        links.exponent,
    )
    wall = data[0]["internal_obstacle_mask"]
    air = mask & data[0]["free_space_mask"]
    domain = np.s_[1:-1, 1:-1]
    ref = np.concatenate([d["rssi_dbm"][:, air].T for d in data], axis=1)
    truth = wall[mask]
    shape = wall.shape
    rti = base.fit_rti(survey, base.CFG["rti"], seed, False)[1]
    ikv = base.fit_r07(survey, base.CFG["r07"])
    dist = (survey.rssi + survey.path_loss(rx)).mean(0) - survey.path_loss(xy)
    preds = {"distance": dist}
    out = {}
    for name, fit, fn in [
        ("rti", rti, base.predict_rti),
        ("ikv", ikv, base.predict_r07),
    ]:
        preds[name] = np.concatenate(
            [fn(survey, fit, q) for q in np.array_split(xy, 24)]
        )
        field = fit["score"]
        arrays[name + "_score"] = field
        flag = field >= fit["threshold"]
        det = flag[mask]
        out[name] = {
            "auc": binary_auc(truth, field[mask]),
            "f1": float(2 * (truth & det).sum() / (truth.sum() + det.sum())),
            "full_free_iou": base.common_free_iou(
                flag[domain], wall[domain], np.ones_like(wall[domain])
            ),
        }
        if name == "ikv":
            arrays["decided"] = fit["decided"]
            dec = fit["decided"][domain]
            out[name].update(
                decided=float(dec.mean()),
                decided_free_iou=base.common_free_iou(flag[domain], wall[domain], dec),
                loss_per_wall_db=np.asarray(fit["coefficient"]).reshape(-1).tolist(),
            )
    for key, p in preds.items():
        pred = p.transpose(0, 2, 1).reshape(*shape, -1)
        assert np.isfinite(pred).all()
        out.setdefault(key, {}).update(
            rmse_db=rmse(pred[air] - ref),
            power=nav.error(nav.filter_result(test, pred, None), test),
        )
        arrays[key + "_pred"] = pred
    return out


def trial(job):
    dest, k, seed = job
    torch.set_num_threads(1)
    label = f"{k}{seed}"
    folder = SURVEY / label
    data = nav.load(k)
    with np.load(folder / "test.npz") as f:
        test = dict(f)
        test["seed"] = int(test["seed"])
    with np.load(folder / "known2.npz") as f:
        run = {
            s: f[s].tolist() for s in ("path", "samples", "initial_xy", "initial_p0")
        }
    fits, links, identity = reconstruct(data, run, seed)
    d = data[0]
    mask = ~links.visited.cpu().numpy()
    mask[[0, -1], :] = mask[:, [0, -1]] = False
    air = mask & d["free_space_mask"]
    xy = (np.indices(mask.shape)[::-1].reshape(2, -1).T + 0.5) * 0.25
    ref = np.concatenate([t["rssi_dbm"][:, air].T for t in data], axis=1)
    arrays = {}
    out = {
        "room": k,
        "seed": seed,
        "identity": identity,
        "n": int(mask.sum()),
        "models": {},
    }
    for name, fit in fits.items():
        evaluated = arena.evaluate(links, fit, data, nav.CFG)
        sigma, p0, diag = fit
        pred = (
            links.predict(sigma, p0, links.xy.new_tensor(xy))
            .detach()
            .cpu()
            .numpy()
            .reshape(*mask.shape, -1)
        )
        field = sigma.detach().cpu().numpy()
        assert np.isfinite(pred).all()
        metrics, tracks = nav.score(
            test, {"prediction": pred, "sigma": field}, mask, data
        )
        metrics["rmse_db"] = rmse(pred[air] - ref)
        metrics["full_f1"] = evaluated["metrics"]["obstacle_f1"]
        metrics["held_rmse"] = evaluated["metrics"]["radio_rmse_db"]
        metrics["air_fp"] = evaluated["metrics"]["air_false_alarm_rate"]
        if "unvisited_wood_auc" in evaluated["metrics"]:
            for z in ("wood", "concrete"):
                metrics[z] = evaluated["metrics"]["unvisited_" + z + "_auc"]
        np.testing.assert_allclose(
            metrics["auc"], evaluated["metrics"]["unvisited_wall_auc"], atol=1e-6
        )
        out["models"][name] = metrics
        arrays.update(
            {
                name + "_sigma": field,
                name + "_p0": np.asarray(evaluated["power"]),
                name + "_prediction": pred,
            }
        )
        arrays.update({name + "_" + z: t for z, t in tracks.items()})
        if "rounds" in diag:
            metrics["blend"] = [float(v["blend"]) for v in diag["rounds"]]
    out["external"] = external(links, seed, xy, data, mask, test, arrays)
    np.savez(dest / f"{label}.npz", **arrays)
    save(dest / f"{label}.json", out)
    return label, out


def main():
    verified(SURVEY)
    extra = (
        nav.data_files()
        + [SURVEY / "receipt.json", *W]
        + [
            ROOT / "scripts" / s
            for s in [
                "wo06_trials.py",
                "run_wo03f_arena.py",
                "run_wo03g_external_baselines.py",
                "run_wo03h_los_carving.py",
            ]
        ]
    )
    extra += list(SURVEY.glob("*/known2.npz")) + list(SURVEY.glob("*/test.npz"))
    for p, threshold in zip(W, [2.0, 2.5]):
        f = p.with_name("metrics.json")
        extra.append(f)
        r = json.loads(f.read_bytes())
        assert (
            r["calibration"]["soft_threshold"] == threshold
            and sha(p) == r["weights_sha256"]
        )
    assert (
        json.loads((carve.OUT / "metrics.json").read_bytes())["selection"]["selected"]
        == LOS
    )
    extra.append(carve.OUT / "metrics.json")
    with evidence("arena", cli().parse_args().attempt, extra) as dest:
        results = {}
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [
                pool.submit(trial, (dest, k, s))
                for k in "DEFABC"
                for s in PLAN["seeds"][k]
            ]
            try:
                for job in as_completed(jobs):
                    label, out = job.result()
                    results[label] = out
                    print(label, len(results), flush=True)
            except BaseException:
                for job in jobs:
                    job.cancel()
                raise
        assert len(results) == 18
        save(dest / "metrics.json", dict(sorted(results.items())))


if __name__ == "__main__":
    main()
