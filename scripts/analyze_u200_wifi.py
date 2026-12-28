"""Analyze a passive capture session or a single standard little-endian raw IQ file."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prowl_tomo.sdr_ofdm import (
    BINS,
    RATE,
    dbamp,
    frames,
    level,
    read_iq,
    sha256,
    stf_metric,
    synthetic,
)

OUT = ROOT / "outputs/probes/wo04a_u200_probe"


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def replay(points, power_key="rx_power_dbfs"):
    """Fixed spatial holdout. Decisions see coordinates and revealed training powers only."""
    if len(points) < 5:
        return {"status": "need_at_least_five_distinct_detected_positions"}
    xy = np.array([p["xy_m"] for p in points])
    power = np.array([p[power_key] for p in points])
    unit = "dbfs" if power_key == "rx_power_dbfs" else "relative_db"
    perm = np.random.default_rng(404).permutation(len(xy))
    held, pool = np.split(perm, [max(1, len(xy) // 4)])
    d = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)

    def curve(policy, seed):
        rng = np.random.default_rng(seed)
        used, available = pool[:2].tolist(), pool[2:].tolist()
        trace = []
        while True:
            w = 1 / np.maximum(d[np.ix_(held, used)], 1e-6) ** 2
            prediction = (w @ power[used]) / w.sum(axis=1)
            trace.append(
                {"count": len(used), "selected": used.copy(),
                 f"predicted_{unit}": prediction.tolist(),
                 "rmse_db": float(np.sqrt(np.mean((prediction - power[held]) ** 2)))}
            )
            if not available:
                return trace
            if policy == "active":
                distances = d[np.ix_(available, used)]
                weights = 1 / np.maximum(distances, 1e-6) ** 2
                weights /= weights.sum(axis=1, keepdims=True)
                mean = weights @ power[used]
                disagreement = np.sqrt(
                    (weights * (power[used] - mean[:, None]) ** 2).sum(axis=1)
                )
                pick = int(np.argmax(distances.min(axis=1) * (1 + disagreement / 6)))
            else:
                pick = int(rng.integers(len(available)))
            used.append(available.pop(pick))

    return dict(
        status="ok",
        points_xy_m=xy.tolist(),
        holdout=held.tolist(),
        **{f"truth_{unit}": power[held].tolist()},
        active=curve("active", 0),
        random={str(i): curve("random", i) for i in (1, 2, 3, 4, 5)},
    )


def selfcheck():
    details = []
    for seed, cfo, delays in [
        (1, 83000, (0, 3, 8)),
        (12, -137000, (0, 4)),
        (25, 185000, (0, 2, 6)),
    ]:
        z, expected, truth = synthetic(seed, cfo=cfo, delays=delays)
        found = list(frames(z))
        if not np.array_equal([f.ltf_sample for f in found], expected):
            raise ValueError("Synthetic preamble count or sample alignment mismatch")
        known = dbamp(truth)
        true_power = float(10 * np.log10(np.mean(abs(truth) ** 2)))
        for f in found:
            got = dbamp(f.cfr)
            # Remove one scalar gain only. Worst tone is stricter than mean or RMS.
            err = (got - got.mean()) - (known - known.mean())
            details.append(
                dict(
                    seed=seed,
                    ltf_sample=int(f.ltf_sample),
                    cfo_error_hz=float(f.cfo_hz - cfo),
                    max_abs_normalized_cfr_error_db=float(abs(err).max()),
                    std_error_db=abs(f.cfr_freq_std_db - float(known.std())),
                    power_error_db=abs(f.rx_power_dbfs - true_power),
                )
            )
    worst = lambda key: max(d[key] for d in details)
    metrics = dict(
        source="synthetic",
        expected=9,
        recovered=len(details),
        false_positives=0,
        detection_rate=len(details) / 9,
        max_cfr_error_db=worst("max_abs_normalized_cfr_error_db"),
        max_std_error_db=worst("std_error_db"),
        max_power_error_db=worst("power_error_db"),
        frames=details,
    )
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    metric, _, _ = stf_metric(z[:1010] - z.mean())
    ax[0].plot(np.arange(len(metric)), metric)
    ax[0].axhline(0.76, ls=":", color="gray")
    ax[0].axvline(expected[0], color="darkorange", label="L-LTF start")
    ax[0].set(
        xlabel="Sample",
        ylabel="Normalized lag-16 correlation",
        title="L-STF synchronization",
    )
    ax[0].legend()
    ax[1].plot(BINS, known, label="Truth")
    ax[1].plot(BINS, dbamp(found[0].cfr), ".", label="Recovered", ms=3)
    ax[1].set(
        xlabel="Signed subcarrier",
        ylabel="Amplitude (dB)",
        title="52 active subcarriers",
    )
    ax[1].legend()
    for key, label in [("power_error_db", "Power"), ("std_error_db", "Selectivity")]:
        ax[2].plot(range(1, 10), [d[key] for d in details], ".-", label=label)
    ax[2].set(
        xlabel="Preamble", ylabel="Absolute error (dB)", title="Power and selectivity"
    )
    ax[2].legend()
    fig.suptitle(
        "SYNTHETIC 802.11g/n legacy preambles | 20 MHz multipath IQ self-check"
    )
    fig.savefig(OUT / "synthetic_ofdm_check.png", dpi=150)
    plt.close(fig)
    if metrics["max_cfr_error_db"] >= 1 or metrics["max_std_error_db"] >= 0.5:
        raise ValueError("Synthetic recovery gate failed")
    return metrics


def recording_gain(config, row):
    """Prefer measured hardware gain. Reject changes in a locked session."""
    gains = config.get("gains_db")
    readback = (row.get("readback") or {}).get("gain_db")
    if gains is not None:
        channel = str(row["channel"])
        if channel not in gains or gains[channel] != row.get("gain_db"):
            raise ValueError(f"Ch {channel} does not match the calibrated gain table")
        if readback is None or abs(readback - gains[channel]) > 0.5:
            raise ValueError(f"Ch {channel} gain readback missing or outside tolerance")
    gain = readback if readback is not None else row.get("gain_db", config.get("gain_db"))
    if gain is not None and not 0 <= gain <= 76:
        raise ValueError("Invalid RX gain")
    return gain


def analyze(a):
    if a.iq:
        if not a.format or not a.channel:
            raise ValueError(
                "Specify --format and --channel for a raw file (20 MSPS required)"
            )
        path = a.iq.resolve()
        folder = path.parent
        config = dict(
            format=a.format, sample_rate_hz=RATE, source="external_iq_unspecified"
        )
        records = [dict(file=path.name, xy_m=a.xy, channel=a.channel)]
    else:
        folder = a.session.resolve()
        meta = json.loads((folder / "session_meta.json").read_text(encoding="utf-8"))
        config, records = meta["config"], meta["recordings"]
        if config["sample_rate_hz"] != RATE:
            raise ValueError("Input must be sampled at 20 MSPS")
    dest = (
        a.output or OUT / "analysis" / (a.iq.stem if a.iq else folder.name)
    ).resolve()
    if dest.is_relative_to((ROOT / "data/raw").resolve()) or dest == folder:
        raise ValueError("Select a separate analysis output directory outside data/raw")
    dest.mkdir(parents=True, exist_ok=True)
    locked = "gains_db" in config
    if locked and set(config["gains_db"]) != set(map(str, config["channels"])):
        raise ValueError("Incomplete channel gain table")
    power_key = "power_relative_db" if locked else "rx_power_dbfs"
    points = []
    spectra = []
    detail = []
    for r in records:
        gain = recording_gain(config, r)
        path = (folder / r["file"]).resolve()
        if path.parent != folder:
            raise ValueError("Recording path outside session")
        if not a.iq and sha256(path) != r["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")
        iq = read_iq(path, config["format"])
        if not a.iq and len(iq) != config["samples"]:
            raise ValueError("Unexpected sample count")
        peak, clip = level(iq)
        observed = list(frames(iq))
        for f in observed:
            detail.append(
                dict(
                    recording=path.name,
                    xy_m=r["xy_m"],
                    channel=r["channel"],
                    ltf_sample=int(f.ltf_sample),
                    cfo_hz=f.cfo_hz,
                    rx_power_dbfs=f.rx_power_dbfs,
                    gain_db=gain,
                    power_relative_db=f.rx_power_dbfs - gain if gain is not None else None,
                    cfr_freq_std_db=f.cfr_freq_std_db,
                    ltf_near_rail_fraction=level(iq[f.ltf_sample : f.ltf_sample + 128])[
                        1
                    ],
                )
            )
            spectra.append(f.cfr)
        median = float(np.median([f.rx_power_dbfs for f in observed])) if observed else None
        points.append(
            dict(
                recording=path.name,
                xy_m=r["xy_m"],
                channel=r["channel"],
                label=r.get("label", ""),
                frames=len(observed),
                peak_component_fs=peak,
                clip_fraction=clip,
                rx_power_dbfs=median,
                gain_db=gain,
                power_relative_db=median - gain if median is not None and gain is not None else None,
                tile_xy=r.get("tile_xy"),
                used_for_map=bool(observed) and not (locked and clip),
                cfr_freq_std_db=float(np.median([f.cfr_freq_std_db for f in observed]))
                if observed
                else None,
            )
        )
    channels = sorted({p["channel"] for p in points})
    if not channels:
        raise ValueError("Session has no complete captures")
    result = {}
    fig, axes = plt.subplots(
        len(channels),
        3,
        squeeze=False,
        figsize=(12, 3.5 * len(channels)),
        layout="constrained",
    )
    for ch, ax in zip(channels, axes):
        valid = [p for p in points if p["channel"] == ch and p["used_for_map"]]
        if len({tuple(p["xy_m"]) for p in valid}) != len(valid):
            raise ValueError("Duplicate coordinates in the same channel")
        for panel, key, title in zip(
            ax[:2],
            [power_key, "cfr_freq_std_db"],
            ["Power minus RX gain (rel. dB)" if locked else "Median L-LTF power (dBFS)",
             "Frequency selectivity (dB)"],
        ):
            if valid:
                xy = np.asarray([p["xy_m"] for p in valid])
                colors = panel.scatter(*xy.T, c=[p[key] for p in valid], s=64)
                fig.colorbar(colors, ax=panel)
            panel.set(
                title=f"Ch {ch} | {title}",
                xlabel="x (m)",
                ylabel="y (m)",
                aspect="equal",
            )
        trace = replay(valid, power_key)
        result[str(ch)] = trace
        if trace["status"] == "ok":
            active = trace["active"]
            budget = [v["count"] for v in active]
            ax[2].plot(budget, [v["rmse_db"] for v in active], ".-", label="Active")
            baseline = [[v["rmse_db"] for v in seq] for seq in trace["random"].values()]
            ax[2].plot(
                budget, np.mean(baseline, axis=0), ".-", label="Random (5 seeds)"
            )
            ax[2].legend()
        else:
            ax[2].text(
                0.5,
                0.5,
                "Insufficient distinct positions",
                ha="center",
                transform=ax[2].transAxes,
            )
        ax[2].set(
            xlabel="Observed positions",
            ylabel="Holdout RMSE (dB)",
            title="Offline replay",
        )
    fig.suptitle(f"{config['source']} | 20 MHz channel-level preamble statistics")
    fig.savefig(dest / "spatial_profile.png", dpi=140)
    plt.close(fig)
    write_json(
        dest / "analysis.json",
        dict(source=config["source"], calibration_id=config.get("calibration_id"),
             gains_db=config.get("gains_db"), map_power_key=power_key,
             power_reference="power_relative_db = L-LTF dBFS minus RX gain in dB, uncalibrated",
             points=points, frames=detail, holdout=result),
    )
    np.savez_compressed(
        dest / "cfr.npz",
        signed_bins=BINS,
        gain_db=np.asarray([f["gain_db"] for f in detail], dtype=float),
        cfr=np.asarray(spectra, dtype="<c8").reshape(-1, 52),
    )
    print(
        f"{config['source']}: {len(points)} recordings, {len(detail)} legacy preambles; {dest}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--session", type=Path, default=OUT / "synthetic_session")
    group.add_argument("--iq", type=Path)
    p.add_argument("--format", choices=["sc16", "fc32"])
    p.add_argument("--channel", type=int, choices=range(1, 14))
    p.add_argument("--xy", type=float, nargs=2, default=[0.0, 0.0])
    p.add_argument("--output", type=Path)
    p.add_argument("--self-check", action="store_true")
    a = p.parse_args()
    try:
        if a.self_check:
            OUT.mkdir(parents=True, exist_ok=True)
            write_json(OUT / "synthetic_metrics.json", selfcheck())
        else:
            analyze(a)
    except (ValueError, KeyError, OSError) as e:
        p.exit(1, f"Analysis stopped: {e}\n")


if __name__ == "__main__":
    main()
