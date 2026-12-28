import ast
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import capture_u200_wifi as capture
from analyze_u200_wifi import replay
from prowl_tomo.sdr_ofdm import (
    BINS,
    LONG,
    RATE,
    dbamp,
    frames,
    level,
    read_iq,
    synthetic,
)


@pytest.mark.parametrize(
    "offset,delays", [(-175000, (0, 5)), (0, (0, 3, 8)), (210000, (0, 2, 6))]
)
def test_known_channel(offset, delays):
    z, starts, h = synthetic(7, cfo=offset, delays=delays)
    detected = list(frames(z))
    assert [f.ltf_sample for f in detected] == list(starts)
    for f in detected:
        delta = dbamp(f.cfr) - dbamp(h)
        assert abs(delta - delta.mean()).max() < 1
        assert abs(f.cfr_freq_std_db - dbamp(h).std()) < 0.5
        assert abs(f.cfo_hz - offset) < 350
        assert abs(f.rx_power_dbfs - 10 * np.log10(np.mean(abs(h) ** 2))) < 0.15


def test_reference_bins():
    # IEEE L-LTF signs on -26..-1 and +1..+26, packed MSB first (+1 -> 1).
    assert list(BINS) == list(range(-26, 0)) + list(range(1, 27))
    assert "".join("1" if k > 0 else "0" for k in LONG) == (
        "1100110101111110011010111110011010100000110010101111"
    )


def test_noise_and_unrelated_periodic_interference():
    rng = np.random.default_rng(243)
    z = 0.01 * (rng.normal(size=30000) + 1j * rng.normal(size=30000))
    z[500:5400] += 0.4 * np.exp(2j * np.pi * np.arange(4900) / 16)
    assert not list(frames(z))


def test_block_boundary():
    z, start, _ = synthetic(4)
    shift = 131072 - 700
    signal = np.r_[np.zeros(shift, complex), z]
    assert [f.ltf_sample for f in frames(signal)] == list(start + shift)


@pytest.mark.parametrize("fmt", ["sc16", "fc32"])
def test_external_file_conventions(tmp_path, fmt):
    z, _, _ = synthetic()
    p = tmp_path / "raw"
    capture.write_iq(p, z, fmt)
    iq = read_iq(p, fmt)
    np.testing.assert_allclose(iq, z, atol=3e-5)
    assert len(list(frames(iq))) == 3
    assert level(np.array([0, 0.9999j]))[1] == 0.5


def test_invalid_file(tmp_path):
    p = tmp_path / "bad"
    p.write_bytes(b"123")
    with pytest.raises(ValueError):
        read_iq(p, "sc16")


def test_spatial_holdout_is_blind():
    points = [
        dict(xy_m=[i % 4, i // 4], rx_power_dbfs=float(i - 40)) for i in range(12)
    ]
    baseline = replay(points)
    for i in baseline["holdout"]:
        points[i]["rx_power_dbfs"] += 24
    changed = replay(points)
    for before, after in zip(baseline["active"], changed["active"], strict=True):
        assert before["selected"] == after["selected"]
        assert not set(before["selected"]) & set(baseline["holdout"])
        assert before["predicted_dbfs"] == after["predicted_dbfs"]
    assert all(
        c[0]["selected"] == baseline["active"][0]["selected"]
        for c in baseline["random"].values()
    )


def test_rx_stream_api(tmp_path):
    # A hardware-free RX-only API double exercises all calls, including short reads.
    cmd = NS()
    stream = NS(issue_stream_cmd=lambda c: None)

    def recv(buf, md, timeout):
        buf[0, :8] = 0.25 + 0.25j
        return 8

    stream.recv = recv
    noop = lambda *args: None
    radio = NS(
        set_rx_rate=noop,
        set_rx_freq=noop,
        set_rx_antenna=noop,
        set_rx_gain=noop,
        set_rx_bandwidth=noop,
        get_rx_rate=lambda c: RATE,
        get_rx_freq=lambda c: 2412e6,
        get_rx_antenna=lambda c: "RX2",
        get_rx_gain=lambda c: 20,
        get_rx_bandwidth=lambda c: RATE,
        get_rx_stream=lambda a: stream,
    )
    u = NS(
        usrp=NS(StreamArgs=lambda *args: NS()),
        types=NS(
            StreamCMD=lambda mode: cmd,
            StreamMode=NS(num_done=1),
            RXMetadata=lambda: NS(error_code=0),
            RXMetadataErrorCode=NS(none=0),
        ),
    )
    path = tmp_path / "received"
    capture.acquire_python(u, radio, path, 2412e6, 20.0, 32, "sc16")
    np.testing.assert_allclose(read_iq(path, "sc16"), np.full(32, 0.25 + 0.25j))
    assert cmd.num_samps == 32


def test_cli_rx_arguments_and_loss(monkeypatch, tmp_path):
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return NS(returncode=0, stdout="Actual RX Rate: 20.000000 Msps", stderr="")

    monkeypatch.setattr(capture.subprocess, "run", run)
    capture.acquire_cli("rx_samples_to_file", tmp_path / "file", 2412e6, 20, 32, "sc16")
    argv = calls[0]
    assert (
        argv[argv.index("--ant") + 1] == "RX2"
        and argv[argv.index("--type") + 1] == "short"
    )
    monkeypatch.setattr(
        capture.subprocess,
        "run",
        lambda *a, **kw: NS(returncode=0, stdout="", stderr="Overflow"),
    )
    with pytest.raises(RuntimeError):
        capture.acquire_cli(
            "rx_samples_to_file", tmp_path / "file", 2412e6, 20, 32, "sc16"
        )


def test_no_transmit_api():
    for src in (
        ROOT / "scripts/capture_u200_wifi.py",
        ROOT / "scripts/analyze_u200_wifi.py",
        ROOT / "src/prowl_tomo/sdr_ofdm.py",
    ):
        tree = ast.parse(src.read_text(encoding="utf-8-sig"))
        attrs = {n.attr.lower() for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not any(
            "tx_" in s or "_tx" in s or s in ("send", "sendall") for s in attrs
        )
        assert "tx_samples_from_file" not in src.read_text(encoding="utf-8").lower()


def test_resume_after_interruption(monkeypatch, tmp_path):
    monkeypatch.setattr(capture, "RAW", tmp_path)
    folder = tmp_path / "sdr_u200_desk" / "station"
    args = NS(
        dry_run=False,
        channels="1,6",
        duration=0.001,
        gain=20.0,
        format="sc16",
        session=folder,
        backend="auto",
    )
    calls = []

    def receiver(path, freq, gain, count, fmt):
        calls.append(freq)
        if len(calls) == 2:
            raise RuntimeError("simulated disconnect")
        capture.write_iq(path, np.full(count, 0.25j, dtype=np.complex64), fmt)
        return {"rate": RATE}

    monkeypatch.setattr(capture, "backend", lambda _: ("rx-test-double", receiver))
    monkeypatch.setattr("builtins.input", lambda prompt: "0 0 los")
    with pytest.raises(RuntimeError, match="simulated disconnect"):
        capture.run(args)
    before = capture.json.loads((folder / "session_meta.json").read_text())[
        "recordings"
    ]
    assert len(before) == 1 and not list(folder.glob("*.part"))
    answers = iter(["0 0 los", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    capture.run(args)
    rows = capture.json.loads((folder / "session_meta.json").read_text())["recordings"]
    assert rows[0] == before[0] and [r["channel"] for r in rows] == [1, 6]
    (folder / rows[0]["file"]).write_bytes(b"damaged test fixture")
    with pytest.raises(ValueError, match="integrity"):
        capture.run(args)
    assert len(calls) == 3


def test_dry_run_protects_raw(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "PROBE", tmp_path / "probe")
    args = NS(
        dry_run=True,
        channels="1",
        duration=0.25,
        gain=20.0,
        format="sc16",
        session=tmp_path / "raw",
    )
    with pytest.raises(ValueError, match="Session must"):
        capture.run(args)
    assert not args.session.exists()
