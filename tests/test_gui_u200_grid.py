"""WO-04b1 synthetic/offline checks. No receiver or display is required."""

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gui_u200_grid_capture as gui
from prowl_tomo.lab_geometry import LabGeometry


def test_lab():
    lab = LabGeometry()
    assert (lab.cols, lab.rows, lab.size, lab.margin) == (25, 12, 0.55, 0.5)
    assert lab.aps == {"AP-1": (13, 7), "AP-2": (6, 5)}
    assert lab.host == (11, 3) and lab.initial == (6, 6)
    assert [(o.x, o.y, o.height) for o in lab.obstacles] == [
        ((18, 25), (1, 1), 2), ((18, 19), (3, 10), 2), ((18, 22), (12, 12), 2),
        ((3, 7), (4, 5), 1.6), ((3, 7), (8, 9), 1.6),
        ((9, 17), (4, 5), 0.7), ((9, 17), (8, 9), 0.7),
    ]
    points = lab.recommended()
    assert len(points) == len(set(points)) == 76
    assert not any(map(lab.obstacle, points))
    assert Counter(map(lab.label, points)) == {"los": 40, "gap": 4, "shadow": 32}
    assert (18, 2) in points and (19, 11) in points and (22, 4) in points
    for x in range(1, 26):
        for y in range(1, 13):
            meters = lab.center((x, y))
            assert lab.tile_at(*meters) == (x, y)
            expected = ((2 * x - 1) * 55 / 200, (2 * y - 1) * 55 / 200)
            assert max(abs(a - b) for a, b in zip(meters, expected)) < 1e-9
    for tile in [(0, 1), (26, 12), (1, 13), (1.4, 1)]:
        with pytest.raises(ValueError):
            lab.center(tile)
    for xy in [(-0.01, 0), (13.75, 0), (0, 6.6)]:
        with pytest.raises(ValueError):
            lab.tile_at(*xy)


def test_settings_and_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "CHECK", tmp_path / "probe")
    for params in [("0", 10, 1), ("14", 10, 1), ("1", "nan", 1), ("1", 5, 0)]:
        with pytest.raises(ValueError):
            gui.settings(True, *params)
    assert gui.settings(False, "1,6,1", 20, 0.5)["samples"] == 10_000_000
    for folder, dry in [(gui.RAW / "fake", True), (gui.CHECK / "fake", False)]:
        with pytest.raises(ValueError):
            gui.session_path(folder, dry)


def test_resume_and_repeat(monkeypatch, tmp_path):
    monkeypatch.setattr(gui, "CHECK", tmp_path)
    monkeypatch.setattr(gui.rx, "backend", lambda *_: pytest.fail("radio accessed"))
    folder = tmp_path / "session"
    lab = LabGeometry()
    cfg = gui.settings(True, "1,6,11", 20, 0.5)
    args = (folder, lab, cfg, (18, 3), "manual")
    with pytest.raises(ValueError, match="障碍"):
        gui.capture_tile(*args)
    assert not folder.exists()

    def disconnect(item):
        if isinstance(item, dict):
            raise RuntimeError("interrupted after save")

    with pytest.raises(RuntimeError, match="interrupted"):
        gui.capture_tile(*args, allow=True, notify=disconnect)
    first = gui.load_session(folder, lab, True)["recordings"]
    assert len(first) == 1
    resumed = gui.capture_tile(*args, allow=True)
    assert resumed["recordings"][0] == first[0]
    assert {r["channel"] for r in resumed["recordings"]} == {1, 6, 11}
    assert gui.capture_tile(*args, allow=True) == resumed
    replaced = gui.capture_tile(*args, allow=True, repeat=True)
    assert replaced["history"] == resumed["recordings"]
    assert len(replaced["recordings"]) == 3
    assert len(list(folder.glob("*.sc16"))) == 6
    for r in replaced["history"]:
        assert gui.rx.sha256(folder / r["file"]) == r["sha256"]
    p = folder / replaced["recordings"][0]["file"]
    p.write_bytes(bytes(p.stat().st_size))
    with pytest.raises(ValueError, match="校验"):
        gui.capture_tile(*args, allow=True)


def test_gain_retry_preserves_map_until_first_save(monkeypatch, tmp_path):
    """Use the real button and event handlers without a display or receiver."""
    monkeypatch.setattr(gui, "CHECK", tmp_path)
    old = tmp_path / "original"
    app = gui.GridApp.__new__(gui.GridApp)
    app.dry, app.busy, app.timer = True, False, None
    app.folder, app.lab, app.tile = old, LabGeometry(), (6, 6)
    app.config = gui.settings(True, "1,6", 20, 0.5)
    meta = gui.capture_tile(old, app.lab, app.config, app.tile, "los")
    app.rows = {(app.tile, r["channel"]): r for r in meta["recordings"]}
    app.events = gui.queue.Queue()
    for key in ("root", "write", "redraw", "button", "status", "path", "countdown"):
        setattr(app, key, MagicMock())
    app.fields = [MagicMock() for _ in range(7)]
    for key, value in dict(gain="10", channels="1,6", duration="0.5", tag="los",
                           allow=False, repeat=False, delay=0).items():
        field = MagicMock()
        field.get.return_value = value
        setattr(app, key, field)
    app.refresh()
    app.fields[2].state.assert_called_with(["!disabled"])
    app.start()
    job = app.countdown.call_args.args[1]
    assert job["folder"] != old and app.folder == old
    app.events.put(None)  # no saved channel, e.g. device error
    app.poll()
    assert app.folder == old and app.config["gain_db"] == 20 and len(app.rows) == 2
    app.start()
    job = app.countdown.call_args.args[1]
    app.worker(job)
    app.poll()
    assert app.folder == job["folder"] and app.config["gain_db"] == 10
    assert len(app.rows) == 2 and gui.load_session(old, app.lab, True) == meta
    app.repeat.get.return_value = True
    app.start()
    job = app.countdown.call_args.args[1]
    assert job["folder"] == app.folder and job["repeat"]


def test_fake_receiver(monkeypatch, tmp_path):
    """Exercise the receiver adapter without loading a driver."""
    monkeypatch.setattr(gui, "RAW", tmp_path)
    calls = []

    def receive(path, freq, gain, count, fmt):
        calls.append((freq, gain, count, fmt))
        gui.rx.write_iq(path, gui.rx.synthetic(samples=count)[0], fmt)
        return {"rate": gui.RATE}

    monkeypatch.setattr(gui.rx, "backend", lambda mode: ("test-double", receive))
    # Keep the hardware-mode fixture out of on-disk session manifests.
    monkeypatch.setattr(gui.rx, "save_meta", lambda *args: None)
    cfg = gui.settings(False, "6", 18, 0.001)
    assert cfg["antenna"] == "RX2"
    meta = gui.capture_tile(tmp_path / "mock", LabGeometry(), cfg, (19, 2), "gap")
    assert calls == [(2437000000, 18, 20000, "sc16")]
    assert meta["recordings"][0]["frames"] == 3


def test_dry_run_and_analysis():
    gui.CHECK.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=gui.CHECK) as temp:
        base = Path(temp)
        folder = base / "session"
        png = base / "preview.png"
        subprocess.run([sys.executable, gui.__file__, "--session", folder, "--dry-run",
                        "--demo", "--snapshot", png], check=True, timeout=90)
        assert png.read_bytes().startswith(b"\x89PNG")
        lab = LabGeometry()
        meta = gui.load_session(folder, lab, True)
        assert meta["coord_system"] == "ceiling_tile_1based"
        assert meta["geometry_config"] == "configs/lab_geometry_wo04b.yaml"
        rows = meta["recordings"]
        assert len(rows) == 15
        assert {r["label"] for r in rows} == {"los", "gap", "shadow"}
        assert Counter(map(gui.quality, rows)) == {"good": 9, "empty": 3, "clip": 3}
        out = base / "analysis"
        subprocess.run([sys.executable, ROOT / "scripts/analyze_u200_wifi.py",
                        "--session", folder, "--output", out], check=True, timeout=90)
        results = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
        assert results["source"] == "synthetic" and len(results["points"]) == 15
        for r, point in zip(rows, results["points"]):
            assert tuple(r["xy_m"]) == lab.center(r["tile_xy"])
            for k in ("frames", "rx_power_dbfs", "cfr_freq_std_db",
                      "peak_component_fs", "clip_fraction"):
                assert r[k] == point[k]
        with np.load(out / "cfr.npz") as data:
            assert data["cfr"].shape == (36, 52)


def test_passive_dependencies():
    for path in (Path(gui.__file__), ROOT / "src/prowl_tomo/lab_geometry.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert "tx" not in node.attr.lower() and node.attr not in {"send", "sendall"}
            if isinstance(node, ast.Import):
                assert all(alias.name != "yaml" for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                assert node.module != "yaml"


def test_calibration_sweep_and_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "CHECK", tmp_path)
    monkeypatch.setattr(gui.time, "sleep", lambda _: None)
    calls = []

    def receive(path, freq, gain, count, fmt):
        ch = (freq // 1_000_000 - 2407) // 5
        calls.append((ch, gain))
        if len(calls) == 1:
            raise gui.InterruptedRX("discard incomplete block")
        return {"gain_db": gain}

    def stats(path, count):
        ch, gain = calls[-1]
        n = 3 if ch in (1, 11) else 0
        peak = (0.48 if ch == 1 else 0.048) * 10 ** ((gain - 10) / 20)
        return dict(peak_component_fs=peak, clip_fraction=0, frames=n, centered_frames=n)

    monkeypatch.setattr(gui, "receiver_backend", lambda _: ("test-double", receive))
    monkeypatch.setattr(gui, "scan_stats", stats)
    monkeypatch.setattr(gui.rx, "save_meta", lambda *args: None)
    report = gui.calibrate()
    assert len(report["rejected"]) == 1
    assert {ch for ch, _ in calls} == set(range(1, 14))
    assert report["gains_db"] == {"1": 10, "11": 30}
    assert gui.calibrated_settings(report, 0.5)["channels"] == [1, 11]
    report["gains_db"]["1"] = 25
    with pytest.raises(ValueError):
        gui.calibrated_settings(report, 0.5)


def test_centered_preamble_filter(tmp_path):
    path = tmp_path / "synthetic.sc16"
    for cfo, expected in [(55_000, 3), (300_000, 0)]:
        gui.rx.write_iq(path, gui.rx.synthetic(cfo=cfo)[0], "sc16")
        stats = gui.scan_stats(path, 8192)
        assert stats["centered_frames"] == expected
    assert gui.next_gain(dict(gain_db=15, clip_fraction=0.01, peak_component_fs=1)) == 5


def test_locked_gain_resume_analysis(tmp_path, monkeypatch):
    import analyze_u200_wifi as analysis
    monkeypatch.setattr(gui, "RAW", tmp_path)
    monkeypatch.setattr(gui.time, "sleep", lambda _: None)
    calls = []

    def receive(path, freq, gain, count, fmt):
        calls.append(gain)
        if len(calls) == 1:
            raise gui.InterruptedRX("simulated lost block")
        gui.rx.write_iq(path, gui.rx.synthetic(samples=count)[0], fmt)
        return {"gain_db": gain}

    monkeypatch.setattr(gui, "receiver_backend", lambda _: ("test-double", receive))
    cfg = gui.settings(False, "1,5", None, 0.001, gains_db={"1": 11, "5": 35},
                       calibration_id="synthetic_test")
    with TemporaryDirectory(dir=tmp_path) as temp:
        folder = Path(temp) / "test_double"
        lab = LabGeometry()
        for tile in [(6, 6), (7, 6), (6, 6)]:
            gui.capture_tile(folder, lab, cfg, tile, "los")
        assert calls == [11, 11, 35, 11, 35]
        meta = gui.load_session(folder, lab, False)
        assert len(meta["recordings"][0]["rejected_attempts"]) == 1
        assert meta["config"] == cfg
        out = Path(temp) / "analysis"
        analysis.analyze(argparse.Namespace(iq=None, session=folder, output=out))
        result = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
        assert result["map_power_key"] == "power_relative_db"
        for p in result["points"] + result["frames"]:
            assert p["power_relative_db"] == pytest.approx(p["rx_power_dbfs"] - p["gain_db"])
        with np.load(out / "cfr.npz") as data:
            assert data["cfr"].shape == (12, 52)
            assert data["gain_db"].tolist() == ([11] * 3 + [35] * 3) * 2
        row = meta["recordings"][0]
        row["readback"]["gain_db"] = 23
        with pytest.raises(ValueError):
            analysis.recording_gain(cfg, row)
        with pytest.raises(ValueError):
            gui.capture_tile(folder, lab, dict(cfg, gains_db={"1": 10, "5": 35}), (6, 6), "los")


def test_windows_usb_receive_args(monkeypatch):
    dll = MagicMock()
    monkeypatch.setattr(gui.C, "CDLL", lambda _: dll)
    dll.uhd_usrp_make.return_value = 0
    dll.uhd_usrp_free.return_value = 0
    dll.uhd_usrp_set_rx_rate.return_value = 0
    dll.uhd_usrp_set_rx_bandwidth.return_value = 0
    dll.uhd_usrp_set_rx_antenna.return_value = 0
    with gui.ExitStack() as stack:
        receiver = gui.WindowsReceiver(stack, "mock")
        assert dll.uhd_usrp_make.call_args.args[1] == (
            b"type=b200,num_recv_frames=32,recv_frame_size=16360"
        )
        dll.uhd_usrp_set_rx_rate.assert_called_once_with(receiver.radio, 20_000_000, 0)


@pytest.mark.parametrize("fault", [None, "gap", "overflow", "sequence", "missing_time"])
def test_windows_rx0_stream(tmp_path, monkeypatch, fault):
    """Drive the C receive loop with fake device timestamps and no UHD library."""
    receiver = gui.WindowsReceiver.__new__(gui.WindowsReceiver)
    receiver.radio = 123
    monkeypatch.setattr(gui.time, "sleep", lambda _: None)
    count = 65536 + 37
    received = 0
    settings = {}

    def call(name, *args):
        nonlocal received
        if name.startswith("usrp_set_rx_"):
            assert args[2] == 0
            settings[name] = args[1]
        elif name == "usrp_get_rx_stream":
            stream = args[1]._obj
            assert stream.count == 1 and stream.channels[0] == 0
        elif name.startswith("usrp_get_rx_"):
            assert args[1] == 0
            if name.endswith("antenna"):
                args[2].value = b"RX2"
            else:
                args[-1]._obj.value = dict(freq=2412e6, gain=20, rate=20e6,
                                           bandwidth=20e6)[name.split("_")[-1]]
        elif name == "rx_streamer_issue_stream_cmd":
            cmd = args[1]._obj
            assert cmd.mode == 100 and cmd.count == count
        elif name == "rx_streamer_recv":
            args[-1]._obj.value = args[2]
            gui.C.memset(args[1][0], 1 if not received else 2, args[2] * 4)
        elif name == "rx_metadata_time_spec":
            args[2]._obj.value = (received + int(received > 0 and fault == "gap")) / 20e6
            received += 65536
        elif name == "rx_metadata_error_code":
            args[1]._obj.value = 8 if fault == "overflow" else 0
        elif name == "rx_metadata_has_time_spec":
            args[1]._obj.value = fault != "missing_time"
        elif name == "rx_metadata_out_of_sequence":
            args[1]._obj.value = fault == "sequence"
        else:
            assert name.endswith(("_make", "_free"))

    receiver.call = call
    path = tmp_path / "mock.sc16"
    args = (path, 2412e6, 20, count, "sc16")
    if fault:
        with pytest.raises(RuntimeError, match="RX2"):
            receiver.receive(*args)
        assert not path.exists()
    else:
        result = receiver.receive(*args)
        assert settings["usrp_set_rx_gain"] == 20
        assert result["received_samples"] == count and result["rx_blocks"] == 2
        assert result["requested_usb_rx_frames"] == 32
        assert result["requested_usb_rx_frame_bytes"] == 16360
        assert path.read_bytes() == bytes([1]) * (65536 * 4) + bytes([2]) * (37 * 4)


def test_overflow_never_joins_partial_bursts(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "RAW", tmp_path)
    monkeypatch.setattr(gui.time, "sleep", lambda _: None)
    attempts = []

    def interrupted(path, freq, gain, count, fmt):
        attempts.append((freq, gain, count))
        path.write_bytes(b"partial")
        raise gui.InterruptedRX("UHD=8")

    monkeypatch.setattr(gui, "receiver_backend", lambda _: ("test-double", interrupted))
    cfg = gui.settings(False, "1", None, 0.5, gains_db={"1": 11}, calibration_id="test")
    folder = tmp_path / "interrupted"
    with pytest.raises(gui.InterruptedRX, match="Ch 1.*UHD=8"):
        gui.capture_tile(folder, LabGeometry(), cfg, (20, 8), "shadow")
    assert attempts == [(2412000000, 11, 10000000)] * 3
    assert not list(folder.glob("*.part")) and not list(folder.glob("*.sc16"))
    assert not (folder / "session_meta.json").exists()


def test_c_receiver_reopens_without_replacing_completed_channels(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "RAW", tmp_path)
    monkeypatch.setattr(gui.time, "sleep", lambda _: None)
    opened, closed, calls = [], [], []

    def backend(stack):
        index = len(opened)
        assert opened == closed
        opened.append(index)
        stack.callback(closed.append, index)

        def acquire(path, freq, gain, count, fmt):
            calls.append((freq, gain, count))
            if index == 0 and freq == 2432000000:
                raise gui.InterruptedRX("UHD=8")
            gui.rx.write_iq(path, gui.rx.synthetic(samples=count)[0], fmt)
            return {"gain_db": gain}

        return "uhd-c-rx0", acquire

    monkeypatch.setattr(gui, "receiver_backend", backend)
    cfg = gui.settings(False, "1,5", None, 0.001, gains_db={"1": 11, "5": 35},
                       calibration_id="mock")
    with TemporaryDirectory(dir=tmp_path) as tmp:
        meta = gui.capture_tile(Path(tmp), LabGeometry(), cfg, (21, 8), "shadow")
        assert opened == closed == [0, 1]
        assert calls == [(2412000000, 11, 20000)] + [(2432000000, 35, 20000)] * 3
        assert [r["channel"] for r in meta["recordings"]] == [1, 5]
        assert [a["reopen"] for a in meta["recordings"][1]["rejected_attempts"]] == [False, True]


def test_isolated_capture_events():
    gui.CHECK.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=gui.CHECK) as folder:
        job = dict(folder=Path(folder), lab=LabGeometry(), cfg=gui.settings(True, "1,5", 10, 0.5),
                   tile=(21, 8), label="shadow")
        events = []
        gui.isolated_capture(job, events.append)
        rows = gui.load_session(Path(folder), job["lab"], True)["recordings"]
        assert len(rows) == 2
        assert [m for m in events if isinstance(m, dict)] == events[-1] == rows
