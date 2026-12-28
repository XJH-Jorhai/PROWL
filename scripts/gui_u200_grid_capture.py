"""Select a WO-04b ceiling tile and record U200 RX2, or rehearse offline."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import ctypes as C
import json
import math
import multiprocessing
import os
from pathlib import Path
import queue
import shutil
import sys
import threading
import time
import uuid

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import capture_u200_wifi as rx
from prowl_tomo.lab_geometry import CONFIG, LabGeometry
from prowl_tomo.sdr_ofdm import BINS, RATE, frames

CHECK = ROOT / "outputs/probes/wo04b1_gui_check"
RAW = rx.RAW / "sdr_u200_desk"
FONT = "Microsoft YaHei" if os.name == "nt" else "DejaVu Sans"
INK, BLUE = "#142e45", "#175abd"
COLORS = {"good": "#14aa78", "empty": "#ffc344", "clip": "#e94755"}
MATERIAL = {2.0: "#37465c", 1.6: "#92aec9", 0.7: "#c7d9ea"}

# UHD 4.6 B200 defaults to 16 queued USB transfers. At 80 MB/s, a short
# scheduling pause can exhaust that queue. This setting is per USRP handle.
RX_USB_FRAMES = 32
# UHD 4.6 b200_impl.hpp: largest permitted USB RX frame (default 8176).
# Reduce completion traffic without changing the over-the-wire IQ format.
RX_USB_FRAME_BYTES = 16360


# Windows UHD 4.6 rx_samples_to_file can pass SIZE_MAX as the gain channel.
# Use the same explicit channel-0 C interface as the WO-04a timestamp probe.
class _StreamArgs(C.Structure):
    _fields_ = [("cpu", C.c_char_p), ("wire", C.c_char_p), ("args", C.c_char_p),
                ("channels", C.POINTER(C.c_size_t)), ("count", C.c_int)]


class _Command(C.Structure):
    _fields_ = [("mode", C.c_int), ("count", C.c_size_t), ("now", C.c_bool),
                ("seconds", C.c_int64), ("fraction", C.c_double)]


class _Tune(C.Structure):
    _fields_ = [("target", C.c_double), ("rf_policy", C.c_int), ("rf", C.c_double),
                ("dsp_policy", C.c_int), ("dsp", C.c_double), ("args", C.c_char_p)]


class WindowsReceiver:
    """One radio per tile. Configure without streaming until receive() is called."""

    def __init__(self, stack, dll_path):
        dll = C.CDLL(str(dll_path))
        handle, size, real, string = C.c_void_p, C.c_size_t, C.c_double, C.c_char_p
        ptr = C.POINTER
        signatures = {
            "get_last_error": [string, size],
            "usrp_make": [ptr(handle), string],
            "usrp_free": [ptr(handle)],
            "usrp_set_rx_antenna": [handle, string, size],
            "usrp_get_rx_antenna": [handle, size, string, size],
            "usrp_set_rx_rate": [handle, real, size],
            "usrp_get_rx_rate": [handle, size, ptr(real)],
            "usrp_set_rx_bandwidth": [handle, real, size],
            "usrp_get_rx_bandwidth": [handle, size, ptr(real)],
            "usrp_set_rx_gain": [handle, real, size, string],
            "usrp_get_rx_gain": [handle, size, string, ptr(real)],
            "usrp_set_rx_freq": [handle, ptr(_Tune), size, ptr(real)],
            "usrp_get_rx_freq": [handle, size, ptr(real)],
            "usrp_get_rx_stream": [handle, ptr(_StreamArgs), handle],
            "rx_streamer_make": [ptr(handle)],
            "rx_streamer_free": [ptr(handle)],
            "rx_streamer_issue_stream_cmd": [handle, ptr(_Command)],
            "rx_streamer_recv": [handle, ptr(handle), size, ptr(handle), real, C.c_bool, ptr(size)],
            "rx_metadata_make": [ptr(handle)],
            "rx_metadata_free": [ptr(handle)],
            "rx_metadata_error_code": [handle, ptr(C.c_int)],
            "rx_metadata_out_of_sequence": [handle, ptr(C.c_bool)],
            "rx_metadata_has_time_spec": [handle, ptr(C.c_bool)],
            "rx_metadata_time_spec": [handle, ptr(C.c_int64), ptr(real)],
        }
        self.api = {}
        for name, args in signatures.items():
            fn = getattr(dll, "uhd_" + name)
            fn.argtypes, fn.restype = args, C.c_int
            self.api[name] = fn
        device_args = (f"type=b200,num_recv_frames={RX_USB_FRAMES},"
                       f"recv_frame_size={RX_USB_FRAME_BYTES}").encode("ascii")
        self.radio = self.handle(stack, "usrp", device_args)
        self.call("usrp_set_rx_antenna", self.radio, rx.PORT.encode(), 0)
        self.call("usrp_set_rx_rate", self.radio, RATE, 0)
        self.call("usrp_set_rx_bandwidth", self.radio, RATE, 0)

    def call(self, name, *args):
        code = self.api[name](*args)
        if code:
            msg = C.create_string_buffer(1024)
            self.api["get_last_error"](msg, len(msg))
            raise RuntimeError(f"{name} ({code}) {msg.value.decode(errors='replace')}")

    def handle(self, stack, name, *args):
        obj = C.c_void_p()
        self.call(name + "_make", C.byref(obj), *args)
        stack.callback(self.call, name + "_free", C.byref(obj))
        return obj

    def configure(self, freq, gain):
        # UHD_TUNE_REQUEST_POLICY_AUTO = 65. uhd_tune_result_t contains five doubles.
        request = _Tune(freq, 65, 0, 65, 0, b"")
        self.call("usrp_set_rx_freq", self.radio, C.byref(request), 0, (C.c_double * 5)())
        self.call("usrp_set_rx_gain", self.radio, gain, 0, b"")
        ant = C.create_string_buffer(32)
        self.call("usrp_get_rx_antenna", self.radio, 0, ant, len(ant))
        actual = dict(antenna=ant.value.decode(), channel_index=0)
        for prop, key in [("rate", "rate"), ("freq", "center_hz"),
                          ("gain", "gain_db"), ("bandwidth", "bandwidth_hz")]:
            value = C.c_double()
            extra = [b""] if prop == "gain" else []
            self.call("usrp_get_rx_" + prop, self.radio, 0, *extra, C.byref(value))
            actual[key] = value.value
        if (actual["antenna"] != rx.PORT or actual["rate"] != RATE
                or abs(actual["center_hz"] - freq) > 1000 or abs(actual["gain_db"] - gain) > 1):
            raise RuntimeError(f"RX2 参数读回异常 {actual}")
        return actual

    def receive(self, path, freq, gain, count, fmt):
        if fmt != "sc16" or count <= 0:
            raise ValueError("RX2 需要正数个 sc16 样本")
        actual = self.configure(freq, gain)
        data = np.empty((count, 2), dtype="<i2")
        data.fill(0)
        # Keep the receive loop free of repeated ctypes allocations.
        buf = (C.c_void_p * 1)()
        address, stride = data.ctypes.data, data.strides[0]
        got, err, seq, timed = C.c_size_t(), C.c_int(), C.c_bool(), C.c_bool()
        sec, frac = C.c_int64(), C.c_double()
        n = blocks = 0
        with ExitStack() as stack:
            stream = self.handle(stack, "rx_streamer")
            md = self.handle(stack, "rx_metadata")
            args = _StreamArgs(b"sc16", b"sc16", b"", C.pointer(C.c_size_t(0)), 1)
            self.call("usrp_get_rx_stream", self.radio, C.byref(args), stream)
            time.sleep(0.2)
            # UHD_STREAM_MODE_NUM_SAMPS_AND_DONE = 100
            self.call("rx_streamer_issue_stream_cmd", stream,
                      C.byref(_Command(100, count, True, 0, 0)))
            while n < count:
                size = min(65536, count - n)
                buf[0] = address + n * stride
                got.value = 0
                self.call("rx_streamer_recv", stream, buf, size, C.byref(md),
                          2.0, False, C.byref(got))
                self.call("rx_metadata_error_code", md, C.byref(err))
                self.call("rx_metadata_out_of_sequence", md, C.byref(seq))
                self.call("rx_metadata_has_time_spec", md, C.byref(timed))
                if err.value or seq.value or not timed.value or not 0 < got.value <= size:
                    raise InterruptedRX(f"RX2 采样中断 @{n}，UHD={err.value}，乱序={seq.value}")
                self.call("rx_metadata_time_spec", md, C.byref(sec), C.byref(frac))
                tick = sec.value * RATE + round(frac.value * RATE)
                if not n:
                    first = tick
                if tick != first + n:
                    raise InterruptedRX(f"RX2 时间戳不连续 @{n}，偏差 {tick - first - n} 样本")
                n += got.value
                blocks += 1
        data.tofile(path)
        actual.update(rx_blocks=blocks, requested_usb_rx_frames=RX_USB_FRAMES,
                      requested_usb_rx_frame_bytes=RX_USB_FRAME_BYTES,
                      received_samples=n, timestamp_gap_samples=0,
                      overflow_count=0, out_of_sequence_count=0)
        return actual


def receiver_backend(stack):
    # A spawned receiver inherits PATH, but not the parent's DLL directories.
    if os.name == "nt" and (rx.UHD_ROOT / "bin").is_dir():
        stack.enter_context(os.add_dll_directory(str(rx.UHD_ROOT / "bin")))
    name, acquire = rx.backend("auto")
    dll = rx.UHD_ROOT / "bin" / "uhd.dll"
    if name == "uhd-cli" and os.name == "nt" and dll.is_file():
        # The MicroPhase package installs libusb beside its firmware directory.
        images = os.environ.get("UHD_IMAGES_DIR")
        if images:
            deps = Path(images).parent / "bin"
            if deps.is_dir():
                stack.enter_context(os.add_dll_directory(str(deps)))
        return "uhd-c-rx0", WindowsReceiver(stack, dll).receive
    return name, acquire


class InterruptedRX(RuntimeError):
    """A finite receive interval was incomplete or discontinuous."""


def scan_stats(path, count):
    """Count centered L-LTF pairs with energy in the occupied OFDM bins."""
    iq = rx.read_iq(path, "sc16")
    if len(iq) != count:
        raise ValueError("标定采样长度不完整")
    peak, clip = rx.level(iq)
    if not peak:
        raise ValueError("标定 IQ 全零")
    offsets, contrast = [], []
    total = 0
    for frame in frames(iq):
        total += 1
        if abs(frame.cfo_hz) > 250_000:
            continue
        start = frame.ltf_sample
        pair = iq[start:start + 128] * np.exp(-2j * np.pi * frame.cfo_hz * np.arange(128) / RATE)
        spectrum = abs(np.fft.fft(pair.reshape(2, 64), axis=1)) ** 2
        active = spectrum[:, BINS].mean()
        guard = spectrum[:, 27:38].mean()
        ratio = float(10 * np.log10((active + 1e-16) / (guard + 1e-16)))
        if ratio >= 3:
            offsets.append(frame.cfo_hz)
            contrast.append(ratio)
    return dict(peak_component_fs=peak, clip_fraction=clip, frames=total,
                centered_frames=len(offsets),
                median_cfo_hz=float(np.median(offsets)) if offsets else None,
                occupied_guard_db=float(np.median(contrast)) if contrast else None)


def next_gain(trial):
    """Aim for ~6 dB headroom. Clipped peaks only give a lower bound."""
    gain = trial["gain_db"]
    peak = trial["peak_component_fs"]
    step = -10 if trial["clip_fraction"] else math.floor(20 * math.log10(0.5 / peak))
    return max(0, min(45, gain + min(30, step)))


def calibrate(notify=print):
    """Receive only. Keep scan statistics separate from spatial recordings."""
    folder = CHECK / "calibrations" / (time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6])
    folder.mkdir(parents=True)
    path = folder / "calibration.json"
    trials = []
    report = dict(id=folder.name, source="u200_rx", antenna=rx.PORT,
                  sample_rate_hz=RATE, bandwidth_hz=RATE, started_utc=rx.now(),
                  trials=trials, rejected=[], status="scanning", gains_db={})
    notify(f"标定 · {folder.name}")
    with ExitStack() as stack:
        backend, acquire = receiver_backend(stack)
        report["backend"] = backend

        def take(ch, gain, phase):
            for attempt in range(3):
                try:
                    return sample(ch, gain, phase, RATE // (2 if attempt == 0 else 4))
                except InterruptedRX as exc:
                    report["rejected"].append(dict(channel=ch, phase=phase, gain_db=gain,
                                                   utc=rx.now(), error=str(exc)))
                    if attempt == 2:
                        raise
                    notify(f"Ch {ch} · 丢弃中断段，重新接收 0.25 s · {exc}")
                    time.sleep(0.35)

        def sample(ch, gain, phase, count):
            freq = (2407 + ch * 5) * 1_000_000
            tmp = folder / "scan.part"
            started = rx.now()
            try:
                readback = acquire(tmp, freq, gain, count, "sc16")
                row = dict(channel=ch, center_hz=freq, gain_db=gain, phase=phase,
                           started_utc=started, samples=count, readback=readback,
                           **scan_stats(tmp, count))
            finally:
                tmp.unlink(missing_ok=True)
            trials.append(row)
            rx.save_meta(path, report)
            notify(f"{phase} Ch {ch:02d} · {gain} dB · {row['centered_frames']}/{row['frames']} 帧"
                   f" · 峰值 {row['peak_component_fs']:.3f} FS · 近轨 {row['clip_fraction']:.4%}")
            return row

        try:
            for ch in range(1, 14):
                first = take(ch, 10, "scan")
                check = take(ch, next_gain(first), "adjust")
                if not (first["centered_frames"] or check["centered_frames"]):
                    continue
                gain = min(next_gain(first), next_gain(check))
                for _ in range(3):
                    final = take(ch, gain, "verify")
                    if final["clip_fraction"] or final["peak_component_fs"] > 0.8:
                        if gain == 0:
                            break
                        gain = next_gain(final)
                        continue
                    if final["centered_frames"]:
                        report["gains_db"][str(ch)] = gain
                        break
            report["status"] = "ready" if report["gains_db"] else "no_active_channels"
        except Exception as exc:
            report.update(status="failed", error=str(exc))
            raise
        finally:
            report["finished_utc"] = rx.now()
            rx.save_meta(path, report)
    if not report["gains_db"]:
        raise ValueError("没有通过复测的活跃信道，原会话未变，请稍后重新标定")
    return report


def settings(dry, channels, gain, duration, *, gains_db=None, calibration_id=None):
    channels = list(dict.fromkeys(int(x) for x in channels.split(",")))
    duration = float(duration)
    if not all(1 <= ch <= 13 for ch in channels):
        raise ValueError("信道范围 1–13，用英文逗号分隔")
    if not 0.001 <= duration <= 5:
        raise ValueError("增益范围 0–76 dB，时长范围 0.001–5 s")
    cfg = dict(source="synthetic" if dry else "u200_rx", channels=channels,
               sample_rate_hz=RATE, bandwidth_hz=RATE, format="sc16",
               antenna=rx.PORT, samples=8192 if dry else round(duration * RATE))
    if gains_db is not None:
        if (dry or not calibration_id or set(gains_db) != set(map(str, channels))
                or any(not 0 <= float(g) <= 76 for g in gains_db.values())):
            raise ValueError("信道与标定增益不匹配")
        cfg.update(gains_db={k: float(v) for k, v in gains_db.items()},
                   calibration_id=calibration_id)
    else:
        if not 0 <= float(gain) <= 76:
            raise ValueError("增益范围 0–76 dB")
        cfg["gain_db"] = float(gain)
    return cfg


def calibrated_settings(report, duration):
    gains = report["gains_db"]
    if (report["status"] != "ready" or report["source"] != "u200_rx"
            or report["antenna"] != rx.PORT or report["sample_rate_hz"] != RATE
            or report["bandwidth_hz"] != RATE or not gains
            or not report["id"].replace("_", "").isalnum()):
        raise ValueError("标定未完成或与当前设备配置不符")
    confirmed = {str(t["channel"]): t["gain_db"] for t in report["trials"]
                 if t["phase"] == "verify" and t["centered_frames"]
                 and not t["clip_fraction"] and t["peak_component_fs"] <= 0.8}
    if gains != confirmed:
        raise ValueError("标定表与复测数据不一致")
    return settings(False, ",".join(gains), None, duration,
                    gains_db=gains, calibration_id=report["id"])


def gain_for(cfg, channel):
    if "gains_db" in cfg:
        return cfg["gains_db"][str(channel)]
    return cfg["gain_db"]


def gain_text(cfg):
    if "gains_db" in cfg:
        return " / ".join(f"{gain_for(cfg, ch):g}" for ch in cfg["channels"])
    return str(cfg["gain_db"])


def session_path(folder, dry):
    base = (CHECK if dry else RAW).resolve()
    folder = folder.resolve()
    if base not in folder.parents:
        raise ValueError(f"请在 {base} 内指定单独的会话目录")
    return folder


def load_session(folder, lab, dry):
    path = session_path(folder, dry) / "session_meta.json"
    if not path.exists():
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    if (meta.get("schema") != 1 or meta.get("geometry_config") != CONFIG
            or meta.get("coord_system") != lab.mode):
        raise ValueError("仅支持本地图生成的方格会话")
    cfg = meta["config"]
    duration = 0.5 if dry else cfg["samples"] / RATE
    if cfg != settings(dry, ",".join(map(str, cfg["channels"])), cfg.get("gain_db"), duration,
                       gains_db=cfg.get("gains_db"), calibration_id=cfg.get("calibration_id")):
        raise ValueError("会话来源或采集参数不兼容")
    seen = set()
    for row in meta["recordings"]:
        tile = tuple(row["tile_xy"])
        key = tile, row["channel"]
        iq = (folder / row["file"]).resolve()
        if (iq.parent != folder or iq.stat().st_size != cfg["samples"] * 4
                or tuple(row["xy_m"]) != lab.center(tile)
                or not {"sha256", "label", "frames", "clip_fraction", "peak_component_fs",
                        "rx_power_dbfs", "cfr_freq_std_db"} <= row.keys()
                or key in seen or key[1] not in cfg["channels"]
                or ("gains_db" in cfg and row.get("gain_db") != gain_for(cfg, key[1]))):
            raise ValueError(f"会话记录异常 {key}")
        seen.add(key)
    return meta


def measure(path, samples):
    iq = rx.read_iq(path, "sc16")
    if len(iq) != samples:
        raise ValueError(f"采样不完整 {len(iq)}/{samples}")
    peak, clip = rx.level(iq)
    if not peak:
        raise ValueError("全零 IQ，请检查 RX2 和 USB")
    values = [(f.rx_power_dbfs, f.cfr_freq_std_db) for f in frames(iq)]
    power, spread = np.median(values, axis=0).tolist() if values else (None, None)
    return dict(peak_component_fs=peak, clip_fraction=clip, frames=len(values),
                rx_power_dbfs=power, cfr_freq_std_db=spread)


def record(folder, lab, cfg, tile, label, ch, backend, example):
    name, acquire = backend
    count = cfg["samples"]
    if shutil.disk_usage(folder).free < count * 4 + 2**20:
        raise OSError("磁盘空间不足")
    freq = (2407 + 5 * ch) * 1_000_000
    dest = folder / (uuid.uuid4().hex + ".sc16")
    temp = dest.with_suffix(".part")
    started = rx.now()
    try:
        if cfg["source"] == "synthetic":
            seed = 10000 * tile[1] + 100 * tile[0] + ch
            amplitude = {"gap": 0.08, "shadow": 0.04}.get(label, 0.13)
            z, _, _ = rx.synthetic(seed, amplitude, cfo=(ch - 5) * 23000)
            if example == "empty":
                z = np.tile(z[:512], 16)
            elif example == "clip":
                z *= 20
            rx.write_iq(temp, z, cfg["format"])
            readback = None
        else:
            readback = acquire(temp, freq, gain_for(cfg, ch), count, cfg["format"])
            if "gains_db" in cfg and abs(readback["gain_db"] - gain_for(cfg, ch)) > 0.5:
                raise RuntimeError(f"Ch {ch} 增益与锁定值不符，请重新标定")
        stats = measure(temp, count)
        digest = rx.sha256(temp)
        temp.rename(dest)
        return dict(file=dest.name, sha256=digest, xy_m=list(lab.center(tile)),
                    tile_xy=list(tile), label=label, channel=ch, center_hz=freq,
                    started_utc=started, backend=name, readback=readback,
                    gain_db=gain_for(cfg, ch), **stats)
    finally:
        temp.unlink(missing_ok=True)


def capture_tile(folder, lab, cfg, tile, label, *, allow=False, repeat=False,
                 notify=print, example=None):
    """Serialize writers and commit each channel independently, even on retry."""
    lab.center(tile)
    if lab.obstacle(tile) and not allow:
        raise ValueError("障碍格已锁定")
    dry = cfg["source"] == "synthetic"
    folder = session_path(folder, dry)
    folder.mkdir(parents=True, exist_ok=True)
    with rx.session_lock(folder), ExitStack() as stack:
        meta = load_session(folder, lab, dry)
        if meta is None:
            meta = dict(schema=1, created_utc=rx.now(), config=cfg, recordings=[],
                        coord_system=lab.mode, geometry_config=CONFIG)
        if cfg != meta["config"]:
            raise ValueError("参数已改变，请恢复原参数或另建会话")
        rows = meta["recordings"]
        previous = {r["channel"]: r for r in rows if tuple(r["tile_xy"]) == tile}
        for old in previous.values():
            if rx.sha256(folder / old["file"]) != old["sha256"]:
                raise ValueError("当前格 IQ 校验失败，已停止")
        backend = None
        for ch in cfg["channels"]:
            old = previous.get(ch)
            if old and not repeat:
                notify(f"Ch {ch}  已完成，跳过")
                continue
            notify(f"{tile}  Ch {ch}  {gain_for(cfg, ch):g} dB  {'合成演练' if dry else 'RX2 接收与分析中'}")
            if backend is None:
                backend = ("synthetic", None) if dry else receiver_backend(stack)
                if not dry:
                    notify(f"接收后端 · {backend[0]}")
            rejected = []
            # A fresh streamer on the same radio is not always enough after
            # repeated overflows. Reopen the C handle once under the same lock.
            attempts = 5 if backend[0] == "uhd-c-rx0" else 3
            for attempt in range(attempts):
                try:
                    row = record(folder, lab, cfg, tile, label, ch, backend, example)
                    break
                except InterruptedRX as exc:
                    if attempt + 1 == attempts:
                        raise InterruptedRX(
                            f"{tile} Ch {ch} 连续 {attempts} 次中断，本次未保存该信道。"
                            f"已完成的记录保留，保持位置不变可续采。{exc}"
                        ) from exc
                    reopen = attempt == 1 and backend[0] == "uhd-c-rx0"
                    rejected.append(dict(utc=rx.now(), error=str(exc), reopen=reopen))
                    notify(f"Ch {ch} · 丢弃中断段 · {exc}")
                    if reopen:
                        notify("正在重新打开 RX2，保持天线位置不变")
                        stack.close()
                        time.sleep(0.8)
                        backend = receiver_backend(stack)
                        if backend[0] != "uhd-c-rx0":
                            raise RuntimeError("接收后端发生变化，停止本格采集")
                    else:
                        time.sleep(0.35)
                    notify(f"Ch {ch} · 按原时长重收（第 {attempt + 2}/{attempts} 次）")
            if rejected:
                row["rejected_attempts"] = rejected
            if old:
                meta.setdefault("history", []).append(old)
                rows.remove(old)
            rows.append(row)
            rx.save_meta(folder / "session_meta.json", meta)
            notify(row)
    return meta


def _capture_process(job, messages):
    """Run a single tile with no Tk event loop or figure redraws in this process."""
    try:
        if os.name == "nt" and job["cfg"]["source"] == "u200_rx":
            # Only the short-lived receiver and its UHD threads. Never realtime.
            kernel = C.WinDLL("kernel32")
            kernel.GetCurrentProcess.restype = C.c_void_p
            kernel.SetPriorityClass.argtypes = [C.c_void_p, C.c_ulong]
            if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x8000):
                messages.put("未能提升接收进程优先级，继续使用普通优先级")
        meta = capture_tile(**job, notify=messages.put)
        messages.put(meta["recordings"])
    except Exception as exc:
        messages.put(f"停止 · {exc}")
    finally:
        messages.put(None)


def isolated_capture(job, notify):
    """Forward small progress messages only. IQ stays in the child."""
    context = multiprocessing.get_context("spawn")
    messages = context.Queue()
    child = context.Process(target=_capture_process, args=(job, messages))
    child.start()
    try:
        while True:
            try:
                item = messages.get(timeout=0.25)
            except queue.Empty:
                if not child.is_alive():
                    raise RuntimeError(f"接收进程意外退出 ({child.exitcode})，请续采未完成信道")
                continue
            if item is None:
                break
            notify(item)
    finally:
        child.join()
        messages.close()
        child.close()


def quality(row):
    if row["clip_fraction"]:
        return "clip"
    return "good" if row["frames"] else "empty"


def describe(row):
    text = (f"Ch {row['channel']:02d}   peak {row['peak_component_fs']:.3f} FS"
            f"   clip {row['clip_fraction'] * 100:.6g}%   {row['frames']} 帧")
    if row["frames"]:
        text += (f"\n中位 {row['rx_power_dbfs']:.2f} dBFS"
                 f"   CFR σ {row['cfr_freq_std_db']:.2f} dB")
    else:
        text += "\n中位功率与 CFR σ 无有效值"
    if row["clip_fraction"]:
        text += "\n近满量程，请重新标定或调低手动增益"
    return text


def draw_map(fig, lab, records, channels, selected, dry):
    fig.clear()
    width = fig.get_figwidth()
    font = max(6, min(12, width * 0.85))
    ax = fig.add_axes((0.054, 0.15, 0.926, 0.73))
    fig.text(0.05, 0.935, "实验室吊顶方格   /   0.55 m", fontfamily=FONT,
             weight="bold", color=INK, size=1.45 * font)
    fig.text(0.98, 0.935, ("合成演练" if dry else "U200   RX2") +
             "    ·    Ch " + " / ".join(map(str, channels)), ha="right",
             fontfamily=FONT, color=BLUE, size=font)
    margin = lab.margin / lab.size
    ax.set(xlim=(0.5 - margin, lab.cols + 0.5 + margin),
           ylim=(0.5 - margin, lab.rows + 0.5 + margin), aspect="equal")
    ax.set_facecolor("#e6edf3")
    ax.add_patch(Rectangle((0.5, 0.5), lab.cols, lab.rows, fc="white", ec=INK))
    for edge in ax.spines.values():
        edge.set(color=INK, linewidth=1.6)
    ax.set_xticks(range(1, lab.cols + 1))
    ax.set_yticks(range(1, lab.rows + 1))
    ax.tick_params(length=0, labelsize=font, colors=INK)
    for area in lab.obstacles:
        x, y = area.x[0], area.y[0]
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), area.x[1] - x + 1,
                               area.y[1] - y + 1, fc=MATERIAL[area.height],
                               hatch="////" if area.height == 2 else None, ec="#728ca6"))
    grouped = defaultdict(dict)
    for row in records:
        grouped[tuple(row["tile_xy"])][row["channel"]] = quality(row)
    for (x, y), states in grouped.items():
        for i, ch in enumerate(channels):
            if ch in states:
                ax.add_patch(Rectangle((x - 0.5 + i / len(channels), y - 0.5),
                                       1 / len(channels), 1, fc=COLORS[states[ch]],
                                       ec="white", lw=0.5))
    ax.vlines(np.arange(lab.cols + 1) + 0.5, 0.5, lab.rows + 0.5, color="#b5c7d5", lw=0.55)
    ax.hlines(np.arange(lab.rows + 1) + 0.5, 0.5, lab.cols + 0.5, color="#b5c7d5", lw=0.55)
    free = [t for t in lab.recommended() if t not in grouped and t != selected]
    if free:
        ax.scatter(*zip(*free), s=(font * 0.87)**2, facecolors="none",
                   edgecolors="#4c85ac", lw=1.1)
    for name, (x, y) in {**lab.aps, "主机": lab.host}.items():
        ax.text(x, y, name, ha="center", va="center", color="white", weight="bold",
                fontfamily=FONT, size=font * 0.78,
                bbox=dict(boxstyle="round,pad=0.16", fc=INK if name == "主机" else "#7541bc",
                          ec="white", lw=0.6))
    if selected:
        x, y = selected
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, ec=BLUE, lw=2.5, zorder=5))
    keys = [
        Patch(fc=MATERIAL[2], hatch="////", ec="#839bb2", label="铁柜 2 m"),
        Patch(fc=MATERIAL[1.6], label="高桌 1.6 m"),
        Patch(fc=MATERIAL[0.7], label="办公桌 0.7 m"),
        Line2D([], [], marker="o", ls="", mfc="none", mec="#4c85ac", label="推荐"),
        Patch(fc=COLORS["good"], label="有帧"),
        Patch(fc=COLORS["empty"], label="零帧"),
        Patch(fc=COLORS["clip"], label="削波"),
        Patch(fc="none", ec=BLUE, lw=2, label="选中"),
    ]
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(0.51, 0.01),
               ncol=len(keys), handlelength=1.1, columnspacing=1.25, frameon=False,
               labelcolor=INK, prop={"family": FONT, "size": font})
    return ax


class GridApp:
    def __init__(self, root, lab, folder, cfg, delay, duration, meta):
        import tkinter as tk
        from tkinter import ttk
        from tkinter.scrolledtext import ScrolledText
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        self.root, self.lab, self.folder = root, lab, folder
        self.dry = cfg["source"] == "synthetic"
        self.tile = lab.initial
        self.events = queue.Queue()
        self.busy = False
        self.timer = None
        self.config = cfg
        self.rows = {} if not meta else {
            (tuple(r["tile_xy"]), r["channel"]): r for r in meta["recordings"]
        }
        self.path = tk.StringVar()
        self.show_session()
        root.geometry(f"{min(1440, root.winfo_screenwidth()-40)}x{min(820, root.winfo_screenheight()-90)}")
        root.minsize(990, 580)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        self.fig = Figure(facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.canvas.mpl_connect("button_press_event", self.click)
        self.canvas.mpl_connect("resize_event", lambda event: self.redraw())
        panel = ttk.Frame(root, padding=14)
        panel.grid(row=0, column=1, sticky="nsew")
        panel.columnconfigure(1, weight=1)
        panel.rowconfigure(11, weight=1)
        self.position = tk.StringVar()
        self.status = tk.StringVar()
        self.allow, self.repeat = tk.BooleanVar(), tk.BooleanVar()
        self.fields = []
        self.tag = tk.StringVar()
        self.channels = tk.StringVar(value=",".join(map(str, cfg["channels"])))
        self.gain = tk.StringVar(value=gain_text(cfg))
        self.duration = tk.StringVar(value=str(duration))
        self.delay = tk.IntVar(value=delay)
        ttk.Label(panel, textvariable=self.position, foreground=INK,
                  font=(FONT, 13, "bold")).grid(row=0, columnspan=2, sticky="w", pady=(0, 10))
        for i, (title, var) in enumerate([
            ("区域标签", self.tag), ("信道", self.channels), ("增益 / dB", self.gain),
            ("每信道 / s", self.duration), ("倒计时 / s", self.delay)
        ], 1):
            ttk.Label(panel, text=title).grid(row=i, column=0, sticky="w", padx=(0, 14))
            if var is self.delay:
                field = ttk.Combobox(panel, textvariable=var, values=(0, 3, 5), state="readonly")
            else:
                field = ttk.Entry(panel, textvariable=var)
            field.grid(row=i, column=1, sticky="ew", pady=3)
            self.fields.append(field)
        for i, (title, var) in enumerate([
            ("允许障碍格采集", self.allow), ("允许重采覆盖当前格", self.repeat)
        ], 6):
            box = ttk.Checkbutton(panel, text=title, variable=var, command=self.refresh)
            box.grid(row=i, column=0, sticky="w", pady=2)
            self.fields.append(box)
        if not self.dry:
            auto = ttk.Button(panel, text="一键自动标定 · Ch 1–13", command=self.start_calibration)
            auto.grid(row=6, column=1, rowspan=2, sticky="e")
            self.fields.append(auto)
        self.button = tk.Button(panel, command=self.start, bg=BLUE, fg="white",
                                font=(FONT, 11, "bold"), relief="flat", pady=7)
        self.button.grid(row=8, columnspan=2, sticky="ew", pady=6)
        ttk.Label(panel, textvariable=self.status, foreground="#a54a18",
                  wraplength=330).grid(row=9, columnspan=2, sticky="w")
        ttk.Label(panel, text="接收日志   /   各信道中位值", foreground=INK,
                  font=(FONT, 10, "bold")).grid(row=10, columnspan=2, sticky="w", pady=6)
        self.log = ScrolledText(panel, width=43, height=5, state="disabled", wrap="word",
                                font=(FONT, 10), bg="white", fg=INK, relief="flat", padx=8)
        self.log.grid(row=11, columnspan=2, sticky="nsew")
        for key, color in dict(good="#007453", empty="#905600", clip="#c32b3e").items():
            self.log.tag_configure(key, foreground=color)
        ttk.Label(root, textvariable=self.path, foreground=INK).grid(row=1, columnspan=2, sticky="w", padx=12, pady=6)
        self.write("合成演练 · 8192 样本/信道，时长不生效" if self.dry else "RX2 · 20 MSPS · sc16")
        self.write(f"已恢复 {len(self.rows)} 条记录。点击方格查看。")
        self.select(self.tile)
        self.gain.trace_add("write", lambda *_: self.refresh() if not self.busy else None)
        self.show_gains()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(80, self.poll)

    def show_session(self):
        mode = "合成演练" if self.dry else "U200 · RX2 被动接收"
        self.root.title(f"PROWL   /   {mode}   /   {self.folder.name}")
        self.path.set(str(self.folder))

    def change_gain(self, gain):
        return bool(self.rows) and "gains_db" not in self.config and gain != self.config["gain_db"]

    def show_gains(self):
        if "gains_db" not in self.config:
            return
        self.write("已锁定每信道增益 · 所有方格通用")
        path = CHECK / "calibrations" / self.config["calibration_id"] / "calibration.json"
        checks = {}
        if path.is_file():
            report = json.loads(path.read_text(encoding="utf-8"))
            checks = {t["channel"]: t for t in report["trials"] if t["phase"] == "verify"}
        for ch in self.config["channels"]:
            text = f"Ch {ch:02d}   {gain_for(self.config, ch):g} dB"
            weak = False
            if ch in checks:
                n = checks[ch]["centered_frames"]
                weak = n < 3
                text += f"   复测 {n} 帧" + (" · 活跃度偏低" if weak else "")
            self.write(text, "empty" if weak else "good")

    def start_calibration(self):
        if self.busy or self.dry:
            return
        try:
            duration = float(self.duration.get())
            if not 0.001 <= duration <= 5:
                raise ValueError("时长范围 0.001–5 s")
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.busy = True
        self.refresh()
        self.button.configure(state="disabled", text="正在被动扫频…")
        self.status.set("保持天线静止 · 标定完成后另开会话")

        def run():
            try:
                report = calibrate(self.events.put)
                self.events.put(("calibrated", calibrated_settings(report, duration)))
            except Exception as exc:
                self.events.put(f"标定失败，保留原会话 · {exc}")
            finally:
                self.events.put(None)

        threading.Thread(target=run).start()

    def write(self, message, color=""):
        self.log.configure(state="normal")
        self.log.insert("end", message + "\n\n", color)
        self.log.see("end")
        self.log.configure(state="disabled")

    def redraw(self):
        self.ax = draw_map(self.fig, self.lab, self.rows.values(), self.config["channels"],
                           self.tile, self.dry)
        self.canvas.draw_idle()

    def click(self, event):
        if self.busy or event.inaxes is not self.ax or event.button != 1:
            return
        tile = math.floor(event.xdata + 0.5), math.floor(event.ydata + 0.5)
        if 1 <= tile[0] <= self.lab.cols and 1 <= tile[1] <= self.lab.rows:
            self.select(tile)

    def select(self, tile):
        self.tile = tile
        self.allow.set(False)
        self.repeat.set(False)
        x, y = self.lab.center(tile)
        self.position.set(f"方格 {tile}    ·    {x:.3f}, {y:.3f} m")
        self.tag.set(self.lab.label(tile))
        for (point, ch), row in self.rows.items():
            if tile == point:
                self.tag.set(row["label"])
                self.write(f"{tile}  " + describe(row), quality(row))
        self.refresh()
        self.redraw()

    def refresh(self):
        area = self.lab.obstacle(self.tile)
        locked = area and not self.allow.get()
        done = sum((self.tile, ch) in self.rows for ch in self.config["channels"])
        message = f"已完成 {done}/{len(self.config['channels'])} 个信道"
        if area:
            kind = {2: "铁柜", 1.6: "高桌", 0.7: "办公桌"}[area.height]
            message = f"注意 · {area.height:g} m {kind}  " + message
        repeat = self.repeat.get() and done
        title = "合成演练" if self.dry else "采集当前格 · RX2"
        try:
            gain = float(self.gain.get())
        except ValueError:
            gain = math.nan
        calibrated = "gains_db" in self.config
        if calibrated:
            message += " · 增益已锁定"
            if repeat:
                title = "重采当前格 · RX2"
        elif not 0 <= gain <= 76:
            locked = True
            message = "请输入 0–76 dB 增益"
        elif self.change_gain(gain):
            message += f"\n原增益 {self.config['gain_db']:g} dB，另存新会话，保留旧数据"
            title = f"以 {gain:g} dB 在新会话" + ("演练" if self.dry else "采集当前格")
        elif repeat:
            title = "重采当前格 · " + title
        self.status.set(message)
        self.button.configure(text=title, bg="#b13830" if repeat else BLUE,
                              state="disabled" if locked else "normal")
        for i, widget in enumerate(self.fields):
            disabled = (self.busy or (i in (1, 2) and calibrated)
                        or (i in (1, 3) and self.rows) or (i == 3 and self.dry))
            widget.state(["disabled" if disabled else "!disabled"])

    def start(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
            self.busy = False
            self.refresh()
            self.write("已取消倒计时")
            return
        if self.busy or (self.lab.obstacle(self.tile) and not self.allow.get()):
            return
        try:
            cfg = settings(self.dry, self.channels.get(), self.gain.get(), self.duration.get(),
                           gains_db=self.config.get("gains_db"),
                           calibration_id=self.config.get("calibration_id"))
        except ValueError as exc:
            self.status.set(str(exc))
            return
        label = self.tag.get().strip() or self.lab.label(self.tile)
        folder = self.folder
        if self.change_gain(cfg.get("gain_db")):
            # Use a separate session to keep all points in each map comparable.
            folder = folder.parent / f"grid_{cfg['gain_db']:g}dB_{uuid.uuid4().hex[:10]}"
        else:
            self.config = cfg
        self.pending = folder, cfg
        self.busy = True
        self.refresh()
        self.redraw()
        self.countdown(self.delay.get(), dict(folder=folder, lab=self.lab, cfg=cfg,
                       tile=self.tile, label=label, allow=self.allow.get(),
                       repeat=self.repeat.get(), notify=self.events.put))

    def countdown(self, seconds, job):
        if seconds:
            self.status.set("请离开天线附近，保持走位区域静止")
            self.button.configure(text=f"{seconds} 秒后开始   ·   点击取消")
            self.timer = self.root.after(1000, self.countdown, seconds - 1, job)
            return
        self.timer = None
        self.status.set("正在处理，请保持天线静止")
        self.button.configure(state="disabled", text="处理中…")
        threading.Thread(target=self.worker, args=(job,)).start()

    def worker(self, job):
        try:
            if job["cfg"]["source"] == "u200_rx":
                self.events.put("独立进程接收 · 请保持天线静止")
                isolated_capture({k: v for k, v in job.items() if k != "notify"}, self.events.put)
            else:
                meta = capture_tile(**job)
                self.events.put(meta["recordings"])
        except Exception as exc:
            self.events.put(f"停止 · {exc}")
        finally:
            self.events.put(None)

    def poll(self):
        while not self.events.empty():
            item = self.events.get_nowait()
            if item is None:
                self.busy = False
                self.repeat.set(False)
                self.allow.set(False)
                self.refresh()
            elif isinstance(item, tuple) and item[0] == "calibrated":
                self.config = item[1]
                self.folder = RAW / ("lab_auto_" + self.config["calibration_id"])
                self.rows.clear()
                self.channels.set(",".join(map(str, self.config["channels"])))
                self.gain.set(gain_text(self.config))
                self.show_session()
                self.write(f"标定完成 · 新会话 {self.folder.name}")
                self.show_gains()
                self.redraw()
            elif isinstance(item, list):
                # Another window may have finished a channel since this map opened.
                self.rows = {(tuple(r["tile_xy"]), r["channel"]): r for r in item}
                self.redraw()
            elif isinstance(item, dict):
                # Switch maps only after the first new channel has been saved.
                if self.folder != self.pending[0]:
                    self.write(f"原会话已保留 · {self.folder.name}")
                    self.folder, self.config = self.pending
                    self.rows.clear()
                    self.show_session()
                    self.write(f"新会话 · {self.folder.name}，增益 {self.config['gain_db']:g} dB")
                self.rows[tuple(item["tile_xy"]), item["channel"]] = item
                self.write(describe(item), quality(item))
                self.redraw()
            else:
                self.write(item)
        self.root.after(80, self.poll)

    def close(self):
        if self.busy and self.timer is None:
            self.status.set("正在处理，请等待本格结束后关闭")
        else:
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path)
    parser.add_argument("--calibration", type=Path, help="Load a completed RX2 calibration.json")
    parser.add_argument("--channels", default="1,6,11")
    parser.add_argument("--gain", type=float, default=20)
    parser.add_argument("--duration", type=float, default=0.5)
    parser.add_argument("--delay", type=int, default=3, choices=(0, 3, 5))
    parser.add_argument("--dry-run", action="store_true", help="Interactive synthetic rehearsal")
    parser.add_argument("--snapshot", type=Path, help="Export a map without starting Tk")
    parser.add_argument("--demo", action="store_true", help="Five synthetic tiles, including noise and clipping")
    args = parser.parse_args()
    if args.demo and not args.dry_run:
        parser.error("--demo requires --dry-run")
    if args.calibration and args.dry_run:
        parser.error("Real RX2 calibration cannot be used in a synthetic session")
    lab = LabGeometry()
    default = CHECK / "dry_session" if args.dry_run else RAW / "lab_wo04b"
    try:
        cfg = settings(args.dry_run, args.channels, args.gain, args.duration)
        if args.calibration:
            report = json.loads(args.calibration.read_text(encoding="utf-8"))
            cfg = calibrated_settings(report, args.duration)
            default = RAW / ("lab_auto_" + cfg["calibration_id"])
        folder = session_path(args.session or default, args.dry_run)
        meta = load_session(folder, lab, args.dry_run)
        if meta:
            if args.calibration and cfg != meta["config"]:
                raise ValueError("原会话与标定表或时长不匹配，请另建会话")
            cfg = meta["config"]
            if not args.dry_run:
                args.duration = cfg["samples"] / RATE
        if args.demo:
            for tile, case in [((6, 6), None), ((18, 2), None), ((22, 6), None),
                               ((21, 9), "empty"), ((14, 3), "clip")]:
                meta = capture_tile(folder, lab, cfg, tile, lab.label(tile), example=case,
                                    notify=lambda msg: print(describe(msg) if isinstance(msg, dict) else msg))
        if args.snapshot:
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            dest = args.snapshot.resolve()
            if dest.suffix.lower() != ".png" or CHECK.resolve() not in dest.parents:
                raise ValueError(f"PNG 请保存至 {CHECK}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            fig = Figure(figsize=(14, 8.8), dpi=140)
            canvas = FigureCanvasAgg(fig)
            draw_map(fig, lab, meta["recordings"] if meta else [], cfg["channels"],
                     lab.initial, args.dry_run)
            canvas.print_png(dest)
        elif not args.demo:
            import tkinter as tk

            if not args.dry_run and os.name == "nt" and (rx.UHD_ROOT / "bin").is_dir():
                bindir = str(rx.UHD_ROOT / "bin")
                dll_handle = os.add_dll_directory(bindir)
                os.environ["PATH"] = bindir + os.pathsep + os.environ["PATH"]
            root = tk.Tk()
            GridApp(root, lab, folder, cfg, args.delay, args.duration, meta)
            root.mainloop()
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Grid capture stopped: {exc}\n")


if __name__ == "__main__":
    main()
