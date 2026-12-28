"""RX-only station capture. Run --help for session and backend options."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prowl_tomo.sdr_ofdm import RATE, level, read_iq, sha256, synthetic

PROBE = ROOT / "outputs/probes/wo04a_u200_probe"
RAW = ROOT / "data/raw"
PORT = "RX2"
UHD_ROOT = Path(
    os.environ.get(
        "UHD_PKG_PATH", Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "UHD"
    )
)


def now():
    return datetime.now(timezone.utc).isoformat()


def cli_path():
    found = shutil.which("rx_samples_to_file")
    if found:
        return found
    for sub in ("lib/uhd/examples", "libexec/uhd/examples", "bin", "examples"):
        p = UHD_ROOT / sub / "rx_samples_to_file.exe"
        if p.is_file():
            return str(p)
    return None


def probe():
    """Only enumerate the USB device and installed host interfaces. No IQ streaming."""
    report = dict(
        checked_utc=now(),
        platform=platform.platform(),
        python=sys.version.split()[0],
        interpreter=sys.executable,
        modules={},
        cli={},
        usb=None,
    )
    for name in ("uhd", "SoapySDR", "gnuradio"):
        try:
            mod = importlib.import_module(name)
            report["modules"][name] = {
                "imported": True,
                "path": getattr(mod, "__file__", None),
            }
        except (ImportError, OSError) as e:
            report["modules"][name] = {"imported": False, "error": str(e)}
    for name in (
        "uhd_find_devices",
        "uhd_usrp_probe",
        "SoapySDRUtil",
        "gnuradio-config-info",
    ):
        p = shutil.which(name)
        backup = UHD_ROOT / "bin" / (name + ".exe")
        report["cli"][name] = p or (str(backup) if backup.is_file() else None)
    report["cli"]["rx_samples_to_file"] = cli_path()
    if os.name == "nt":
        ps = (
            "$ErrorActionPreference='Stop'; "
            "$d=Get-CimInstance Win32_PnPEntity | Where-Object { $_.Present -and "
            "($_.PNPDeviceID -like 'USB\\VID_2500*' -or $_.Name -match 'WestBridge|ANTSDR|USRP') }; "
            "ConvertTo-Json -Compress -InputObject @($d | ForEach-Object { "
            "[pscustomobject]@{name=$_.Name; hardware_id=($_.PNPDeviceID -split '\\\\')[1]; "
            "problem_code=$_.ConfigManagerErrorCode; service=$_.Service} })"
        )
        r = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
        )
        report["usb"] = (
            json.loads(r.stdout)
            if not r.returncode
            else {"query_error": r.stderr.strip()}
        )
    finder = report["cli"]["uhd_find_devices"]
    if finder:
        r = subprocess.run(
            [finder, "--args", "type=b200"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
        )
        msg = r.stdout + r.stderr
        report["uhd_discovery"] = dict(
            returncode=r.returncode,
            b200_found=bool(re.search(r"type:\s*b200", msg, re.I)),
            b205mini_reported="b205mini" in msg.lower(),
        )
    elif report["modules"]["uhd"]["imported"]:
        u = importlib.import_module("uhd")
        # Discovery only: opening MultiUSRP may initialize the FPGA.
        found = u.find("type=b200")
        report["uhd_discovery"] = dict(
            b200_found=bool(len(found)), method="Python uhd.find"
        )
    else:
        report["uhd_discovery"] = {"status": "unavailable", "b200_found": None}
    return report


def save_meta(path, meta):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


@contextmanager
def session_lock(folder):
    # The operating system releases this lock even if the process is interrupted.
    with (folder / ".session.lock").open("a+b") as f:
        if not f.tell():
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def acquire_python(u, radio, path, freq, gain, count, fmt):
    radio.set_rx_rate(RATE, 0)
    radio.set_rx_antenna(PORT, 0)
    radio.set_rx_freq(freq, 0)
    radio.set_rx_bandwidth(RATE, 0)
    radio.set_rx_gain(gain, 0)
    actual = dict(
        rate=radio.get_rx_rate(0),
        center_hz=radio.get_rx_freq(0),
        gain_db=radio.get_rx_gain(0),
        bandwidth_hz=radio.get_rx_bandwidth(0),
        antenna=radio.get_rx_antenna(0),
    )
    if (
        abs(actual["rate"] - RATE) > 1
        or actual["antenna"] != PORT
        or abs(actual["center_hz"] - freq) > 1000
    ):
        raise RuntimeError(f"Unexpected RX configuration: {actual}")
    args = u.usrp.StreamArgs("fc32", "sc16")
    args.channels = [0]
    stream = radio.get_rx_stream(args)
    time.sleep(0.15)
    cmd = u.types.StreamCMD(u.types.StreamMode.num_done)
    cmd.num_samps, cmd.stream_now = count, True
    buf = np.empty((1, min(count, 65536)), np.complex64)
    out = np.empty(count, np.complex64)
    md = u.types.RXMetadata()
    stream.issue_stream_cmd(cmd)
    n = 0
    while n < count:
        got = stream.recv(buf, md, 2.0)
        if (
            md.error_code != u.types.RXMetadataErrorCode.none
            or not 0 < got <= count - n
        ):
            raise RuntimeError(f"Interrupted RX stream at {n}/{count}: {md.strerror()}")
        out[n : n + got] = buf[0, :got]
        n += got
    write_iq(path, out, fmt)
    return actual


def write_iq(path, iq, fmt):
    if fmt == "sc16":
        np.clip(np.rint(iq.astype("<c8").view("<f4") * 32768), -32768, 32767).astype(
            "<i2"
        ).tofile(path)
    else:
        iq.astype("<c8").tofile(path)


def acquire_cli(exe, path, freq, gain, count, fmt):
    argv = [
        exe,
        "--args",
        "type=b200",
        "--rate",
        str(RATE),
        "--freq",
        str(freq),
        "--gain",
        str(gain),
        "--bw",
        str(RATE),
        "--ant",
        PORT,
        "--nsamps",
        str(count),
        "--type",
        {"fc32": "float", "sc16": "short"}[fmt],
        "--file",
        str(path),
    ]
    r = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60 + count / RATE,
    )
    msg = r.stdout + "\n" + r.stderr
    if r.returncode or re.search(
        r"\boverflow\b(?! is likely)|timeout while streaming|ERROR_CODE|(?m:^O+\s*$)", msg, re.I
    ):
        raise RuntimeError(f"UHD CLI failed or lost samples: {msg[-1500:]}")
    match = re.search(r"Actual RX Rate:\s*([\d.]+)\s*Msps", msg, re.I)
    if not match or abs(float(match[1]) - RATE / 1e6) > 0.00001:
        raise RuntimeError("UHD CLI did not confirm an actual 20 MSPS sample rate")
    return {"rate": float(match[1]) * 1e6, "readback": "CLI reports limited settings"}


def backend(choice):
    if choice != "cli":
        try:
            u = importlib.import_module("uhd")
            radio = u.usrp.MultiUSRP("type=b200")
            return "python-uhd", lambda *a: acquire_python(u, radio, *a)
        except (ImportError, OSError, RuntimeError, AttributeError) as e:
            if choice == "python":
                raise
            print(
                f"Python UHD unavailable ({e}). Checking the RX CLI.", file=sys.stderr
            )
    exe = cli_path()
    if not exe:
        raise RuntimeError(
            "No RX backend. See hardware/README.md (WestBridge / WinUSB) or use --dry-run."
        )
    return "uhd-cli", lambda *a: acquire_cli(exe, *a)


def run(a):
    channels = list(dict.fromkeys(int(v) for v in a.channels.split(",")))
    if not channels or any(not 1 <= v <= 13 for v in channels):
        raise ValueError("Use comma-separated Wi-Fi channels 1..13")
    if not math.isfinite(a.gain) or not 0 <= a.gain <= 76:
        raise ValueError("Gain must be finite and within 0..76 dB")
    if not 0.001 <= a.duration <= 5:
        raise ValueError("Duration must be in 0.001..5 seconds")
    count = 8192 if a.dry_run else round(a.duration * RATE)
    default = (
        PROBE / "synthetic_session"
        if a.dry_run
        else RAW / "sdr_u200_desk" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    folder = (a.session or default).resolve()
    allowed = PROBE if a.dry_run else RAW / "sdr_u200_desk"
    if not folder.is_relative_to(allowed.resolve()):
        raise ValueError(f"Session must be inside {allowed}")
    path = folder / "session_meta.json"
    source = "synthetic" if a.dry_run else "u200_rx"
    config = dict(
        source=source,
        channels=channels,
        sample_rate_hz=RATE,
        bandwidth_hz=RATE,
        gain_db=a.gain,
        format=a.format,
        antenna=PORT,
        samples=count,
    )
    if a.dry_run:
        name, acquire = "synthetic", None
    else:
        name, acquire = backend(a.backend)
    folder.mkdir(parents=True, exist_ok=True)
    with session_lock(folder):
        meta = (
            json.loads(path.read_text(encoding="utf-8"))
            if path.exists()
            else dict(schema=1, created_utc=now(), config=config, recordings=[])
        )
        if meta["config"] != config:
            raise ValueError(
                "Session settings differ. Restore settings or start a new session."
            )
        completed = set()
        for r in meta["recordings"]:
            p = folder / r["file"]
            if p.parent != folder or sha256(p) != r["sha256"]:
                raise ValueError(f"Session integrity check failed: {p.name}")
            completed.add((*r["xy_m"], r["channel"]))
        save_meta(path, meta)
        print(
            f"Session: {folder}\n{source} | {name} | {PORT} | {count / RATE:g} s/channel"
        )
        demo = iter(
            (float(x), float(y), "synthetic") for y in (0, 1, 2) for x in (0, 1, 2, 3)
        )
        while True:
            if a.dry_run:
                point = next(demo, None)
                if point is None:
                    break
                x, y, label = point
            else:
                try:
                    line = input("Position x y [label], or Enter to finish: ").strip()
                except EOFError:
                    break
                if not line:
                    break
                try:
                    sx, sy, *tags = line.split(maxsplit=2)
                    x, y = float(sx), float(sy)
                    if not all(map(math.isfinite, (x, y))):
                        raise ValueError
                    label = tags[0] if tags else ""
                except ValueError:
                    print("Example: 1.5 0.0 los")
                    continue
            for ch in channels:
                key = (x, y, ch)
                if key in completed:
                    continue
                required = count * ({"sc16": 4, "fc32": 8}[a.format])
                if shutil.disk_usage(folder).free < required + 2**20:
                    raise OSError(f"Insufficient disk space for {required} bytes of IQ")
                freq = (2407 + 5 * ch) * 1_000_000
                p = folder / (uuid.uuid4().hex + "." + a.format)
                tmp = p.with_suffix(".part")
                start = now()
                try:
                    if a.dry_run:
                        seed = int(10 * x + 100 * y + ch)
                        z, _, _ = synthetic(
                            seed, 0.15 / (1 + 0.22 * x + 0.15 * y), cfo=(ch - 5) * 23000
                        )
                        write_iq(tmp, z, a.format)
                        readback = None
                    else:
                        readback = acquire(tmp, freq, a.gain, count, a.format)
                    iq = read_iq(tmp, a.format)
                    if len(iq) != count:
                        raise ValueError(f"Incomplete capture ({len(iq)}/{count})")
                    peak, clipped = level(iq)
                    del iq
                    if peak == 0:
                        raise ValueError("All-zero IQ; check RX2 and USB")
                    digest = sha256(tmp)
                    tmp.rename(p)
                    meta["recordings"].append(
                        dict(
                            file=p.name,
                            sha256=digest,
                            xy_m=[x, y],
                            label=label,
                            channel=ch,
                            center_hz=freq,
                            started_utc=start,
                            backend=name,
                            readback=readback,
                            peak_component_fs=peak,
                            clip_fraction=clipped,
                        )
                    )
                    save_meta(path, meta)
                    completed.add(key)
                    warn = (
                        " / CLIP: lower gain and start a new session" if clipped else ""
                    )
                    print(
                        f"({x:g},{y:g}) ch{ch}: peak {peak:.3f} FS, near-rail {clipped:.3%}{warn}",
                        flush=True,
                    )
                finally:
                    tmp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channels", default="1,6,11")
    p.add_argument("--gain", type=float, default=20.0)
    p.add_argument("--duration", type=float, default=0.25)
    p.add_argument("--format", choices=("sc16", "fc32"), default="sc16")
    p.add_argument("--backend", choices=("auto", "python", "cli"), default="auto")
    p.add_argument(
        "--session", type=Path, help="Existing session to resume, or a new directory"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="12 synthetic positions, 8192 samples per channel",
    )
    p.add_argument(
        "--probe",
        action="store_true",
        help="Print USB and host diagnostics without recording",
    )
    try:
        a = p.parse_args()
        dll_handle = None
        if os.name == "nt" and (UHD_ROOT / "bin").is_dir():
            dll_handle = os.add_dll_directory(str(UHD_ROOT / "bin"))
            os.environ["PATH"] = str(UHD_ROOT / "bin") + os.pathsep + os.environ["PATH"]
        if a.probe:
            print(json.dumps(probe(), indent=2, ensure_ascii=True))
        else:
            run(a)
    except (
        ValueError,
        OSError,
        RuntimeError,
        ImportError,
        subprocess.SubprocessError,
    ) as e:
        p.exit(1, f"Capture stopped: {e}\n")


if __name__ == "__main__":
    main()
