"""Legacy 20 MHz Wi-Fi preamble measurements. Complex input is full-scale normalized."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

RATE = 20_000_000
BINS = np.r_[np.arange(-26, 0), np.arange(1, 27)]
# IEEE 802.11 legacy L-LTF in increasing signed-frequency order, DC omitted.
LONG = np.array(
    [
        1,
        1,
        -1,
        -1,
        1,
        1,
        -1,
        1,
        -1,
        1,
        1,
        1,
        1,
        1,
        1,
        -1,
        -1,
        1,
        1,
        -1,
        1,
        -1,
        1,
        1,
        1,
        1,
        1,
        -1,
        -1,
        1,
        1,
        -1,
        1,
        -1,
        1,
        -1,
        -1,
        -1,
        -1,
        -1,
        1,
        1,
        -1,
        -1,
        1,
        -1,
        1,
        -1,
        1,
        1,
        1,
        1,
    ]
)
SPECTRUM = np.zeros(64, complex)
SPECTRUM[BINS] = LONG * 64 / np.sqrt(52)
LTF = np.fft.ifft(SPECTRUM)
_short = np.zeros(64, complex)
_short[np.r_[-24:0:4, 4:25:4]] = (1 + 1j) * np.array(
    [1, -1, 1, -1, -1, 1, -1, -1, 1, 1, 1, 1]
)
STF16 = np.fft.ifft(_short)[:16] * 64 / np.sqrt(24)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_iq(path, fmt):
    size = {"fc32": 8, "sc16": 4}[fmt]
    if not Path(path).stat().st_size or Path(path).stat().st_size % size:
        raise ValueError("Empty or truncated interleaved I/Q file")
    if fmt == "fc32":
        return np.memmap(path, dtype="<c8", mode="r")
    pairs = np.memmap(path, dtype="<i2", mode="r").reshape(-1, 2)
    return (pairs.astype("f4") / 32768).view("c8").ravel()


def level(iq):
    """Peak component and fraction of samples with I or Q near a converter rail."""
    if not np.isfinite(iq).all():
        raise ValueError("Nonfinite IQ")
    peak = np.maximum(abs(iq.real), abs(iq.imag))
    return float(peak.max()), float(np.mean(peak >= 0.999))


def dbamp(x):
    return 20 * np.log10(np.maximum(abs(x), 1e-12))


@dataclass
class Frame:
    ltf_sample: int
    cfo_hz: float
    rx_power_dbfs: float
    cfr_freq_std_db: float
    cfr: np.ndarray


def rolling(x, n):
    total = np.r_[
        0, np.cumsum(x, dtype=np.complex128 if np.iscomplexobj(x) else np.float64)
    ]
    return total[n:] - total[:-n]


def stf_metric(iq):
    power = abs(iq) ** 2
    cross = rolling(iq[16:] * iq[:-16].conj(), 48)
    e1, e2 = rolling(power[:-16], 48), rolling(power[16:], 48)
    corr = abs(cross) / np.sqrt(np.maximum(e1 * e2, 1e-24))
    return corr, cross, (e1 + e2) / 96


def _block(iq):
    z = iq - np.mean(iq, dtype=np.complex128)
    corr, cross, energy = stf_metric(z)
    # Lower-tail local noise estimate allows sparse bursts and changing noise floors.
    floor = np.quantile(energy, 0.15)
    mask = (corr > 0.76) & (energy > max(1e-14, 1.8 * floor))
    edges = np.diff(np.r_[False, mask, False].astype(int))
    for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if right - left < 34:
            continue
        slope = np.angle(cross[left:right].sum()) / 16
        # Bound both LTF symbols to the recording. Test both matched-filter peaks.
        lo, hi = max(0, left + 100), min(len(z) - 128, left + 235)
        if hi < lo:
            continue
        w = z[lo : hi + 128] * np.exp(-1j * slope * np.arange(hi + 128 - lo))
        mf = abs(np.correlate(w, LTF, "valid")) / np.sqrt(
            np.maximum(64 * rolling(abs(w) ** 2, 64), 1e-24)
        )
        n = hi - lo + 1
        score = np.minimum(mf[:n], mf[64 : 64 + n])
        i = int(np.argmax(score))
        if score[i] < 0.47:
            continue
        syms = w[i : i + 128].reshape(2, 64)
        repeat = np.vdot(syms[0], syms[1])
        if abs(repeat) < 0.65 * np.linalg.norm(syms[0]) * np.linalg.norm(syms[1]):
            continue
        fine = np.angle(repeat) / 64
        corrected = (syms.ravel() * np.exp(-1j * fine * np.arange(128))).reshape(2, 64)
        h = np.fft.fft(corrected.mean(axis=0))[BINS] / SPECTRUM[BINS]
        yield Frame(
            lo + i,
            (slope + fine) * RATE / (2 * np.pi),
            float(10 * np.log10(np.mean(abs(syms) ** 2))),
            float(dbamp(h).std()),
            h,
        )


def frames(iq):
    """Overlap handles preambles split across chunks, retaining a single timestamp."""
    last = -320
    for start in range(0, len(iq), 131072):
        lo = max(0, start - 512)
        block = iq[lo : start + 131072]
        if len(block) < 256:
            continue
        for f in _block(block):
            f.ltf_sample += lo
            if f.ltf_sample - last >= 192:
                yield f
                last = f.ltf_sample


def synthetic(seed=0, gain=0.13, cfo=83_000, delays=(0, 3, 8), samples=8192):
    """Known legacy training fields plus uncoded OFDM symbols. No RF hardware."""
    rng = np.random.default_rng(seed)
    h = np.zeros(max(delays) + 1, complex)
    coeff = np.array([1, 0.39 * np.exp(0.8j), 0.22 * np.exp(-1.2j)])[: len(delays)]
    h[list(delays)] = gain * coeff
    starts = np.array([560, 2651, 5901])
    z = np.zeros(samples, complex)
    for i in starts:
        data = np.zeros(64, complex)
        data[BINS] = rng.choice([-1, 1], 52) * 64 / np.sqrt(52)
        symbol = np.fft.ifft(data)
        packet = np.r_[np.tile(STF16, 10), LTF[-32:], LTF, LTF, symbol[-16:], symbol]
        burst = np.convolve(packet, h)
        z[i : i + len(burst)] += burst
    z *= np.exp(2j * np.pi * cfo * np.arange(samples) / RATE)
    noise = 0.001 * (rng.normal(size=samples) + 1j * rng.normal(size=samples))
    return (
        (z + noise + 0.004 - 0.003j).astype("complex64"),
        starts + 192,
        np.fft.fft(h, 64)[BINS],
    )
