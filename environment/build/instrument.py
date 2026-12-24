"""From the surface velocities of a simulated weld to the files an inspector would get.

`clean/<weld>.npz` holds what 2 x 12 ideal channels would record: one trace per pair of elements (transmitter and
receiver can change places), 20 samples per microsecond, half precision with one scale per trace. `welds.json` says
what the instrument, the cables and the papers were like. The noise is made here, from a fixed seed.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 20.0  # samples per microsecond in clean/
FULL_SCALE = 32767
NOISE = 1.2e-5  # rms, in the units of the simulation
RANGE = 9e-3
SETTINGS = {
    "rate": 40.0,  # samples per microsecond
    "delay": 0.6,  # from the first sample to the middle of the pulse
    "spread": 0.15,  # relative scatter of the sensitivities
    "dead": [],  # channels without signal
    "weak": [],  # [channel, factor]
    "swapped": [],  # pairs of channels with exchanged cables
    "inverted": [],  # channels with exchanged wires
    "noise": 1.0,  # times the usual electronic noise
    "clip": 1.0,  # times the usual range
}


def pack(record, dt: float, middle: float) -> dict:
    """[transmitter, receiver, sample] at steps dt, the pulse's middle at `middle` -> arrays for clean/"""
    n = record.shape[0]
    i, j = np.triu_indices(n)
    traces = (record[i, j].astype(float) + record[j, i]) / 2
    samples = int(traces.shape[-1] * dt * RATE) - 1
    traces = resample(traces, dt, np.arange(samples) / RATE)
    scale = np.abs(traces).max(-1)
    return dict(traces=(traces / scale[:, None]).astype(np.float16), scale=scale.astype(np.float32), middle=np.float64(middle))


def unpack(file) -> tuple[np.ndarray, float]:
    """[transmitter, receiver, sample] with RATE samples per microsecond, and the time of the middle of the pulse"""
    z = np.load(file)
    traces = z["traces"].astype(float) * z["scale"][:, None]
    n = int(np.sqrt(2 * len(traces)))
    i, j = np.triu_indices(n)
    out = np.empty((n, n, traces.shape[-1]))
    out[i, j] = out[j, i] = traces
    return out, float(z["middle"])


def resample(traces, dt: float, times):
    """band-limited values of traces with step dt at other times; nothing before the first sample"""
    n = traces.shape[-1]
    size, fine = 2 * n, 8
    spectrum = np.fft.rfft(traces, size, axis=-1)
    dense = np.fft.irfft(spectrum, size * fine, axis=-1) * fine
    at = np.asarray(times) / (dt / fine)
    k = np.floor(at).astype(int)
    ok = (k >= 0) & (k + 1 < size * fine)
    k = np.clip(k, 0, size * fine - 2)
    return (dense[..., k] * (1 - (at - k)) + dense[..., k + 1] * (at - k)) * ok


def digitise(clean, middle: float, settings: dict, seed: int):
    """int16[transmitter, receiver, sample] as the instrument stores them"""
    s = {**SETTINGS, **settings}
    rng = np.random.default_rng(seed)
    count, n = clean.shape[0], clean.shape[-1]
    samples = int((n / RATE - 0.5 - middle + s["delay"]) * s["rate"])
    out = resample(clean, 1 / RATE, np.arange(samples) / s["rate"] - s["delay"] + middle)
    gain = np.exp(rng.normal(0, s["spread"], count))
    for channel, factor in s["weak"]:
        gain[channel] *= factor
    gain[s["dead"]] = 0.0
    gain[s["inverted"]] *= -1
    out *= gain[:, None, None] * gain[None, :, None]
    order = np.arange(count)
    for a, b in s["swapped"]:
        order[[a, b]] = order[[b, a]]
    out = out[order][:, order]
    out += rng.normal(0, NOISE * s["noise"], out.shape)
    return np.clip(np.rint(out / (RANGE * s["clip"]) * FULL_SCALE), -FULL_SCALE, FULL_SCALE).astype("<i2")


def welds(root: Path = HERE) -> dict:
    return json.loads((root / "welds.json").read_text())


def write_case(name: str, folder: Path, root: Path = HERE) -> dict:
    """The two files of a weld. Returns what a correct program finds."""
    weld = welds(root)[name]
    clean, middle = unpack(root / "clean" / f"{name}.npz")
    folder.mkdir(parents=True, exist_ok=True)
    digitise(clean, middle, weld["instrument"], zlib.crc32(name.encode())).tofile(folder / "recording.bin")
    (folder / "inspection.json").write_text(json.dumps(weld["papers"], indent=2) + "\n")
    return {"cracks": weld["cracks"]}
