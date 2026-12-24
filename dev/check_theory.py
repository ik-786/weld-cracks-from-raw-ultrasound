"""Compares the wave simulation with theory that shares nothing with it.

    python dev/check_theory.py        # two minutes on two cores

1. The surface wave runs with the speed that follows from the Rayleigh equation.
2. The back wall echo has the time and the amplitude of ray theory for a line load.
3. The echo of a crack (simulated with the crack minus simulated without it) is what the integral equation for the
   opening of a crack gives: a boundary integral in the frequency domain against finite differences in time.

No number is fitted: the load is known in absolute units.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "simulation"), str(ROOT / "solution")]
import find_cracks as fc  # noqa: E402
from weld import DENSITY, Probes, Weld, pulse, record  # noqa: E402

FLAT = dict(cap=(-8.0, 8.0, 0.0), root=(-2.0, 2.0, 0.0), grain=(0, 0.1, 0, 0.1))
THICK = 18.0
CL, CT = 5.92, 3.24
PROBES = Probes(-14.0, 14.0)
SHOTS = [0, 6, 11, 12, 18, 23]
CRACKS = {"upright": ((0.0, 6.0), (0.0, 10.0)), "leaning by 13 degrees": ((0.6, 6.0), (-0.6, 11.0)),
          "leaning by 19 degrees": ((1.6, 7.0), (0.0, 11.6))}
LIMIT = 13.0  # us: later echoes have been to both surfaces more than once, which the theory leaves out


def spectra(traces, dt, f):
    """Fourier integrals at the frequencies f up to LIMIT"""
    t = np.arange(traces.shape[-1]) * dt
    window = np.clip((LIMIT - t) / 1.0, 0, 1)
    return (traces * window) @ np.exp(-2j * np.pi * t[:, None] * f[None]) * dt


def main() -> int:
    bad = 0

    def say(what, ok):
        nonlocal bad
        bad += not ok
        print(("ok    " if ok else "WRONG ") + what, flush=True)

    bare, dt, _ = record(Weld(THICK, **FLAT), PROBES, 24.0, shots=SHOTS)
    f = np.linspace(1.7, 5.3, 145)
    fine = pulse(dt / 8, 3.0, PROBES.frequency, PROBES.bandwidth)
    load = np.exp(-2j * np.pi * f[:, None] * np.arange(len(fine))[None] * dt / 8) @ fine * dt / 8
    load = load / (DENSITY * CT**2)  # the theory has shear modulus 1

    # 1. surface wave: phase over the distance between the elements of the left probe
    d = PROBES.x[1:9] - PROBES.x[0]
    s = np.fft.rfft(bare[0, 1:9] * np.clip((d[:, None] / 2.6 + 1.6 - np.arange(bare.shape[-1])[None] * dt) / 0.5, 0, 1), 4096, axis=-1)
    q = np.fft.rfftfreq(4096, dt)
    k = np.argmin(np.abs(q - PROBES.frequency))
    slope = np.polyfit(d[3:], np.unwrap(np.angle(s[3:, k]) + 2 * np.pi * q[k] * d[3:] / 3.0) - 2 * np.pi * q[k] * d[3:] / 3.0, 1)[0]
    speed, right = -2 * np.pi * q[k] / slope, fc.rayleigh_speed(CL, CT)
    say(f"surface wave {speed:.4f} mm/us, Rayleigh {right:.4f}", abs(speed / right - 1) < 0.003)

    # the grid is a little stiffer than the steel it stands for
    cl, ct = 1.0024 * CL, 1.0014 * CT

    # 2. first longitudinal echo of the back wall inside the left probe
    x = PROBES.x
    d = np.abs(x[:12] - x[0])
    way = np.hypot(d, 2 * THICK)
    t = np.arange(bare.shape[-1]) * dt
    gate = np.clip((0.7 + 1.4 / 3.5 * 2 - np.abs(t[None] - way[:, None] / cl - 0.4)) / 0.3, 0, 1)
    seen = (bare[0, :12] * gate) @ np.exp(-2j * np.pi * t[:, None] * f[None]) * dt
    aperture = np.sinc(f[None] * PROBES.width * (d / way / cl)[:, None]) ** 2
    theory = fc.mirror_echo("L", d, 2 * THICK, cl, ct)[:, None] * np.sqrt(2 * np.pi * f)[None] * PROBES.width * aperture
    theory = theory * np.exp(-2j * np.pi * f[None] * way[:, None] / cl) * load[None]
    use = slice(3, 10)
    ratio = (np.conj(theory[use]) * seen[use]).sum() / (np.abs(theory[use]) ** 2).sum()
    say(f"back wall echo: simulation / theory {abs(ratio):.3f}, phase {np.degrees(np.angle(ratio)):+.0f} degrees", abs(abs(ratio) - 1) < 0.05 and abs(np.angle(ratio)) < 0.2)

    # 3. cracks
    i, j = (g.ravel() for g in np.meshgrid(SHOTS, np.arange(24), indexing="ij"))
    zero = np.zeros(24)
    world = fc.World(cl, ct, x - x[0], zero, zero + THICK, PROBES.width)
    evidence = SimpleNamespace(world=world, i=i, j=j, f=f, pulse=load, bench=SimpleNamespace(x=(x - x[0])[:12]))
    model = fc.CrackModel(evidence)
    for name, crack in CRACKS.items():
        with_crack, _, _ = record(Weld(THICK, cracks=(crack,), **FLAT), PROBES, 24.0, shots=SHOTS)
        echo = spectra((with_crack - bare).reshape(len(i), -1).astype(float), dt, f)
        m = model.spectra([(p - x[0], z) for p, z in crack])
        # the same window for the theory
        back = np.exp(2j * np.pi * f[:, None] * t[None]) * (f[1] - f[0]) * 2
        m = spectra((m @ back).real, dt, f)
        both, size = (np.conj(m) * echo).sum(), (np.abs(m) ** 2).sum()
        alike = abs(both) / np.sqrt(size * (np.abs(echo) ** 2).sum())
        say(f"echo of a crack {name}: correlation {alike:.3f}, simulation / theory {abs(both) / size:.3f}, phase {np.degrees(np.angle(both)):+.0f} degrees",
            alike > 0.9 and abs(abs(both) / size - 1) < 0.08)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
