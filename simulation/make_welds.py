"""Simulates the welds and writes what the tests and the examples need.

    python simulation/make_welds.py [WELD ...] [--jobs 2]      # about a minute per weld on two cores
    python simulation/make_welds.py --check WELD ...           # simulates again and compares with what is stored

WELD is the beginning of a name, such as w05 or example.

For every weld: clean/<weld>.npz with the recording of an ideal instrument, and an entry in welds.json with the
cracks, the papers and the settings of the instrument. Hidden welds go to tests/, examples to environment/build/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "simulation"), str(ROOT / "tests")]
from instrument import SETTINGS, pack  # noqa: E402
from weld import Probes, Weld, record  # noqa: E402
from welds import ALL, HIDDEN, INSTRUMENTS  # noqa: E402


def truth(weld: Weld, probes: Probes) -> list[dict]:
    """The cracks as the program has to report them: tips inside the metal, x from the first element."""
    right = weld.left if weld.right is None else weld.right
    out = []
    for crack in weld.cracks:
        tips, breaks = [], None
        for x, z in crack:
            u = np.clip((x - weld.cap[0]) / (weld.cap[1] - weld.cap[0]), 0, 1)
            v = np.clip((x - weld.root[0]) / (weld.root[1] - weld.root[0]), 0, 1)
            top = weld.step * u - 4 * weld.cap[2] * u * (1 - u)
            bottom = weld.left + (weld.step + right - weld.left) * v + 4 * weld.root[2] * v * (1 - v)
            if z <= top:
                breaks = "scan"
            elif z >= bottom:
                breaks = "back"
            else:
                tips.append([round(float(x - probes.x[0]), 3), z])
        out.append({"tips": tips, "breaks": breaks})
    return out


def papers(name: str, weld: Weld, probes: Probes) -> dict:
    """What the inspector wrote down: sizes to a few per cent, places to a millimetre, speeds from a handbook."""
    right = weld.left if weld.right is None else weld.right
    off = np.random.default_rng(500 + list(ALL).index(name)).uniform(-1, 1, 8)
    half = lambda v: float(np.round(v * 2) / 2)  # noqa: E731
    x0 = probes.x[0]
    return {
        "sampling_rate_mhz": INSTRUMENTS.get(name, {}).get("rate", SETTINGS["rate"]),
        "elements_per_probe": probes.count,
        "pitch_mm": probes.pitch,
        "element_width_mm": round(probes.width, 3),
        "frequency_mhz": probes.frequency,
        "gap_mm": None if probes.right is None else half(probes.right - probes.left + 1.2 * off[0]),
        "thickness_mm": [half(weld.left * (1 + 0.02 * off[1]))] + ([] if probes.right is None else [half(right * (1 + 0.02 * off[2]))]),
        "speeds_mm_per_us": {"longitudinal": 5.92, "shear": 3.24},
        "cap_mm": [half(weld.cap[0] - x0 + off[3]), half(weld.cap[1] - x0 + off[4])],
        "root_mm": [half(weld.root[0] - x0 + 0.7 * off[5]), half(weld.root[1] - x0 + 0.7 * off[6])],
    }


def entry(name: str) -> dict:
    weld, probes = ALL[name]
    return {"cracks": truth(weld, probes), "papers": papers(name, weld, probes), "instrument": INSTRUMENTS.get(name, {})}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("welds", nargs="*", metavar="WELD", help="default: all")
    p.add_argument("--check", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    bad = 0
    for name in [n for n in ALL if not a.welds or any(n.startswith(w) for w in a.welds)]:
        home = ROOT / "tests" if name in HIDDEN else ROOT / "environment" / "build"
        book = home / "welds.json"
        file = home / "clean" / f"{name}.npz"
        stored = json.loads(book.read_text()) if book.exists() else {}
        new = pack(*record(*ALL[name], processes=a.jobs))
        if a.check:
            old = np.load(file)
            size = new["scale"][:, None]
            miss = np.abs(new["traces"] * size - old["traces"].astype(float) * old["scale"][:, None]) / size
            ok = miss.max() < 0.004 and stored[name] == json.loads(json.dumps(entry(name)))
            print(f"{name}: largest difference {100 * miss.max():.3f} % of a trace's peak, {'same' if ok else 'NOT THE SAME'}", flush=True)
            bad += not ok
            continue
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, **new)
        stored[name] = entry(name)
        order = [n for n in ALL if n in stored]
        book.write_text("{\n" + ",\n".join(f'"{n}": {json.dumps(stored[n])}' for n in order) + "\n}\n")
        print(f"{name}: {file.stat().st_size / 1000:.0f} kB", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
