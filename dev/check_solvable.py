"""Shows that every recording determines its cracks to better than the tolerance.

    python dev/check_solvable.py [WELD ...] [--jobs 2]

For every tip the crack is fitted to the recording with this tip held half a millimetre away from the truth, in eight
directions, while everything else may adapt: the other end, the place of the second probe, the strength of the echo.
The misfit is weighted with what no crack explains, so a rise by 1 is about what chance does, and a rise by 16 is four
standard deviations. The strongest thing that looks like a crack once the cracks are taken out, or in a weld without
any, is reported as well: it has to stay well below the weakest crack.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.update({f"{k}_NUM_THREADS": "1" for k in ("OMP", "OPENBLAS", "MKL")})
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "simulation"), str(ROOT / "tests"), str(ROOT / "solution")]
import find_cracks as fc  # noqa: E402
from check import TOLERANCE  # noqa: E402
from instrument import write_case  # noqa: E402
from welds import HIDDEN  # noqa: E402

RISE = 16.0  # four standard deviations


def judge(name: str) -> tuple[str, list[str], bool, float, float]:
    weld, probes = HIDDEN[name]
    x0 = probes.x[0]
    with tempfile.TemporaryDirectory(prefix="weld_") as tmp:
        write_case(name, Path(tmp), ROOT / "tests")
        bench = fc.Bench(tmp)
    if probes.right is not None:
        true = probes.right - x0, weld.step
        bench.take(min(bench.join(), key=lambda p: np.hypot(p[0] - true[0], p[1] - true[1])))
    hunt = fc.Hunt(bench)
    lines, fine, least = [], True, np.inf
    if weld.cracks:
        for crack in weld.cracks:
            hunt.things.append(fc.Thing([(x - x0, np.clip(z, hunt.surface(x - x0, False), hunt.surface(x - x0, True))) for x, z in crack], 1.0))
        hunt.remove()
        for t in hunt.things:
            t.gain = hunt.settle(t.tips, free=False, rounds=1)[2]
        hunt.polish(sorted(hunt.things, key=lambda t: -t.gain))
    for k, (thing, crack) in enumerate(zip(list(hunt.things), weld.cracks)):
        hunt.remove(but=k)
        free = hunt.fit.blocks[2].any()
        tips, shift, full = hunt.settle(thing.tips, free=free, rounds=10)  # the best fit under the same weights
        tips = sorted(tips, key=lambda p: p[1])
        crack = sorted(crack, key=lambda p: p[1])
        for side, (x, z) in enumerate(crack):
            x -= x0
            if not hunt.surface(x, False) + 0.1 < z < hunt.surface(x, True) - 0.1:
                continue  # the mouth
            other = tips[1 - side]
            rises = []
            for turn in np.arange(8) * np.pi / 4:
                held = (x + TOLERANCE * np.cos(turn), z + TOLERANCE * np.sin(turn))

                def value(p):
                    gap, step = (p[2], p[3]) if free else hunt.shift
                    return hunt.fit.gain((held, (p[0], p[1])), (gap, step)) - (gap / 0.25) ** 2 - (step / 0.15) ** 2

                start = list(other) + (list(shift) if free else [])
                _, v = fc.climb(value, start, (0.2, 0.3) + ((0.1, 0.06) if free else ()), rounds=8, tol=0.12)
                rises.append(full - v)
            lines.append(f"tip at ({x:.1f}, {z:.1f}): the crack explains {full:.0f}, {TOLERANCE} mm off the misfit rises by {min(rises):.0f} to {max(rises):.0f}")
            fine &= min(rises) > RISE
            least = min(least, *rises)
    hunt.remove()
    left = [v for v, tips, _ in hunt.next() if hunt.is_crack(tips)]
    lines.append(f"best false crack: {max(left, default=0):.0f}")
    fine &= max(left, default=0) < hunt.enough
    return name, lines, fine, least, max(left, default=0)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("welds", nargs="*")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = p.parse_args()
    names = [n for n in HIDDEN if not a.welds or any(n.startswith(w) for w in a.welds)]
    bad, weakest, strongest = 0, np.inf, 0.0
    with ProcessPoolExecutor(a.jobs) as pool:
        for name, lines, fine, least, false in pool.map(judge, names):
            weakest, strongest = min(weakest, least), max(strongest, false)
            print(f"{name}: {'ok' if fine else 'NOT DETERMINED'}")
            for line in lines:
                print("    " + line, flush=True)
            bad += not fine
    print(f"{len(names) - bad} of {len(names)} recordings determine what is in the weld: with a tip {TOLERANCE} mm off the misfit rises "
          f"by at least {weakest:.0f}, and no false crack explains more than {strongest:.0f}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
