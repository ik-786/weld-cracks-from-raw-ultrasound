"""Draws docs/waves.gif: one element of the left probe fires into the first example weld.

    python dev/make_waves.py        # needs matplotlib and pillow
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "simulation")]
from weld import Model, pulse  # noqa: E402
from welds import EXAMPLES  # noqa: E402

FIRES = 8
UNTIL, FRAMES = 13.0, 52
WIDE = 780
SHEAR, PRESSURE = np.array([178, 24, 43]), np.array([33, 102, 172])
STEEL, AIR, INK = np.array([250, 250, 248]), np.array([205, 208, 212]), (40, 44, 52)


def font(size):
    import matplotlib

    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)


def main():
    weld, probes = EXAMPLES["example_1"]
    m = Model(weld, probes)
    s = m.section
    elements = [m.element(x) for x in probes.x]
    signal = pulse(s.dt, UNTIL + 0.4, probes.frequency, probes.bandwidth)
    steps = [int((0.4 + UNTIL * (k + 1) / FRAMES) / s.dt) for k in range(FRAMES)]
    out, shots = s.run(elements[FIRES], [(c, v / len(c)) for c, v in elements], signal, 4, snapshots=steps)
    pad = s.pad
    cols = np.flatnonzero((m.x > probes.x[0] - 2) & (m.x < probes.x[-1] + 2)) + pad
    rows = np.arange(pad, pad + len(m.z))
    solid = s.solid[np.ix_(cols, rows)]
    scale = WIDE / len(cols)
    size = (WIDE, int(round(len(rows) * scale)))
    shift = 34
    x0, z0 = m.x[cols[0] - pad], m.z[0]
    at = lambda x, z: ((x - x0) / m.h * scale, (z - z0) / m.h * scale + shift)  # noqa: E731
    small, normal = font(13), font(15)
    frames = []
    for k, (vx, vz) in enumerate(shots):
        curl = np.zeros_like(vx)
        div = np.zeros_like(vx)
        curl[:-1, :-1] = (vx[:-1, 1:] - vx[:-1, :-1]) - (vz[1:, :-1] - vz[:-1, :-1])
        div[1:, 1:] = (vx[1:, 1:] - vx[:-1, 1:]) + (vz[1:, 1:] - vz[1:, :-1])
        loud = 0.55 * np.percentile(np.abs(curl[np.ix_(cols, rows)][solid]), 99.6) + 1e-12
        c = np.clip(np.abs(curl[np.ix_(cols, rows)]) / loud, 0, 1)[..., None] ** 1.25
        d = np.clip(1.6 * np.abs(div[np.ix_(cols, rows)]) / loud, 0, 1)[..., None] ** 1.25
        rgb = STEEL * (1 - d) + PRESSURE * d
        rgb = rgb * (1 - c) + SHEAR * c
        rgb = np.where(solid[..., None], rgb, AIR).astype(np.uint8)
        picture = Image.fromarray(rgb.transpose(1, 0, 2)).resize(size, Image.LANCZOS)
        frame = Image.new("RGB", (WIDE, size[1] + shift + 26), (255, 255, 255))
        frame.paste(picture, (0, shift))
        pen = ImageDraw.Draw(frame)
        for n, x in enumerate(probes.x):
            z = 0.0 if n < probes.count else weld.step
            (a, top), (b, bottom) = at(x - probes.width / 2, z - 1.0), at(x + probes.width / 2, z - 0.1)
            pen.rectangle((a, top, b, bottom), fill=(230, 145, 30) if n == FIRES else (95, 100, 110))
        pen.line([at(*p) for p in weld.cracks[0]], fill=(0, 0, 0), width=3)
        pen.text((8, 8), "one element fires, all 24 listen", font=normal, fill=INK)
        pen.text((WIDE - 84, 8), f"{(k + 1) * UNTIL / FRAMES:4.1f} µs", font=normal, fill=INK)
        base = size[1] + shift + 6
        pen.rectangle((8, base + 2, 20, base + 14), fill=tuple(PRESSURE))
        pen.text((26, base), "longitudinal waves", font=small, fill=INK)
        pen.rectangle((178, base + 2, 190, base + 14), fill=tuple(SHEAR))
        pen.text((196, base), "shear waves", font=small, fill=INK)
        pen.line((300, base + 8, 322, base + 8), fill=(0, 0, 0), width=3)
        pen.text((328, base), "the crack", font=small, fill=INK)
        frames.append(frame)
    # few colours, so that the file stays small: ramps from steel to either wave, their mixtures, and the drawing's own
    mix = lambda c, d: (STEEL * (1 - d) + PRESSURE * d) * (1 - c) + SHEAR * c  # noqa: E731
    colours = [mix(c, 0) for c in np.linspace(0, 1, 20)] + [mix(0, d) for d in np.linspace(0.05, 1, 19)]
    colours += [mix(c, d) for c in (0.25, 0.5, 0.75) for d in (0.35, 0.7, 1.0)]
    colours += [AIR, INK, (0, 0, 0), (255, 255, 255), (230, 145, 30), (95, 100, 110), (150, 153, 158)]
    table = np.zeros((256, 3), np.uint8)
    table[: len(colours)] = np.array(colours)
    palette = Image.new("P", (1, 1))
    palette.putpalette(table.tobytes())
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    target = ROOT / "docs" / "waves.gif"
    frames[0].save(target, save_all=True, append_images=frames[1:] + [frames[-1]] * 6, duration=110, loop=0, optimize=False)
    print(target.relative_to(ROOT), target.stat().st_size // 1000, "kB", frames[0].size)


if __name__ == "__main__":
    main()
