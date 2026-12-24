"""Draws the pictures of the README except the animation.

    python dev/make_figures.py [image] [theory] [accuracy]        # needs matplotlib

image: what the usual method (total focusing) makes of three recordings
theory: the echo of a crack as simulated, as calculated, and the difference
accuracy: how far the reference's tips are off, from the results of scripts/run_local.py --matrix --save results
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "simulation"), str(ROOT / "tests"), str(ROOT / "solution"), str(ROOT / "dev")]
import find_cracks as fc  # noqa: E402
from instrument import write_case  # noqa: E402
from welds import ALL, HIDDEN  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                     "svg.fonttype": "path", "svg.hashsalt": "welds"})
INK, FOUND = "#22262b", "#e8740c"


def outline(ax, weld, x0, colour, **k):
    """surfaces of plates, cap and root"""
    x = np.linspace(-40, 40, 1601)
    right = weld.right or weld.left
    u = np.clip((x - weld.cap[0]) / (weld.cap[1] - weld.cap[0]), 0, 1)
    v = np.clip((x - weld.root[0]) / (weld.root[1] - weld.root[0]), 0, 1)
    ax.plot(x - x0, weld.step * u - 4 * weld.cap[2] * u * (1 - u), color=colour, **k)
    ax.plot(x - x0, weld.left + (weld.step + right - weld.left) * v + 4 * weld.root[2] * v * (1 - v), color=colour, **k)


def image():
    names = ["w12_wrong_papers", "w02_root_toe", "w09_pores_only"]
    titles = ["a crack", "a crack at the root", "no crack, five pores"]
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.2), layout="constrained")
    for name, title, ax in zip(names, titles, axes):
        weld, probes = ALL[name]
        with tempfile.TemporaryDirectory() as tmp:
            write_case(name, Path(tmp), ROOT / "tests")
            bench = fc.Bench(tmp)
        bench.take(bench.join()[0])
        x0 = probes.x[0]
        centre = np.mean(weld.root[:2]) - x0
        x, z = np.arange(centre - 9.5, centre + 9.5, 0.1), np.arange(1.0, 21.5, 0.1)
        X, Z = (g.ravel() for g in np.meshgrid(x, z, indexing="ij"))
        picture = 0
        for side, probe in enumerate(bench.probes):  # shear waves straight to the point and straight back
            place = (bench.x, 0.0) if side == 0 else (bench.gap + bench.x, bench.step)
            t = np.hypot(X[None] - place[0][:, None], Z[None] - place[1]) / bench.ct
            alive = bench.gain[probe] != 0
            total = sum(bench.at(probe[i], probe[j], t[i] + t[j]) for i in range(bench.n) for j in range(bench.n) if i != j and alive[i] and alive[j])
            picture = np.maximum(picture, np.abs(total) / alive.sum() ** 2)
        picture = picture.reshape(len(x), len(z))
        deep = max(weld.left, weld.step + (weld.right or weld.left))
        inside = (z > 2.5) & (z < deep - 0.5)
        level = 20 * np.log10(picture / picture[:, inside].max() + 1e-9)
        m = ax.imshow(level.T, extent=[x[0], x[-1], z[-1], z[0]], cmap="magma", vmin=-20, vmax=0, aspect="equal", interpolation="bilinear")
        outline(ax, weld, x0, "white", lw=1)
        for (xa, za), (xb, zb) in weld.cracks:
            ax.plot([xa - x0, xb - x0], [za, zb], color="#3fd0ff", lw=1.6)
        for a, b, d in weld.pores:
            ax.add_patch(plt.Circle((a - x0, b), d / 2, fill=False, ec="#3fd0ff", lw=1.2))
        ax.set(xlim=(x[0], x[-1]), ylim=(21.5, -2.0), title=title, xlabel="x (mm)")
        ax.set_facecolor("#30343a")
    axes[0].set_ylabel("depth z (mm)")
    bar = fig.colorbar(m, ax=axes, shrink=0.82, pad=0.01)
    bar.set_label("brightness (dB)")
    fig.savefig(ROOT / "docs" / "usual_image.png")
    print("docs/usual_image.png")


def theory():
    import check_theory as ct
    from types import SimpleNamespace
    from weld import DENSITY, Weld, pulse, record

    shot, crack = 11, ct.CRACKS["leaning by 13 degrees"]
    probes = ct.PROBES
    bare, dt, _ = record(Weld(ct.THICK, **ct.FLAT), probes, 24.0, shots=[shot])
    echo, _, _ = record(Weld(ct.THICK, cracks=(crack,), **ct.FLAT), probes, 24.0, shots=[shot])
    echo = (echo - bare)[0].astype(float)
    t = np.arange(echo.shape[-1]) * dt
    f = np.linspace(1.0, 6.2, 210)
    fine = pulse(dt / 8, 3.0, probes.frequency, probes.bandwidth)
    load = np.exp(-2j * np.pi * f[:, None] * np.arange(len(fine))[None] * dt / 8) @ fine * dt / 8 / (DENSITY * ct.CT**2)
    x = probes.x - probes.x[0]
    zero = np.zeros(24)
    world = fc.World(1.0024 * ct.CL, 1.0014 * ct.CT, x, zero, zero + ct.THICK, probes.width)
    model = fc.CrackModel(SimpleNamespace(world=world, i=zero.astype(int) + shot, j=np.arange(24), f=f, pulse=load, bench=SimpleNamespace(x=x[:12])))
    calculated = (model.spectra([(p - probes.x[0], z) for p, z in crack]) @ np.exp(2j * np.pi * f[:, None] * t[None]) * (f[1] - f[0]) * 2).real
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.6), sharey=True, layout="constrained")
    top = 0.35 * np.abs(echo[:, t < 13.5]).max()
    for ax, data, title in zip(axes, (echo, calculated, echo - calculated), ("wave simulation", "theory, nothing fitted", "difference")):
        ax.imshow(data.T, extent=[0.5, 24.5, t[-1] - 0.4, -0.4], aspect="auto", cmap="RdBu_r", vmin=-top, vmax=top, interpolation="bilinear")
        ax.set(xlabel="receiving element", title=title, ylim=(13.0, 3.0), xticks=[1, 6, 12, 18, 24])
        ax.axvline(12.5, color="#9aa0a6", lw=0.8)
    axes[0].set_ylabel("time after the pulse (µs)")
    axes[0].text(6.5, 3.5, "left probe", ha="center", va="center", fontsize=8, color=INK)
    axes[0].text(18.5, 3.5, "right probe", ha="center", va="center", fontsize=8, color=INK)
    fig.savefig(ROOT / "docs" / "theory.png")
    print("docs/theory.png")


def accuracy():
    from check import TOLERANCE

    results = {f.stem: json.loads(f.read_text())["reference"]["errors_mm"] for f in sorted((ROOT / "results").rglob("w*.json"))}
    fig, ax = plt.subplots(figsize=(8.8, 2.5), layout="constrained")
    names = list(HIDDEN)
    for k, name in enumerate(names):
        e = results[name]
        if e:
            ax.plot([k] * len(e), e, "o", color=FOUND, ms=6, mec="white", mew=0.8, zorder=3)
        else:
            ax.text(k, 0.015, "none", ha="center", va="bottom", fontsize=8, color="#6b6b6b")
    ax.axhline(TOLERANCE, color=INK, lw=1)
    ax.text(len(names) - 0.4, TOLERANCE + 0.012, "allowed", ha="right", va="bottom", fontsize=8, color=INK)
    ax.set(xlim=(-0.6, len(names) - 0.4), ylim=(0, TOLERANCE + 0.07), ylabel="tips off by (mm)", yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xticks(range(len(names)), [n.split("_")[0] for n in names])
    ax.grid(axis="y", color="#e4e6e8", lw=0.7)
    ax.set_axisbelow(True)
    fig.savefig(ROOT / "docs" / "accuracy.svg", metadata={"Date": None})
    print("docs/accuracy.svg")


if __name__ == "__main__":
    for what in sys.argv[1:] or ["image", "theory", "accuracy"]:
        {"image": image, "theory": theory, "accuracy": accuracy}[what]()
