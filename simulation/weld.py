"""A butt weld between two plates in cross-section, and what two rows of ultrasonic elements record on it.

Lengths in mm, times in microseconds, frequencies in MHz, speeds in mm/us. x runs along the plates with 0 in
the middle of the weld, z downwards from the scan surface of the left plate.
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np

import wave

DENSITY = 7.85
SPONGE = 7.0  # absorbing ends of the plates


@dataclass(frozen=True)
class Weld:
    left: float  # thickness of the left plate
    right: float | None = None  # thickness of the right plate, if it is another
    step: float = 0.0  # how much deeper the scan surface of the right plate lies
    cap: tuple = (-8.0, 8.0, 1.5)  # toes and height of the reinforcement on top
    root: tuple = (-2.0, 2.0, 1.0)  # toes and height of the root, negative if it is hollow
    undercut: tuple = ()  # (toe of the cap, "left" or "right", depth)
    cl: float = 5.92
    ct: float = 3.24
    slower: float = 0.0  # how much slower the weld metal is, as a fraction
    grain: tuple = (0.6, 0.12, 1.2, 0.2)  # scatter of the speeds in % and size of the grains: plates, weld metal
    cracks: tuple = ()  # each a pair of points (x, z)
    pores: tuple = ()  # (x, z, diameter)
    laminations: tuple = ()  # (x from, x to, z)
    seed: int = 0


@dataclass(frozen=True)
class Probes:
    left: float  # centre of the element of the left probe next to the weld
    right: float | None  # the same of the right probe, None if there is none
    count: int = 12
    pitch: float = 1.2
    frequency: float = 3.5
    bandwidth: float = 0.7

    @property
    def x(self):
        a = self.left - self.pitch * np.arange(self.count)[::-1]
        return a if self.right is None else np.concatenate([a, self.right + self.pitch * np.arange(self.count)])

    @property
    def width(self):
        return 0.4 * self.pitch


def smooth_noise(shape, size, h, rng):
    n = max(1, int(np.ceil(3 * size / h)))
    k = np.exp(-((np.arange(-n, n + 1) * h / size) ** 2))
    k /= np.sqrt((k**2).sum())
    g = rng.standard_normal(shape)
    for axis in (0, 1):
        g = np.apply_along_axis(lambda a: np.convolve(a, k, "same"), axis, g)
    return g


class Model:
    """The weld on the grid of the wave program. An element is eight cells wide."""

    def __init__(self, weld: Weld, probes: Probes):
        self.weld, self.probes = weld, probes
        h = self.h = probes.width / 8
        right = weld.left if weld.right is None else weld.right
        ends = [probes.x[0], probes.x[-1] if probes.right is not None else max(12.0, weld.cap[1] + 4)]
        above = max(weld.cap[2], weld.cap[2] - weld.step, 0) + 6 * h
        below = max(weld.left, weld.step + right) + max(weld.root[2], 0) + 6 * h
        x0 = np.floor((ends[0] - 1.0 - SPONGE) / h) * h
        x1 = np.ceil((ends[1] + 1.0 + SPONGE) / h) * h
        z0 = -np.ceil(above / h) * h
        self.x = x0 + (np.arange(int(round((x1 - x0) / h))) + 0.5) * h
        self.z = z0 + (np.arange(int(round((below - z0) / h))) + 0.5) * h
        X, Z = np.meshgrid(self.x, self.z, indexing="ij")
        self.solid = self.shape(X, Z, right)
        inside = self.weld_metal(X, Z, right)
        rng = np.random.default_rng(weld.seed)
        s1, d1, s2, d2 = weld.grain
        scatter = 1 + np.where(inside, s2 / 100 * smooth_noise(X.shape, d2, h, rng), s1 / 100 * smooth_noise(X.shape, d1, h, rng))
        scatter = np.where(inside, scatter * (1 - weld.slower), scatter)
        self.section = wave.Section(self.solid, weld.cl * scatter, weld.ct * scatter, np.full(X.shape, DENSITY), h, SPONGE)

    def shape(self, X, Z, right):
        w = self.weld
        (cl, cr, cap), (rl, rr, root) = w.cap, w.root
        u = np.clip((X - cl) / (cr - cl), 0, 1)
        v = np.clip((X - rl) / (rr - rl), 0, 1)
        outer = w.step * u - 4 * cap * u * (1 - u)
        inner = w.left + (w.step + right - w.left) * v + 4 * root * v * (1 - v)
        solid = (Z > outer) & (Z < inner)
        for x, side, depth in w.undercut:
            level = 0.0 if side == "left" else w.step
            solid &= ~(((X - x) / 0.5) ** 2 + ((Z - level) / depth) ** 2 < 1)
        for (xa, za), (xb, zb) in w.cracks:
            solid &= ~self.slit(X, Z, xa, za, xb, zb)
        for a, b, z in w.laminations:
            solid &= ~self.slit(X, Z, a, z, b, z)
        for x, z, d in w.pores:
            solid &= ~((X - x) ** 2 + (Z - z) ** 2 < d * d / 4)
        return solid

    def slit(self, X, Z, xa, za, xb, zb):
        """The cells of a crack: a chain one cell wide. The waves see its ends a cell and a half further out than the
        centres of its last cells, so it is drawn shorter by as much."""
        length = np.hypot(xb - xa, zb - za)
        ux, uz = (xb - xa) / length, (zb - za) / length
        along, off = (X - xa) * ux + (Z - za) * uz, np.abs((Z - za) * ux - (X - xa) * uz)
        return (along > self.h) & (along < length - self.h) & (off <= self.h / 2 * max(abs(ux), abs(uz)) + 1e-9)

    def weld_metal(self, X, Z, right):
        w = self.weld
        bottom = (w.left + w.step + right) / 2
        t = np.clip(Z / bottom, 0, 1)
        return (X > w.cap[0] * (1 - t) + w.root[0] * t) & (X < w.cap[1] * (1 - t) + w.root[1] * t)

    def element(self, x):
        a = int(round((x - self.probes.width / 2 - (self.x[0] - self.h / 2)) / self.h))
        return np.arange(a, a + 8), np.full(8, 1.0)


def pulse(dt, duration, frequency, bandwidth):
    """The pressure under an element; the middle of the pulse is 1.4 periods after the start."""
    t = np.arange(int(np.ceil(duration / dt))) * dt - 1.4 / frequency
    width = 2 * np.sqrt(np.log(2)) / (np.pi * bandwidth * frequency)
    return np.exp(-((t / width) ** 2)) * np.cos(2 * np.pi * frequency * t)


def duration(weld: Weld, probes: Probes) -> float:
    """Long enough for shear waves from one probe by the back wall to the other, and from either probe to a crack and back."""
    deep = max(weld.left, weld.step + (weld.right or weld.left))
    return max(np.hypot(0.85 * np.ptp(probes.x), 2 * deep) / weld.ct, 1.12 * deep) + 3.6


def _shot(job):
    model, i, signal, every = job
    elements = [model.element(x) for x in model.probes.x]
    return model.section.run((elements[i][0], elements[i][1]), [(c, v / len(c)) for c, v in elements], signal, every)


def record(weld: Weld, probes: Probes, length: float | None = None, processes=2, every=4, shots=None):
    """[transmitter, receiver, sample] of surface velocities, the time step, and the time of the middle of the pulse."""
    model = Model(weld, probes)
    signal = pulse(model.section.dt, length or duration(weld, probes), probes.frequency, probes.bandwidth)
    jobs = [(model, i, signal, every) for i in (range(len(probes.x)) if shots is None else shots)]
    wave.library()  # compiled once, before the processes start
    with Pool(processes) as pool:
        out = pool.map(_shot, jobs, chunksize=1)
    return np.array(out), model.section.dt * every, 1.4 / probes.frequency
