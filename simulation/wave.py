"""Builds wave.c and runs it: a solid section with voids, sources and receivers on its surface."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_lib = None


def library():
    global _lib
    if _lib is None:
        source = HERE / "wave.c"
        tag = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
        target = Path(tempfile.gettempdir()) / f"wave_{tag}.so"
        if not target.exists():
            part = target.with_suffix(f".{os.getpid()}")
            subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-mprefer-vector-width=512", "-shared", "-fPIC", "-o", str(part), str(source)], check=True)
            part.replace(target)
        _lib = ctypes.CDLL(str(target))
    return _lib


def _p(a, kind=ctypes.c_float):
    return a.ctypes.data_as(ctypes.POINTER(kind))


class Section:
    """A plane section on a grid. solid[i, k]: column i, row k; cl, ct in mm/us, rho in g/cm3, h in mm."""

    def __init__(self, solid, cl, ct, rho, h, sponge, cfl=0.9):
        pad = 4
        nx, nz = solid.shape[0] + 2 * pad, solid.shape[1] + 2 * pad
        nz = (nz + 15) // 16 * 16
        full = np.zeros((nx, nz), bool)
        full[pad:pad + solid.shape[0], pad:pad + solid.shape[1]] = solid
        full[:pad] = full[pad]
        full[-pad:] = full[-pad - 1]
        def grid(v):
            g = np.zeros((nx, nz), np.float64)
            g[pad:pad + solid.shape[0], pad:pad + solid.shape[1]] = v
            g[:pad] = g[pad]
            g[-pad:] = g[-pad - 1]
            return np.where(full, g, 0.0)
        cl, ct, rho = grid(cl), grid(ct), grid(rho)
        self.pad, self.nx, self.nz, self.h, self.solid = pad, nx, nz, h, full
        self.dt = cfl * h / (cl.max() * np.sqrt(2.0) * (9 / 8 + 1 / 24))
        q = self.dt / h
        mu = rho * ct**2
        l2m = rho * cl**2
        with np.errstate(divide="ignore"):
            four = 1 / mu[:-1, :-1] + 1 / mu[1:, :-1] + 1 / mu[:-1, 1:] + 1 / mu[1:, 1:]
        corner = np.zeros_like(mu)
        corner[:-1, :-1] = np.where(np.isfinite(four), 4 / np.where(np.isfinite(four), four, 1), 0)
        def light(a, b):
            total = a + b
            return np.where(total > 0, 2 / np.where(total > 0, total, 1), 0)
        bx, bz = np.zeros_like(rho), np.zeros_like(rho)
        bx[:-1] = light(rho[:-1], rho[1:])
        bz[:, :-1] = light(rho[:, :-1], rho[:, 1:])
        f = lambda a: np.ascontiguousarray(a, np.float32)
        self.bx, self.bz, self.l2m, self.lam, self.mu = f(bx * q), f(bz * q), f(l2m * q), f((l2m - 2 * mu) * q), f(corner * q)
        n = int(round(sponge / h))
        ramp = np.clip((n - np.arange(nx)) / max(n, 1), 0, 1)
        ramp = np.maximum(ramp, ramp[::-1])
        self.damp = f(np.exp(-3.0 * cl.max() / max(sponge, h) * ramp**3 * self.dt))
        void = ~full
        near = np.zeros_like(void)
        for a in range(-2, 3):
            for b in range(-2, 3):
                near |= np.roll(np.roll(void, a, 0), b, 1)
        # columns in which the surface is flat and the metal sound for a while: first and last solid row
        first, last = np.argmax(full, axis=1), nz - 1 - np.argmax(full[:, ::-1], axis=1)
        def flat(row, inwards):
            ok = np.ones(nx, bool)
            for a in range(-3, 4):
                ok &= np.roll(row, a) == row
                for b in range(6):
                    ok &= np.roll(full, a, 0)[np.arange(nx), row + b * inwards]
            ok[:4] = ok[-4:] = False
            return ok
        up, down = flat(first, 1), flat(last, -1)
        self.above, self.below = np.where(up, first, -1).astype(np.int32), np.where(down, last, -1).astype(np.int32)
        k = np.arange(nz)
        smooth = (up[:, None] & (k >= first[:, None] - 3) & (k <= first[:, None] + 1)) | (down[:, None] & (k <= last[:, None] + 3) & (k >= last[:, None] - 1))
        v = near & ((bx > 0) | (bz > 0)) & ~smooth
        s = near & ((l2m > 0) | (corner > 0)) & ~smooth
        self.vfirst, self.vnode = self._list(v)
        self.sfirst, self.snode = self._list(s)
        # row of the loaded node of the outer surface in every column: the first solid cell from above
        self.top = np.argmax(full, axis=1) - 1

    @staticmethod
    def _list(mask):
        mask = mask.copy()
        mask[:, :2] = mask[:, -2:] = False
        first = np.concatenate([[0], np.cumsum(mask.sum(1))]).astype(np.int32)
        return first, np.nonzero(mask)[1].astype(np.int32)

    def run(self, source, receivers, pulse, every, block=8, snapshots=(), top=None):
        """source: (columns, weights); receivers: list of (columns, weights); pulse: one value per step."""
        lib, top = library(), self.top if top is None else top
        nx, nz, nt = self.nx, self.nz, len(pulse)
        srow, sw = np.full(nx, -1, np.int32), np.zeros(nx, np.float32)
        c = np.asarray(source[0]) + self.pad
        srow[c], sw[c] = top[c], source[1]
        rrow, rch, rw = np.full(nx, -1, np.int32), np.zeros(nx, np.int32), np.zeros(nx, np.float32)
        for n, (columns, weights) in enumerate(receivers):
            c = np.asarray(columns) + self.pad
            rrow[c], rch[c], rw[c] = top[c], n, weights
        fields = [np.zeros((nx, nz), np.float32) for _ in range(5)]
        out = np.zeros(((nt - 1) // every + 1, len(receivers)), np.float32)
        keep = np.zeros(3 * nz + 16, np.float32)
        pulse = np.ascontiguousarray(pulse, np.float32)
        i32 = ctypes.c_int
        def go(start, count, blk):
            lib.wave_run(nx, nz, count, blk, _p(self.bx), _p(self.bz), _p(self.l2m), _p(self.lam), _p(self.mu), _p(self.damp),
                         _p(self.vfirst, i32), _p(self.vnode, i32), _p(self.sfirst, i32), _p(self.snode, i32), _p(self.above, i32), _p(self.below, i32), *[_p(a) for a in fields],
                         _p(pulse), _p(srow, i32), _p(sw), _p(rrow, i32), _p(rch, i32), _p(rw), len(receivers), every,
                         _p(out), _p(keep), start)
        shots, at = [], 0
        for s in snapshots:
            go(at, s - at, block)
            at = s
            shots.append((fields[0].copy(), fields[1].copy()))
        go(at, nt - at, block)
        return (out.T, shots) if snapshots else out.T
