"""Finds the cracks in a butt weld from what two rows of ultrasonic elements recorded on it.

    python find_cracks.py CASE_DIR OUTPUT.json

1. Channels: which are dead, plugged into each other's place, reversed, how sensitive is each (Recording).
2. Calibration: time of the pulse, wave speeds, thickness from the echoes that depend only on the distance of two
   elements of one probe; shape of the pulse from the first echo of the back wall (Bench).
3. Place of the second probe: the wave that runs straight across the weld, and the reflections of either back wall
   (Bench.join). If several places fit, the cracks decide.
4. Everything the bare plates explain is taken out of the recording (Evidence, Quiet).
5. A matched filter looks for short straight pieces of crack at every place and in every direction (Search). From the
   best pieces the whole crack is climbed to with the full echo of a crack: all waves, the back wall as a mirror, and
   the opening of the crack from an integral equation (CrackModel, stretch, settle).
6. What is found is subtracted and the search goes on (Hunt). Pieces of the root, pores and laminations are found the
   same way; they are too short or lie too flat to be cracks and are not reported.

Lengths in mm, times in microseconds. x runs from the first element of the left probe, z down from its surface.
Fields are complex amplitudes for e^{+iwt}, so a wave that travels a distance r carries e^{-ikr}.
"""

import json
import sys
from pathlib import Path

import numpy as np

pi = np.pi


# --- signals -------------------------------------------------------------------------------------------------------
def analytic(x, up=1):
    """analytic signal along the last axis, up times as many samples"""
    n = x.shape[-1]
    spectrum = np.fft.fft(x, axis=-1)
    out = np.zeros(x.shape[:-1] + (n * up,), complex)
    out[..., 1 : n // 2] = 2 * spectrum[..., 1 : n // 2]
    return np.fft.ifft(out, axis=-1) * up


def bandpass(x, rate, low, high):
    n = x.shape[-1]
    f = np.fft.rfftfreq(n, 1 / rate)
    edge = 0.25 * low
    gain = np.clip((f - low + edge) / edge, 0, 1) * np.clip((high + edge - f) / edge, 0, 1)
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * np.sin(gain * pi / 2) ** 2, n, axis=-1)


def climb(f, x, step, rounds=60, tol=1e-3):
    """maximises f from x: a parabola along every coordinate, then along the way walked, with shrinking steps"""
    x, step = np.array(x, float), np.array(step, float)
    best, first = f(x), step.copy()
    for _ in range(rounds):
        old = x.copy()
        for k in range(len(x)):
            e = np.zeros(len(x))
            e[k] = step[k]
            a, b = f(x - e), f(x + e)
            curve = a + b - 2 * best
            t = np.clip(0.5 * (a - b) / curve, -1, 1) if curve < 0 else (1.0 if b > a else -1.0)
            trial = x + t * e
            for u, w in ((f(trial), trial), (a, x - e), (b, x + e)):
                if u > best:
                    best, x = u, w
        d = x - old
        if np.any(d):
            v = f(x + d)
            if v > best:
                best, x = v, x + d
        if np.all(np.abs(x - old) < 0.5 * step):
            step = step * 0.5
        if np.all(step < tol * first):
            break
    return x, best


# --- waves in steel ------------------------------------------------------------------------------------------------
def rayleigh_speed(cl, ct):
    lo, hi = 0.80 * ct, 0.9999 * ct
    for _ in range(50):
        c = (lo + hi) / 2
        r = (2 - (c / ct) ** 2) ** 2 - 4 * np.sqrt(1 - (c / cl) ** 2) * np.sqrt(1 - (c / ct) ** 2)
        lo, hi = (c, hi) if r < 0 else (lo, c)
    return (lo + hi) / 2


def shear_from_surface(cr, cl):
    """the shear speed for which the surface wave has speed cr"""
    lo, hi = cr, 1.2 * cr
    for _ in range(40):
        ct = (lo + hi) / 2
        lo, hi = (ct, hi) if rayleigh_speed(cl, ct) < cr else (lo, ct)
    return ct


def load(sine, kind, cl, ct):
    """far field of a unit normal line load on the surface of a half-space (w = 1, shear modulus 1): displacement times
    sqrt(distance) times e^{ikr}, along the ray for "L", across it (cos, -sin) for "T"; it goes as w^-1/2"""
    kl, kt = 1 / cl, 1 / ct
    k = kl if kind == "L" else kt
    q = k * sine
    al, be = np.sqrt(q * q - kl * kl + 0j), np.sqrt(q * q - kt * kt + 0j)
    r = (2 * q * q - kt * kt) ** 2 - 4 * q * q * al * be
    front = k * np.sqrt(k / (2 * pi)) * np.sqrt(np.maximum(1 - sine**2, 0)) * np.exp(1j * pi / 4)
    return front * (1j * (2 * q * q - kt * kt) / r if kind == "L" else 2 * q * al / r)


def reflection(sine, kind, cl, ct):
    """displacement coefficients at a free surface below the wave: {"L": .., "T": ..}; the shear polarisation of a
    direction n is (n_z, -n_x)"""
    kl, kt = 1 / cl, 1 / ct
    q = (kl if kind == "L" else kt) * sine
    down_l, down_t = np.sqrt(1 - (q / kl) ** 2 + 0j), np.sqrt(1 - (q / kt) ** 2 + 0j)
    down_l, down_t = np.where(down_l.imag > 0, -down_l, down_l), np.where(down_t.imag > 0, -down_t, down_t)
    lam = (kt / kl) ** 2 - 2

    def stress(wave, sign):
        if wave == "L":
            nx, nz = q / kl, sign * down_l
            return kl * (lam + 2 * nz**2), kl * 2 * nx * nz
        nx, nz = q / kt, sign * down_t
        return kt * 2 * nz * -nx, kt * (nx * -nx + nz * nz)

    (a, b), (c, d), (e, f) = stress(kind, 1), stress("L", -1), stress("T", -1)
    det = c * f - d * e
    return {"L": (-a * f + b * e) / det, "T": (-c * b + d * a) / det}


def line_response(kind, cl, ct):
    """amplitude of the wave that a unit line force along its polarisation sends out, times sqrt(distance w)"""
    c = cl if kind == "L" else ct
    return -1j / 4 * np.sqrt(2 * c / pi) * np.exp(1j * pi / 4) * (ct / c) ** 2


def mirror_echo(kind, dx, dz, cl, ct):
    """echo of a flat back wall over a horizontal distance dx and a total depth dz: amplitude without travel time,
    width of the elements and w^1/2"""
    way = np.hypot(dx, dz)
    s = np.abs(dx) / way
    f = load(s, kind, cl, ct)
    sign = -1 if kind == "L" else 1  # the receiver sees the wave from the other side: odd for shear
    return sign * 1j * f * f * reflection(s, kind, cl, ct)[kind] / line_response(kind, cl, ct) / np.sqrt(way)


def bend(dx, down, up, ca, cb):
    """where a wave that comes down with speed ca and leaves with cb meets the back wall: distance from its start"""
    lo, hi = np.minimum(0, dx), np.maximum(0, dx)
    x = dx * down / (down + up)
    for _ in range(8):  # Newton on the law of refraction
        r1, r2 = np.sqrt(x * x + down * down), np.sqrt((dx - x) ** 2 + up * up)
        miss = x / (r1 * ca) - (dx - x) / (r2 * cb)
        x = np.clip(x - miss / (down * down / (r1**3 * ca) + up * up / (r2**3 * cb)), lo, hi)
    return x


# --- the recording -------------------------------------------------------------------------------------------------
class Recording:
    """the traces, with every channel in its place and known sensitivity"""

    def __init__(self, folder):
        folder = Path(folder)
        self.papers = p = json.loads((folder / "inspection.json").read_text())
        self.rate, self.f0 = float(p["sampling_rate_mhz"]), float(p["frequency_mhz"])
        self.n, self.pitch, self.width = int(p["elements_per_probe"]), p["pitch_mm"], p["element_width_mm"]
        self.count = self.n * (1 if p["gap_mm"] is None else 2)
        raw = np.fromfile(folder / "recording.bin", "<i2").reshape(self.count, self.count, -1).astype(float)
        clipped = np.abs(raw) >= 32767
        ring = int(round(1.2 / self.f0 * self.rate))  # the filter spreads the damage of a clipped sample
        total = np.cumsum(np.concatenate([np.zeros(raw.shape[:2] + (ring + 1,)), clipped, np.zeros(raw.shape[:2] + (ring,))], -1), -1)
        self.clipped = total[..., 2 * ring + 1 :] - total[..., : -2 * ring - 1] > 0.5
        self.data = bandpass(raw - np.median(raw, axis=-1, keepdims=True), self.rate, 0.4 * self.f0, 1.7 * self.f0)
        self.probes = [np.arange(self.n)] + ([np.arange(self.n, 2 * self.n)] if self.count > self.n else [])
        self.x = np.arange(self.n) * self.pitch
        self.repair()

    def repair(self):
        """dead channels, exchanged cables and wires, sensitivities: all from the waves that stay in one plate"""
        self.gain = np.ones(self.count)
        order = np.arange(self.count)
        for probe in self.probes:
            d = self.data[np.ix_(probe, probe)]
            level = np.sqrt((d**2).mean(-1))
            np.fill_diagonal(level, np.nan)
            level = np.nanmedian(level, axis=1)
            alive = level > 0.08 * np.median(level)
            self.gain[probe[~alive]] = 0
            last = int((1.5 + 1.15 * self.n * self.pitch / (0.9 * 3.0)) * self.rate) + int(self.rate)
            peak = np.abs(analytic(d))[..., :last].argmax(-1) / self.rate
            order[probe[self.places(peak, alive)]] = probe
        self.data = self.data[order][:, order]
        self.clipped = self.clipped[order][:, order]
        self.gain = self.gain[order]
        for probe in self.probes:
            self.sensitivities(probe)

    def places(self, peak, alive):
        """where every channel sits, from the travel times of the surface wave"""
        n = self.n
        i, j = np.nonzero(np.triu(np.ones((n, n), bool), 3) & alive[:, None] & alive[None, :])
        t = (peak[i, j] + peak[j, i]) / 2
        gap = (j - i) * self.pitch
        slope = np.median([np.median((t[gap > g + 3] - np.median(t[np.abs(gap - g) < 1e-6])) / (gap[gap > g + 3] - g)) for g in np.unique(gap)[:6]])
        start = np.median(t - gap * slope)
        cost = np.full((n, n), np.inf)
        for c in np.flatnonzero(alive):
            others = np.flatnonzero(alive & (np.arange(n) != c))
            measured = (peak[c, others] + peak[others, c]) / 2
            for m in range(n):
                away = np.abs(m - others)
                use = away >= 2
                cost[c, m] = np.median(np.abs(measured[use] - start - away[use] * self.pitch * slope))
        place = np.arange(n)
        best = cost.argmin(1)
        for c in np.flatnonzero(alive):
            if best[c] != c and cost[c, c] > 3 * cost[c, best[c]] + 0.05:
                place[c] = best[c]
        # a cable exchanged with that of a dead channel leaves that one unexplained
        missing = sorted(set(range(n)) - set(place))
        double = [c for c in np.flatnonzero(~alive) if (place == place[c]).sum() > 1]
        for c, m in zip(double, missing):
            place[c] = m
        return place if len(set(place)) == n else np.arange(n)

    def sensitivities(self, probe):
        """gains with sign: every trace against the median of all traces over the same distance"""
        d = self.data[np.ix_(probe, probe)]
        alive = self.gain[probe] != 0
        n = self.n
        window = slice(0, int((2.0 + n * self.pitch / 2.8) * self.rate))
        w = d[..., window]
        good = ~self.clipped[np.ix_(probe, probe)][..., window]
        sign, size = np.ones(n), np.zeros(n)
        for _ in range(4):
            g = sign * np.exp(-size)
            mean = self.along(w * g[:, None, None] * g[None, :, None], alive)
            c, a = np.zeros((n, n)), np.full((n, n), np.nan)
            for i, j in np.argwhere(alive[:, None] & alive[None] & ~np.eye(n, dtype=bool)):
                m, q = mean[abs(i - j)], good[i, j]
                if abs(i - j) <= n - 5 and q.sum() > 40:
                    both, mm = (w[i, j] * m)[q].sum(), (m[q] ** 2).sum()
                    c[i, j] = both / np.sqrt((w[i, j][q] ** 2).sum() * mm + 1e-30)
                    a[i, j] = np.log(abs(both) / (mm + 1e-30) + 1e-30)
            v = sign * alive
            for _ in range(50):
                v = c @ v
                v /= np.abs(v).max()
            sign = np.where(v < 0, -1.0, 1.0)
            if sign.sum() < 0:
                sign = -sign
            g = np.zeros(n)  # log gains: a_ij = g_i + g_j
            for _ in range(30):
                b = np.where(np.isnan(a).all(1)[:, None], 0.0, np.where(alive[None], a - g[None], np.nan))
                g = np.where(alive, np.nanmedian(b, axis=1), 0) * 0.5 + g * 0.5
            size = g - np.median(g[alive])
        self.gain[probe] = np.where(alive, sign * np.exp(size), 0)

    @staticmethod
    def along(d, alive):
        """median over all pairs of elements at the same distance"""
        n = len(alive)
        out = []
        for gap in range(n):
            pairs = [(i, i + gap) for i in range(n - gap) if alive[i] and alive[i + gap]]
            t = [d[i, j] for i, j in pairs] + ([d[j, i] for i, j in pairs] if gap else [])
            out.append(np.median(t, axis=0) if t else np.zeros(d.shape[-1]))
        return np.array(out)

    def corrected(self):
        g = np.where(self.gain == 0, 1, self.gain)
        d = self.data / g[:, None, None] / g[None, :, None]
        d[self.gain == 0] = 0
        d[:, self.gain == 0] = 0
        return d


# --- calibration ---------------------------------------------------------------------------------------------------
class Echoes:
    """the echoes under one probe that depend on the distance of the elements only: samples [distance, time]"""

    def __init__(self, recording, probe, corrected):
        alive = recording.gain[probe] != 0
        self.up = 4
        self.rate = recording.rate * self.up
        self.d = np.arange(recording.n) * recording.pitch
        self.a = analytic(recording.along(corrected[np.ix_(probe, probe)], alive), self.up)
        pairs = np.array([sum(alive[i] and alive[i + g] for i in range(recording.n - g)) for g in range(recording.n)])
        self.w = np.sqrt(pairs / recording.n)

    def stack(self, times, use):
        """size of the coherent sum along times[distance]"""
        q = times * self.rate
        k = np.clip(q.astype(int), 0, self.a.shape[1] - 2)
        r = np.arange(len(times))
        v = self.a[r, k] * (1 - q + k) + self.a[r, k + 1] * (q - k)
        return np.abs((v * self.w)[use].sum()) / np.sqrt((self.w[use] ** 2).sum())

    def calibrate(self, speeds, thickness):
        """time of the pulse, speeds and thickness: surface wave, first and second echo of the back wall"""
        cl0, ct0 = speeds["longitudinal"], speeds["shear"]
        d = self.d
        near, far, surface = d >= 0, d >= 0.35 * d[-1], d >= 0.2 * d[-1]
        run = lambda p: self.stack(p[0] + d / p[1], surface)
        start = max((run((t0, cr)), t0, cr) for cr in np.arange(0.965, 1.036, 0.005) * rayleigh_speed(cl0, ct0) for t0 in np.arange(0.1, 1.61, 0.02))
        (t0, cr), _ = climb(run, start[1:], (0.02, 0.01))

        # steels differ in density and stiffness but hardly in Poisson's ratio: the surface wave tells both speeds
        likely = cl0 * cr / rayleigh_speed(cl0, ct0)
        doubt = 0.02 * thickness + 0.35  # what lies beyond may be the second echo of a lamination

        def bulk(p):
            t0, cl, thick = p
            if abs(thick - thickness) > doubt:
                return 0.0
            v = self.stack(t0 + np.hypot(d, 2 * thick) / cl, near) + self.stack(t0 + np.hypot(d, 4 * thick) / cl, near)
            return v * np.exp(-(((cl / likely - 1) / 0.006) ** 2) / 2)

        deep = np.arange(thickness - doubt, thickness + doubt, 0.04)
        start = (0, likely, thickness)
        for cl in np.arange(0.99, 1.011, 0.005) * likely:
            v = np.array([bulk((t0, cl, t)) for t in deep])
            for k in range(3, len(deep) - 3):  # a peak, not the flank of one outside
                if v[k] > start[0] and v[k] == v[k - 3 : k + 4].max():
                    start = (v[k], cl, deep[k])
        (delay, cl, thick), _ = climb(bulk, (t0, start[1], start[2]), (0.02, 0.02, 0.05))
        self.delay, self.cl, self.thick, self.cr = delay, cl, thick, cr


class Bench(Recording):
    """a calibrated recording"""

    def __init__(self, folder):
        super().__init__(folder)
        c = self.corrected()
        self.echo = [Echoes(self, p, c) for p in self.probes]
        for e, thickness in zip(self.echo, self.papers["thickness_mm"]):
            e.calibrate(self.papers["speeds_mm_per_us"], thickness)
        self.delay, self.cl, self.cr = (float(np.mean([getattr(e, k) for e in self.echo])) for k in ("delay", "cl", "cr"))
        self.ct = shear_from_surface(self.cr, self.cl)
        # what an echo gives best is thickness over speed
        self.thick = [e.thick / e.cl * self.cl for e in self.echo]
        self.nfft = 2 * c.shape[-1]
        self.freq = np.fft.rfftfreq(self.nfft, 1 / self.rate)
        self.band = np.flatnonzero((self.freq > 0.45 * self.f0) & (self.freq < 1.55 * self.f0))
        self.pulse = self.find_pulse()
        self.compress(np.fft.rfft(c, self.nfft, axis=-1)[..., self.band])
        self.gap = self.step = 0.0

    def find_pulse(self):
        """spectrum of the pulse with its delay, in absolute units, from the first echo of the back walls"""
        f = self.freq[self.band]
        t = np.arange(self.data.shape[-1]) / self.rate
        top, bottom = 0, 0
        for e, thick in zip(self.echo, self.thick):
            use = e.d >= 0.4 * e.d[-1]
            use[-4:] = False
            way = np.hypot(e.d, 2 * thick)
            window = np.clip((0.9 + 1.5 / self.f0 - np.abs(t[None] - self.delay - way[:, None] / self.cl)) / 0.45, 0, 1)
            x = np.fft.rfft(e.a[:, :: e.up].real * np.sin(window * pi / 2) ** 2, self.nfft, axis=-1)[:, self.band]
            aperture = np.sinc(f[None] * self.width * (e.d / way / self.cl)[:, None]) ** 2
            m = mirror_echo("L", e.d, 2 * thick, self.cl, self.ct)[:, None] * np.sqrt(2 * pi * f)[None] * self.width * aperture
            m = m * np.exp(-2j * pi * f[None] * way[:, None] / self.cl)
            top, bottom = top + (np.conj(m) * x)[use].sum(0), bottom + (np.abs(m) ** 2)[use].sum(0)
        flat = top / bottom * np.exp(2j * pi * f * self.delay)  # smooth apart from the delay
        k = np.hanning(2 * int(0.12 * self.f0 / (f[1] - f[0])) + 3)
        m = len(k) // 2
        pad = np.concatenate([flat[m:0:-1], flat, flat[-2 : -m - 2 : -1]])
        return np.convolve(pad, k / k.sum(), "valid") * np.exp(-2j * pi * f * self.delay)

    def compress(self, spectrum):
        """analytic traces whose pulse is short, without phase, and begins at the instant of transmission"""
        size, f = np.abs(self.pulse), self.freq[self.band]
        shape = np.maximum(np.sin(pi * (f - f[0]) / (f[-1] - f[0])), 0) ** 0.7
        gain = np.conj(self.pulse) / (size**2 + (0.12 * size.max()) ** 2) * shape
        x = np.zeros(spectrum.shape[:2] + (self.nfft * 4,), complex)
        x[..., self.band] = spectrum * gain
        self.fine = (np.fft.ifft(x, axis=-1) * self.nfft * 4 / gain.size)[..., : self.data.shape[-1] * 4]
        self.finerate = self.rate * 4

    def at(self, i, j, t):
        """compressed trace of the pairs (i, j) at times t (arrays that broadcast)"""
        q = t * self.finerate
        k = np.clip(q.astype(int), 0, self.fine.shape[-1] - 2)
        return self.fine[i, j, k] * (1 - q + k) + self.fine[i, j, k + 1] * (q - k)

    # --- where the second probe is
    def first_wave(self, a, b):
        """gap from the longitudinal wave that runs straight across the weld, and its doubt. The phase is compared with
        the same wave within the probes; without a surface above it under the cap the wave is a little ahead"""
        turn = 0
        for p in self.probes:
            for g in range(max(3, self.n // 3), self.n - 1):
                for i in range(self.n - g):
                    if self.gain[p[i]] and self.gain[p[i + g]]:
                        turn = turn + self.at(p[i], p[i + g], np.array([self.x[g] / self.cl]))[0] * self.x[g] ** 1.5
        near = self.x[b - self.n] - self.x[a]
        paper = self.x[-1] + self.papers["gap_mm"]
        around = paper + np.arange(-2.2, 2.21, 0.1)
        total = []
        for g in around:
            v = self.at(a, b, (g + near) / self.cl) * (g + near) ** 1.5
            total.append(v.sum() / np.sqrt((np.abs(v) ** 2).sum() * len(v)))
        best = int(np.argmax(np.abs(total)))
        if abs(total[best]) < 0.88:  # something blocks the way below the surface
            return paper, 1.0
        off = np.angle(total[best] * np.conj(turn) * np.exp(1j * np.radians(38)))
        return float(around[best] - off / (2 * pi) * self.cl / self.f0), 0.3

    def join(self, keep=0.2, most=4):
        """possible places of the second probe (gap, step, longitudinal speed), best first, from the waves that either
        back wall reflects from one probe to the other"""
        a, b = np.meshgrid(self.probes[0], self.probes[1], indexing="ij")
        live = (self.gain[a] != 0) & (self.gain[b] != 0)
        a, b = a[live], b[live]
        xa, xb = self.x[a], self.x[b - self.n]
        self.speeds = np.linspace(0.98, 1.02, 41) * self.cl
        self.shear = np.array([shear_from_surface(self.cr, c) for c in self.speeds])
        self.thick0, self.cl0 = list(self.thick), self.cl
        gap0, doubt = self.first_wave(a, b)
        root = self.papers["root_mm"]

        def value(p):
            gap, step, cl = p
            ct = np.interp(cl, self.speeds, self.shear)
            ta, tb = (t * cl / self.cl0 for t in self.thick0)
            dx = gap + xb - xa
            q = []
            for level, depth, side in ((ta, 2 * ta - step, 0), (step + tb, step + 2 * tb, 1)):
                turn = xa + dx * level / depth
                use = turn < root[0] - 1.0 if side == 0 else turn > root[1] + 1.0
                if use.sum() < 4:
                    continue
                way = np.hypot(dx[use], depth)
                for kind, c in (("L", cl), ("T", ct)):
                    m = mirror_echo(kind, dx[use], depth, cl, ct)
                    v = self.at(a[use], b[use], way / c)
                    q.append((v * np.conj(m)).real.sum() / np.sqrt((np.abs(m) ** 2).sum() * ((np.abs(v) ** 2).sum() + 1e-30)))
            q = sum(q) / len(q) if len(q) < 4 else (sum(q) / 4 + (sum(q) - min(q)) / 3) / 2  # a crack may block one way
            return q - 0.02 * ((cl / self.cl0 - 1) / 0.004) ** 2 - 0.03 * ((gap - gap0) / doubt) ** 2

        grid = [
            (value((gap, step, cl)), gap, step, cl)
            for cl in self.cl0 * np.linspace(0.992, 1.008, 9)
            for gap in np.arange(gap0 - 2.4 * doubt, gap0 + 2.4 * doubt + 0.01, 0.15)
            for step in np.arange(-2.4, 2.41, 0.12)
        ]
        grid.sort(reverse=True)
        starts, ends = [], []
        for v, gap, step, cl in grid:
            if len(starts) >= 14 or v < 0.45 * grid[0][0]:
                break
            if all(abs(gap - s[0]) >= 0.4 or abs(step - s[1]) >= 0.3 for s in starts):
                starts.append((gap, step))
                ends.append(climb(value, (gap, step, cl), (0.08, 0.06, 0.01), rounds=25, tol=0.05)[::-1])
        ends.sort(key=lambda e: -e[0])
        places = []
        for v, p in ends:
            if v > ends[0][0] - keep and len(places) < most and all(abs(p[0] - o[0]) > 0.25 or abs(p[1] - o[1]) > 0.2 for o in places):
                places.append(tuple(p))
        return places

    def take(self, place):
        self.gap, self.step, self.cl = place
        self.thick = [t * self.cl / self.cl0 for t in self.thick0]
        self.ct = float(np.interp(self.cl, self.speeds, self.shear))


# --- what the plates explain ---------------------------------------------------------------------------------------
class World:
    """where the elements and the surfaces are"""

    def __init__(self, cl, ct, xe, ze, back, width):
        self.cl, self.ct, self.width = cl, ct, width
        self.xe, self.ze, self.back = xe, ze, back

    def legs(self, px, pz):
        """all ways from the elements to points: (kind at the point, time, amplitude of the displacement at w = 1,
        direction x, z, slowness along the surface), each [element, point]"""
        cl, ct = self.cl, self.ct
        ze, back = self.ze[:, None], self.back[:, None]
        dx, dz = px[None] - self.xe[:, None], pz[None] - ze
        r = np.hypot(dx, dz)
        s = dx / r
        out = [(kind, r / c, load(s, kind, cl, ct) / np.sqrt(r), s, dz / r, s / c) for kind, c in (("L", cl), ("T", ct))]
        down, up = back - ze, np.maximum(back - pz[None], 0.05)
        seen = back > pz[None]  # the plate on this side may end above the point
        for a, ca in (("L", cl), ("T", ct)):
            for b, cb in (("L", cl), ("T", ct)):
                x = dx * down / (down + up) if a == b else bend(dx, down, up, ca, cb)
                r1, r2 = np.hypot(x, down), np.hypot(dx - x, up)
                s1 = x / r1
                s2 = np.clip(s1 * cb / ca, -0.9999, 0.9999)
                c1, c2 = down / r1, np.sqrt(1 - s2**2)
                spread = np.sqrt(r1 + r2 * (cb * c1**2) / (ca * c2**2))
                amp = seen * load(s1, a, cl, ct) / spread * reflection(s1, a, cl, ct)[b]
                out.append((b, r1 / ca + r2 / cb, amp, s2, -c2, s1 / ca))
        return out


class Evidence:
    """the recording without the echoes that depend only on the distance of two elements of one probe, as short complex
    series per pair of elements"""

    def __init__(self, bench: Bench):
        b = self.bench = bench
        n = b.n
        one = np.ones(n)
        if len(b.probes) > 1:
            xe, ze = np.concatenate([b.x, b.gap + b.x]), np.concatenate([0 * one, b.step * one])
            back = np.concatenate([b.thick[0] * one, (b.step + b.thick[1]) * one])
        else:
            xe, ze, back = b.x, 0 * one, b.thick[0] * one
        self.world = World(b.cl, b.ct, xe, ze, back, b.width)
        c = b.corrected()
        for p in b.probes:
            alive = b.gain[p] != 0
            block = c[np.ix_(p, p)]
            for d in range(n):
                i = np.arange(n - d)
                ok = alive[i] & alive[i + d]
                if ok.sum() >= min(5, n // 3):
                    mean = np.mean(np.concatenate([block[i[ok], i[ok] + d], block[i[ok] + d, i[ok]]]), axis=0)
                    block[i, i + d] -= mean
                    if d:
                        block[i + d, i] -= mean
            c[np.ix_(p, p)] = block
        c = (c + c.transpose(1, 0, 2)) / 2
        live = b.gain != 0
        i, j = np.nonzero(np.triu(np.ones((b.count, b.count), bool)))
        own = (i < n) == (j < n)
        # an element hears itself too loudly; far pairs of one probe are too few to know their common echoes
        keep = live[i] & live[j] & (i != j) & ~(own & (j - i > n - 1 - min(5, n // 3)))
        self.i, self.j = i[keep], j[keep]
        self.block = np.where(~own[keep], 2, (self.i >= n).astype(int))  # 0 left probe, 1 right probe, 2 across
        # echoes that come later went between the surfaces several times
        thick, far = float(np.mean(b.thick)), float(np.mean(np.abs(xe - np.mean(b.papers["root_mm"]))))
        self.end = min(max(1.1 * thick, 2.4 * np.hypot(far, thick) / b.ct), c.shape[-1] / b.rate - 0.5)
        c = c[..., : int((self.end + 2.5) * b.rate)]
        t = np.arange(c.shape[-1]) / b.rate
        self.t0, self.span = 2.0, t[-1] - 2.0
        self.k = int(np.ceil(0.92 * b.f0 * self.span))
        self.f = 0.54 * b.f0 + np.arange(self.k) / self.span
        wave = np.exp(-2j * pi * self.f[:, None] * t[None]) * (np.clip((t - self.t0) / 0.5, 0, 1) * np.clip((t[-1] - t) / 0.5, 0, 1))
        self.y = c[self.i, self.j] @ wave.T  # spectra [pair, frequency]
        fine = b.freq[b.band]
        still = b.pulse * np.exp(2j * pi * fine * b.delay)
        self.pulse = (np.interp(self.f, fine, still.real) + 1j * np.interp(self.f, fine, still.imag)) * np.exp(-2j * pi * self.f * b.delay)
        self.back_to_time = np.exp(2j * pi * self.f * self.t0)
        self.times = self.t0 + np.arange(self.k) * self.span / self.k
        g = np.minimum(np.abs(b.gain), 1)  # weak channels are noisy
        self.trust = np.minimum(g[self.i] * g[self.j], 1) ** 2

    def series(self, spectra):
        """complex envelopes [pair, instant] of spectra [pair, frequency]"""
        return np.fft.ifft(spectra * self.back_to_time, axis=-1)


class Quiet:
    """takes out what the bare plates explain with strengths of their own: echoes that depend on the distance only,
    surface waves thrown back by the toes of the cap or carried over it, and the reflections of the back wall across the
    weld, whose strength may change slowly along the wall. The model of a crack goes through the same mill"""

    def __init__(self, ev: Evidence, waves=6):
        self.ev = ev
        b, w = ev.bench, ev.world
        om = 2 * pi * ev.f
        x = w.xe
        self.groups, self.toes = [], []
        for block, side in ((0, 1), (1, -1)):
            q = np.flatnonzero(ev.block == block)
            if not len(q):
                continue
            gap = ev.j[q] - ev.i[q]
            self.groups += [q[gap == d] for d in np.unique(gap)]
            u = np.exp(1j * side * om[None] * (x[ev.i[q]] + x[ev.j[q]])[:, None] / b.cr)
            for d in np.unique(gap):
                u[gap == d] -= u[gap == d].mean(0)
            self.toes.append((q, u / np.sqrt((np.abs(u) ** 2).sum(0))))
        self.q = np.flatnonzero(ev.block == 2)
        if not len(self.q):
            return
        i, j = ev.i[self.q], ev.j[self.q]
        dx, step = x[j] - x[i], w.ze[j] - w.ze[i]
        self.over = np.exp(-1j * om[None] * dx[:, None] / b.cr) / np.sqrt(len(self.q))
        ta, tb = b.thick[0], b.thick[1]
        band = ((ev.f - b.f0) / (0.55 * b.f0))[None]
        columns = []

        def add(time, amp, slow_i, slow_j, turn):
            base = (amp * np.exp(-1j * om[:, None] * time)).T * np.sqrt(om)[None] * w.width * ev.pulse[None]
            base = base * np.sinc(om[None] * w.width * slow_i[:, None] / 2 / pi) * np.sinc(om[None] * w.width * slow_j[:, None] / 2 / pi)
            u = (turn - turn.min()) / (np.ptp(turn) + 1e-9)
            for k in range(waves):
                c = base * np.cos(pi * k * u)[:, None]
                columns.append(c)
                if k < waves // 2:
                    columns.append(c * band)

        def converted(down, up):
            """longitudinal down, shear up: time, amplitude, both sines, place of the reflection"""
            p = bend(dx, down, up, b.cl, b.ct)
            r1, r2 = np.hypot(p, down), np.hypot(dx - p, up)
            s1, s2 = p / r1, (dx - p) / r2
            spread = np.sqrt(r1 + r2 * b.ct * (1 - s1**2) / (b.cl * (1 - s2**2)))
            amp = 1j * load(s1, "L", b.cl, b.ct) * load(s2, "T", b.cl, b.ct) * reflection(s1, "L", b.cl, b.ct)["T"]
            return r1 / b.cl + r2 / b.ct, amp / line_response("T", b.cl, b.ct) / spread, s1, s2, p

        root = np.mean(b.papers["root_mm"])
        left = x[i] + dx * ta / (2 * ta - step) < root
        depth = np.where(left, 2 * ta - step, step + 2 * tb)
        level = np.where(left, ta, step + tb)
        way = np.hypot(dx, depth)
        for kind, c in (("L", b.cl), ("T", b.ct)):
            add(way / c, mirror_echo(kind, dx, depth, b.cl, b.ct), dx / way / c, dx / way / c, x[i] + dx * level / depth)
        t, amp, s1, s2, p = converted(level, level - step)
        add(t, amp, s1 / b.cl, s2 / b.ct, x[i] + p)
        t, amp, s1, s2, p = converted(level - step, level)
        add(t, amp, s2 / b.ct, s1 / b.cl, x[j] - p)
        straight = np.exp(-1j * om[None] * np.hypot(dx, step)[:, None] / b.cl) * ev.pulse[None]
        middle = x[i] + x[j]
        for c in (straight, straight * (dx / dx.mean() - 1)[:, None]):
            columns += [c, c * band, c * (middle / middle.mean() - 1)[:, None]]
        m = np.array([(c - self.over * (np.conj(self.over) * c).sum(0)).ravel() for c in columns]).T
        u, s, _ = np.linalg.svd(m / np.sqrt((np.abs(m) ** 2).sum(0)), full_matrices=False)
        self.basis = u[:, s > 1e-3 * s[0]]

    def __call__(self, y):
        y = y.copy()
        for g in self.groups:
            y[g] -= y[g].mean(0)
        for q, u in self.toes:
            y[q] -= u * (np.conj(u) * y[q]).sum(0)
        if len(self.q):
            v = y[self.q]
            v = (v - self.over * (np.conj(self.over) * v).sum(0)).ravel()
            y[self.q] = (v - self.basis @ (self.basis.conj().T @ v)).reshape(len(self.q), -1)
        return y


# --- the echo of a crack -------------------------------------------------------------------------------------------
def bessel(orders, x):
    """J_0 .. J_orders at x > 0 by downward recurrence"""
    top = int(max(orders, x.max()) + 30 + 2 * np.sqrt(max(orders, x.max())))
    a, b, total = np.zeros_like(x), np.full_like(x, 1e-30), np.zeros_like(x)
    out = np.zeros((orders + 1, len(x)))
    for m in range(top, 0, -1):
        a, b = b, 2 * m / x * b - a
        if m % 8 == 0:
            f = np.where(np.abs(b) > 1e50, 1e-50, 1.0)
            a, b, total = a * f, b * f, total * f
            out *= f
        if m - 1 <= orders:
            out[m - 1] = b
        if m % 2 == 1:
            total += b if m == 1 else 2 * b
    return out / total


_legendre = {}


def legendre(n):
    if n not in _legendre:
        _legendre[n] = np.polynomial.legendre.leggauss(n)
    return _legendre[n]


def compliance(kl, kt, a, n):
    """How a crack of half length a opens and slides under a traction, for wave numbers kl and kt and shear modulus 1.

    The opening is a sum of sqrt(1 - s^2) U_m(s), m < n. In the wave number q along the crack the traction is the
    Rayleigh function over 2 al kt^2 (opening) or 2 be kt^2 (sliding) times the opening. The part that grows like q is
    integrated by hand, the rest numerically with substitutions that take the roots out. Returns both inverse matrices"""
    static = 1 - (kl / kt) ** 2
    gap = kt * kt - kl * kl
    x, w = legendre(int(kt * a / 2) + 24)
    ph, w1 = (x + 1) * pi / 4, w * pi / 4
    s, c = np.sin(ph), np.cos(ph)
    q1, q2 = kl * s, np.sqrt(kl * kl + gap * s * s)
    reach = np.arccosh(max(3.0, 1.6 * (n + 25) / (a * kt)))
    x, w = legendre(int(kt * np.cosh(reach) * a / 2) + 30)
    u = (x + 1) * reach / 2
    q3 = kt * np.cosh(u)
    q = np.concatenate([q1, q2, q3])
    al = np.concatenate([1j * kl * c, np.sqrt(gap) * s + 0j, np.sqrt(q3 * q3 - kl * kl) + 0j])
    be = np.concatenate([1j * np.sqrt(kt * kt - q1 * q1), 1j * np.sqrt(gap) * c, kt * np.sinh(u) + 0j])
    wq = np.concatenate([kl * c * w1, gap * s * c / q2 * w1, kt * np.sinh(u) * w * reach / 2])
    r = (2 * q * q - kt * kt) ** 2 - 4 * q * q * al * be
    k = np.arange(n)
    f = bessel(n, q * a)[1 : n + 1] * (k + 1)[:, None] / (q * a)
    half = (k[None] - k[:, None]) // 2
    sign = np.where((k[:, None] + k) % 2 == 0, np.where(half % 2 == 0, 1.0, -1.0), 0.0)
    out = []
    for d in (al, be):
        z = a * a * pi * sign * ((f * (r / (2 * d * kt * kt) + static * q) * wq) @ f.T)
        z[k, k] -= pi / 2 * (k + 1) * static
        out.append(np.linalg.inv(z))
    return out


def tractions(leg, normal, cl, ct):
    """normal and shear traction per w^1/2 of a wave on a line, shear modulus 1"""
    kind, _, amp, nx, nz, _ = leg
    tx, tz = normal[1], -normal[0]
    along, across = nx * normal[0] + nz * normal[1], nx * tx + nz * tz
    if kind == "L":
        f = -1j / cl * amp
        return f * ((cl / ct) ** 2 - 2 + 2 * along**2), f * 2 * along * across
    p_n, p_t = nz * normal[0] - nx * normal[1], nz * tx - nx * tz
    f = -1j / ct * amp
    return f * 2 * along * p_n, f * (along * p_t + p_n * across)


class CrackModel:
    """echoes of straight cracks for the pairs and frequencies of the evidence"""

    step = 0.2

    def __init__(self, ev: Evidence):
        self.ev, self.world, self.om = ev, ev.world, 2 * pi * ev.f
        self.table = {}
        self.away = (ev.world.xe > ev.bench.x[-1] + 1e-6).astype(float)  # elements of the right probe

    def inverse(self, z):
        """compliance at kt a = z, between tabulated sizes"""
        def entry(m):
            if m not in self.table:
                size = m * self.step
                self.table[m] = compliance(self.world.ct / self.world.cl, 1.0, size, int(size) + 9)
            return self.table[m]

        m = int(z / self.step)
        u = z / self.step - m
        a, b = entry(m), entry(m + 1)
        size = min(int(z) + 8, a[0].shape[0], b[0].shape[0])
        return [p[:size, :size] * (1 - u) + q[:size, :size] * u for p, q in zip(a, b)]

    def spectra(self, tips, shift=(0.0, 0.0)):
        """[pair, frequency]; shift moves the right probe (gap, step). By reciprocity the echo is the traction of the
        receiver's wave times the opening under the transmitter's wave, summed along the crack"""
        (x1, z1), (x2, z2) = tips
        w, om = self.world, self.om
        a = max(np.hypot(x2 - x1, z2 - z1) / 2, 0.3)
        along = ((x2 - x1) / 2 / a, (z2 - z1) / 2 / a)
        normal = (-along[1], along[0])
        size = int(om[-1] / w.ct * a) + 8
        m = int(2.0 * om[-1] / w.ct * a) + 14
        th = pi * np.arange(1, m + 1) / (m + 1)
        xi, weight = np.cos(th), pi / (m + 1) * np.sin(th) ** 2
        basis = (a * weight[:, None] * np.sin(np.arange(1, size + 1)[None] * th[:, None]) / np.sin(th)[:, None]).astype(complex)
        if shift[0] or shift[1]:
            w = World(w.cl, w.ct, w.xe + shift[0] * self.away, w.ze + shift[1] * self.away, w.back + shift[1] * self.away, w.width)
        legs = w.legs((x1 + x2) / 2 + xi * a * along[0], (z1 + z2) / 2 + xi * a * along[1])
        time = np.array([leg[1] for leg in legs])
        half = w.width / 2 / pi * np.array([leg[5] for leg in legs])
        tn, ts = (np.array(t) for t in zip(*(tractions(leg, normal, w.cl, w.ct) for leg in legs)))
        phase, turn = np.exp(-1j * om[0] * time), np.exp(-1j * (om[1] - om[0]) * time)
        i, j = self.ev.i, self.ev.j
        out = np.empty((len(i), len(om)), complex)
        knot = 6  # the width of the elements acts smoothly: straight lines between every sixth frequency
        for q, v in enumerate(om):
            if q:
                phase *= turn
            if q % knot == 0:
                aperture = np.sinc(v * half)
                slope = (np.sinc((v + knot * (om[1] - om[0])) * half) - aperture) / knot
            wave = phase * (aperture + slope * (q % knot))
            zn, zs = self.inverse(v / w.ct * a)
            n = len(zn)
            bn, bs = (wave * tn).sum(0) @ basis[:, :n], (wave * ts).sum(0) @ basis[:, :n]
            out[:, q] = -1j * v * v * w.width * (bn @ zn @ bn.T + bs @ zs @ bs.T)[i, j]
        return out * self.ev.pulse


# --- cracks in the recording ---------------------------------------------------------------------------------------
def lenient(angle, free=np.radians(30)):
    """1 while a phase is small, then falls like a cosine: thin gaps and speeds that are 0.1 % off turn it a little"""
    return np.cos(np.maximum(np.abs(angle) - free, 0))


class Fit:
    """a crack against the recording: both go through Quiet, both are weighted with the power of what is left"""

    def __init__(self, ev: Evidence):
        self.ev, self.model, self.quiet = ev, CrackModel(ev), Quiet(ev)
        self.blocks = [ev.block == b for b in range(3)]
        n = ev.bench.count
        where = -np.ones((n, n), int)
        where[ev.i, ev.j] = np.arange(len(ev.i))
        self.next = []  # for every pair the neighbouring pairs of the same block
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                i, j = np.clip(ev.i + di, 0, n - 1), np.clip(ev.j + dj, 0, n - 1)
                k = where[np.minimum(i, j), np.maximum(i, j)]
                ok = (k >= 0) & (ev.block[k] == ev.block)
                self.next.append((ok, k[ok]))
        self.fade = np.clip(ev.end - ev.times + 0.5, 0, 1)
        self.first = self.y = ev.series(self.quiet(ev.y))
        self.weigh(self.y)

    def weigh(self, rest):
        p = np.abs(rest) ** 2
        total, count = np.zeros_like(p), np.zeros(len(p))
        for ok, k in self.next:
            total[ok] += p[k]
            count[ok] += 1
        c = np.cumsum(np.concatenate([np.zeros((len(p), 1)), total / count[:, None]], 1), 1)
        m = np.arange(p.shape[1])
        a, b = np.maximum(m - 1, 0), np.minimum(m + 2, len(m))
        p = (c[:, b] - c[:, a]) / (b - a)
        floor = np.ones(len(p))
        for q in self.blocks:
            if q.any():
                floor[q] = np.median(p[q])
        self.w = self.ev.trust[:, None] / (p + floor[:, None]) * self.fade[None]

    def echo(self, tips, shift=(0.0, 0.0)):
        return self.ev.series(self.quiet(self.model.spectra(tips, shift)))

    def gain(self, tips, shift=(0.0, 0.0), loose=False):
        """drop of the weighted misfit by a crack with one strength for all blocks of pairs and nearly the right phase
        in each; loose: any phase"""
        m = self.echo(tips, shift)
        a = c = 0
        for q in self.blocks:
            t = (self.w[q] * np.conj(m[q]) * self.y[q]).sum()
            a += abs(t) * (1 if loose else lenient(np.angle(t)))
            c += (self.w[q] * np.abs(m[q]) ** 2).sum()
        s = np.clip(a / (c + 1e-30), 0, 1.2)
        return 2 * s * a - s * s * c


def openness(slow, cl, ct):
    """opening and sliding of a long crack for unit traction with a slowness along the crack, over w"""
    sl, st = 1 / cl, 1 / ct
    al, be = np.sqrt(slow**2 - sl * sl + 0j), np.sqrt(slow**2 - st * st + 0j)
    r = (2 * slow**2 - st * st) ** 2 - 4 * slow**2 * al * be
    return 2 * al * st * st / r, 2 * be * st * st / r


class Search:
    """matched filter for short straight pieces of crack at every place and in every direction. A piece scatters like a
    part of an endless crack, every wave is plane across it"""

    def __init__(self, fit: Fit, length=2.0, grid=0.24, turns=16, below=1.6):
        self.fit, self.length = fit, length
        ev, w = fit.ev, fit.ev.world
        cap, root = ev.bench.papers["cap_mm"], ev.bench.papers["root_mm"]
        self.x = np.arange(min(cap[0], root[0]) - 2.0, max(cap[1], root[1]) + 2.0, grid)
        self.z = np.arange(below, w.back.max() - 0.4, grid)
        px, pz = (g.ravel() for g in np.meshgrid(self.x, self.z, indexing="ij"))
        self.angle = np.arange(turns) * pi / turns - pi / 2  # of the piece against the vertical
        legs = w.legs(px, pz)
        legs = [legs[k] for k in (0, 1, 2, 5)]  # L, T, L by the back wall, T by the back wall
        self.om = 2 * pi * ev.bench.f0
        self.time = np.array([leg[1] for leg in legs], np.float32)
        self.pull = np.empty((2, turns, len(legs), len(w.xe), len(px)), np.complex64)
        self.turn = np.empty((turns, len(legs), len(w.xe), len(px)), np.float32)  # half the phase along the piece
        for t, a in enumerate(self.angle):
            along = (np.sin(a), np.cos(a))
            for k, leg in enumerate(legs):
                s = (leg[3] * along[0] + leg[4] * along[1]) / (w.cl if leg[0] == "L" else w.ct)
                aperture = np.sinc(self.om * w.width * leg[5] / 2 / pi)
                for u, (pull, give) in enumerate(zip(tractions(leg, (-along[1], along[0]), w.cl, w.ct), openness(s, w.cl, w.ct))):
                    self.pull[u, t, k] = pull * np.sqrt(give) * aperture
                self.turn[t, k] = self.om * length / 2 * s
        self.sine, self.cosine = np.sin(self.turn), np.cos(self.turn)

    def pieces(self, count=40, apart=0.7, turn=3):
        """the strongest pieces that are not neighbours of stronger ones, as pairs of ends"""
        fit, ev = self.fit, self.fit.ev
        up = 8
        base = -2j * pi * ev.f * ev.world.width * ev.pulse
        pad = np.zeros((len(ev.i), ev.k * up), complex)
        pad[:, : ev.k] = np.fft.fft(fit.w * fit.y, axis=-1) * np.conj(base * ev.back_to_time) / ev.k
        t = np.arange(ev.k * up) * ev.span / (ev.k * up)
        c = (np.fft.ifft(pad, axis=-1) * ev.k * up * np.exp(2j * pi * ev.f[0] * t)).astype(np.complex64)
        c = np.concatenate([c, c[:, :1]], 1)
        weight = np.fft.ifft(np.fft.fft(fit.w, axis=-1) * np.conj(np.fft.fft(np.abs(np.fft.ifft(base)) ** 2)), axis=-1).real.astype(np.float32)
        top = np.zeros((len(self.angle), len(self.x) * len(self.z)), np.float32)
        energy = np.zeros_like(top)
        tiny = np.float32(1e-6)
        rate = np.float32(ev.k * up / ev.span)
        for q, (i, j) in enumerate(zip(ev.i, ev.j)):
            for a in range(len(self.time)):
                when = self.time[a, None, i] + self.time[:, j]  # [wave of j, place]
                k = when * rate
                m = k.astype(np.int32)
                k -= m
                m %= ev.k * up
                v = c[q][m]
                v += (c[q][m + 1] - v) * k
                wt = weight[q][((when - ev.t0) * ev.k / ev.span).astype(np.int32) % ev.k]
                for d in range(len(self.angle)):
                    f = self.pull[0, d, :, j] * self.pull[0, d, a, i]
                    f += self.pull[1, d, :, j] * self.pull[1, d, a, i]
                    s = self.sine[d, :, j] * self.cosine[d, a, i] + self.cosine[d, :, j] * self.sine[d, a, i]
                    s /= self.turn[d, :, j] + self.turn[d, a, i] + tiny  # a plane wave along the piece: sin(x) / x
                    x, y = f.real * s, f.imag * s
                    top[d] += (x * v.real + y * v.imag).sum(0)
                    energy[d] += ((x * x + y * y) * wt).sum(0)
        top, energy = self.length * top, self.length**2 * energy
        score = (np.maximum(top, 0) ** 2 / (energy + 0.02 * energy.max())).reshape(len(self.angle), len(self.x), len(self.z))
        out, n = [], len(self.angle)
        r = int(round(apart / (self.x[1] - self.x[0])))
        for _ in range(count):
            t, a, b = np.unravel_index(np.argmax(score), score.shape)
            if score[t, a, b] <= 0:
                break
            dx, dz = np.sin(self.angle[t]) * self.length / 2, np.cos(self.angle[t]) * self.length / 2
            out.append(((self.x[a] - dx, self.z[b] - dz), (self.x[a] + dx, self.z[b] + dz)))
            for d in range(-turn, turn + 1):
                score[(t + d) % n, max(0, a - r) : a + r + 1, max(0, b - r) : b + r + 1] = 0
        return out


def apart(tips, others):
    """smallest distance of two straight things"""
    u = np.linspace(0, 1, 41)[:, None]
    a, b = (np.array(t[0]) * (1 - u) + np.array(t[1]) * u for t in (tips, others))
    return np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)).min()


class Thing:
    """something straight that sends echoes back: a crack, or a part of the root, of a pore, of a lamination"""

    def __init__(self, tips, gain):
        self.tips, self.gain = tuple(sorted(tips, key=lambda p: p[1])), gain


class Hunt:
    """finds the things one after the other, the strongest first"""

    lean, rise = np.radians(58), 1.9  # a crack is steeper and reaches further from top to bottom than what is none
    weak, enough = 60.0, 100.0  # gain below which nothing is left to find; gain of a crack

    def __init__(self, bench: Bench, talk=False):
        self.bench, self.talk = bench, talk
        self.ev = Evidence(bench)
        self.fit = Fit(self.ev)
        self.search = Search(self.fit)
        self.things = []
        self.shift = (0.0, 0.0)

    def say(self, *a):
        if self.talk:
            print(*a, file=sys.stderr, flush=True)

    # --- the plates between the toes: straight lines
    def surface(self, x, back):
        w, (a, b) = self.ev.world, self.bench.papers["root_mm" if back else "cap_mm"]
        level = w.back if back else w.ze
        return float(np.interp(x, [a, b], [level[0], level[-1]]))

    def is_crack(self, tips):
        (xa, za), (xb, zb) = tips
        height = min(zb, self.surface(xb, True)) - max(za, self.surface(xa, False))
        return height > self.rise and np.arctan2(abs(xb - xa), abs(zb - za)) < self.lean

    # --- fits
    def stretch(self, tips, rounds=10):
        """from a piece to the whole thing: steps along and across the piece, any phase per block"""
        a, b = np.array(tips[0]), np.array(tips[1])
        u = (b - a) / np.hypot(*(b - a))
        n = np.array([-u[1], u[0]])
        far = float(self.ev.world.back.max()) + 0.5
        place = lambda p: (tuple(a + p[0] * u + p[1] * n), tuple(b + p[2] * u + p[3] * n))

        def value(p):
            s, t = place(p)
            if p[2] - p[0] < -1.2 or min(s[1], t[1]) < 0.3 or max(s[1], t[1]) > far:
                return -1.0
            return self.fit.gain((s, t), self.shift, loose=True)

        p, _ = climb(value, np.zeros(4), (0.7, 0.12, 0.7, 0.12), rounds=rounds, tol=0.15)
        return place(p)

    def settle(self, tips, free, rounds=6):
        """tips, and if free the place of the second probe, with the right phases: tips, shift, gain"""
        a, b = np.array(tips[0], float), np.array(tips[1], float)
        length = np.hypot(*(b - a))
        u = (b - a) / length
        n = np.array([-u[1], u[0]])
        far = float(self.ev.world.back.max()) + 0.5
        free = free and self.fit.blocks[2].any()
        place = lambda p: (tuple(a + p[0] * u + p[1] * n), tuple(b + p[2] * u + p[3] * n))

        def value(p):
            s, t = place(p)
            if p[2] - p[0] < 0.8 - length or min(s[1], t[1]) < 0.0 or max(s[1], t[1]) > far:
                return -1.0
            gap, step = p[4:] if free else self.shift
            return self.fit.gain((s, t), (gap, step)) - (gap / 0.25) ** 2 - (step / 0.15) ** 2

        p, v = climb(value, [0.0] * 4 + (list(self.shift) if free else []), (0.4, 0.1, 0.4, 0.1) + ((0.1, 0.06) if free else ()), rounds=rounds, tol=0.12)
        return place(p), tuple(p[4:]) if free else self.shift, v

    def whole(self, piece):
        """the whole thing around a piece"""
        q = self.stretch(piece)
        loose = self.fit.gain(q, self.shift, loose=True)
        if loose < self.weak:
            return q, self.shift, loose  # it can only get weaker
        return self.settle(q, free=not self.sure(), rounds=7)

    def next(self, tries=4):
        """the strongest things in what is left: (gain, tips, shift)"""
        ranked = sorted(((self.fit.gain(t, self.shift, loose=True), t) for t in self.search.pieces()), key=lambda r: -r[0])
        out = []
        for g, piece in ranked:
            if len(out) >= tries or out and g < 0.25 * ranked[0][0]:
                break
            if any(self.within(np.mean(piece, 0), o[1]) for o in out):
                continue
            tips, shift, v = self.whole(piece)
            out.append((v, tuple(sorted(tips, key=lambda p: p[1])), shift))
            self.say("    piece %.0f ->" % g, np.round(np.ravel(tips), 2).tolist(), "%.0f" % v, "crack" if self.is_crack(out[-1][1]) else "-")
        return out

    @staticmethod
    def within(m, tips, near=0.35):
        a, b = np.array(tips[0]), np.array(tips[1])
        length = np.hypot(*(b - a))
        u = (b - a) / length
        s, d = (m - a) @ u, abs((m - a) @ np.array([-u[1], u[0]]))
        return -0.3 < s < length + 0.3 and d < near

    # --- bookkeeping
    def sure(self):
        """the things that are cracks, the strongest first: only they are straight enough to place the second probe"""
        return sorted((t for t in self.things if self.is_crack(t.tips)), key=lambda t: -t.gain)

    def remove(self, but=None):
        """leaves in the fit the recording without the things, or without all but one; each has its own strength and
        phase in every block"""
        fit = self.fit
        echoes = [fit.echo(t.tips, self.shift) for t in self.things]
        rest, one = fit.first.copy(), fit.first.copy()
        for q in fit.blocks:
            if not q.any() or not echoes:
                continue
            r = np.sqrt(fit.w[q])
            m = np.array([(r * e[q]).ravel() for e in echoes]).T
            strength = np.linalg.lstsq(m, (r * fit.first[q]).ravel(), rcond=None)[0]
            for k, (s, e) in enumerate(zip(strength, echoes)):
                rest[q] -= s * e[q]
                if k != but:
                    one[q] -= s * e[q]
        fit.weigh(rest)
        fit.y = rest if but is None else one

    def polish(self, which):
        """things once more, each without the others; the strongest crack also places the second probe"""
        for t in which:
            self.remove(but=self.things.index(t))
            tips, self.shift, t.gain = self.settle(t.tips, free=t in self.sure()[:1], rounds=5)
            t.tips = tuple(sorted(tips, key=lambda p: p[1]))
        self.remove()
        self.say("  now", [(np.round(np.ravel(t.tips), 2).tolist(), round(t.gain), "crack" if self.is_crack(t.tips) else "-") for t in self.things], "shift", np.round(self.shift, 2).tolist())

    def join_up(self):
        """two things in one line that touch are one"""
        new = self.things[-1]
        for old in self.things[:-1]:
            (a, b), (c, d) = sorted((old.tips, new.tips), key=lambda t: t[0][1])
            u = np.subtract(d, a) / np.hypot(*np.subtract(d, a))
            off = max(abs(np.dot(np.subtract(p, a), (-u[1], u[0]))) for p in (b, c))
            if np.dot(np.subtract(c, b), u) < 1.0 and off < 0.35 and d[1] > b[1]:
                self.things.remove(old)
                new.tips = (a, d)
                return

    def run(self, first=None, most=6):
        while len(self.things) < most:
            found = first or self.next()
            first = None
            if not found:
                break
            if not any(v > self.weak and self.is_crack(tips) for v, tips, _ in found):
                break  # what is left is root, cap and pores
            v, tips, shift = max(found, key=lambda f: f[0])
            if self.is_crack(tips):
                self.shift = shift
            self.things.append(Thing(tips, v))
            self.join_up()
            self.remove()
            new = self.things[-1]
            self.polish([new] + [t for t in self.sure()[:1] if t is not new])
        self.polish(self.sure())
        return self.cracks()

    def cracks(self):
        out, sure = [], []
        for t in sorted(self.things, key=lambda t: -t.gain):
            # what touches a stronger crack makes up for the flaws of the model
            if self.is_crack(t.tips) and t.gain > self.enough and all(apart(t.tips, o.tips) > 1.2 for o in sure):
                sure.append(t)
                (xa, za), (xb, zb) = t.tips
                # the mouth of a crack is hard to see, but no tip inside the metal is closer to a surface than 3 mm
                if zb > self.surface(xb, True) - 1.5:
                    out.append({"tips": [[xa, za]], "breaks": "back"})
                elif za < self.surface(xa, False) + 1.5:
                    out.append({"tips": [[xb, zb]], "breaks": "scan"})
                else:
                    out.append({"tips": [[xa, za], [xb, zb]], "breaks": None})
        return out


def find_cracks(folder, talk=False):
    bench = Bench(folder)
    if len(bench.probes) == 1:
        return Hunt(bench, talk).run()
    places = bench.join()
    best = None
    for place in places:
        bench.take(place)
        hunt = Hunt(bench, talk)
        if len(places) == 1:
            return hunt.run()
        first = hunt.next(2)
        score = max((v if hunt.is_crack(tips) else 0.3 * v for v, tips, _ in first), default=0)
        hunt.say("  place", np.round(place, 3).tolist(), "%.0f" % score)
        if best is None or score > best[0]:
            best = score, place, hunt, first
    _, place, hunt, first = best
    bench.take(place)
    return hunt.run(first)


def main():
    cracks = find_cracks(sys.argv[1], talk="-v" in sys.argv)
    for c in cracks:
        c["tips"] = [[round(float(v), 3) for v in t] for t in c["tips"]]
    Path(sys.argv[2]).write_text(json.dumps({"cracks": cracks}, indent=2) + "\n")


if __name__ == "__main__":
    main()
