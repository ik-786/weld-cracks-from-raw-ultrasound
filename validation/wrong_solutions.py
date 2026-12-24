"""Plausible but wrong programs, each one edit away from the reference solution.

Each is what a competent implementation looks like when it misses one property
of the waves, the plates, the probes or the flaws. scripts/run_local.py builds
every variant from solution/find_cracks.py and requires it to fail.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Wrong:
    name: str
    fixed: str
    broken: str
    what: str


WRONG = [
    # --- channels
    Wrong("cables_trusted",
          "order[probe[self.places(peak, alive)]] = probe", "order[probe] = probe",
          "Takes it for granted that every channel is plugged into its own place."),
    Wrong("polarity_ignored",
          "self.gain[probe] = np.where(alive, sign * np.exp(size), 0)", "self.gain[probe] = np.where(alive, np.exp(size), 0)",
          "Corrects the sensitivities, but does not notice channels with reversed wires."),
    Wrong("dead_channels_kept",
          "alive = level > 0.08 * np.median(level)", "alive = level > 0",
          "Does not notice channels that record nothing but noise."),
    # --- calibration
    Wrong("thickness_from_the_papers",
          "self.delay, self.cl, self.thick, self.cr = delay, cl, thick, cr", "self.delay, self.cl, self.thick, self.cr = delay, cl, thickness, cr",
          "Works with the thickness in the papers."),
    Wrong("lamination_for_back_wall",
          "doubt = 0.02 * thickness + 0.35", "doubt = 0.07 * thickness",
          "Looks for the back wall in a wider range than the papers allow and finds the second echo of a lamination."),
    # --- the second probe
    Wrong("gap_from_the_papers",
          "    places = bench.join()\n", '    bench.join()\n    places = [(bench.x[-1] + bench.papers["gap_mm"], 0.0, bench.cl)]\n',
          "Puts the right probe where the papers say."),
    Wrong("surfaces_in_line",
          "for step in np.arange(-2.4, 2.41, 0.12)", "for step in (0.0,)",
          "Measures the distance of the probes, but assumes that the two plates lie at the same height."),
    Wrong("step_upside_down",
          "np.concatenate([0 * one, b.step * one])", "np.concatenate([0 * one, -b.step * one])",
          "Puts the elements of the right probe higher where its plate lies deeper."),
    Wrong("first_place_taken",
          "    places = bench.join()\n", "    places = bench.join()[:1]\n",
          "Takes the place of the right probe that fits the back wall best, although others fit nearly as well."),
    # --- waves
    Wrong("back_wall_ignored",
          "legs = w.legs((x1 + x2) / 2 + xi * a * along[0], (z1 + z2) / 2 + xi * a * along[1])",
          "legs = w.legs((x1 + x2) / 2 + xi * a * along[0], (z1 + z2) / 2 + xi * a * along[1])[:2]",
          "Leaves out the waves that reach a crack by the back wall."),
    Wrong("no_mode_conversion",
          "tn, ts = (np.array(t) for t in zip(*(tractions(leg, normal, w.cl, w.ct) for leg in legs)))",
          "tn, ts = (np.array(t) for t in zip(*(tractions(leg, normal, w.cl, w.ct) for leg in legs)))\n        tn[3:5], ts[3:5] = 0, 0",
          "Forgets that a wave changes its kind when the back wall reflects it."),
    Wrong("plates_left_in",
          "        y = y.copy()\n        for g in self.groups:", "        return y\n        for g in self.groups:",
          "Subtracts the echoes common to all pairs, but leaves the back wall across the weld in the recording."),
    # --- cracks, and what is none
    Wrong("one_crack_per_weld",
          "def run(self, first=None, most=6):", "def run(self, first=None, most=1):",
          "Stops after the strongest thing it finds."),
    Wrong("every_echo_a_crack",
          "return height > self.rise and np.arctan2(abs(xb - xa), abs(zb - za)) < self.lean", "return True",
          "Reports pores and pieces of the root as cracks."),
    Wrong("ghosts_reported",
          " and all(apart(t.tips, o.tips) > 1.2 for o in sure)", "",
          "Reports a second crack where the first one is not quite what the model of a crack says."),
    Wrong("always_two_tips",
          "if zb > self.surface(xb, True) - 1.5:", "if False:",
          "Reports the mouth of a crack in the back wall as a second tip."),
]


def apply(source: str, wrong: list[Wrong]) -> str:
    """The reference solution with the given mistakes made. Every edit must match exactly once."""
    for w in wrong:
        if source.count(w.fixed) != 1:
            raise ValueError(f"{w.name}: expected exactly one match in the reference solution, found {source.count(w.fixed)}")
        source = source.replace(w.fixed, w.broken)
    return source
