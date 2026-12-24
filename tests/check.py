"""Compares an answer with the cracks of a weld."""

from itertools import permutations
from math import hypot, isfinite

TOLERANCE = 0.5  # mm


def distance(tips, others) -> float:
    """largest distance of a tip from its partner, for the better of the two ways to pair them"""
    return min(max(hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(tips, p)) for p in permutations(others))


def read(answer) -> list[dict]:
    """the answer as a list of cracks, or a ValueError that says what is wrong with it"""
    if not isinstance(answer, dict) or not isinstance(answer.get("cracks"), list):
        raise ValueError('the output has to be {"cracks": [...]}')
    out = []
    for c in answer["cracks"]:
        try:
            tips = [[float(x), float(z)] for x, z in c["tips"]]
            breaks = c["breaks"]
        except (TypeError, KeyError, ValueError) as e:
            raise ValueError(f"cannot read the crack {c!r}") from e
        if breaks not in (None, "back", "scan") or len(tips) != (2 if breaks is None else 1) or not all(isfinite(v) for t in tips for v in t):
            raise ValueError(f"a crack has two tips, or one tip and the surface it breaks: {c!r}")
        out.append({"tips": tips, "breaks": breaks})
    return out


def errors(answer, truth) -> tuple[list[float], str | None]:
    """for every true crack the distance of the tips in mm, and what is wrong, if anything"""
    try:
        found = read(answer)
    except ValueError as e:
        return [], str(e)
    cracks = truth["cracks"]
    best = None
    kinds = lambda cs: sorted(str(c["breaks"]) for c in cs)  # noqa: E731
    if len(found) != len(cracks):
        return [], f"{len(found)} cracks reported, there are {len(cracks)}"
    if kinds(found) != kinds(cracks):
        return [], f"wrong surfaces: reported {[c['breaks'] for c in found]}, true {[c['breaks'] for c in cracks]}"
    for p in permutations(found):
        if all(a["breaks"] == b["breaks"] for a, b in zip(p, cracks)):
            e = [distance(a["tips"], b["tips"]) for a, b in zip(p, cracks)]
            if best is None or max(e, default=0) < max(best, default=0):
                best = e
    far = [round(e, 2) for e in best if e > TOLERANCE]
    return best, f"tips are {far} mm off, allowed are {TOLERANCE} mm" if far else None


def check(answer, truth) -> str | None:
    return errors(answer, truth)[1]
