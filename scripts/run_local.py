"""Runs the task's verifier on this machine, without Docker.

    python scripts/run_local.py --oracle          # reference solution, expect reward 1
    python scripts/run_local.py --null            # no program, expect reward 0
    python scripts/run_local.py --wrong NAME      # reference with one mistake, expect reward 0
    python scripts/run_local.py --solution FILE   # any candidate program

It mirrors the container layout in a scratch directory (APP_DIR, TESTS_DIR,
LOGS_DIR). A full run of the reference takes about ten minutes on two cores.

    python scripts/run_local.py --matrix [--welds w05 w11] [--wrongs NAME ...] [--save DIR]
    python scripts/run_local.py --summary DIR

The matrix shows which weld catches which mistake. --save keeps the result of
every weld, and --summary puts them together; CI uses this to spread the matrix
over many machines.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.update({f"{k}_NUM_THREADS": "1" for k in ("OMP", "OPENBLAS", "MKL")})  # one core per program
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "validation"), str(ROOT / "tests")]
import wrong_solutions  # noqa: E402
from check import errors  # noqa: E402
from instrument import welds, write_case  # noqa: E402

REFERENCE = ROOT / "solution" / "find_cracks.py"
HIDDEN = list(welds(ROOT / "tests"))
TIME_LIMIT = 600  # s for one weld, as in tests/test_outputs.py


def variant(name: str) -> str:
    source = REFERENCE.read_text()
    if name == "reference":
        return source
    return wrong_solutions.apply(source, [w for w in wrong_solutions.WRONG if w.name == name])


def run(mode: str, name: str | None = None, candidate: Path | None = None) -> int:
    with tempfile.TemporaryDirectory(prefix="weld_task_") as tmp:
        tmp = Path(tmp)
        app, tests, logs = tmp / "app", tmp / "tests", tmp / "logs"
        shutil.copytree(ROOT / "environment" / "app", app)
        shutil.copytree(ROOT / "tests", tests)
        env = {**os.environ, "APP_DIR": str(app), "TESTS_DIR": str(tests), "LOGS_DIR": str(logs),
               "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
        if mode == "oracle":
            subprocess.run(["bash", str(ROOT / "solution" / "solve.sh")], env=env, check=True)
        elif mode == "wrong":
            (app / "find_cracks.py").write_text(variant(name))
        elif mode == "candidate":
            shutil.copy(candidate, app / "find_cracks.py")
        proc = subprocess.run(["bash", str(tests / "test.sh")], env=env, capture_output=True, text=True)
        print(proc.stdout[-4000:])
        return int((logs / "reward.txt").read_text().strip())


# --- which weld catches which mistake ----------------------------------------


def _too_long(*_):
    raise TimeoutError(f"more than {TIME_LIMIT} s")


def judge(name: str, folder: str, truth: dict) -> tuple[str, dict]:
    """What is wrong with one program's output on one weld (None if nothing), and how far off its tips are."""
    module = types.ModuleType(name)
    exec(compile(variant(name), name, "exec"), module.__dict__)
    signal.signal(signal.SIGALRM, _too_long)
    signal.alarm(TIME_LIMIT)
    try:
        far, problem = errors(json.loads(json.dumps({"cracks": module.find_cracks(folder)}, default=float)), truth)
        return name, {"problem": problem, "errors_mm": [round(e, 3) for e in far]}
    except Exception as e:  # noqa: BLE001  (whatever a wrong program runs into)
        return name, {"problem": f"crash: {e!r}", "errors_mm": []}
    finally:
        signal.alarm(0)


def matrix(chosen: list[str], wrongs: list[str], jobs: int, save: Path | None) -> int:
    names = wrongs or [w.name for w in wrong_solutions.WRONG]
    results = {}
    for weld in HIDDEN:
        if chosen and not any(weld.startswith(n) for n in chosen):
            continue
        with tempfile.TemporaryDirectory(prefix="weld_") as tmp, ProcessPoolExecutor(jobs) as pool:
            truth = write_case(weld, Path(tmp), ROOT / "tests")
            results[weld] = dict(f.result() for f in [pool.submit(judge, n, tmp, truth) for n in ["reference"] + names])
        r = results[weld]
        print(f"{weld}: reference {r['reference']['problem'] or 'passes'}, tips off by {r['reference']['errors_mm']} mm", flush=True)
        for n in names:
            print(f"    {n}: {r[n]['problem'] or 'right'}", flush=True)
        if save:
            save.mkdir(parents=True, exist_ok=True)
            (save / f"{weld}.json").write_text(json.dumps(r, indent=1) + "\n")
    print()
    return summary(results, names, complete=not chosen)


def summary(results: dict[str, dict], names: list[str], complete: bool = True) -> int:
    done = sorted(results)
    print("| program | welds it gets wrong | which |")
    print("|---|---|---|")
    problems = 0
    for name in ["reference"] + names:
        failed = [w for w in done if results[w][name]["problem"]]
        print(f"| `{name}` | {len(failed)} of {len(done)} | {' '.join(w.split('_')[0] for w in failed)} |")
        problems += bool(failed) if name == "reference" else complete and not failed
    far = {w: max(results[w]["reference"]["errors_mm"], default=None) for w in done}
    print("\nlargest error of a tip, reference: " + ", ".join(f"{w.split('_')[0]} {e:.2f}" for w, e in far.items() if e is not None) + " mm")
    if complete and len(done) != len(HIDDEN):
        print(f"results of {len(HIDDEN) - len(done)} welds are missing")
        problems += 1
    return 1 if problems else 0


def main() -> int:
    everything = [w.name for w in wrong_solutions.WRONG]
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--oracle", action="store_true")
    g.add_argument("--null", action="store_true")
    g.add_argument("--wrong", choices=everything)
    g.add_argument("--solution", type=Path)
    g.add_argument("--matrix", action="store_true")
    g.add_argument("--summary", type=Path)
    p.add_argument("--welds", nargs="+", default=[])
    p.add_argument("--wrongs", nargs="+", default=[], choices=everything)
    p.add_argument("--save", type=Path)
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = p.parse_args()
    if a.matrix:
        return matrix(a.welds, a.wrongs, a.jobs, a.save)
    if a.summary:
        return summary({f.stem: json.loads(f.read_text()) for f in a.summary.rglob("w*.json")}, everything)
    if a.solution:
        reward, want = run("candidate", candidate=a.solution), None
    elif a.wrong:
        reward, want = run("wrong", a.wrong), 0
    else:
        reward, want = run("oracle" if a.oracle else "null"), int(a.oracle)
    print(f"reward: {reward}")
    return 0 if want is None or reward == want else 1


if __name__ == "__main__":
    sys.exit(main())
