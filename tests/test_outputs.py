"""Verifier: runs /app/find_cracks.py on 20 welds it has never seen.

The recordings come from a wave simulation of welds with known cracks
(simulation/ in the repository); what an ideal instrument would have recorded is
in tests/clean, and tests/instrument.py adds cables, sensitivities and noise.
Only the two files of the case reach the program. All welds have to be right
(tests/check.py).
"""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check import check  # noqa: E402
from instrument import welds, write_case  # noqa: E402

APP = Path(os.environ.get("APP_DIR", "/app"))
PROGRAM = APP / "find_cracks.py"
TIME_LIMIT = 600
JOBS = int(os.environ.get("VERIFIER_JOBS", "2"))
ENV = {**os.environ, **{f"{k}_NUM_THREADS": "1" for k in ("OMP", "OPENBLAS", "MKL")}}
HIDDEN = list(welds())


def grade(name: str) -> str | None:
    """Runs the program on one weld and says what is wrong, if anything."""
    with tempfile.TemporaryDirectory(prefix="weld_") as tmp:
        folder, work = Path(tmp) / "case", Path(tmp) / "work"
        work.mkdir()
        truth = write_case(name, folder)
        output = work / "cracks.json"
        try:
            run = subprocess.run([sys.executable, "-I", str(HERE / "sandbox.py"), str(PROGRAM), str(folder), str(output)],
                                 capture_output=True, text=True, timeout=TIME_LIMIT, cwd=work, env=ENV)
        except subprocess.TimeoutExpired:
            return f"find_cracks.py took more than {TIME_LIMIT} s"
        if run.returncode:
            return f"find_cracks.py exited with {run.returncode}: {run.stderr[-1500:]}"
        try:
            answer = json.loads(output.read_text())
        except (OSError, ValueError) as e:
            return f"no valid JSON output: {e!r}"
        return check(answer, truth)


@pytest.fixture(scope="session")
def verdicts():
    if not PROGRAM.exists():
        pytest.fail("/app/find_cracks.py does not exist")
    with ThreadPoolExecutor(JOBS) as pool:
        yield {name: pool.submit(grade, name) for name in HIDDEN}


@pytest.mark.parametrize("name", HIDDEN)
def test_weld(name, verdicts):
    problem = verdicts[name].result()
    assert problem is None, problem
