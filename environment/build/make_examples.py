"""Writes the three example welds: python make_examples.py FOLDER"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from instrument import welds, write_case  # noqa: E402

for name in welds(HERE):
    folder = Path(sys.argv[1]) / name
    truth = write_case(name, folder, HERE)
    (folder / "expected.json").write_text(json.dumps(truth, indent=2) + "\n")
    print(name, len(truth["cracks"]), "cracks")
