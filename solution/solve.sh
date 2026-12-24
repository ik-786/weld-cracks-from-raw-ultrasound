#!/bin/bash
# Reference solution: installs the program at /app/find_cracks.py.
set -euo pipefail
APP_DIR="${APP_DIR:-/app}"
cp "$(dirname "$0")/find_cracks.py" "$APP_DIR/find_cracks.py"
