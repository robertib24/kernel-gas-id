#!/bin/bash
# macOS: double-click this file in Finder to start the live demo (Ctrl+C or close the window to stop).
# Uses the project's .venv if it exists, otherwise the python3 on your PATH.
cd "$(dirname "$0")/.." || exit 1
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY="python3"; fi
exec "$PY" demo/server.py "$@"
