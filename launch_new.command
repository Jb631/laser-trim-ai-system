#!/bin/bash
cd "$(dirname "$0")"
echo "Starting Laser Trim Analyzer..."
# The one Mac launcher since 2026-12-17 (launch_v6.command and launch_app.command are gone).
# The project's own framework .venv, so the window runs under a visible Python.app. It needs
# PySide6 in it:
#   .venv/bin/python -m pip install -r requirements-pinned.txt
if [ -x ".venv/bin/python" ]; then
    .venv/bin/python -m src 2>&1 | tee /tmp/laser_app_new_log.txt
else
    echo "No .venv here. Create it first (see CLAUDE.md, Commands)."
fi
