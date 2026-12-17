#!/bin/bash
cd "$(dirname "$0")"
echo "Starting Laser Trim Analyzer (new screens)..."
# The project's own .venv, like launch_v6.command. The new screens need PySide6 in it:
#   .venv/bin/python -m pip install -r requirements-pinned.txt
if [ -x ".venv/bin/python" ]; then
    .venv/bin/python -m src --qt 2>&1 | tee /tmp/laser_app_new_log.txt
else
    echo "No .venv here. Create it first (see CLAUDE.md, Commands)."
fi
