"""Run a script with arguments read from a JSON file: ``python tests/_run_from_file.py <arguments.json>``.

The file holds ``[script path, argument, ...]``. The script runs as ``__main__`` in this process, with its own exit code
and streams, but neither its name nor its arguments are on a command line. The GPU gate counts any process whose command
line names a listed script as GPU work, so a test that starts such a script on scripted engines would make the gate
refuse, or a live run stop, on a machine where one is running.
"""
from __future__ import annotations

import json
import runpy
import sys

if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as fh:
        sys.argv = json.load(fh)
    runpy.run_path(sys.argv[0], run_name="__main__")
