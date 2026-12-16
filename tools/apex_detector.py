"""Launcher: ``python tools/apex_detector.py analyze recording.mp4`` (same as ``python -m apex_detector`` from src/)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from apex_detector.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
