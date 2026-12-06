"""
Apex Legends weapon & optic detector — retrospective analysis of recorded video.

Reads a recording (or an already-encoded UDP video stream), crops the calibrated
HUD regions, recognises the equipped weapon (PaddleOCR text + OpenCV template
matching) and its optic, confirms detections over time and writes a timestamped
change history as JSON / CSV.

Deliberately read-only: no input injection, no screen grabbing of the live game,
no target detection. See docs/APEX_DETECTOR.md.
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
