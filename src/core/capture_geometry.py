"""Where the captured frame sits on the 'screen' a surface draws on (pure).

The Web ESP page draws on the real desktop/device picture, but the detector works on a capture that can be a
sub-region of it: a UDP stream cropped around the crosshair by an OBS filter, or a fixed-crop UVC square.
``screen_and_offset`` is the one place that says how big that picture is and where the capture sits in it; both
the snapshot builder (``esp_server``) and the debug readout (``visual_debug``) call it, so what the debug HUD
reports is what the page really uses.
"""
from __future__ import annotations

from typing import Tuple

from .ai_loop_utils import get_capture_dimensions


def screen_and_offset(c, cap_w: int | None = None, cap_h: int | None = None) -> Tuple[int, int, int, int]:
    """``(screen_w, screen_h, offset_x, offset_y)`` for config ``c``.

    * udp: the stream is a crop an OBS filter cut out of the desktop; there is no way to learn its position from the
      stream, so it is assumed centred (the same assumption the aim/detection-region logic relies on).
    * uvc + fixed crop: the cropped square is a window onto the device's real frame; the real frame is the screen
      and the offset is the crop's centred, even-rounded origin (as ``_compute_fixed_uvc_crop_region``).
    * everything else: the capture is the screen.
    """
    if cap_w is None or cap_h is None:
        cap_w, cap_h = get_capture_dimensions(c)
    method = str(getattr(c, "screenshot_method", "")).lower()
    offset_x = offset_y = 0
    if method == "udp":
        screen_w = int(getattr(c, "width", cap_w or 1920))
        screen_h = int(getattr(c, "height", cap_h or 1080))
        if cap_w > 0 and cap_h > 0:
            offset_x = (screen_w - cap_w) // 2
            offset_y = (screen_h - cap_h) // 2
    elif method == "uvc" and str(getattr(c, "uvc_crop_mode", "dynamic")).lower() == "fixed":
        full_w = int(getattr(c, "uvc_actual_width", 0) or 0) or int(getattr(c, "uvc_width", 0) or 0)
        full_h = int(getattr(c, "uvc_actual_height", 0) or 0) or int(getattr(c, "uvc_height", 0) or 0)
        if cap_w > 0 and cap_h > 0 and full_w >= cap_w and full_h >= cap_h:
            screen_w, screen_h = full_w, full_h
            offset_x = ((full_w - cap_w) // 2) & ~1
            offset_y = ((full_h - cap_h) // 2) & ~1
        else:
            screen_w, screen_h = cap_w, cap_h
    else:
        screen_w, screen_h = cap_w, cap_h
    return int(screen_w), int(screen_h), int(offset_x), int(offset_y)
