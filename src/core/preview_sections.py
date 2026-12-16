"""Which sections the right-hand preview panel shows (pure, no Qt)."""


def preview_sections(config) -> "tuple[bool, bool]":
    """(stream_active, roi_active): which sections the right-hand preview panel shows.

    The stream preview needs an NDI/UVC/UDP source with the preview switched on; the ROI preview
    needs weapon detection (OCR1 or the HUD detector) and does not depend on the capture method.
    """
    if config is None:
        return False, False
    method = str(getattr(config, 'screenshot_method', 'mss')).lower()
    stream = method in ('ndi', 'uvc', 'udp') and bool(getattr(config, 'uvc_show_window', True))
    roi = str(getattr(config, 'second_inference_mode', 'off')) in ('v1_ocr', 'v2_onnx')
    return stream, roi
