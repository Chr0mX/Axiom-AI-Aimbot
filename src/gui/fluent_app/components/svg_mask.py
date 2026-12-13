"""Draw one SVG into an opacity mask with Qt (``QtSvg``), for ``core.attachment_icon_builder``.

The app's own PyQt6 already carries QtSvg, so the one-click icon build on the Other page needs no
cairosvg and no terminal. Output matches cairosvg's alpha channel (worst correlation 0.999 on the 47-icon
pack it was checked against). Needs a ``QGuiApplication``; ``QSvgRenderer`` loads the bytes only, it
never follows external resources.
"""
from __future__ import annotations

import numpy as np


def render_svg_mask(data: bytes, size: int):
    """-> ``(size, size)`` uint8 array, the glyph's opacity, or ``None`` when Qt cannot draw it."""
    from PyQt6.QtCore import QByteArray
    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtSvg import QSvgRenderer

    renderer = QSvgRenderer(QByteArray(data))
    if not renderer.isValid():
        return None
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    painter = QPainter(img)
    try:
        renderer.render(painter)
    finally:
        painter.end()
    ptr = img.constBits()
    if ptr is None:
        return None
    ptr.setsize(img.sizeInBytes())
    arr = np.frombuffer(ptr, np.uint8).reshape(size, img.bytesPerLine() // 4, 4)[:, :size, :]
    # little-endian ARGB32 is B, G, R, A in memory
    return np.ascontiguousarray(arr[:, :, 3])
