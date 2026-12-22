"""Which MAKCU stream button a config name means (pure; shared by the aim loop and the status panel).

``ai_loop`` and ``gui/status_panel`` each had their own mapping: the status panel only knew ``rmb`` and treated
every other name (middle, side1, side2) as the LEFT button, so with a middle/side trigger the "Aim Status" row
showed Aiming while LEFT was held. One table now serves both.
"""
from __future__ import annotations

BUTTON_ATTRS = {
    'lmb': 'lmb_held',
    'rmb': 'rmb_held',
    'mmb': 'mmb_held',
    'side1': 'side1_held',
    'side2': 'side2_held',
}


def button_held(mm, name: str) -> bool:
    """MAKCU stream button state for a config button name; an unknown name falls back to the left button."""
    return bool(getattr(mm, BUTTON_ATTRS.get(str(name), 'lmb_held')))
