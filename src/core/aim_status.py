"""What "Aim Status" means, in one place (pure).

Aim Status is *whether the aim is engaged right now*: Aim Toggle on AND the aim loop's own verdict
(``config.makcu_aim_active``). That verdict already includes everything the loop applies — Always Aim, the aim keys,
the MAKCU trigger button (hold or toggle), the remote button and the **disengage delay** (the loop keeps aiming for
``makcu_disengage_delay`` seconds after the button is released). The status panel used to re-read the physical MAKCU
button instead, so with a 2 s delay it showed "Idle" at the release while the crosshair was still being driven for
two more seconds.
"""
from __future__ import annotations

from typing import Any


def aim_engaged(config: Any) -> bool:
    """True while the aim loop is driving the crosshair (see the module docstring)."""
    return bool(getattr(config, 'AimToggle', False)) and bool(getattr(config, 'makcu_aim_active', False))
