"""Improved version of the safest MPCC racing controller.

Like :mod:`racing_mpcc_safe`, but slower before gate 3 while its exact pose is unknown. Most crashes
of that variant were collisions with the frame of gate 3 after a late correction.

Select it with ``python scripts/deploy.py --controller racing_mpcc_safe2.py`` (or ``sim.py``).
"""

from __future__ import annotations

from dataclasses import replace

from lsy_drone_racing.control.racing_mpcc_safe import RacingMPCCSafe


class RacingMPCCSafe2(RacingMPCCSafe):
    """MPCC racing controller, most conservative tuning with a slower approach of gate 3."""

    TUNING = replace(RacingMPCCSafe.TUNING, v_unknown3=1.1)
