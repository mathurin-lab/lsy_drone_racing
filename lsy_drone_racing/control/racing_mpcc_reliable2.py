"""Improved version of the reliable MPCC racing controller.

Like :mod:`racing_mpcc_reliable`, but slower before gate 3 while its exact pose is unknown.

Select it with ``python scripts/deploy.py --controller racing_mpcc_reliable2.py`` (or ``sim.py``).
"""

from __future__ import annotations

from dataclasses import replace

from lsy_drone_racing.control.racing_mpcc_reliable import RacingMPCCReliable


class RacingMPCCReliable2(RacingMPCCReliable):
    """MPCC racing controller, reliable tuning with a slower approach of gate 3."""

    TUNING = replace(RacingMPCCReliable.TUNING, v_unknown3=1.1)
