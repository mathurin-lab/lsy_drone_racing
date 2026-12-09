"""Faster variant of the MPCC controller with online planning.

Like :mod:`racing_mpcc_online`, but the planner may use more thrust and tilt and approaches gates
whose exact pose is unknown at a higher speed.

The controller requires ``control_mode = "attitude"`` in the config.
"""

from __future__ import annotations

from dataclasses import replace

from lsy_drone_racing.control.racing_mpcc_online import RacingMPCCOnline


class RacingMPCCOnlineFast(RacingMPCCOnline):
    """MPCC racing controller with online planning, fast limits."""

    TUNING = replace(RacingMPCCOnline.TUNING, pole_radius=0.14)
    LIMITS = RacingMPCCOnline.LIMITS._replace(
        v_unknown=2.4, v_offset=0.8, thrust_max=15.5, tilt_max=0.95
    )
