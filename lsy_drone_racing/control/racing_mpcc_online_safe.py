"""Slow variant of the MPCC controller with online planning, for the first real flights.

Like :mod:`racing_mpcc_online`, but the planner uses less thrust, tilt and speed.

The controller requires ``control_mode = "attitude"`` in the config.
"""

from __future__ import annotations

from lsy_drone_racing.control.racing_mpcc_online import RacingMPCCOnline


class RacingMPCCOnlineSafe(RacingMPCCOnline):
    """MPCC racing controller with online planning, slow limits."""

    LIMITS = RacingMPCCOnline.LIMITS._replace(
        v_unknown=1.6, v_known=2.5, v_max=3.0, thrust_max=12.5, tilt_max=0.6
    )
