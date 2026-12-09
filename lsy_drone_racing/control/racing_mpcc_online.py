"""MPCC racing controller with online trajectory planning for arbitrary tracks (levels 2 and 3).

The other variants follow a route that was tuned for the level 2 track. This one plans a
time-optimized trajectory for the track it observes (:mod:`track_planner`) and plans the remaining
part again from the current state whenever the exact pose of a gate or pole is revealed. The
contouring MPC follows the trajectory as a geometric path; the planned speed profile is its
progress reference, so a disturbance delays the drone but never creates a position error.

The controller requires ``control_mode = "attitude"`` in the config.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.racing_mpcc_online_base import MPCCTuning, OnlineMPCCBase, Path
from lsy_drone_racing.control.track_planner import N_MID, Limits, TrackPlanner

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.control.track_planner import Trajectory

REPLAN_MIN_TIME = 0.12  # No new plan if the next gate is closer than this [s]
REROUTE_COST = 0.4  # Search a new route if a revealed object makes the plan this much worse [s]
MISSED_DIST = 0.3  # A gate is missed if the progress is this far behind it without a passage [m]
STUCK_TIME = 0.5  # Search a new route after this time at low speed [s]
ROUTE_TRIALS = 10  # Number of new routes to try, one per control step
ROUTE_GAIN = 0.05  # A new route has to be this much better [s]
TAKEOFF_HEIGHT = 0.04  # Climb vertically until this height above the start [m]


class RacingMPCCOnline(OnlineMPCCBase):
    """MPCC racing controller that plans its path online."""

    TUNING: ClassVar[MPCCTuning] = replace(
        MPCCTuning(),
        q_progress=200.0,
        r_rpy=4.0,
        q_drpy=2.0,
        rti_iters=2,  # Leaves time for the planner within the control period
        rti_iters_change=2,
        tunnel_half_len=0.08,
        tunnel_after=0.05,
        gate_before=0.4,
        gate_after=0.15,
        stuck_time=np.inf,  # Handled by a new route instead of a progress jump
    )
    LIMITS: ClassVar[Limits] = Limits()
    SPEED_MARGIN: ClassVar[float] = 1.2  # Speed limit relative to the planned speed

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Plan the first trajectory and build the solver."""
        limits = config.env.track.safety_limits
        self._planner = TrackPlanner(
            obs, limits["pos_limit_low"], limits["pos_limit_high"], self.LIMITS
        )
        self._lost_time, self._routes_left = 0.0, 0
        super().__init__(obs, info, config)
        # Compile the functions that are required in flight
        z = self._planner.guess
        self._planner.reroute(obs, np.zeros(3))
        self._planner.replan(obs, np.zeros(3), 0, self._trajectory.durations[0])
        self._planner.guess = z

    def _update_track(self, obs: dict, force: bool = False) -> bool:
        """Plan (again) if the known track changed."""
        known = np.concatenate((obs["gates_visited"], obs["obstacles_visited"])).astype(bool)
        if force:
            self._known = known
            self._store_track(obs)
            takeoff = {"pos": self._start + [0, 0, 2 * TAKEOFF_HEIGHT], "vel": [0, 0, 0.8]}
            self._set_trajectory(self._planner.plan(obs | takeoff))
            return True
        passed = int(obs["n_gates_passed"])
        if passed < 0 or passed >= len(self._sequence):
            return False
        if self._is_lost(obs, passed):
            self._known = known
            self._store_track(obs)
            self._routes_left, self._plan_cost = ROUTE_TRIALS, np.inf
        if np.array_equal(known, self._known):
            return self._routes_left > 0 and self._try_route(obs)
        times = np.concatenate(([0.0], np.cumsum(self._trajectory.durations[self._node :])))
        now = float(np.interp(self._theta, self._path_s, self._path_t))
        k = int(np.clip(np.searchsorted(times, now, side="right") - 1, 0, len(times) - 2))
        # The environment decides whether a gate is passed, not the progress on the path
        if (self._node + k) // (N_MID + 1) > passed:
            return False  # Just before the gate plane: plan after the passage
        if (self._node + k) // (N_MID + 1) < passed:
            k = passed * (N_MID + 1) - self._node
            if self._node + k >= len(self._trajectory.pos) - 1:
                return False
            now = times[k]
        remaining = times[k + 1] - now
        is_gate = (self._node + k + 1) % (N_MID + 1) == 0
        if remaining < REPLAN_MIN_TIME:
            if is_gate:  # Too late to react before this gate: plan after it
                return False
            k += 1  # Skip the free node
            remaining = times[k + 1] - now
        self._known = known
        self._store_track(obs)
        expected = self._plan_cost - now
        acc = self._acceleration(obs)
        trajectory = self._planner.replan(obs, acc, self._node + k, remaining)
        self._set_trajectory(trajectory)
        self._theta = 0.0
        self._routes_left = ROUTE_TRIALS if trajectory.cost > expected + REROUTE_COST else 0
        return True

    def _is_lost(self, obs: dict, passed: int) -> bool:
        """Whether the drone missed the next gate or stopped in front of an obstacle."""
        slow = self._tick * self._dt > 1.0 and np.linalg.norm(obs["vel"]) < self._t.stuck_speed
        self._lost_time = self._lost_time + self._dt if slow else 0.0
        if self._lost_time > STUCK_TIME:
            self._lost_time = 0.0
            return True
        last = self._theta > self._path.gate_s + MISSED_DIST
        return bool(np.any(last & (self._passage_of_center >= passed)))

    def _try_route(self, obs: dict) -> bool:
        """Try one new route to the next gate and take it if it is better than the current plan."""
        straight = self._routes_left == ROUTE_TRIALS
        self._routes_left -= 1
        guess = self._planner.guess
        trajectory = self._planner.reroute(obs, self._acceleration(obs), straight)
        now = float(np.interp(self._theta, self._path_s, self._path_t))
        if not trajectory.cost < self._plan_cost - now - ROUTE_GAIN:
            self._planner.guess = guess
            return False
        self._set_trajectory(trajectory)
        self._theta = 0.0
        return True

    def _store_track(self, obs: dict):
        self._gates_pos = np.array(obs["gates_pos"], float)
        self._gates_quat = np.array(obs["gates_quat"], float)
        self._obstacles_pos = np.array(obs["obstacles_pos"], float)

    def _acceleration(self, obs: dict) -> NDArray[np.floating]:
        """Current acceleration according to the thrust model."""
        p = self._params
        force = self._thrust_scale * (p["acc_coef"] + p["cmd_f_coef"] * self._thrust_state)
        return R.from_quat(obs["quat"]).apply([0, 0, force / p["mass"]]) + p["gravity_vec"]

    def _set_trajectory(self, trajectory: Trajectory):
        """Convert a trajectory to the path of the MPC with a speed profile."""
        self._trajectory, self._node = trajectory, trajectory.node
        self._plan_cost = trajectory.cost
        t, pos, vel = trajectory.sample()
        # Straight extension behind the last gate
        direction = vel[-1] / max(np.linalg.norm(vel[-1]), 1e-3)
        steps = np.arange(1, 41)[:, None] * 0.025
        self._path = Path.from_samples(np.concatenate((pos, pos[-1] + steps * direction)))
        s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))))
        self._path_s, self._path_t, self._path_v = s, t, np.linalg.norm(vel, axis=1)
        nodes = np.arange(self._node, len(trajectory.pos))
        gates = np.nonzero((nodes % (N_MID + 1) == 0) & (np.arange(len(nodes)) > 0))[0]
        node_t = np.concatenate(([0.0], np.cumsum(trajectory.durations[self._node :])))
        self._path.gate_s = np.interp(node_t[gates], t, s)
        self._passage_of_center = nodes[gates] // (N_MID + 1) - 1
        self._gate_of_center = self._planner.sequence[self._passage_of_center]

    def _speed_reference(self, thetas: NDArray[np.floating]) -> NDArray[np.floating]:
        # At the start the planned speed is zero: look slightly ahead
        return np.maximum(np.interp(thetas + 0.05, self._path_s, self._path_v), 0.4)

    def _slow_stages(self, thetas: NDArray[np.floating], visited: NDArray[np.bool_]) -> NDArray:
        return (self.SPEED_MARGIN * self._speed_reference(thetas) + 0.1) ** 2

    def _command(self, u: NDArray[np.floating]) -> NDArray[np.floating]:
        """Climb vertically at first: the drone must not drift over the edge of its platform."""
        if self._height < TAKEOFF_HEIGHT and self._tick * self._dt < 1.0:
            u = np.array([0.0, 0.0, 0.0, max(float(u[3]), 1.5 * self._hover)])
            self._cmd = u
        return super()._command(u)

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the attitude and collective thrust command [roll, pitch, yaw, thrust]."""
        self._height = float(obs["pos"][2]) - self._start[2]
        return super().compute_control(obs, info)
