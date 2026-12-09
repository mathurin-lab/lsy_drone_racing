"""Time-optimized trajectory planner for arbitrary race tracks.

The trajectory is a chain of quintic polynomial segments. Every gate passage is a node of the chain
and there are ``N_MID`` free nodes before it. The decision variables are the positions of the free
nodes and the durations of the segments; the velocities and accelerations of the nodes follow from
them as the solution of a linear system (minimum jerk). This is the idea of Z. Wang et al.,
"Geometrically Constrained Trajectory Optimization for Multicopters", IEEE T-RO 2022.

The total time is minimized by gradient descent with penalties for the thrust and tilt limits, the
gate frames, the poles and the arena. Different routes around the obstacles are different local
minima, hence the first plan starts from many random initial guesses. When the exact pose of an
object is revealed, the remaining trajectory is optimized again from the current drone state.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jp
import numpy as np
from scipy.spatial.transform import Rotation as R

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

N_MID = 2  # Free nodes between two gate passages
N_SAMPLES = 12  # Samples per segment at which the penalties are evaluated
T_MIN = 0.04  # Minimum duration of a segment [s]
GRAVITY = 9.81
WEIGHT = 30.0  # Final weight of the constraint violations


class Limits(NamedTuple):
    """Limits of the planned trajectory (the trade-off between speed and reliability)."""

    thrust_max: float = 14.0  # Mass-normalized collective thrust [m/s^2]
    thrust_min: float = 4.0
    tilt_max: float = 0.8  # [rad]
    v_max: float = 5.0  # [m/s]
    v_unknown: float = 2.2  # At a gate whose exact pose is not revealed yet [m/s]
    v_offset: float = 1.5  # Reduction per lateral distance from the gate axis [1/s]
    reveal_dist: float = 0.8  # The two limits above apply within this horizontal distance
    speed_weight: float = 1.0
    v_known: float = 3.5  # At a revealed gate [m/s]
    angle_max: float = 0.5  # Between the velocity and the gate axis at the crossing [rad]
    v_through: float = 1.0  # Minimum speed along the gate axis inside the gate [m/s] ...
    through_dist: float = 0.2  # ... and up to this distance from the gate plane
    frame_dist: float = 0.28  # Distance of the drone center from gate frames
    frame_dist_target: float = 0.18  # ... from the frame that is crossed (opening: +-0.2 m)
    frame_weight: float = 100.0
    pole_dist: float = 0.22  # Distance of the drone center from poles
    unknown_margin: float = 0.08  # Additional distance from objects that are not revealed yet
    wall_dist: float = 0.2  # Distance from the limits of the arena
    z_min: float = 0.3
    z_max: float = 1.75
    jerk_weight: float = 2e-5


class Track(NamedTuple):
    """Track as it is currently known, with one entry per gate, pole or passage."""

    gates_pos: Array
    gates_rot: Array  # Rotation matrices (gate frame to world)
    gates_known: Array
    poles: Array
    poles_known: Array
    sequence: Array  # Gate of every passage
    direction: Array  # 1: forward, -1: reverse
    low: Array  # Arena limits
    high: Array


class Start(NamedTuple):
    """Initial state and the index of the node it replaces (earlier nodes are in the past)."""

    pos: Array
    vel: Array
    acc: Array
    node: Array


@dataclass
class Trajectory:
    """Nodes and segment durations of a planned trajectory."""

    pos: NDArray  # (n + 1, 3)
    vel: NDArray
    acc: NDArray
    durations: NDArray  # (n,)
    node: int  # First valid node
    cost: float

    def sample(self, n: int = 40) -> tuple[NDArray, NDArray, NDArray]:
        """Times, positions and velocities along the valid part, n samples per segment."""
        k = self.node
        s = np.arange(n) / n
        seg = (self.pos[k:], self.vel[k:], self.acc[k:], self.durations[k:])
        pos, vel, _, _ = (np.asarray(x) for x in _evaluate(*seg, s, np))
        t0 = np.concatenate(([0.0], np.cumsum(seg[3])))
        times = t0[:-1, None] + s[None, :] * seg[3][:, None]
        return (
            np.append(times.ravel(), t0[-1]),
            np.concatenate((pos.reshape(-1, 3), self.pos[-1:])),
            np.concatenate((vel.reshape(-1, 3), self.vel[-1:])),
        )


# Quintic Hermite basis: coefficients of (p0, v0*T, a0*T^2, p1, v1*T, a1*T^2) for s^0 ... s^5
_HERMITE = np.array(
    [
        [1, 0, 0, -10, 15, -6],
        [0, 1, 0, -6, 8, -3],
        [0, 0, 0.5, -1.5, 1.5, -0.5],
        [0, 0, 0, 10, -15, 6],
        [0, 0, 0, -4, 7, -3],
        [0, 0, 0, 0.5, -1, 0.5],
    ]
)


def _jerk_matrix() -> NDArray:
    """Matrix Q of the integral of the squared jerk over s in [0, 1] for the Hermite data."""
    power = np.zeros((6, 6))
    for i in range(3, 6):
        for j in range(3, 6):
            ci, cj = i * (i - 1) * (i - 2), j * (j - 1) * (j - 2)
            power[i, j] = ci * cj / (i + j - 5)
    return _HERMITE @ power @ _HERMITE.T


_JERK = _jerk_matrix()


def _evaluate(
    pos: Array, vel: Array, acc: Array, T: Array, s: NDArray, xp: object = jp
) -> tuple[Array, ...]:
    """Position, velocity, acceleration and jerk of all segments at the phases s: (seg, s, 3)."""
    t = T[:, None]
    data = xp.stack(
        (pos[:-1], vel[:-1] * t, acc[:-1] * t**2, pos[1:], vel[1:] * t, acc[1:] * t**2), axis=1
    )
    out = []
    coef = _HERMITE
    for k in range(4):
        basis = coef @ np.stack([s**i for i in range(coef.shape[1])])  # (6, s)
        value = xp.einsum("nkd,ks->nsd", data, xp.asarray(basis, dtype=pos.dtype))
        out.append(value / T[:, None, None] ** k)
        coef = coef[:, 1:] * np.arange(1, coef.shape[1])
    return tuple(out)


def _min_jerk(pos: Array, T: Array, start: Start) -> tuple[Array, Array]:
    """Velocities and accelerations of the nodes that minimize the integral of squared jerk."""
    n = T.shape[0]
    scale = jp.stack((jp.ones(n), T, T**2, jp.ones(n), T, T**2), axis=1)
    Q = jp.asarray(_JERK, pos.dtype)[None] * (scale[:, :, None] * scale[:, None, :])
    Q = Q / T[:, None, None] ** 5
    free, fixed = np.array([1, 2, 4, 5]), np.array([0, 3])
    rows = 2 * np.arange(n)[:, None] + np.arange(4)[None, :]
    H = (
        jp.zeros((2 * n + 2, 2 * n + 2))
        .at[rows[:, :, None], rows[:, None, :]]
        .add(Q[:, free[:, None], free[None, :]])
    )
    ends = jp.stack((pos[:-1], pos[1:]), axis=1)
    g = jp.zeros((2 * n + 2, 3)).at[rows].add(Q[:, free[:, None], fixed[None, :]] @ ends)
    # The start node and everything before it is fixed
    given = jp.repeat(jp.arange(n + 1) <= start.node, 2)
    value = jp.tile(jp.stack((start.vel, start.acc)), (n + 1, 1)) * given[:, None]
    rhs = jp.where(given[:, None], value, -(g + H @ value))
    keep = ~given[:, None] & ~given[None, :]
    H = jp.where(keep, H, 0.0) + jp.diag(given.astype(pos.dtype))
    d = 1.0 / jp.sqrt(jp.diag(H))  # Jacobi scaling, required in single precision
    x = d[:, None] * jp.linalg.solve(H * d[:, None] * d[None, :], d[:, None] * rhs)
    return x[0::2], x[1::2]


def _norm(x: Array) -> Array:
    return jp.sqrt(jp.sum(x**2, axis=-1) + 1e-9)


def _unpack(z: dict, track: Track, start: Start) -> tuple[Array, ...]:
    """Nodes and durations of the decision variables."""
    n_legs = track.sequence.shape[0]
    gates = track.gates_pos[track.sequence]
    pos = jp.concatenate((z["mid"], gates[:, None, :]), axis=1).reshape(-1, 3)
    pos = jp.concatenate((start.pos[None], pos))
    T = T_MIN + jp.exp(z["log_t"])
    k = jp.arange(n_legs * (N_MID + 1) + 1)
    past = k <= start.node
    pos = jp.where(past[:, None], start.pos, pos)
    T = jp.where(k[:-1] < start.node, 1.0, T)
    vel, acc = _min_jerk(pos, T, start)
    return pos, vel, acc, T


def _cost(z: dict, track: Track, start: Start, lim: Limits, weight: float) -> Array:
    """Total time plus weighted constraint violations."""
    pos, vel, acc, T = _unpack(z, track, start)
    n_seg = T.shape[0]
    valid = (jp.arange(n_seg) >= start.node).astype(pos.dtype)
    s = (np.arange(N_SAMPLES) + 0.5) / N_SAMPLES
    p, v, a, j = _evaluate(pos, vel, acc, T, s)
    f = a + jp.array([0.0, 0.0, GRAVITY])
    thrust = _norm(f)

    def hinge(x: Array) -> Array:
        return jp.maximum(x, 0.0) ** 2

    pen = 0.01 * (hinge(thrust - lim.thrust_max) + hinge(lim.thrust_min - thrust))
    pen += 0.01 * hinge(jp.cos(lim.tilt_max) * thrust - f[..., 2])
    pen += 0.3 * hinge(_norm(v) - lim.v_max)
    # Arena (not at the start on the ground)
    pen += 10 * jp.sum(hinge(track.low[:2] + lim.wall_dist - p[..., :2]), axis=-1)
    pen += 10 * jp.sum(hinge(p[..., :2] - track.high[:2] + lim.wall_dist), axis=-1)
    z_min = jp.where(jp.arange(n_seg) == 0, -1.0, lim.z_min)[:, None]
    pen += 10 * (hinge(z_min - p[..., 2]) + hinge(p[..., 2] - lim.z_max))
    # Poles: vertical capsules
    rel = p[..., None, :] - track.poles
    above = jp.maximum(rel[..., 2], 0.0)
    dist = _norm(jp.concatenate((rel[..., :2], above[..., None]), axis=-1))
    need = lim.pole_dist + lim.unknown_margin * ~track.poles_known
    pen += 30 * jp.sum(hinge(need - dist), axis=-1)
    # Gates: square frame (inner half width 0.2, outer 0.36) on a stand
    rel = p[..., None, :] - track.gates_pos
    local = jp.einsum("gji,nsgj->nsgi", track.gates_rot, rel)
    ax, ay, az = jp.abs(local[..., 0]), jp.abs(local[..., 1]), jp.abs(local[..., 2])
    ring = jp.maximum(jp.abs(jp.maximum(ay, az) - 0.28) - 0.08, 0.0)
    frame = _norm(jp.stack((ring, jp.maximum(ax - 0.01, 0.0)), axis=-1))
    stand = jp.stack((ax - 0.05, ay - 0.05, local[..., 2] + 0.36), axis=-1)
    dist = jp.minimum(frame, _norm(jp.maximum(stand, 0.0)))
    need = lim.frame_dist + lim.unknown_margin * ~track.gates_known
    need = jp.broadcast_to(need, (n_seg, len(track.gates_pos)))
    passage = np.arange(n_seg) // (N_MID + 1)
    first = np.arange(n_seg) % (N_MID + 1) == 0
    entering = ~first[:, None] & (
        track.sequence[passage][:, None] == jp.arange(len(track.gates_pos))
    )
    leaving = (first & (passage > 0))[:, None] & (
        track.sequence[np.maximum(passage - 1, 0)][:, None] == jp.arange(len(track.gates_pos))
    )
    # Slow in the vicinity of a gate that is not revealed yet, to be able to correct the path
    again = jp.any(jp.triu(track.sequence[:, None] == track.sequence[None, :], k=1), axis=0)
    unknown = ~track.gates_known[track.sequence] & ~again  # A second passage is always known
    target = local[np.arange(n_seg), :, track.sequence[passage]]
    near = jax.nn.sigmoid((lim.reveal_dist - _norm(target[..., :2])) / 0.05)
    near *= unknown[passage][:, None]
    offset = _norm(target[..., 1:2])
    v_near = jp.maximum(lim.v_unknown - lim.v_offset * offset, 1.0)
    pen += lim.speed_weight * near * hinge(_norm(v) - v_near)
    # Fly through the opening in the right direction only: without this, turning around in the
    # gate plane would be a local minimum
    normal = track.gates_rot[track.sequence][:, :, 0] * track.direction[:, None]
    inside = jax.nn.sigmoid((lim.through_dist - ax) / 0.03)
    inside *= jax.nn.sigmoid((0.3 - jp.maximum(ay, az)) / 0.03)
    for leg, used in ((passage, passage >= 0), (np.maximum(passage - 1, 0), passage > 0)):
        at_gate = inside[np.arange(n_seg), :, track.sequence[leg]]
        along = jp.sum(v * normal[leg][:, None], axis=-1)
        pen += 0.5 * used[:, None] * at_gate * hinge(lim.v_through - along)
    need = jp.where(entering | leaving, lim.frame_dist_target, need)
    pen += lim.frame_weight * jp.sum(hinge(need[:, None, :] - dist), axis=-1)
    running = jp.sum(valid * T * (jp.mean(pen, axis=1)))
    smooth = jp.sum(valid * T * jp.mean(jp.sum(j**2, axis=-1), axis=1))
    # Gate crossings
    idx = (np.arange(track.sequence.shape[0]) + 1) * (N_MID + 1)
    ahead = (idx > start.node).astype(pos.dtype)
    v_gate = vel[idx]
    speed = _norm(v_gate)
    along = jp.sum(v_gate * normal, axis=-1)
    v_lim = jp.where(unknown, lim.v_unknown, lim.v_known)
    gate = lim.speed_weight * hinge(speed - v_lim) + 0.5 * hinge(
        jp.cos(lim.angle_max) * speed - along
    )
    gate += 0.5 * hinge(lim.v_through - along)
    total = jp.sum(valid * T) + lim.jerk_weight * smooth
    return total + weight * (running * 10 + jp.sum(ahead * gate))


@partial(jax.jit, static_argnames=("n_iter",))
def _optimize(
    z: dict, track: Track, start: Start, lim: Limits, n_iter: int, lr: float, w0: float, w1: float
) -> tuple[dict, Array]:
    """Adam with a decaying step size and a growing penalty weight."""
    grad = jax.grad(_cost)

    def step(carry: tuple, i: Array) -> tuple[tuple, None]:
        z, m, s = carry
        phase = i / n_iter
        g = grad(z, track, start, lim, w0 * (w1 / w0) ** phase)
        size = jp.sqrt(sum(jp.sum(x**2) for x in jax.tree.leaves(g)))
        ok = jp.isfinite(size)
        g = jax.tree.map(lambda x: jp.where(ok, x / jp.maximum(1.0, size / 20.0), 0.0), g)
        m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        s = jax.tree.map(lambda s, g: 0.97 * s + 0.03 * g**2, s, g)
        rate = lr * (1 - 0.9 * phase)
        c1, c2 = 1 - 0.9 ** (i + 1), 1 - 0.97 ** (i + 1)
        z = jax.tree.map(lambda z, m, s: z - rate * (m / c1) / (jp.sqrt(s / c2) + 1e-6), z, m, s)
        return (z, m, s), None

    zero = jax.tree.map(jp.zeros_like, z)
    (z, _, _), _ = jax.lax.scan(step, (z, zero, zero), jp.arange(n_iter, dtype=jp.float32))
    return z, _cost(z, track, start, lim, w1)


_optimize_batch = jax.jit(
    jax.vmap(_optimize, in_axes=(0, None, None, None, None, None, None, None)), static_argnums=(4,)
)
_unpack_jit = jax.jit(_unpack)


class TrackPlanner:
    """Plans the trajectory through all gates and updates it when objects are revealed."""

    def __init__(self, obs: dict, low: NDArray, high: NDArray, limits: Limits, seed: int = 0):
        """Store the track description.

        Args:
            obs: Initial observation.
            low: Lower position limits of the arena.
            high: Upper position limits of the arena.
            limits: Limits of the trajectory.
            seed: Seed of the random initial guesses.
        """
        self.device = jax.devices("cpu")[0]
        self.limits = limits
        self.sequence = np.asarray(obs["gate_sequence"], np.int32)
        self._direction = np.sign(np.asarray(obs["gate_sequence_direction"], np.float32))
        self._low, self._high = np.asarray(low, np.float32), np.asarray(high, np.float32)
        self._rng = np.random.default_rng(seed)
        self.guess: dict | None = None  # Decision variables of the last plan

    def _track(self, obs: dict) -> Track:
        return Track(
            np.asarray(obs["gates_pos"], np.float32),
            R.from_quat(obs["gates_quat"]).as_matrix().astype(np.float32),
            np.asarray(obs["gates_visited"], bool),
            np.asarray(obs["obstacles_pos"], np.float32),
            np.asarray(obs["obstacles_visited"], bool),
            self.sequence,
            self._direction,
            self._low,
            self._high,
        )

    def _trajectory(self, track: Track, start: Start, cost: float) -> Trajectory:
        nodes = (np.asarray(x, float) for x in _unpack_jit(self.guess, track, start))
        return Trajectory(*nodes, int(start.node), float(cost))

    def _guesses(self, track: Track, start: NDArray, n: int, sigma: float) -> dict:
        """Random initial guesses: leave every gate and approach the next one along their axes."""
        gates = track.gates_pos[self.sequence]
        normal = track.gates_rot[self.sequence][:, :, 0] * self._direction[:, None]
        after = np.concatenate((start[None] + [[0, 0, 0.4]], gates[:-1] + 0.5 * normal[:-1]))
        mid = np.linspace(after, gates - 0.5 * normal, N_MID, axis=1)
        noise = self._rng.normal(size=(n, *mid.shape)) * [sigma, sigma, 0.5 * sigma]
        noise[0] = 0.0
        mid = np.clip(mid + noise, self._low + [0.3, 0.3, 0.4], self._high - [0.3, 0.3, 0.3])
        return {"mid": mid.astype(np.float32), "log_t": self._durations(mid, gates, start)}

    @staticmethod
    def _durations(mid: NDArray, gates: NDArray, start: NDArray) -> NDArray:
        """Initial guess of the segment durations (logarithmic) for guesses of the free nodes."""
        gates = np.broadcast_to(gates[:, None], (*mid.shape[:2], 1, 3))
        nodes = np.concatenate((mid, gates), axis=2).reshape(len(mid), -1, 3)
        first = np.broadcast_to(start, (len(mid), 1, 3))
        length = np.linalg.norm(np.diff(nodes, axis=1, prepend=first), axis=-1)
        return np.log(0.1 + length / 1.5).astype(np.float32)

    def _solve(
        self, z: dict, track: Track, start: Start, n_iter: int, lr: float, w0: float
    ) -> Trajectory:
        """Optimize a batch of guesses and keep the best one."""
        with jax.default_device(self.device):
            z, cost = _optimize_batch(z, track, start, self.limits, n_iter, lr, w0, WEIGHT)
            cost = np.nan_to_num(np.asarray(cost), nan=np.inf)
            best = int(np.argmin(cost))
            self.guess = {k: np.array(v[best]) for k, v in z.items()}
            return self._trajectory(track, start, cost[best])

    def plan(self, obs: dict, n_guesses: int = 96, n_iter: int = 400) -> Trajectory:
        """Plan the whole trajectory from the observed state with many random initial guesses."""
        track, start = self._track(obs), self._start(obs, np.zeros(3), 0)
        pos = start.pos
        return self._solve(self._guesses(track, pos, n_guesses, 0.4), track, start, n_iter, 0.03, 1)

    def replan(self, obs: dict, acc: NDArray, node: int, remaining: float) -> Trajectory:
        """Optimize the remaining trajectory again from the current state (a few milliseconds).

        Args:
            obs: Current observation.
            acc: Current acceleration.
            node: Node at the beginning of the current segment, replaced by the current state.
            remaining: Remaining duration of the current segment.
        """
        track, start = self._track(obs), self._start(obs, acc, node)
        z = {k: v.copy() for k, v in self.guess.items()}
        z["log_t"][node] = np.log(max(remaining - T_MIN, 0.01))
        return self._improve(z, track, start, 40, 0.015, WEIGHT)

    def reroute(self, obs: dict, acc: NDArray, straight: bool = False) -> Trajectory:
        """Try one random new way through the next gate, keeping the rest as initial guess.

        Required if a revealed object blocks the route: the gradient does not lead around it. Call
        it in consecutive control steps and keep the best result.

        Args:
            obs: Current observation.
            acc: Current acceleration.
            straight: Try the straight way instead of a random one.
        """
        track, leg = self._track(obs), int(obs["n_gates_passed"])
        start = self._start(obs, acc, leg * (N_MID + 1))
        # New guess for the way to the next gate and from there to the one after it
        gates = track.gates_pos[self.sequence[leg : leg + 2]]
        normal = track.gates_rot[self.sequence[leg : leg + 2]][:, :, 0]
        normal = normal * self._direction[leg : leg + 2, None]
        way = np.linspace(start.pos, gates[0] - 0.4 * normal[0], N_MID + 1)[None, 1:]
        if len(gates) > 1:
            after = np.linspace(gates[0] + 0.5 * normal[0], gates[1] - 0.5 * normal[1], N_MID)
            way = np.concatenate((way, after[None]))
        if not straight:
            way = way + self._rng.normal(size=way.shape) * [0.4, 0.4, 0.2]
        way = np.clip(way, self._low + [0.3, 0.3, 0.4], self._high - [0.3, 0.3, 0.3])
        z = {k: v.copy() for k, v in self.guess.items()}
        z["mid"][leg : leg + 2] = way
        seg = slice(leg * (N_MID + 1), (leg + 2) * (N_MID + 1))
        z["log_t"][seg] = self._durations(way[None], gates, start.pos)[0]
        return self._improve(z, track, start, 60, 0.03, 3.0)

    def _improve(
        self, z: dict, track: Track, start: Start, n_iter: int, lr: float, w0: float
    ) -> Trajectory:
        """Optimize a single guess."""
        with jax.default_device(self.device):
            z, cost = _optimize(z, track, start, self.limits, n_iter, lr, w0, WEIGHT)
            self.guess = {k: np.array(v) for k, v in z.items()}
            return self._trajectory(track, start, cost)

    @staticmethod
    def _start(obs: dict, acc: NDArray, node: int) -> Start:
        state = (np.asarray(x, np.float32) for x in (obs["pos"], obs["vel"], acc))
        return Start(*state, np.int32(node))
