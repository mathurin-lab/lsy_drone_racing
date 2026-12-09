"""Analyze flights recorded with ``fly_logged.py``: gate crossings, altitude, thrust and latency.

Usage:

    python scripts/analyze_flight.py                      # Latest flight
    python scripts/analyze_flight.py logs/flights/*.jsonl

Prints a report per flight and saves a plot next to each log.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from scipy.spatial.transform import Rotation as R

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG_DIR = Path(__file__).parents[1] / "logs" / "flights"


def load(path: Path) -> tuple[dict, dict[str, np.ndarray], dict | None]:
    """Load a log as (start record, arrays over the steps, end record or None if aborted)."""
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:  # Last line of a killed program
            break
    steps = [r for r in records if r["type"] == "step"]
    data = {k: np.array([s[k] for s in steps]) for k in (steps[0] if steps else {}) if k != "type"}
    end = next((r for r in records if r["type"] == "end"), None)
    if data and not is_sim(records[0]):
        data["t"] = data["t"] - data["t"][0]
    elif data:  # The simulation does not run in real time
        data["t"] = np.arange(len(steps)) / records[0]["freq"]
    return records[0], data, end


def is_sim(start: dict) -> bool:
    """Whether the flight was simulated."""
    return start["source"] == "sim"


def gate_frame(d: dict[str, np.ndarray], i: int, gate: int) -> tuple[np.ndarray, np.ndarray]:
    """Position and velocity of the drone at step i in the frame of a gate (x: through it)."""
    rot = R.from_quat(d["gates_quat"][i, gate])
    rel = d["pos"][i] - d["gates_pos"][i, gate]
    return rot.apply(rel, inverse=True), rot.apply(d["vel"][i], inverse=True)


def attitude_delay(d: dict[str, np.ndarray], drone: str) -> tuple[float, float]:
    """Delay [s] of the attitude command that explains the measured roll and pitch best.

    The identified attitude model is simulated with the delayed recorded commands. Returns the
    delay and the remaining RMS error [rad].
    """
    p = load_params(Dynamics.so_rpy_rotor_drag, drone)
    k, c, b = (np.asarray(p[n], float)[:2] for n in ("rpy_coef", "rpy_rates_coef", "cmd_rpy_coef"))
    measured = R.from_quat(d["quat"]).as_euler("xyz")[:, :2]
    dt = 0.001
    time = np.arange(0.0, d["t"][-1], dt)
    sent = d["t"] + (d["solve_time"] if d["real"] else 0.0)
    best = (0.0, np.inf)
    for delay in np.arange(0.0, 0.121, 0.005):
        idx = np.searchsorted(sent, time - delay, side="right") - 1
        cmd = np.where(idx[:, None] >= 0, d["action"][np.maximum(idx, 0), :2], 0.0)
        x, v = measured[0].copy(), np.zeros(2)
        out = np.empty((len(time), 2))
        for i, u in enumerate(cmd):
            out[i] = x
            v = v + dt * (k * x + c * v + b * u)
            x = x + dt * v
        model = np.stack([np.interp(d["t"], time, out[:, a]) for a in range(2)], axis=1)
        rms = float(np.sqrt(np.mean((model - measured) ** 2)))
        if rms < best[1]:
            best = (float(delay), rms)
    return best


def report(path: Path):
    """Print the report of a flight and save its plot."""
    start, d, end = load(path)
    print(f"\n=== {path.name}")
    if not d or len(d["t"]) < 10:
        print("Too short to analyze")
        return
    d["real"] = not is_sim(start)
    sequence = start["gate_sequence"]
    t, passed = d["t"], d["n_gates_passed"].astype(int)
    n_end = int(end["n_gates_passed"]) if end else int(passed[-1])
    result = "FINISHED" if n_end == len(sequence) else "NOT FINISHED"
    print(f"{result}: {n_end}/{len(sequence)} gates, {t[-1]:.2f} s" + ("" if end else " (aborted)"))

    speed = np.linalg.norm(d["vel"], axis=1)
    tilt = np.arccos(np.clip(R.from_quat(d["quat"]).as_matrix()[:, 2, 2], -1, 1))
    print("Crossings, offset from the gate center in cm (opening: +-20):")
    print("  passage  gate  time  lateral  height  speed  tilt[deg]  climb[m/s]  thrust scale")
    crossings = []
    for k in range(n_end):
        i = int(np.argmax(passed > k)) - 1 if passed[-1] > k else len(t) - 1
        rel, vel = gate_frame(d, i, sequence[k])
        rel = rel - vel * rel[0] / vel[0]  # Extrapolate at most one step to the gate plane
        scale = d["thrust_scale"][i] if "thrust_scale" in d else np.nan
        crossings.append(t[i])
        print(
            f"  {k + 1:7d}  {sequence[k] + 1:4d}  {t[i]:4.2f}  {100 * rel[1]:+7.1f}  "
            f"{100 * rel[2]:+6.1f}  {speed[i]:5.2f}  {np.rad2deg(tilt[i]):9.0f}  "
            f"{d['vel'][i, 2]:+10.2f}  {scale:12.2f}"
        )
    if n_end < len(sequence):
        rel, _ = gate_frame(d, -1, sequence[n_end])
        print(f"Last position relative to the next gate (number {sequence[n_end] + 1}) in cm:")
        print(
            f"  along {100 * rel[0]:+.0f}, lateral {100 * rel[1]:+.0f}, height {100 * rel[2]:+.0f}"
        )
    delay, rms = attitude_delay(d, start["drone"])
    print(f"Extra attitude delay: {1000 * delay:.0f} ms (RMS error {np.rad2deg(rms):.1f} deg)")
    print(
        f"Solve time: median {1000 * np.median(d['solve_time']):.1f} ms, "
        f"max {1000 * d['solve_time'].max():.1f} ms"
    )
    if d["real"]:
        period = np.diff(t)
        print(f"Control period: max {1000 * period.max():.0f} ms (goal {1000 / start['freq']:.0f})")
    if "fail_count" in d:
        print(f"Steps with a solver failure: {np.count_nonzero(d['fail_count'])}")

    fig, axes = plt.subplots(5, 1, figsize=(9, 11), sharex=True)
    axes[0].plot(t, d["pos"][:, 2], label="drone")
    if "path_pos" in d:
        axes[0].plot(t, d["path_pos"][:, 2], "--", label="path")
        axes[1].plot(t, 100 * np.linalg.norm(d["pos"] - d["path_pos"], axis=1))
    axes[0].legend()
    axes[2].plot(t, speed)
    axes[3].plot(t, np.rad2deg(tilt))
    axes[4].plot(t, d["action"][:, 3], label="command [N]")
    if "thrust_scale" in d:
        axes[4].plot(t, d["thrust_scale"], label="estimated scale [-]")
    axes[4].legend()
    labels = ("height [m]", "path error [cm]", "speed [m/s]", "tilt [deg]", "thrust")
    for ax, label in zip(axes, labels):
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        for c in crossings:
            ax.axvline(c, color="k", lw=0.8, ls=":")
    axes[0].set_title(f"{path.stem} (dotted: gate crossings)")
    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=120)
    plt.close(fig)
    print(f"Plot: {path.with_suffix('.png')}")


if __name__ == "__main__":
    files = [Path(f) for f in sys.argv[1:]] or sorted(LOG_DIR.glob("*.jsonl"))[-1:]
    if not files:
        sys.exit(f"No flights in {LOG_DIR}")
    for file in files:
        report(file)
