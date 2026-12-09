"""Fly (real drone or simulation) and record every control step to ``logs/flights/``.

The controller is wrapped at load time, so neither the controllers nor ``deploy.py``/``sim.py`` are
modified. Every step is written immediately: the log survives a crash of the drone or the program.

Usage:

    python scripts/fly_logged.py --controller racing_mpcc_safe.py          # Real drone
    python scripts/fly_logged.py --controller racing_mpcc_safe.py --sim    # Simulation

Analyze the result with ``python scripts/analyze_flight.py``.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import fire
import numpy as np

from lsy_drone_racing.utils import load_controller

if TYPE_CHECKING:
    from lsy_drone_racing.control.controller import Controller

LOG_DIR = Path(__file__).parents[1] / "logs" / "flights"
# Internal values of the MPCC controllers worth recording (skipped if a controller lacks them)
INTERNALS = ("theta", "thrust_scale", "thrust_state", "fail_count")

logger = logging.getLogger(__name__)


def _plain(value: Any) -> Any:
    """Convert a value to a JSON type with short floats."""
    value = np.asarray(value)
    return (np.round(value.astype(float), 5) if value.dtype.kind == "f" else value).tolist()


def logged(controller_cls: type[Controller], name: str, source: str) -> type[Controller]:
    """Create a subclass of the controller that records its inputs and outputs."""

    class LoggedController(controller_cls):
        def __init__(self, obs: dict, info: dict, config: dict):
            super().__init__(obs, info, config)
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%m%d_%H%M%S_%f")[:-3]
            path = LOG_DIR / f"{stamp}_{source}_{Path(name).stem}.jsonl"
            self._log_file = open(path, "w", buffering=1)  # Line buffered
            self._log_start = time.perf_counter()
            self._log_write(
                type="start",
                controller=name,
                source=source,
                drone=config.sim.drone,
                freq=config.env.freq,
                gate_sequence=obs["gate_sequence"],
            )
            logger.info(f"Recording the flight to {path}")

        def _log_write(self, **values: Any):
            try:
                record = {k: v if isinstance(v, str) else _plain(v) for k, v in values.items()}
                self._log_file.write(json.dumps(record) + "\n")
            except (OSError, TypeError, ValueError) as e:  # Never endanger the flight
                logger.warning(f"Flight log entry lost: {e}")

        def compute_control(self, obs: dict, info: dict | None = None) -> np.ndarray:
            t = time.perf_counter()
            action = super().compute_control(obs, info)
            values = {k: v for k, v in obs.items() if not k.startswith("gate_sequence")}
            for key in INTERNALS:
                if hasattr(self, f"_{key}"):
                    values[key] = getattr(self, f"_{key}")
            if hasattr(self, "_path") and hasattr(self, "_theta"):
                values["path_pos"] = self._path(np.array([self._theta]))[0][0]
            solve_time = time.perf_counter() - t
            self._log_write(
                type="step", t=t - self._log_start, solve_time=solve_time, action=action, **values
            )
            return action

        def step_callback(
            self,
            action: np.ndarray,
            obs: dict,
            reward: float,
            terminated: bool,
            truncated: bool,
            info: dict,
        ) -> bool:
            finished = super().step_callback(action, obs, reward, terminated, truncated, info)
            if terminated or truncated or finished:
                self._log_write(
                    type="end",
                    t=time.perf_counter() - self._log_start,
                    n_gates_passed=obs["n_gates_passed"],
                    terminated=terminated,
                    truncated=truncated,
                )
            return finished

    return LoggedController


def main(controller: str, config: str = "level2.toml", sim: bool = False, **kwargs: Any):
    """Run ``deploy.py`` (or ``sim.py``) with a recorded controller.

    Args:
        controller: The name of the controller file in `lsy_drone_racing/control/`.
        config: The name of the configuration file in `config/`.
        sim: Fly in the simulation instead of on the real drone.
        kwargs: Further arguments of the launched script, e.g. `render` or `n_runs`.
    """
    if sim:
        import sim as script

        run: Callable = script.simulate
    else:
        import deploy as script

        run = script.main
    source = "sim" if sim else "real"
    script.load_controller = lambda path: logged(load_controller(path), path.name, source)
    run(config=config, controller=controller, **kwargs)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("jax").setLevel(logging.ERROR)
    for name in (__name__, "lsy_drone_racing", "deploy", "sim"):
        logging.getLogger(name).setLevel(logging.INFO)
    fire.Fire(main)
