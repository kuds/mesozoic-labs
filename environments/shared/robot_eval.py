"""Robot-only evaluation evidence. No field participates in training or certification."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any

from .curriculum.command_evaluation import info_command_family
from .episode_ledger import EpisodeLedger
from .gait.balance_telemetry import actuator_force_limits
from .gait.robot_health import drive_names, evaluation_rows
from .model_id import ModelId

logger = logging.getLogger(__name__)
ROBOT_LEDGER_FILENAME = "eval_robot_health.csv"


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rank(row: dict[str, Any]) -> tuple[float, ...]:
    return tuple(_number(row.get(key)) or 0.0 for key in ("longest_near_limit_ms", "near_limit_ms", "peak_fraction"))


def summarize_panel(rows: list[dict[str, Any]], *, episodes: int) -> dict[str, Any]:
    """Reduce either live or CSV rows. Count simultaneous hits only once per episode."""
    usable = [r for r in rows if r["coverage"] == "measured"]
    measured = {r["episode"] for r in usable}
    affected = {r["episode"] for r in usable if float(r["near_limit_ms"]) > 0}
    worst = None
    if usable:
        row = max(usable, key=_rank)
        worst = {k: row.get(k) for k in ("actuator", "family", "speed_band", "outcome")}
        for key in ("episode", "env", "panel_seed", "worker_episode"):
            value = row.get(key)
            worst[key] = int(value) if value not in ("", None) else None
        for key in (
            "speed_mps",
            "heading_rad",
            "peak_fraction",
            "peak_nm",
            "near_limit_ms",
            "longest_near_limit_ms",
            "first_near_limit_s",
        ):
            worst[key] = _number(row.get(key))
    rms = max(usable, key=lambda r: float(r["rms_nm"]), default=None)
    summary: dict[str, Any] = {
        "episodes": episodes,
        "measured": len(measured),
        "affected": len(affected) if measured else None,
        "unmeasured_drives": len(rows) - len(usable),
        "worst": worst,
        "peak_rms_nm": float(rms["rms_nm"]) if rms else None,
        "rms_actuator": rms["actuator"] if rms else None,
    }
    for outcome in ("completed", "failed"):
        subset = {r["episode"] for r in rows if r["outcome"] == outcome}
        summary[outcome] = {
            "episodes": len(subset),
            "measured": len(subset & measured),
            "affected": len(subset & affected) if subset & measured else None,
        }
    return summary


class RobotEvaluation:
    """One auxiliary ledger per stage. Only the current panel and alert streaks are used live."""

    def __init__(self, model_id: ModelId, stage: int | str, directory: Path | None, panel_seed: int | None):
        from .plant_contract import load_plant_versions
        from .stage_manifest import resolve_stage_key

        path = directory / ROBOT_LEDGER_FILENAME if directory else None
        self.ledger = EpisodeLedger(path, fixed_columns=("timesteps", "episode", "env", "actuator"))
        version = load_plant_versions()[1].get(model_id)
        self.identity = {
            "schema": "mesozoic.robot-health/v1",
            **model_id.record(),
            "physics_revision": version.physics_revision if version else None,
            "stage": resolve_stage_key(model_id, stage).id if version else str(stage),
            "run_dir": directory.parent.name if directory else None,
            "panel_seed": panel_seed,
        }
        self._rows: list[dict[str, Any]] = []
        self._ordinals: Counter[int] = Counter()
        self._streaks: dict[tuple[str, str, str], int] = {}
        self.latest: dict[str, Any] = {}
        self.progress_warnings: list[dict[str, Any]] = []
        self._warned = False

    def capture(self, trace: Any, env: Any, worker: int, episode: int, info: Any, settle_steps: int) -> None:
        """The live env can already be on the next reset. Only use its nominal layout."""
        ordinal = self._ordinals[worker]
        self._ordinals[worker] += 1
        try:
            names = drive_names(env.model)
            with env.nominal_physics():
                nominal = actuator_force_limits(env.model)
            speed = _number(info.get("desired_speed"))
            family = str(self.identity["stage"]) if speed is None else info_command_family(info)
            band = ""
            if speed:
                lower = math.floor(speed * 40) / 40
                band = f"[{lower:.3f}, {lower + 0.025:.3f})"
            meta = {
                **self.identity,
                "env": worker,
                "episode": episode,
                "worker_episode": ordinal,
                "family": family,
                "speed_band": band,
                "speed_mps": speed,
                "heading_rad": _number(info.get("desired_heading")),
                "outcome": "completed" if info.get("TimeLimit.truncated") else "failed",
            }
            rows: list[dict[str, Any]]
            if trace is None:
                rows = [{"actuator": name} for name in names]
            else:
                rows = evaluation_rows(trace, names, settle_steps=settle_steps)
            for i, row in enumerate(rows):
                row.update(
                    meta,
                    nominal_lower_nm=_number(nominal[i, 0]),
                    nominal_upper_nm=_number(nominal[i, 1]),
                    coverage="measured" if row.get("peak_fraction") is not None else "unavailable",
                )
            # At most one short signed waveform per episode, around the worst drive's first hit.
            worst = max(rows, key=_rank)
            if worst.get("first_near_limit_s") is not None:
                dt = trace.dt / trace.frame_skip
                index = round(worst["first_near_limit_s"] / dt)
                start = max(0, index - 10)
                forces = trace.actuator_force_substep.reshape(-1, len(names))
                samples = forces[start : index + 11, names.index(worst["actuator"])]
                worst["event_start_s"] = start * dt
                worst["sample_dt_s"] = dt
                worst["event_nm_json"] = json.dumps(samples.tolist(), allow_nan=False)
            self._rows.extend(rows)
        except Exception:  # noqa: BLE001 - reporting must never change a rollout
            self._warn_once()

    def _warn_once(self) -> None:
        if not self._warned:
            self._warned = True
            logger.warning("Robot evaluation telemetry incomplete. Training continues.", exc_info=True)

    def publish(self, timesteps: int, episodes: int, log: Any) -> None:
        rows, self._rows = self._rows, []
        self._ordinals.clear()
        try:
            for row in rows:
                row["timesteps"] = timesteps
            self.ledger.extend(rows)
            self.latest = {"timesteps": timesteps, **summarize_panel(rows, episodes=episodes)}
            self._report(rows, log)
        except Exception:  # noqa: BLE001 - reporting must never change a rollout
            self.latest = {"timesteps": timesteps, "episodes": episodes, "measured": 0}
            self._streaks.clear()
            self._warn_once()

    def _report(self, rows: list[dict[str, Any]], log: Any) -> None:
        panel = self.latest
        keys = {(r["actuator"], r["family"], r["speed_band"]) for r in rows if (r.get("near_limit_ms") or 0) > 0}
        incomplete = panel["measured"] < panel["episodes"] or panel["unmeasured_drives"]
        self._streaks = {} if incomplete else {key: self._streaks.get(key, 0) + 1 for key in keys}
        # First occurrence, next comparable panel, then once every ten while it persists.
        alert = sorted({drive for (drive, _, _), n in self._streaks.items() if n in (1, 2) or n % 10 == 0})
        recurring = sorted({drive for (drive, _, _), n in self._streaks.items() if n >= 2})
        panel["recurring_drives"] = recurring
        worst = panel["worst"]
        if incomplete or alert:
            msg = (
                f"Robot evaluation at {panel['timesteps']:,} steps: "
                f"{panel['affected']}/{panel['measured']} measured episodes near torque cap"
            )
            if not panel["measured"]:
                msg = f"Robot evaluation at {panel['timesteps']:,} steps: no torque measurements"
            if incomplete:
                msg += f" (incomplete coverage, {panel['episodes']} expected)"
            if worst and panel["affected"]:
                msg += (
                    f", {worst['actuator']} longest {worst['longest_near_limit_ms']:.2f} ms, "
                    f"episode {int(worst['episode'])}, first hit {worst['first_near_limit_s']:.3f} s"
                )
                if worst["speed_mps"] is not None:
                    msg += f", command {worst['speed_mps']:.3f} m/s"
                if worst["panel_seed"] is not None:
                    msg += f", panel seed {worst['panel_seed']}"
            if alert:
                msg += ", alerting drives: " + ", ".join(alert)
            if recurring:
                msg += ", recurring: " + ", ".join(recurring)
            logger.warning("%s", msg)
            self.progress_warnings.append({"timesteps": panel["timesteps"], "source": "robot_eval", "message": msg})
            del self.progress_warnings[:-10]
        for key in ("measured", "affected", "episodes", "peak_rms_nm"):
            if panel[key] is not None:
                log.record("robot_eval/" + key, panel[key])
        if worst:
            for key in ("longest_near_limit_ms", "peak_fraction"):
                log.record("robot_eval/" + key, worst[key])
