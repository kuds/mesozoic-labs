"""Compare policy/optimizer diagnostics and in-training evaluations across runs.

Windows span the first and last 20% of recorded rollout steps. Sparse
optimizer and termination rows are selected by their own timestamps
within those windows. Termination shares pool the underlying event counts.

RMS action changes pool adjacent control-step pairs over actuators within
episodes. The shared comparison is the clipped command. Pre-clip PPO samples
and commands after the plant filter are separate. A historical reward-side
``action_delta`` alone cannot identify any of these signals.

Usage::

    python environments/shared/scripts/compare_run_diagnostics.py \\
        pre=/path/to/run_a/stage1 post=/path/to/run_b/stage1

    # labels are optional; the directory name is used when omitted
    python environments/shared/scripts/compare_run_diagnostics.py run_a/stage1
"""

import sys
from pathlib import Path

import numpy as np

if (_repo_root := str(Path(__file__).resolve().parents[3])) not in sys.path:
    sys.path.insert(0, _repo_root)

from environments.shared.config import read_recorded_stage_config
from environments.shared.evaluation_history import recorded_horizon_reached, recorded_mean_std, recorded_survival
from environments.shared.file_io import read_json_object
from environments.shared.model_id import ModelId
from environments.shared.run_layout import stage_file
from environments.shared.training_diagnostics import (
    command_reference,
    recorded_timing,
    root_height_label,
    step_windows,
    termination_mix,
)

# Signals worth comparing between two runs, in report order.  Each entry is
# (npz key, display label, n_actuators-normalized?).
_ALGO_SIGNALS = (
    ("algo_std", "policy std (algo_std)", False),
    ("algo_entropy_loss", "entropy loss", False),
    ("algo_approx_kl", "approx KL", False),
    ("algo_clip_fraction", "clip fraction", False),
    ("algo_explained_variance", "explained variance", False),
    ("algo_value_loss", "value loss", False),
    ("algo_grad_norm", "PPO clipped gradient norm", False),
)

_ENV_SIGNALS = (
    ("policy_action_delta", "PPO pre-clip change RMS", True),
    ("clipped_action_delta", "clipped command change RMS", True),
    ("filtered_action_delta", "filtered command change RMS", True),
    ("clipped_action_abs_mean", "mean |clipped command|", False),
    ("filtered_action_abs_mean", "mean |filtered command|", False),
    ("abs_speed", "body speed (m/s)", False),
    ("drift_distance", "mean drift from anchor (m)", False),
    ("distance_traveled", "mean XY path to date (m)", False),
    ("xy_displacement_m", "mean XY offset from spawn (m)", False),
    ("tilt_angle", "tilt (rad)", False),
    ("pelvis_height", "root clearance (m)", False),
)

_WINDOW = 0.20


def _finite(arr):
    arr = np.asarray(arr, dtype=float).reshape(-1)
    return arr[np.isfinite(arr)]


def _n_actuators(stage_dir: Path, config: dict) -> int | None:
    """Read the action dimension from the stage's saved plant identity."""
    for plant in (config.get("plant_identity", config), read_json_object(stage_file(stage_dir, "plant_identity.json"))):
        if not isinstance(plant, dict):
            continue
        dim = plant.get("action_dim") or plant.get("nu")
        if isinstance(dim, int) and not isinstance(dim, bool) and dim > 0:
            return dim
    return None


class Run:
    """One stage directory's diagnostics + evaluation history."""

    def __init__(self, label: str, stage_dir: Path):
        self.label = label
        self.stage_dir = stage_dir
        diag_path = stage_file(stage_dir, "diagnostics.npz")
        if not diag_path.exists():
            raise SystemExit(f"{diag_path} not found")
        with np.load(str(diag_path)) as diag_npz:
            self.diag = {k: np.array(diag_npz[k]) for k in diag_npz.files}
        config = read_recorded_stage_config(stage_dir) or {}
        try:
            self.height_label = root_height_label(ModelId.from_record(config))
        except ValueError:
            self.height_label = "Root height"
        self.drift_anchor = {True: "command event start", False: "spawn", None: "unknown"}[
            command_reference(config, self.diag)
        ]
        self.n_act = _n_actuators(stage_dir, config)
        dimensions = _finite(self.diag.get("action_dim", []))
        if dimensions.size:
            observed = dimensions[0]
            if (
                observed > 0
                and observed.is_integer()
                and np.all(dimensions == observed)
                and self.n_act in (None, observed)
            ):
                self.n_act = int(observed)
            else:
                self.n_act = None
        eval_path = stage_file(stage_dir, "evaluations.npz")
        if eval_path.exists():
            with np.load(str(eval_path)) as eval_npz:
                self.evals: dict[str, np.ndarray] | None = {k: np.array(eval_npz[k]) for k in eval_npz.files}
        else:
            self.evals = None
        self.horizon, self.control_dt_s = recorded_timing(stage_dir, self.diag, self.evals)
        self.terminations = termination_mix(self.diag, last_fraction=_WINDOW)
        self.reached: list[bool] | None = None
        self.survived: list[bool] | None = None
        if self.evals and "results" in self.evals and self.evals["results"].ndim == 2 and self.evals["results"].size:
            self.reached = recorded_horizon_reached(self.evals, self.horizon)[-1]
            self.survived = recorded_survival(self.evals, self.horizon)[-1]

    def signal(self, key: str, normalize: bool):
        """Window means for *key*, RMS-per-joint normalized when asked."""
        clock = "algo_timesteps" if key.startswith("algo_") else "timesteps"
        windows = step_windows(self.diag.get("timesteps"), self.diag.get(clock), _WINDOW)
        values = self.diag.get(key)
        if windows is None or values is None or values.shape != windows[0].shape:
            return None, None
        if not normalize:
            return tuple(float(v.mean()) if v.size else None for v in (_finite(values[mask]) for mask in windows))
        # The first sample of each episode contributes no pair. Pool by
        # observed pair counts before taking the root, never across resets.
        counts = self.diag.get(f"{key}_count")
        if not self.n_act or counts is None or values.shape != counts.shape:
            return None, None

        def rms(window):
            measured = window & np.isfinite(values) & np.isfinite(counts) & (counts > 0)
            if not measured.any() or (values[measured] < 0).any():
                return None
            return float(np.sqrt(np.average(values[measured], weights=counts[measured]) / self.n_act))

        return tuple(rms(mask) for mask in windows)

    def termination_shares(self) -> dict:
        """Event shares in the last fifth of recorded training steps."""
        return self.terminations.shares

    def eval_curve(self):
        """Return (timesteps, per-eval mean reward, per-eval mean length)."""
        if self.evals is None:
            return None
        steps = np.asarray(self.evals.get("timesteps"), dtype=float)
        rewards = np.asarray(self.evals.get("results"), dtype=float)
        lengths = np.asarray(self.evals.get("ep_lengths"), dtype=float)
        if not rewards.size or rewards.ndim != 2 or steps.shape != (len(rewards),):
            return None
        means = recorded_mean_std(lengths)[0] if lengths.shape == rewards.shape else np.full(steps.shape, np.nan)
        return steps, recorded_mean_std(rewards)[0], means

    def full_horizon_share(self) -> float | None:
        """Share reaching the scheduled length in the last screen, including terminal events."""
        return sum(self.reached) / len(self.reached) if self.reached else None


def _delta(a, b):
    if a is None or b is None:
        return ""
    diff = b - a
    return f"{diff:+.3f}"


def _report_signals(runs, signals, heading):
    print(f"\n{heading}")
    print("-" * 96)
    header = f"{'signal':34s}"
    for run in runs:
        header += f"{run.label + ' first→last':>28s}"
    if len(runs) == 2:
        header += f"{'Δ(last)':>12s}"
    print(header)
    for key, label, normalize in signals:
        cells, lasts = [], []
        for run in runs:
            first, last = run.signal(key, normalize)
            lasts.append(last)
            cells.append(" → ".join("n/a" if x is None else f"{x:.3f}" for x in (first, last)))
        if not normalize and all(c == "n/a → n/a" for c in cells):
            continue
        row = f"{label:34s}" + "".join(f"{c:>28s}" for c in cells)
        if len(runs) == 2:
            delta = _delta(lasts[0], lasts[1])
            if key == "drift_distance" and (
                runs[0].drift_anchor == "unknown" or runs[0].drift_anchor != runs[1].drift_anchor
            ):
                delta = "n/a"
            row += f"{delta:>12s}"
        print(row)


def _report_eval(runs):
    print("\nIn-training evaluation history (screening only)")
    print("-" * 96)
    for run in runs:
        curve = run.eval_curve()
        if curve is None:
            reason = "no evaluations.npz" if run.evals is None else "no aligned evaluation results"
            print(f"{run.label}: {reason}")
            continue
        ts, rewards, lengths = curve
        print(f"{run.label}:")
        print(
            f"    evaluations           {len(ts)} through step {ts[-1]:,.0f}, {len(run.evals['results'][-1])} episodes per screen"
        )
        if np.isfinite(rewards).any():
            best = int(np.argmax(np.where(np.isfinite(rewards), rewards, -np.inf)))
            print(f"    best mean reward      {rewards[best]:.1f} at {ts[best]:,.0f} steps")
        latest = f"{rewards[-1]:.1f}" if np.isfinite(rewards[-1]) else "n/a"
        print(f"    last mean reward      {latest}")
        length = f"{lengths[-1]:.1f} steps" if np.isfinite(lengths[-1]) else "n/a"
        if run.control_dt_s and np.isfinite(lengths[-1]):
            length += f" ({lengths[-1] * run.control_dt_s:g} s)"
        print(f"    last mean ep length   {length}")
        if run.horizon is None:
            print("    last horizon reach    n/a (missing, invalid or conflicting max_episode_steps)")
        else:
            duration = f"{run.horizon * run.control_dt_s:g} s" if run.control_dt_s else "control interval unavailable"
            print(f"    scheduled horizon     {run.horizon} steps ({duration})")
            share = run.full_horizon_share()
            if share is None:
                print("    last horizon reach    n/a (episode lengths missing or invalid)")
            else:
                print(f"    last horizon reach    {sum(run.reached)}/{len(run.reached)} ({share:.1%}) by length")
                if run.survived:
                    n, total = sum(run.survived), len(run.survived)
                    print(f"    last survival         {n}/{total} ({n / total:.1%}) without termination")
                else:
                    print("    last survival         n/a (termination causes missing or incomplete)")
        # Decile trace makes a peak-then-decline shape obvious without a plot.
        step = max(1, len(rewards) // 10)
        trace = " ".join(f"{r:.0f}" if np.isfinite(r) else "n/a" for r in rewards[::step])
        print(f"    reward decile trace   {trace}")


def _report_terminations(runs):
    print("\nTermination mix over the last 20% of recorded rollout steps (excludes time limits)")
    print("-" * 96)
    reasons = sorted({r for run in runs for r in run.termination_shares()})
    header = f"{'reason':34s}" + "".join(f"{run.label:>28s}" for run in runs)
    print(header)
    print(f"{'terminal events':34s}" + "".join(f"{run.terminations.label:>28s}" for run in runs))
    for reason in reasons:
        cells = []
        for run in runs:
            mix = run.terminations
            if mix.total:
                cells.append(f"{mix.counts.get(reason, 0)}/{mix.total} ({mix.shares.get(reason, 0):.1%})")
            else:
                cells.append("n/a")
        print(f"{reason:34s}" + "".join(f"{cell:>28s}" for cell in cells))


def compare(runs):
    print("=" * 96)
    print("Run diagnostics comparison")
    print("=" * 96)
    for run in runs:
        dt = f"{run.control_dt_s * 1000:g} ms" if run.control_dt_s else "unknown"
        print(f"{run.label:10s} {run.stage_dir}  (action_dim={run.n_act or 'unknown'}, control interval={dt})")
        print(f"    {run.height_label} above local ground. Drift anchor is {run.drift_anchor}.")
        if "algo_timesteps" in run.diag and not np.all(run.diag.get("algo_post_update", 0) == 1):
            print("    Legacy optimizer records may be stamped one rollout late and omit the last update.")
        elif "algo_timesteps" not in run.diag:
            print("    Optimizer metrics unavailable.")
    _report_signals(runs, _ALGO_SIGNALS, "Policy / optimizer diagnostics (first 20% → last 20%)")
    print("\nAction RMS in normalized command units per actuator per control step.")
    print("The clipped command is common to all models. Filtered commands are measured before actuator delay.")
    _report_signals(runs, _ENV_SIGNALS, "Rollout behaviour (first 20% → last 20%)")
    _report_terminations(runs)
    _report_eval(runs)
    print()


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    runs = []
    for arg in argv:
        label, sep, path = arg.partition("=")
        if not sep:
            label, path = Path(arg).name, arg
        stage_dir = Path(path).expanduser()
        if not stage_dir.is_dir():
            raise SystemExit(f"not a directory: {stage_dir}")
        runs.append(Run(label, stage_dir))
    compare(runs)


if __name__ == "__main__":
    main(sys.argv[1:])
