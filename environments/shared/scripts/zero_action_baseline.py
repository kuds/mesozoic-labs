"""Measure reward, survival and foot contact under zero action.

Zero action sends the model's home control values, which can include motor
torques. Use the stage's reset noise by default, override it for one panel,
or compare a range of noise levels on the same seeds.

    python -m environments.shared.scripts.zero_action_baseline --episodes 40 --noise 0.05
    python -m environments.shared.scripts.zero_action_baseline --model-id tyrannosaurus_rex anatomical --sweep-noise
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

if (_repo_root := str(Path(__file__).resolve().parents[3])) not in sys.path:
    sys.path.insert(0, _repo_root)

from environments.shared.config import build_env, env_kwargs_record, load_stage_config
from environments.shared.constants import PUBLICATION_SEED_START
from environments.shared.curriculum.gate_schema import STANCE_GATE_KINDS
from environments.shared.curriculum.stance_gate_v2 import STANCE_GATE_V2_KIND
from environments.shared.curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND
from environments.shared.episode_outcome import survived_horizon
from environments.shared.file_io import atomic_write_json, atomic_write_text, read_json_object
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.result_bundle import read_bundle_status
from environments.shared.species_names import add_model_id_argument, model_display_name, parsed_model_ids
from environments.shared.stance_diagnostics import STANDARD_TOUCH_THRESHOLD_N, derive_stance_info, touch_rule_label

#: Legacy stage numbers this script accepts; files resolve via the manifest.
#: 1 hold, 2 locomote.  3 (the hunt) resolves to no stage since decision D-D59.
KNOWN_STAGES = frozenset({1, 2})

#: The models scored when no ``--model-id`` is given: the panel this tool has
#: always measured, written out as models (decision D-D33) so its default
#: output does not change.
DEFAULT_MODEL_IDS = (
    ModelId("tyrannosaurus_rex", "anatomical"),
    ModelId("velociraptor_mongoliensis", "anatomical"),
    ModelId("brachiosaurus_altithorax", "anatomical"),
    ModelId("dibothrosuchus_elaphros", "anatomical"),
)

#: The baseline record: one per model under ``<log_base>/<species>/<embodiment>/zero_action_baselines/``
#: and a copy in the run directory.  v2 (decision D-D33) nests the results by
#: species, then embodiment (``results[<species>][<embodiment>]``), each
#: carrying both identity fields.
ZERO_ACTION_BASELINE_SCHEMA = "mesozoic.zero-action-baseline/v2"

NOISE_SWEEP = (0.01, 0.05, 0.10, 0.15, 0.20)

#: The name of a stamped record or table under ``zero_action_baselines/``: ``YYYYmmdd_HHMMSS``, which sorts by time.
_STAMP_PATTERN = re.compile(r"\d{8}_\d{6}")


def _record_text(payload: dict) -> str:
    """A baseline record as it is written: indented, sorted, no NaN and no trailing newline."""
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def _same_apart_from_capture_time(existing: dict | None, payload: dict) -> bool:
    """Whether the record *existing* holds what *payload* holds, ``captured_at`` aside (False without one).

    Compared as written text, so a value that changed type (``100`` to ``100.0``) counts as a change.
    """
    if existing is None:
        return False
    try:
        return _record_text({**existing, "captured_at": None}) == _record_text({**payload, "captured_at": None})
    except ValueError:  # a NaN no record of this tool holds: not the same, and the write says why
        return False


def _newest_stamped(directory: Path, suffix: str) -> Path | None:
    """The newest ``<stamp><suffix>`` file in *directory* (``None``: none yet)."""
    if not directory.is_dir():
        return None
    stamped = [path for path in directory.glob(f"*{suffix}") if _STAMP_PATTERN.fullmatch(path.stem)]
    return max(stamped, key=lambda path: path.name, default=None)


def score(env, episodes: int, seed: int, noise: float | None = None) -> dict:
    """Average whole episodes equally, including falls in the touch diagnostics."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if noise is not None:
        env.reset_noise_scale = noise
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    rewards: list[float] = []
    lengths: list[int] = []
    terminations: dict[str, int] = {}
    survived: list[bool] = []
    contacts: list[tuple[float, float, float]] = []
    horizon = env.max_episode_steps

    for index in range(episodes):
        env.reset(seed=seed + index)
        total, steps = 0.0, 0
        unsupported = 0.0
        all_feet: list[float] = []
        while True:
            _, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            steps += 1
            if touch := derive_stance_info(info):
                unsupported += touch["unsupported_duty"]
                # A quadruped can have both sides supported with only two feet down.
                all_feet.append(touch.get("all_feet_support_duty", touch["bilateral_support_duty"]))
            if terminated or truncated:
                reason = info.get("termination_reason") or ("terminated" if terminated else "truncated")
                terminations[reason] = terminations.get(reason, 0) + 1
                break
        rewards.append(total)
        lengths.append(steps)
        survived.append(survived_horizon(steps, horizon, terminated=terminated))
        if len(all_feet) == steps:
            # Only adjacent samples in the same episode can record a transition.
            changes = np.count_nonzero(np.diff(all_feet))
            rate = changes / ((steps - 1) * env.dt) if steps > 1 else 0.0
            contacts.append((sum(all_feet) / steps, unsupported / steps, rate))

    rewards_arr = np.asarray(rewards)
    lengths_arr = np.asarray(lengths)
    standing = np.asarray(survived, dtype=bool)
    result = {
        "reward_mean": float(rewards_arr.mean()),
        "reward_std": float(rewards_arr.std()),
        "reward_mean_minus_std": float(rewards_arr.mean() - rewards_arr.std()),
        # Keep the conditional reward absent when no episode survived.
        "reward_mean_standing": float(rewards_arr[standing].mean()) if standing.any() else None,
        "reward_std_standing": float(rewards_arr[standing].std()) if standing.any() else None,
        "n_standing": int(standing.sum()),
        "length_mean": float(lengths_arr.mean()),
        "full_horizon_share": float(standing.mean()),
        "terminations": terminations,
        "horizon": horizon,
        "episodes": int(rewards_arr.size),
        "reset_noise_scale": float(env.reset_noise_scale),
    }
    # Incomplete readings would silently change the denominator.
    if len(contacts) == episodes:
        duty, unsupported_duty, switch_rate = np.mean(contacts, axis=0).tolist()
        result.update(
            standard_touch_threshold_n=STANDARD_TOUCH_THRESHOLD_N,
            touch_min_window_s=float(env.dt),
            standard_touch_all_feet_support_duty=duty,
            standard_touch_unsupported_duty=unsupported_duty,
            standard_touch_all_feet_switches_per_s=switch_rate,
        )
    return result


def gate_margin(gate: float | None, floor: float | None) -> float | None:
    """Return the gate's margin over a measured floor when both exist."""
    if gate is None or floor is None:
        return None
    return float(gate - floor)


def _standing_text(result: dict) -> str:
    """Format the standing score, which is unavailable when nothing stood."""
    if result["n_standing"] == 0:
        return "-"
    return f"{result['reward_mean_standing']:.1f}"


def _touch_summary(result: dict) -> str:
    if "standard_touch_all_feet_support_duty" not in result:
        return ""
    rule = touch_rule_label(result["standard_touch_threshold_n"], result["touch_min_window_s"], reward=False)
    return (
        f"  Foot touch across all episodes ({rule})\n"
        f"    All feet {result['standard_touch_all_feet_support_duty']:.2%}  ·  "
        f"No feet {result['standard_touch_unsupported_duty']:.2%}\n"
        f"    Changes into or out of all-feet contact  {result['standard_touch_all_feet_switches_per_s']:.2f}/s"
    )


def report(model_id: ModelId, stage: int, episodes: int, seed: int, sweep: bool, noise: float | None = None) -> None:
    env = build_env(model_id, stage)
    try:
        label = f"{model_id} stage {stage}"
        if sweep:
            print(f"\n{label}: zero-action baseline vs reset_noise_scale ({episodes} episodes)")
            print(f"  {'noise':>7}{'reward':>12}{'mean-std':>11}{'standing':>11}{'ep length':>11}{'full-horizon':>14}")
            for noise in NOISE_SWEEP:
                result = score(env, episodes, seed, noise=noise)
                print(
                    f"  {noise:>7}{result['reward_mean']:>12.1f}{result['reward_mean_minus_std']:>11.1f}"
                    f"{_standing_text(result):>11}"
                    f"{result['length_mean']:>11.1f}{result['full_horizon_share']:>13.0%}"
                )
            return

        result = score(env, episodes, seed, noise=noise)
        print(f"\n{label}: zero-action baseline ({episodes} episodes, reset_noise={env.reset_noise_scale})")
        print(f"  reward             {result['reward_mean']:.2f} +/- {result['reward_std']:.2f}")
        print(f"  reward mean-std    {result['reward_mean_minus_std']:.2f}")
        standing = (
            "no surviving episodes"
            if result["n_standing"] == 0
            else f"{result['reward_mean_standing']:.2f} +/- {result['reward_std_standing']:.2f}"
        )
        print(f"  reward standing    {standing}   ({result['n_standing']} of {result['episodes']} episodes survived)")
        print(f"  episode length     {result['length_mean']:.1f} of {result['horizon']}")
        print(f"  full-horizon share {result['full_horizon_share']:.0%}")
        print(f"  terminations       {result['terminations']}")
        if summary := _touch_summary(result):
            print(summary)
        kind = load_stage_config(model_id, stage)["curriculum_kwargs"].get("gate_kind")
        if kind == STANCE_HEADING_GATE_KIND:
            print("  Zero action was measured at 0° only. Certification checks floor support at all six headings.")
        elif kind in STANCE_GATE_KINDS:
            print("  Compare support and completion against the configured hold criteria.")
        else:
            print("  a trained policy must beat all three of reward, mean-std, and full-horizon share")
            print("  and 'reward standing' is what it must beat to have learned more than 'do not fall'")
    finally:
        env.close()


def _standing_summary(report: dict) -> str:
    """Describe completed holds using the recorder's foot order and the gate's reference population."""
    from environments.shared.curriculum.stance_gate_v2 import statue_reference
    from environments.shared.gait.stance_metrics import StanceEpisodeMetrics
    from environments.shared.reporting.stance_report import render_hold_extremes

    rows = report["episode_evidence"]
    standing = [row for row in rows if row["reached_horizon"]]
    summary = f"{len(standing)}/{len(rows)} reached the horizon, {report['result']['n_clean']}/{len(rows)} clean"
    if not standing:
        return f"{summary}\n  Foot loads, floor support, pad/toe coverage and drift  n/a (no completed holds)"

    reference = statue_reference((StanceEpisodeMetrics.from_row(row) for row in standing), horizon=report["horizon"])
    labels = [foot["label"].upper() for foot in report["measurement"]["feet"]]
    shares = reference.foot_load_share
    loads = "n/a"
    if labels and len(labels) == len(shares) and all(np.isfinite(shares)):
        loads = "   ".join(f"{label} {share:.2%}" for label, share in zip(labels, shares))
    return "\n".join(
        [
            summary,
            "  Post-settle measurements for full-horizon episodes",
            f"  {'Mean foot load shares':<28} {loads}",
            render_hold_extremes(standing),
        ]
    )


def statue_stance_verdict(model_id: ModelId, stage: int, stage_cfg: dict, *, episodes: int, seed: int) -> dict:
    """The hold gate's verdict on the statue, for a stage that declares a hold kind.

    Use the same seeds and the stage's own contact criteria. When zero
    action falls before the scored window (as on the Allosaurus's torque
    plant, physics r2), keep the diagnostic failures and check feasibility
    with an active controller.

    A stage that declares the six-heading certificate (``hold_quality_heading/v1``,
    D-D32) is preflighted at 0 degrees only to keep notebook startup short.
    The record names that cell (``headings_deg``). Certification runs all
    six headings because the other outcomes cannot be inferred from this
    one. In particular, the adult Triceratops's pyramidal friction cone can
    change floor forces at diagonal headings.
    """
    from environments.shared.reporting.stance_report import build_stance_gate_report

    kind = stage_cfg["curriculum_kwargs"].get("gate_kind")
    scored_cfg = stage_cfg
    if kind == STANCE_HEADING_GATE_KIND:
        # The certificate's 0 deg cell: the same block, scored by the v2 code it applies at each heading.
        scored_cfg = {
            **stage_cfg,
            "curriculum_kwargs": {**stage_cfg["curriculum_kwargs"], "gate_kind": STANCE_GATE_V2_KIND},
        }
    report = build_stance_gate_report(
        model_id, stage, stage_config=scored_cfg, zero_action=True, episodes=episodes, seed=seed
    )
    record = {
        "gate_kind": kind,
        "scored_gate_kind": report.get("scored_gate_kind"),
        "passed": bool(report["passed"]),
        "failures": list(report["failures"]),
    }
    if kind == STANCE_HEADING_GATE_KIND:
        record["headings_deg"] = [0.0]
    if report.get("scored_gate_kind") == STANCE_GATE_V2_KIND and "episode_evidence" in report:
        record["standing_summary"] = _standing_summary(report)
    if "result" in report:
        record.update(
            {
                "n_clean": report["result"]["n_clean"],
                "n_episodes": report["result"]["n_episodes"],
                "clean_lcb": report["result"]["clean_lcb"],
            }
        )
    return record


def preflight(
    model_ids, *, stage: int, episodes: int, seed: int, model_id: ModelId, log_base, run_dir
) -> dict[ModelId, dict]:
    """The notebook's pre-flight: judge each model's stage gate against its zero-action floor and print the table.

    Return the metrics keyed by model even if saving is disabled or the run is sealed.

    Saves one record per model of *model_ids* under ``<log_base>/<species>/<embodiment>/zero_action_baselines/``
    and the table beside the record of *model_id* (the model the notebook trains), whose record is also copied
    into *run_dir* (what ``curriculum.baseline_watch`` reads) unless that run's bundle is complete.  The notebook
    calls this every session, so nothing is rewritten that would only change its time: a model's new stamped
    record (and the table) is skipped when the newest one there holds the same apart from ``captured_at``, and the
    run's copy is rewritten only when it is absent or differs apart from ``captured_at`` (a new plant, env kwargs
    or score) -- a rewrite with a new time alone changed a declared file of a ``partial`` bundle.  Every file is
    written atomically.

    A stage that declares a hold kind (``gate_schema.STANCE_GATE_KINDS``) is judged by the hold gate's own
    verdict on the statue (:func:`statue_stance_verdict`), recorded under ``stance_gate``, rather than by its
    reward RAIL -- which the statue clears by design, so the old reading printed "FAILS — a statue clears this
    gate" for every hold stage while saying nothing about the hold criteria.
    """
    results: dict[ModelId, dict] = {}
    summaries: dict[ModelId, str] = {}
    for name in model_ids:
        env = build_env(name, stage)
        try:
            result = score(env, episodes, seed)
        finally:
            env.close()

        stage_cfg = load_stage_config(name, stage)
        gate = stage_cfg["curriculum_kwargs"].get("min_avg_reward")
        stance_gate = None
        if stage_cfg["curriculum_kwargs"].get("gate_kind") in STANCE_GATE_KINDS:
            stance_gate = statue_stance_verdict(name, stage, stage_cfg, episodes=episodes, seed=seed)

        if stance_gate is not None:
            # Keep display text in the table only. A formatting change must not rewrite a run's baseline JSON.
            summaries[name] = stance_gate.pop("standing_summary", "")
            # A passive fall gives no standing reference. Keep the underlying decision and reasons.
            if result["n_standing"] == 0:
                verdict = "NO STANDING BASELINE — zero action never finished. Test an active balance controller."
            elif stance_gate["gate_kind"] == STANCE_HEADING_GATE_KIND:
                outcome = "passed" if stance_gate["passed"] else "failed"
                verdict = f"Zero action {outcome} the 0° hold check. Certification requires all six headings."
            else:
                verdict = (
                    "OK — the statue passes the hold gate"
                    if stance_gate["passed"]
                    else "CHECK GATE — the hold gate refuses the statue"
                )
        elif gate is None:
            verdict = "NO GATE"
        elif gate <= result["reward_mean"]:
            verdict = "FAILS — a statue clears this gate"
        elif result["n_standing"] == 0:
            # The statue never reaches the horizon, so there is no standing floor to
            # compare against.  That is its own problem: a plant that falls over under
            # its own home controller is not ready for a balance stage.
            verdict = "CHECK PLANT — the statue never survives a full episode"
        elif gate <= result["reward_mean_standing"]:
            verdict = "WEAK — binds only against a falling statue"
        else:
            verdict = "OK"

        result.update(
            {
                **name.record(),
                "display_name": model_display_name(name),
                "stage": stage,
                "min_avg_reward": gate,
                "verdict": verdict,
                "margin_over_mean": gate_margin(gate, result["reward_mean"]),
                "margin_over_standing": gate_margin(gate, result["reward_mean_standing"]),
                **({} if stance_gate is None else {"stance_gate": stance_gate}),
                "env_kwargs": env_kwargs_record(stage_cfg["env_kwargs"]),
                "plant_identity": current_plant_identity(name).to_dict(),
            }
        )
        results[name] = result

    # ---- table ----------------------------------------------------------------
    header = f"{'model':<42}{'reward':>10}{'mean-std':>10}{'standing':>10}{'full-hz':>9}{'gate':>9}  verdict"
    lines = [
        f"zero-action baseline — stage {stage}, {episodes} episodes, seed {seed}",
        "",
        header,
        "-" * len(header),
    ]
    for name, r in results.items():
        gate_text = "—" if r["min_avg_reward"] is None else f"{r['min_avg_reward']:.0f}"
        standing_text = "—" if r["n_standing"] == 0 else f"{r['reward_mean_standing']:.1f}"
        lines.append(
            f"{model_display_name(name):<42}{r['reward_mean']:>10.1f}{r['reward_mean_minus_std']:>10.1f}"
            f"{standing_text:>10}{r['full_horizon_share']:>8.0%}"
            f"{gate_text:>9}  {r['verdict']}"
        )
    for name, summary in summaries.items():
        stance_gate = results[name]["stance_gate"]
        touch = _touch_summary(results[name])
        if summary or touch:
            lines.extend(["", f"{model_display_name(name)} — zero action at 0°"])
        if touch:
            lines.append(touch)
        if summary:
            lines.append(f"  {summary}")
        if stance_gate["passed"]:
            continue
        check = "0° hold check" if stance_gate["gate_kind"] == STANCE_HEADING_GATE_KIND else stance_gate["gate_kind"]
        lines.extend(["", f"{model_display_name(name)} failed the {check} under zero action."])
        lines += [f"  - {failure}" for failure in stance_gate["failures"]]
    if summaries:
        lines.extend(["", "For hold stages, compare floor support and completion against the stage criteria."])
    else:
        lines += [
            "",
            "A trained stage-1 policy must beat 'reward', 'mean-std' AND 'full-hz' to have",
            "learned to balance at all, and 'standing' to have learned more than 'do not fall'.",
        ]
    report_text = "\n".join(lines)
    print(report_text)

    # ---- save to the log directory --------------------------------------------
    if log_base is None:
        print("\nLOG_BASE not defined — run the storage-configuration cell to save results.")
        return results
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    captured_at = datetime.now().isoformat()

    def payload_for(names):
        nested: dict[str, dict[str, dict]] = {}
        for name in names:
            nested.setdefault(name.species, {})[name.embodiment] = results[name]
        return {
            "schema": ZERO_ACTION_BASELINE_SCHEMA,
            "captured_at": captured_at,
            "stage": stage,
            "episodes": episodes,
            "seed": seed,
            "results": nested,
        }

    # A new stamped record only when the baseline changed: the notebook runs this
    # every session, and a record differing only in its time says nothing new.
    for name in results:
        model_dir = name.path(Path(log_base)) / "zero_action_baselines"
        payload = payload_for([name])
        newest = _newest_stamped(model_dir, ".json")
        if newest is not None and _same_apart_from_capture_time(read_json_object(newest), payload):
            print(f"\nUnchanged: {newest} holds the same baseline apart from its time; no new record")
            continue
        atomic_write_json(
            model_dir / f"{stamp}.json", payload, indent=2, sort_keys=True, allow_nan=False, trailing_newline=False
        )
        print(f"\nSaved: {model_dir / (stamp + '.json')}")

    # The human-readable table covers every model measured, so it belongs with
    # the one this notebook is training; it carries no time, so an unchanged
    # table is the newest one's text.
    table_dir = model_id.path(Path(log_base)) / "zero_action_baselines"
    newest_table = _newest_stamped(table_dir, ".txt")
    try:
        table_unchanged = newest_table is not None and newest_table.read_text(encoding="utf-8") == report_text + "\n"
    except (OSError, ValueError):
        table_unchanged = False
    if not table_unchanged:
        atomic_write_text(table_dir / f"{stamp}.txt", report_text + "\n")

    # Drop a copy in the run directory too, so this run carries the calibration
    # its own gate was judged against — except in a run whose bundle is complete:
    # that bundle is immutable and keeps the copy it was sealed with (a rewrite,
    # with its new captured_at, would stop the bundle verifying).  A copy that
    # holds the same baseline apart from captured_at is kept as it is: a
    # partial bundle declares it, and a rewrite would read as a changed file.
    if run_dir is not None and model_id in results:
        run_copy = Path(run_dir) / "zero_action_baseline.json"
        payload = payload_for([model_id])
        if read_bundle_status(run_dir) == "complete":
            print(f"Not copied to run: {run_dir} holds a complete bundle, which keeps the copy it was sealed with")
        elif _same_apart_from_capture_time(read_json_object(run_copy), payload):
            print(f"Run copy unchanged: {run_copy} holds the same baseline apart from its time")
        else:
            atomic_write_json(run_copy, payload, indent=2, sort_keys=True, allow_nan=False, trailing_newline=False)
            print(f"Copied to run: {run_copy}")
    return results


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_model_id_argument(parser, default=DEFAULT_MODEL_IDS, what="score")
    parser.add_argument(
        "--stage",
        type=int,
        default=1,
        choices=sorted(KNOWN_STAGES),
        help="legacy stage number, applied to every model (default 1)",
    )
    parser.add_argument("--episodes", type=int, default=30, help="episodes per measurement (default 30)")
    parser.add_argument(
        "--seed",
        type=int,
        default=PUBLICATION_SEED_START,
        help=f"first evaluation seed (default {PUBLICATION_SEED_START})",
    )
    noise = parser.add_mutually_exclusive_group()
    noise.add_argument("--noise", type=float, help="override the stage's reset_noise_scale")
    noise.add_argument("--sweep-noise", action="store_true", help="sweep reset_noise_scale instead of one point")
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.noise is not None and (not np.isfinite(args.noise) or args.noise < 0):
        parser.error("--noise must be finite and nonnegative")

    for model_id in parsed_model_ids(parser, args):
        report(model_id, args.stage, args.episodes, args.seed, args.sweep_noise, args.noise)


if __name__ == "__main__":
    main(sys.argv[1:])
