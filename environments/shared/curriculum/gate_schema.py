"""Versioned, fail-closed schema for curriculum advancement gates.

The gate plumbing used to fail *open* in three separate ways, so a stage
could advance on evidence nobody had checked:

1. :func:`~environments.shared.curriculum.manager.thresholds_from_configs`
   copied six known keys out of ``[curriculum]`` and silently dropped
   everything else.  A stage config carrying only new-style gate fields
   therefore produced *no* thresholds at all, and SB3 fell back to
   :class:`~environments.shared.curriculum.manager.StageThreshold`'s
   permissive defaults (``min_avg_reward = -inf``, length and success floors
   ``0``) — which advance on any evaluation whatsoever.
2. The JAX backend's ``jax_curriculum.check_stage_gate`` (retired by D-D17)
   logged a warning and returned ``True`` when ``min_avg_reward`` was absent.
3. Neither backend rejected an unrecognised key, so a typo in a threshold
   name disabled that threshold instead of failing.

Together those mean *removing* a gate key is indistinguishable from having
no gate, and the permissive reading always wins.  That is the wrong default
for a mechanism whose entire job is to decide whether a policy is good
enough to build the next stage on.

This module makes the gate explicit and versioned instead.  Every stage
config declares ``gate_schema_version`` and ``gate_kind``; unknown keys,
unknown kinds and unsupported versions are **fatal** whenever advancement is
enabled.  Running without a gate is still possible, but only by declaring
``gate_kind = "none/v1"``, which is recorded in the config and refuses to
advance rather than passing by default.

Adding a new gate kind means adding an entry to :data:`GATE_KINDS` and
teaching every training backend (since D-D17, only SB3) to evaluate it — the
schema deliberately will not let one backend understand a gate another silently
ignores.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from .command_tracking_gate import (
    COMMAND_TRACKING_GATE_KIND,
    COMMAND_TRACKING_REQUIRED_KEYS,
    COMMAND_TRACKING_THRESHOLD_KEYS,
    thresholds_from_curriculum,
)
from .recovery_gate import RECOVERY_GATE_KIND
from .stance_gate import STANCE_GATE_KIND
from .stance_gate_v2 import (
    CRITERION_BAR_RANGES,
    STANCE_GATE_V2_KIND,
    STANCE_V2_REPORT_SCHEMA,
    STANCE_V2_REQUIRED_KEYS,
    STANCE_V2_THRESHOLD_KEYS,
    WINDOW_HOP_KEY_FLOORS,
)
from .stance_heading_gate import (
    STANCE_HEADING_GATE_KIND,
    STANCE_HEADING_PANEL_CSV,
    STANCE_HEADING_REPORT_JSON,
    STANCE_HEADING_REPORT_SCHEMA,
    STANCE_HEADING_REPORT_TXT,
    STANCE_HEADING_REQUIRED_KEYS,
    STANCE_HEADING_THRESHOLD_KEYS,
)

#: Bumped when the meaning of an existing key changes.  Adding a new gate
#: kind does not require a bump; changing how an existing one is evaluated
#: does.
GATE_SCHEMA_VERSION = 1

#: Threshold fields each gate kind consumes.  A stage config may carry only
#: the threshold keys belonging to the kind it declares, so a field left over
#: from a different gate is an error rather than dead config.
GATE_KINDS: dict[str, frozenset[str]] = {
    # The historical gate: a conjunction of per-evaluation means, repeated
    # ``required_consecutive`` times.  Named so a future capability gate can
    # coexist with it rather than silently replace it.
    "reward_and_length/v1": frozenset(
        {
            "min_avg_reward",
            "min_avg_episode_length",
            "min_avg_forward_vel",
            "min_eval_episodes",
            "required_consecutive",
        }
    ),
    # Stage 1a's hold-quality gate.  Judges physical stance -- did the body
    # reach the horizon, and did it keep both feet loaded once settled --
    # rather than return, because on stage 1 the zero-action statue is the
    # global optimum and no reward threshold separates it from a competent
    # policy (docs/STAGE1_SPLIT_PLAN.md 2.3.1).  ``min_avg_reward`` is carried
    # here too, but as a RAIL set well below the statue: its only job is
    # rejecting a policy that threw away most of the available return, and it
    # is deliberately not the gate.  See
    # :mod:`environments.shared.curriculum.stance_gate` for the statistic.
    STANCE_GATE_KIND: frozenset(
        {
            "min_full_horizon_fraction",
            "max_unsupported_duty",
            "max_unsupported_duty_ucb",
            "settle_steps",
            "min_avg_reward",
            "min_eval_episodes",
            "required_consecutive",
        }
    ),
    # The floor-truth hold gate (decision D-D23): every panel episode is
    # classified clean or not on the floor normal force under each leg
    # (environments/shared/gait), and the gate certifies an exact binomial
    # LCB on the clean fraction over the 40-episode panel -- v1's touch duty
    # mean was met by policies that hop, chatter, stand on a pad edge or
    # saturate their legs (the 2026-10 stance-hack audit).  The key set is
    # the gate module's own (``STANCE_V2_THRESHOLD_KEYS``), so the registry
    # and the implementation cannot drift: the per-episode criteria, the
    # statue-relative ratios judged against a statue panel rolled in the same
    # report, ``min_avg_reward`` as an optional rail and
    # ``required_consecutive`` as hysteresis.  No stage declares it yet, so
    # registering it moves no digest (gate_config_view projects declared keys
    # only).  See :mod:`environments.shared.curriculum.stance_gate_v2`.
    STANCE_GATE_V2_KIND: STANCE_V2_THRESHOLD_KEYS,
    # The six-heading hold certificate (decision D-D32): v2's episode
    # classification on a fixed grid of whole-scene turns (-90, -45, 0, 45,
    # 90 and 180 degrees, protocol whole_scene_yaw/v1, fixed in the gate
    # module), passing only when v2 passes at every heading AND the exact
    # bound on seeds clean at every heading clears the bar.  Exactly v2's
    # keys (``STANCE_HEADING_THRESHOLD_KEYS``), so a hold stage moves to it by
    # its gate_kind alone; ``min_eval_episodes`` and ``min_clean_hold_lcb``
    # then state both the per-heading and the grouped panel.  Registering it
    # adds no key, so it moves no digest of a stage that does not declare it.
    # See :mod:`environments.shared.curriculum.stance_heading_gate`.
    STANCE_HEADING_GATE_KIND: STANCE_HEADING_THRESHOLD_KEYS,
    # The recover stage's gate (stage 1b): certifies per-shove recovery
    # under the scheduled pushes via an exact binomial LCB on episode
    # success, with an optional paired null-superiority criterion that
    # consumes the resolver's frozen null panels and is authoritative when
    # declared.  Frozen for trex 2026-08-28 (plan P5) with measured
    # thresholds (configs/tyrannosaurus_rex/anatomical/recover.toml); none/v1 remains only for
    # future non-advancing pilots.  See
    # :mod:`environments.shared.curriculum.recovery_gate` for the statistic.
    "recover_quality/v1": frozenset(
        {
            "min_recovery_success_lcb",
            "recovery_t_recover_steps",
            "recovery_dwell_steps",
            "min_paired_success_delta_lcb",
            "min_avg_reward",
            "min_eval_episodes",
            "required_consecutive",
        }
    ),
    # The command-tracking gate (decision D-D61): a stage whose command is
    # live is judged on a fixed panel of seeded episodes under one of two
    # profiles, selected by the string-valued ``profile`` key.  ``walk``
    # judges the locomote node's cruise family (survival and success bounds:
    # heading settle, in-tolerance fraction after settle, speed along the
    # commanded heading) and its whole-episode stand family (the stop held,
    # no fall), each with a minimum count; ``follow`` the behavior
    # certificate's per-episode statistics under the gate's own keys, with
    # an optional paired comparison against a reference policy.  Both judge
    # each moving episode's floor-truth gait as well (the gait clause:
    # ``gait_limbs`` and the biped's or the quadruped's required bars), so an
    # episode that tracks the command is judged on its footfalls too.  The key set
    # is the gate module's own (``COMMAND_TRACKING_THRESHOLD_KEYS``: both
    # profiles' keys), and a stage may carry only its profile's
    # (``thresholds_from_curriculum``, called below).  Registering it moved
    # no digest (gate_config_view projects declared keys only, and no
    # committed stage declared it then); every committed locomote stage declares it,
    # under the walk profile, since decision D-D62.  See
    # :mod:`environments.shared.curriculum.command_tracking_gate`.
    COMMAND_TRACKING_GATE_KIND: COMMAND_TRACKING_THRESHOLD_KEYS,
    # An explicit, recorded non-advancing mode for pilots and diagnostics.
    # Declaring it is the ONLY supported way to run a stage with no gate, and
    # it refuses to advance rather than passing by default.
    "none/v1": frozenset(),
}

#: The gate kinds whose verdict is read off a hold gate report
#: (``reporting.stance_report``): the post-stage pipeline rolls the report for
#: a stage declaring any of them, and each kind's judge arm then checks the
#: report was scored under that kind (``hold_quality/v2`` and the heading
#: certificate re-derive it).
STANCE_GATE_KINDS: frozenset[str] = frozenset({STANCE_GATE_KIND, STANCE_GATE_V2_KIND, STANCE_HEADING_GATE_KIND})

#: The hold kinds scored on floor truth with v2's keys and per-episode
#: classification: ``hold_quality/v2`` at the training heading and the
#: six-heading certificate (D-D32).  Every place that treats v2's keys --
#: the config-load bar checks, the manager's threshold copy, the catalog's
#: export, the CLI curriculum's post-training judge -- keys on membership
#: here, so the certificate shares them by being listed.
FLOOR_TRUTH_STANCE_GATE_KINDS: frozenset[str] = frozenset({STANCE_GATE_V2_KIND, STANCE_HEADING_GATE_KIND})

#: Gate kinds judged against a FROZEN null resolution: the stage's
#: ``gate_resolution.json`` (pre-registered null panels and thresholds) must
#: be frozen BEFORE the node trains, and the trained policy is rolled over
#: exactly that panel afterwards (``freeze_recovery_gate``).  The notebook's
#: chain loop keys its freeze-then-roll flow on membership here rather than
#: on a hard-coded stage id, so a second frozen-null kind joins by being
#: listed, not by another ``== "recover"`` predicate.
FROZEN_NULL_GATE_KINDS: frozenset[str] = frozenset({RECOVERY_GATE_KIND})

#: Threshold fields a gate kind cannot function without.  Declaring a kind and
#: omitting its required fields used to fail OPEN on the SB3 path: the schema
#: passed, ``thresholds_from_configs`` produced no fields, and
#: ``CurriculumManager`` fell back to ``StageThreshold``'s permissive defaults
#: (``min_avg_reward = -inf``) — advancing on any evaluation — while the JAX
#: path (retired by D-D17) raised.  Requiring the core field here closes that
#: hole for every gate reader.
_REQUIRED_THRESHOLD_KEYS: dict[str, frozenset[str]] = {
    "reward_and_length/v1": frozenset({"min_avg_reward"}),
    # All three hold criteria are required.  The UCB in particular is the
    # one that certifies -- omitting it would leave the gate resting on raw
    # panel fractions, which is the low-power reading this kind exists to
    # replace.  ``min_avg_reward`` is NOT required: it is a rail, and a config
    # may legitimately decline to set one.
    STANCE_GATE_KIND: frozenset(
        {
            "min_full_horizon_fraction",
            "max_unsupported_duty",
            "max_unsupported_duty_ucb",
        }
    ),
    # The panel size and the bar (a binomial bound's power is a function of
    # the declared n), the settle window that splits
    # every episode, and the seven criteria every audit hack fails at least
    # one of while every statue clears all of them.  The species-specific
    # flatness and coverage keys, the statue-relative ratios and the rails
    # stay optional (``STANCE_V2_REQUIRED_KEYS`` documents the choice).
    STANCE_GATE_V2_KIND: STANCE_V2_REQUIRED_KEYS,
    # v2's, for the reason v2's are: the certificate applies v2 at each heading.
    STANCE_HEADING_GATE_KIND: STANCE_HEADING_REQUIRED_KEYS,
    # The LCB and both event-definition constants are load-bearing: without
    # t_recover/dwell the success event is undefined, and without the LCB
    # the gate would rest on a raw fraction.  min_paired_success_delta_lcb
    # is optional — it activates the paired-null criterion, which needs the
    # resolver's frozen baselines; min_avg_reward stays an optional rail.
    "recover_quality/v1": frozenset(
        {
            "min_recovery_success_lcb",
            "recovery_t_recover_steps",
            "recovery_dwell_steps",
        }
    ),
    # The profile alone at this level: which bars are required depends on
    # it, so validate_gate_config enforces the profile's own required keys
    # through the gate module's reader.
    COMMAND_TRACKING_GATE_KIND: COMMAND_TRACKING_REQUIRED_KEYS,
    "none/v1": frozenset(),
}

# A gate kind with no required-keys declaration would fail with a bare
# KeyError mid-validation; make the omission unmissable at import instead.
# Deliberately a raise, not an assert: `python -O` strips asserts, and a
# fail-closed guarantee that disappears under an optimisation flag is the
# same class of defect as the gates this module exists to harden.
if set(_REQUIRED_THRESHOLD_KEYS) != set(GATE_KINDS):
    raise RuntimeError(
        "every gate kind must declare its required threshold fields; "
        f"missing from _REQUIRED_THRESHOLD_KEYS: {sorted(set(GATE_KINDS) - set(_REQUIRED_THRESHOLD_KEYS))}"
    )

#: Keys that configure the stage's schedule rather than its gate.
_SCHEDULE_KEYS = frozenset(
    {
        "timesteps",
        "ramp_timesteps",
        "ramp_start_value",
        "warmup_timesteps",
        "warmup_clip_range",
        "warmup_ent_coef",
    }
)

#: Keys that configure collapse/early-stop detection rather than the gate.
#: The ``hop_watch_*`` keys (curriculum/hop_watch.py) are the second early
#: stop: a hold run still hopping late in training.  Like the collapse keys
#: they enter no gate, recipe or task digest.
_COLLAPSE_KEYS = frozenset(
    {
        "collapse_min_evals",
        "collapse_patience",
        "collapse_drop_fraction",
        "collapse_peak_floor",
        "collapse_peak_floor_fraction",
        "collapse_peak_floor_reference",
        "collapse_peak_warmup_timesteps",
        "collapse_smoothing_window",
        "hop_watch_max_unsupported_duty",
        "hop_watch_after_timesteps",
        "hop_watch_stop",
    }
)

#: Keys that configure diagnostics and reporting rather than the gate. Each
#: is already read with a default somewhere in the trainer, which means each
#: was *intended* to be settable from a TOML -- but the fail-closed check
#: below rejects any key it does not know, so setting one was fatal. Same
#: trap ``max_checkpoints`` hit; registering them is what makes them reachable.
_DIAGNOSTIC_KEYS = frozenset(
    {
        "diagnostics_plateau_window",
        "diagnostics_plateau_min_relative_variation",
        "supplementary_episodes",
        "hold_report_episodes",
        "baseline_warn_after_budget_fraction",
        # The posture-drift advisory (curriculum/posture_watch.py): a warning
        # line, never a stop; like the baseline warning, in no digest.
        "posture_drift_warn_over_bar_fraction",
        "posture_drift_warn_consecutive_evals",
        "posture_drift_warn_repeat_evals",
        # Its earlier companion, the signed CoP trend toward an edge (posture_watch.PostureTrendWatchCallback).
        "posture_trend_warn_over_bar_fraction",
        "posture_trend_warn_consecutive_evals",
        "posture_trend_window_evals",
        "posture_trend_warn_repeat_evals",
        "hold_probe_filter_hz",
        "hold_probe_hold_constant",
        "hold_probe_release_ablation",
        "hold_probe_impulse_speeds",
        "hold_probe_spawn_yaw_deg",
    }
)

#: Keys that configure artifact retention rather than the gate.  Without an
#: entry here the fail-closed unknown-key check below would reject any TOML
#: that set one, which would make the setting unreachable from config —
#: the only place it is meant to be set.  ``checkpoint_archive_every_timesteps``
#: also keeps the newest periodic checkpoint of every interval of that many
#: steps (``checkpoints.prune_periodic_checkpoints``; validated by
#: ``checkpoints.checkpoint_archive_every``).
_RETENTION_KEYS = frozenset({"max_checkpoints", "checkpoint_archive_every_timesteps"})

#: The stage-entry key that sets the policy's exploration noise when the
#: stage is warm-started: ``warm_start_log_std``, the value written into
#: every entry of a PPO policy's state-independent ``log_std`` after the
#: parent's parameters are loaded (``train_base._apply_warm_start_log_std``).
#: Like the warm-up and ramp keys it acts only on a load that crosses the
#: node's edge (``initialize_next_stage``), never on a same-stage resume, a
#: fresh start or a root; and like them it enters the recipe digest
#: (``config.SHAPING_KEY_PREFIXES`` has ``warm_start_``), not the gate or
#: task digest.  :func:`declared_warm_start_log_std` is its one reader.
#: Untested in training: no committed stage declares it, and the walking
#: pilot it was written for (pilot 2, 2026-10) was never launched.
WARM_START_LOG_STD_KEY = "warm_start_log_std"
_WARM_START_KEYS = frozenset({WARM_START_LOG_STD_KEY})

#: Keys that record measurement provenance rather than configure anything.
#: ``statue_constants_physics_revision`` pins the plant revision the stage's
#: statue-derived constants (``min_avg_reward``,
#: ``collapse_peak_floor_reference``) were measured on;
#: test_statue_constant_freshness.py cross-checks it against the plant
#: manifest so a plant bump that forgets the re-measurement fails CI.  No
#: trainer reads it.
_PROVENANCE_KEYS = frozenset({"statue_constants_physics_revision"})

#: Keys that configure PUBLICATION rather than the gate (decision D-B9,
#: BEHAVIOR_RECIPES_PLAN §4.5).  ``certification_seeds`` is the number of
#: distinct-seed runs a deliverable needs before it stops being labelled
#: provisional (default :data:`DEFAULT_CERTIFICATION_SEEDS`).  Deliberately
#: NOT a threshold key: it is in no :data:`GATE_KINDS` set, so it enters
#: neither the gate digest (:func:`gate_config_view` projects thresholds
#: only) nor the recipe digest (``config.hyperparameters_sha256`` covers the
#: algorithm block and the shaping keys) nor the task fingerprint — bumping
#: it relabels a published deliverable without invalidating any verdict.
#: Read at publication (``reporting.bundles``) and by the catalog through
#: :func:`declared_certification_seeds`.
_PUBLICATION_KEYS = frozenset({"certification_seeds"})

#: ``certification_seeds`` when a stage declares none: one run certifies a
#: deliverable at n = 1, today's behaviour (plan §4.5).
DEFAULT_CERTIFICATION_SEEDS = 1

#: The schema's own declaration keys.
_SCHEMA_KEYS = frozenset({"gate_schema_version", "gate_kind"})

#: The retired per-backend override sub-table, ``[curriculum.jax]`` in TOML
#: (the ``curriculum_kwargs["jax"]`` key in a mapping).  It let a stage state a
#: JAX-calibrated scalar bar beside the shared one, which only the JAX/MJX
#: trainer applied.  D-D17 retired that trainer.  ``config.load_stage_config``
#: refuses the TOML table, as it does a top-level ``[jax]``, so it stops every
#: path that reads a stage file, the CLI and the SB3 notebook alike, and
#: ``cli._apply_overrides`` refuses an ``--override curriculum.jax=...``.
#: Where this schema runs (CLI ``curriculum`` training, through
#: ``thresholds_from_configs``), :func:`validate_gate_config` refuses the key
#: by name as well, for a ``curriculum_kwargs`` mapping built in memory, which
#: would otherwise get the unknown-key refusal and its advice to add the key
#: to this module.
_RETIRED_BACKEND_TABLE = "jax"

#: Every threshold key any gate kind knows about, used to tell "belongs to a
#: different gate kind" apart from "not a gate key at all".
_ALL_THRESHOLD_KEYS = frozenset().union(*GATE_KINDS.values())

#: Every ``[curriculum]`` key that is not a threshold: the schema declaration,
#: schedule, collapse, retention, warm-start, diagnostic, provenance and
#: publication keys.  The retired ``[curriculum.jax]`` table is not one of
#: them: :func:`validate_gate_config` refuses it by name.  A gate module that
#: reads its own thresholds strictly (``command_tracking_gate.thresholds_from_curriculum``)
#: accepts these beside its keys and refuses anything else.
NON_THRESHOLD_CURRICULUM_KEYS = frozenset(
    _SCHEMA_KEYS
    | _SCHEDULE_KEYS
    | _COLLAPSE_KEYS
    | _RETENTION_KEYS
    | _WARM_START_KEYS
    | _DIAGNOSTIC_KEYS
    | _PROVENANCE_KEYS
    | _PUBLICATION_KEYS
)

#: Gate kinds retired by a decision: the kind, mapped to the decision that
#: removed it and what it was removed with.  A retired kind is no alias and
#: no longer a key of :data:`GATE_KINDS`; every gate reader refuses it naming
#: the decision (:func:`retired_gate_declarations`), whether a stage TOML
#: declares it (:func:`validate_gate_config`, and ``train_base.train`` before
#: it builds anything) or a frozen record does (a ``stage_config.json`` read
#: by the in-training manager, the post-stage judge
#: ``reporting.gates.evaluate_stage_gate``, the recorded-history reading and
#: publication), and none of them judges such a stage on the reward
#: conjunction instead.  ``task_success/v1`` was removed with the hunt nodes,
#: the T. rex bite having been the only stage that declared it (decision
#: D-D59).  A kind renamed rather than removed is in
#: :data:`RENAMED_GATE_KINDS`.
RETIRED_GATE_KINDS: dict[str, tuple[str, str]] = {
    "task_success/v1": ("D-D59", "the hunt nodes"),
}

#: ``[curriculum]`` keys retired by a decision, refused the same way:
#: ``min_success_rate`` (the ``reward_and_length/v1`` task-success floor,
#: set only by hunt stages), ``min_success_lcb`` (``task_success/v1``'s bar)
#: and ``task_success_panel_episodes`` (the size of that kind's evidence
#: panel) went with the hunt nodes (decision D-D59).  A retired key is
#: refused rather than ignored: a frozen record that sets one was judged on
#: a criterion no reader evaluates any more, and dropping it would judge the
#: stage on its remaining thresholds alone.
RETIRED_CURRICULUM_KEYS: dict[str, tuple[str, str]] = {
    "min_success_rate": ("D-D59", "the hunt nodes"),
    "min_success_lcb": ("D-D59", "the hunt nodes"),
    "task_success_panel_episodes": ("D-D59", "the hunt nodes"),
}

#: Gate kinds renamed by a decision: the old kind, mapped to the registered kind
#: that replaced it and the decision.  They are refused like a removed kind
#: (:func:`retired_gate_declarations`), but the refusal names the replacement.
#: No reader accepts both names (decision D-D82 (6)), so a stage declares the
#: new kind, and a frozen record that declares the old one is not re-read under
#: it.  The replacement must be registered (checked at import), so a kind
#: renamed twice would need its entry chained, as ``stage_manifest``'s tables
#: are.  Decision D-D82 renamed ``stance_quality/v1``, ``/v2``,
#: ``stance_quality_heading/v1`` and ``recovery_quality/v1`` with the stages
#: (its second PR), thresholds unchanged.
RENAMED_GATE_KINDS: dict[str, tuple[str, str]] = {
    "stance_quality/v1": ("hold_quality/v1", "D-D82"),
    "stance_quality/v2": ("hold_quality/v2", "D-D82"),
    "stance_quality_heading/v1": ("hold_quality_heading/v1", "D-D82"),
    "recovery_quality/v1": ("recover_quality/v1", "D-D82"),
}

#: ``[curriculum]`` keys renamed by a decision, refused the same way: the old
#: key, mapped to the key that replaced it and the decision.  Decision D-D82
#: renamed the keys that name the hold behavior in its third PR, values and
#: meanings unchanged: the v2 and six-heading bar, the certificate's panel
#: size and the five report-only probes.
RENAMED_CURRICULUM_KEYS: dict[str, tuple[str, str]] = {
    "min_clean_stance_lcb": ("min_clean_hold_lcb", "D-D82"),
    "stance_report_episodes": ("hold_report_episodes", "D-D82"),
    "stance_probe_filter_hz": ("hold_probe_filter_hz", "D-D82"),
    "stance_probe_hold_constant": ("hold_probe_hold_constant", "D-D82"),
    "stance_probe_release_ablation": ("hold_probe_release_ablation", "D-D82"),
    "stance_probe_impulse_speeds": ("hold_probe_impulse_speeds", "D-D82"),
    "stance_probe_spawn_yaw_deg": ("hold_probe_spawn_yaw_deg", "D-D82"),
}

#: Report schema ids renamed by a decision: the old id, mapped to the id that
#: replaced it and the decision.  No reader accepts both (decision D-D82 (5)
#: and (6)): a report, panel or probe record declaring an old id is refused
#: naming the new one, never read as it.  Decision D-D82 renamed the hold reports' ids in
#: its third PR, the number continuing past every number the family used
#: (D-D33's rule): the v2 report's /v5 is /v6, so the v1 report's /v4 is /v7.
#: The replacements are the live constants (``stance_report.REPORT_SCHEMA``,
#: ``stance_gate_v2.STANCE_V2_REPORT_SCHEMA``,
#: ``stance_heading_gate.STANCE_HEADING_REPORT_SCHEMA`` and
#: ``stance_report.HEADING_PROBE_SCHEMA``), checked at import here and in
#: ``reporting.stance_report``.
RENAMED_REPORT_SCHEMAS: dict[str, tuple[str, str]] = {
    "mesozoic.stance-gate-report/v4": ("mesozoic.hold-gate-report/v7", "D-D82"),
    "mesozoic.stance-gate-report/v5": ("mesozoic.hold-gate-report/v6", "D-D82"),
    "mesozoic.stance-heading-report/v2": ("mesozoic.hold-heading-report/v3", "D-D82"),
    "mesozoic.stance-heading-probe/v1": ("mesozoic.hold-heading-probe/v2", "D-D82"),
}

#: Stage-directory file names renamed by a decision: the old name, mapped to
#: the name that replaced it and the decision.  A file saved under an old name
#: is never read as the new one: a session re-entering a run that holds one is
#: refused (``result_bundle.refuse_pre_report_rename_run``, D-D82 as amended
#: 2026-12-10 (R3) (vi)), the run index lists it under the role ``renamed`` and
#: says why once per stage (the same), and a reader that finds the new name missing names
#: the old file beside it.  Decision D-D82 renamed the hold reports, panels and
#: probe reports in its third PR.
RENAMED_ARTIFACT_NAMES: dict[str, tuple[str, str]] = {
    **{
        f"stance_{stem}.{extension}": (f"hold_{stem}.{extension}", "D-D82")
        for stem in (
            "gate_report",
            "heading_report",
            "heading_probe",
            "gate_probe_filtered",
            "gate_probe_constant",
            "gate_probe_release",
            "gate_probe_impulse",
            "gate_probe_heading",
        )
        for extension in ("json", "txt")
    },
    "stance_panel_selected.csv": ("hold_panel_selected.csv", "D-D82"),
    "stance_heading_panel_selected.csv": ("hold_heading_panel_selected.csv", "D-D82"),
}


def _check_renamed_gate_names() -> None:
    """Refuse a renamed gate kind or key that is still live or whose replacement is not.

    Called once at import, and by the tests on patched tables.  An old name
    still registered (or retired as removed) would be accepted, or refused
    with another text, under the name it lost; a replacement that is not
    registered would point at a name no reader accepts.  Deliberately a
    raise, not an assert (see the required-keys check above).  The report
    schema and file-name tables (decision D-D82's third change) are checked
    for one hop, no two old names mapped to one, and every live constant in
    reach being a replacement; ``reporting.stance_report`` checks its own.
    """
    live_keys = _ALL_THRESHOLD_KEYS | NON_THRESHOLD_CURRICULUM_KEYS
    for old, (replacement, _decision) in RENAMED_GATE_KINDS.items():
        if old in GATE_KINDS or old in RETIRED_GATE_KINDS:
            raise RuntimeError(
                f"RENAMED_GATE_KINDS renames {old!r}, which GATE_KINDS or RETIRED_GATE_KINDS still holds"
            )
        if replacement not in GATE_KINDS:
            raise RuntimeError(f"RENAMED_GATE_KINDS renames {old!r} to {replacement!r}, which is not a registered kind")
    for old, (replacement, _decision) in RENAMED_CURRICULUM_KEYS.items():
        if old in live_keys or old in RETIRED_CURRICULUM_KEYS or old == _RETIRED_BACKEND_TABLE:
            raise RuntimeError(
                f"RENAMED_CURRICULUM_KEYS renames {old!r}, which is still a [curriculum] key or retired as removed"
            )
        if replacement not in live_keys:
            raise RuntimeError(
                f"RENAMED_CURRICULUM_KEYS renames {old!r} to {replacement!r}, which is not a [curriculum] key"
            )
    for table_name, table in (
        ("RENAMED_REPORT_SCHEMAS", RENAMED_REPORT_SCHEMAS),
        ("RENAMED_ARTIFACT_NAMES", RENAMED_ARTIFACT_NAMES),
    ):
        replacements = [replacement for replacement, _decision in table.values()]
        for old, (replacement, _decision) in table.items():
            if replacement == old or replacement in table:
                raise RuntimeError(f"{table_name} renames {old!r} to {replacement!r}, itself a renamed name")
        if len(set(replacements)) != len(replacements):
            raise RuntimeError(f"{table_name} renames two names to one")
    for table_name, table, live in (
        ("RENAMED_REPORT_SCHEMAS", RENAMED_REPORT_SCHEMAS, (STANCE_V2_REPORT_SCHEMA, STANCE_HEADING_REPORT_SCHEMA)),
        (
            "RENAMED_ARTIFACT_NAMES",
            RENAMED_ARTIFACT_NAMES,
            (STANCE_HEADING_REPORT_JSON, STANCE_HEADING_REPORT_TXT, STANCE_HEADING_PANEL_CSV),
        ),
    ):
        targets = {replacement for replacement, _decision in table.values()}
        for name in live:
            if name in table or name not in targets:
                raise RuntimeError(f"{name!r} is a live name that {table_name} does not name as a replacement")


_check_renamed_gate_names()


def _renamed_gate_message(subject: str, replacement: str, decision: str, verb: str) -> str:
    return (
        f"{subject} was renamed to {replacement!r} (decision {decision}); use {replacement!r} (no reader accepts "
        f"both names, so a frozen record {verb} the old one cannot be re-judged: retrain the stage)"
    )


def renamed_curriculum_key_message(key: object) -> "str | None":
    """The refusal for a renamed ``[curriculum]`` key (:data:`RENAMED_CURRICULUM_KEYS`), or None for any other."""
    if not isinstance(key, str) or key not in RENAMED_CURRICULUM_KEYS:
        return None
    replacement, decision = RENAMED_CURRICULUM_KEYS[key]
    return _renamed_gate_message(f"[curriculum] key {key!r}", replacement, decision, "setting")


def renamed_report_schema_message(schema: object) -> "str | None":
    """The refusal for a renamed hold report schema id (:data:`RENAMED_REPORT_SCHEMAS`), or None for any other."""
    if not isinstance(schema, str) or schema not in RENAMED_REPORT_SCHEMAS:
        return None
    replacement, decision = RENAMED_REPORT_SCHEMAS[schema]
    return _renamed_gate_message(f"report schema {schema!r}", replacement, decision, "declaring")


def renamed_artifact_name_message(name: object) -> "str | None":
    """The refusal for a renamed stage file (:data:`RENAMED_ARTIFACT_NAMES`), or None for any other name."""
    if not isinstance(name, str) or name not in RENAMED_ARTIFACT_NAMES:
        return None
    replacement, decision = RENAMED_ARTIFACT_NAMES[name]
    return _renamed_gate_message(f"file {name!r}", replacement, decision, "saved under")


def former_artifact_name(name: str) -> "str | None":
    """The name *name* replaced (:data:`RENAMED_ARTIFACT_NAMES`), or None when it replaced none."""
    return next((old for old, (replacement, _decision) in RENAMED_ARTIFACT_NAMES.items() if replacement == name), None)


def renamed_record_notes(file_names: "Iterable[str]", curriculum: "Mapping[str, Any] | None") -> list[str]:
    """Why a stage folder's renamed files and recorded keys are not read; empty when none.

    Decision D-D82 as amended 2026-12-10 (R3) (vi).

    ``"<name>: <renamed_artifact_name_message(name)>"`` for each name of
    *file_names* in :data:`RENAMED_ARTIFACT_NAMES`, sorted, then
    ``"stage_config.json: <renamed_curriculum_key_message(key)>"`` for each
    key of *curriculum* (the ``[curriculum]`` block a recorded
    ``stage_config.json`` holds) in :data:`RENAMED_CURRICULUM_KEYS`, sorted.
    Reads nothing: the callers list the folder and read the record.
    """
    names = sorted(set(file_names) & set(RENAMED_ARTIFACT_NAMES))
    keys = sorted(set(curriculum) & set(RENAMED_CURRICULUM_KEYS)) if isinstance(curriculum, Mapping) else []
    return [f"{name}: {renamed_artifact_name_message(name)}" for name in names] + [
        f"stage_config.json: {renamed_curriculum_key_message(key)}" for key in keys
    ]


def renamed_gate_kind_message(kind: object) -> "str | None":
    """The refusal for a renamed gate kind (:data:`RENAMED_GATE_KINDS`), or None for any other value.

    The same text :func:`retired_gate_declarations` gives, for the readers of a frozen record that route on its
    kind by membership or equality: they refuse or warn with it rather than read the record as another kind
    (decision D-D82 (5) and (6)).
    """
    if not isinstance(kind, str) or kind not in RENAMED_GATE_KINDS:
        return None
    replacement, decision = RENAMED_GATE_KINDS[kind]
    return _renamed_gate_message(f"gate_kind {kind!r}", replacement, decision, "declaring")


def retired_gate_declarations(curriculum: Mapping[str, Any]) -> list[str]:
    """One refusal per retired gate kind or ``[curriculum]`` key *curriculum* declares; empty when none.

    ``retired_gate_declarations({"gate_kind": "task_success/v1"})`` is
    ``["gate_kind 'task_success/v1' was removed with the hunt nodes
    (decision D-D59); no gate reader evaluates it, so a stage or record
    declaring it is refused (a stage declares a registered kind instead,
    e.g. 'command_tracking/v1' for a locomote stage; known kinds: [...]; a frozen
    record cannot be re-judged, so retrain the stage)"]``, and a retired key
    such as ``min_success_rate`` reads ``"[curriculum] key
    'min_success_rate' was removed with the hunt nodes (decision D-D59);
    ..."``.  The kind comes first, then the keys in sorted order; a retired
    ``[curriculum.jax]`` override table is searched too, since a frozen record
    written before the stage loader refused the table may carry one.  A
    renamed kind or key (:data:`RENAMED_GATE_KINDS`,
    :data:`RENAMED_CURRICULUM_KEYS`) is refused the same way, naming its
    replacement: ``"gate_kind 'stance_quality/v1' was renamed to
    'hold_quality/v1' (decision D-D82); use 'hold_quality/v1' (no reader
    accepts both names, so a frozen record declaring the old one cannot be
    re-judged: retrain the stage)"`` since decision D-D82 entered it, and
    ``"[curriculum] key 'min_clean_stance_lcb' was renamed to
    'min_clean_hold_lcb' (decision D-D82); use 'min_clean_hold_lcb' (no
    reader accepts both names, so a frozen record setting the old one cannot
    be re-judged: retrain the stage)"`` (:func:`renamed_curriculum_key_message`)
    since its third change; the keys are sorted across both tables.
    """
    messages: list[str] = []
    kind = curriculum.get("gate_kind")
    if isinstance(kind, str) and kind in RETIRED_GATE_KINDS:
        decision, removed_with = RETIRED_GATE_KINDS[kind]
        messages.append(
            f"gate_kind {kind!r} was removed with {removed_with} (decision {decision}); no gate reader "
            "evaluates it, so a stage or record declaring it is refused (a stage declares a registered kind "
            f"instead, e.g. 'command_tracking/v1' for a locomote stage; known kinds: {sorted(GATE_KINDS)}; a frozen "
            "record cannot be re-judged, so retrain the stage)"
        )
    elif (renamed := renamed_gate_kind_message(kind)) is not None:
        messages.append(renamed)
    keys = set(curriculum)
    overrides = curriculum.get(_RETIRED_BACKEND_TABLE)
    if isinstance(overrides, Mapping):
        keys |= set(overrides)
    for key in sorted(keys & (set(RETIRED_CURRICULUM_KEYS) | set(RENAMED_CURRICULUM_KEYS))):
        if key in RETIRED_CURRICULUM_KEYS:
            decision, removed_with = RETIRED_CURRICULUM_KEYS[key]
            messages.append(
                f"[curriculum] key {key!r} was removed with {removed_with} (decision {decision}); no gate "
                "reader evaluates it, so a stage or record setting it is refused (delete the key)"
            )
        else:
            messages.append(str(renamed_curriculum_key_message(key)))
    return messages


def gate_config_view(curriculum: Mapping[str, Any]) -> dict[str, Any]:
    """The gate-configuration projection a verdict records and reuse compares (decision D-A22).

    ``{"gate_kind", "gate_schema_version", "thresholds"}`` where
    ``thresholds`` holds, in sorted key order, exactly the threshold keys the
    declared kind consumes (:data:`GATE_KINDS`) that *curriculum* declares —
    so every advancing kind's ``min_eval_episodes`` / ``required_consecutive``
    are in it (``none/v1`` consumes nothing), while schedule, collapse,
    diagnostic, retention, provenance and publication keys
    (``certification_seeds``, decision D-B9) and the retired
    ``[curriculum.jax]`` override table, which the stage loader and
    :func:`validate_gate_config` refuse, are not (the JAX path that applied
    it wrote no verdict, decision D-A5).  A null kind (a stage that
    declares no gate; ``stage_artifacts`` records it as null) or an
    unregistered one projects through :data:`_ALL_THRESHOLD_KEYS` instead, so
    it hashes deterministically rather than raising.  Hash it with
    :func:`gate_config_sha256`.
    """
    kind = curriculum.get("gate_kind")
    keys = GATE_KINDS[kind] if isinstance(kind, str) and kind in GATE_KINDS else _ALL_THRESHOLD_KEYS
    return {
        "gate_kind": kind,
        "gate_schema_version": curriculum.get("gate_schema_version"),
        "thresholds": {key: curriculum[key] for key in sorted(keys) if key in curriculum},
    }


def gate_config_sha256(view: Mapping[str, Any]) -> str:
    """:func:`environments.shared.result_bundle.hashing.gate_config_sha256`, re-exported.

    Imported lazily, the way ``config.hyperparameters_sha256`` reaches the
    same module: ``result_bundle`` must stay importable without
    ``curriculum``, so the dependency runs one way only.
    """
    from ..result_bundle.hashing import gate_config_sha256 as _gate_config_sha256

    return _gate_config_sha256(view)


def same_threshold(declared: Any, frozen: Any) -> bool:
    """Whether a declared threshold and a recorded one state the same criterion.

    Numbers compare as floats, so ``100`` and ``100.0`` agree.  Two strings
    that do not parse as numbers agree only when they are equal: the one
    categorical threshold, ``command_tracking/v1``'s ``profile``, is a word.
    Anything else that will not compare as a number counts as a
    disagreement: the fail-closed reading of "these two records cannot be
    shown to agree".
    """
    if declared is None or frozen is None:
        return declared is None and frozen is None
    try:
        return float(declared) == float(frozen)
    except (TypeError, ValueError):
        return isinstance(declared, str) and isinstance(frozen, str) and declared == frozen


def gate_config_differences(recorded_thresholds: Mapping[str, Any], current_view: Mapping[str, Any]) -> list[str]:
    """Every threshold on which a verdict's recorded gate and the current view disagree.

    One sorted line per differing key, ``"<key>: judged at <recorded>,
    configured <current> now"``, over the union of both key sets — a key
    only one side declares is a difference.  Compared through
    :func:`same_threshold`, so ``100`` and ``100.0`` agree.  Empty when only
    the kind or schema version differs, which the caller names itself.

    A recorded key that a decision renamed (:data:`RENAMED_CURRICULUM_KEYS`),
    whose replacement the current view holds and the record does not, is
    folded with its replacement into one line, ``"<old>: renamed to '<new>'
    (decision D-D82), and no reader accepts both names; judged at <recorded>,
    configured <current> now"``.  The line is always reported, even when the
    values agree, because the old name is never read as the new one.  A
    recorded old key whose replacement the current view does not hold is
    listed under its own name, as any other key.
    """
    current = current_view.get("thresholds")
    current_thresholds: Mapping[str, Any] = current if isinstance(current, Mapping) else {}
    renamed = {
        old: replacement
        for old, (replacement, _decision) in RENAMED_CURRICULUM_KEYS.items()
        if old in recorded_thresholds and replacement not in recorded_thresholds and replacement in current_thresholds
    }
    differences: list[str] = []
    for key in sorted((set(recorded_thresholds) | set(current_thresholds)) - set(renamed.values())):
        recorded = recorded_thresholds.get(key)
        if key in renamed:
            replacement = renamed[key]
            differences.append(
                f"{key}: renamed to {replacement!r} (decision {RENAMED_CURRICULUM_KEYS[key][1]}), and no reader "
                f"accepts both names; judged at {recorded!r}, configured {current_thresholds.get(replacement)!r} now"
            )
            continue
        configured = current_thresholds.get(key)
        if not same_threshold(recorded, configured):
            differences.append(f"{key}: judged at {recorded!r}, configured {configured!r} now")
    return differences


def finite_gate_metric(value: Any) -> float | None:
    """The metric as a float, or ``None`` when it was not measured.

    Lives here, at the bottom of the gate stack, because every gate reader
    needs the same answer, and SB3 and the retired JAX backend got it wrong
    in the same way.  A threshold
    comparison against an unmeasured metric is the archetypal fail-open:
    ``nan < threshold`` is ``False``, so an unfiltered NaN *clears* every
    floor beneath it, and a gate that could not measure anything reports a
    pass.  Measured on both paths before this guard existed --
    ``min_avg_reward = 1950`` against a NaN reward returned ``(True, [])``
    from ``reporting.gates`` and from the JAX backend's
    ``jax_eval.check_stage_gate`` (retired by D-D17) alike.

    ``None`` and ``""`` are the two "not measured" sentinels the trainers
    actually write, and non-finite values join them, so every caller can
    treat one return of ``None`` as "this criterion is unproven" and fail.

    The empty-string test is ``isinstance`` rather than ``value == ""``
    because the latter is an elementwise comparison against a numpy array,
    and ``if array_of_bools`` then raises "truth value ... is ambiguous".
    A gate helper that can raise on its input is a gate that can take a
    stage's artifacts down with it, so the comparison is one that cannot.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class GateSchemaError(ValueError):
    """A stage config's advancement gate is missing, unknown, or malformed."""


def _describe(stage: int | str) -> str:
    return f"stage {stage}"


def positive_gate_count(value: Any) -> int | None:
    """Read an integral count consistently from a recipe, an evaluation or a saved report."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value < 1 or (isinstance(value, float) and not value.is_integer()):
        return None
    return int(value)


def validate_advancement_counts(stage: int | str, thresholds: Mapping[str, Any]) -> None:
    """A failed evaluation resets its streak to zero, so a zero requirement would advance even on failure."""
    for key in ("required_consecutive", "min_eval_episodes"):
        if key in thresholds and positive_gate_count(thresholds[key]) is None:
            raise GateSchemaError(
                f"{_describe(stage)}: {key} must be a whole number of at least 1, got {thresholds[key]!r}"
            )


def declared_certification_seeds(curriculum: Mapping[str, Any], *, stage: int | str = "?") -> int:
    """The ``certification_seeds`` a ``[curriculum]`` block declares, default 1 (decision D-B9).

    The one reader every consumer shares — the bundle writer, the audit and
    the catalog — so the default and the type rule cannot drift between
    them.  A present value must be a positive integer (a bool is not one);
    anything else is a :class:`GateSchemaError`, never a silent default.
    """
    value = curriculum.get("certification_seeds", DEFAULT_CERTIFICATION_SEEDS)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise GateSchemaError(
            f"{_describe(stage)}: certification_seeds must be a positive integer (the number of passing "
            "training seeds a deliverable needs before it stops being provisional; default "
            f"{DEFAULT_CERTIFICATION_SEEDS}), not {value!r}"
        )
    return value


def declared_warm_start_log_std(curriculum: Mapping[str, Any], *, stage: int | str = "?") -> float | None:
    """The ``warm_start_log_std`` a ``[curriculum]`` block declares, as a float; ``None`` when it declares none.

    The one reader the schema check and the trainer share, so the type rule
    cannot drift between them.  A present value must be a finite real number
    (a bool is not one): the natural log of the standard deviation every
    actuator's exploration noise is set to, e.g. -1.5 for 0.223 (the T. rex
    hold's own ``log_std_init``).  Anything else is a
    :class:`GateSchemaError`, whether or not the run warm-starts.
    """
    if WARM_START_LOG_STD_KEY not in curriculum:
        return None
    value = curriculum[WARM_START_LOG_STD_KEY]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GateSchemaError(
            f"{_describe(stage)}: {WARM_START_LOG_STD_KEY} must be a finite number (the log of the policy's "
            f"exploration std set at a warm start, e.g. -1.5 for std 0.223), not {value!r}"
        )
    return float(value)


def validate_gate_config(
    stage: int | str,
    curriculum_kwargs: Mapping[str, Any],
    *,
    advancement_enabled: bool = True,
) -> str:
    """Validate one stage's ``[curriculum]`` block and return its gate kind.

    Args:
        stage: Stage identifier, used only in error messages.
        curriculum_kwargs: The stage config's ``curriculum_kwargs`` mapping.
        advancement_enabled: Whether this run may advance between stages.
            When ``False`` a missing gate declaration is tolerated, because a
            single-stage pilot has nothing to advance to; every other defect
            is still fatal, since a malformed gate is a bug either way.

    Returns:
        The declared gate kind, or ``"none/v1"`` when advancement is disabled
        and no kind was declared.

    Raises:
        GateSchemaError: If the block carries an unknown key or the retired
            ``[curriculum.jax]`` table, declares an
            unknown gate kind or schema version, carries a threshold field
            that its declared kind does not consume, declares a
            floor-truth hold (``hold_quality/v2`` or the heading
            certificate) fraction bar outside its range
            (``stance_gate_v2.CRITERION_BAR_RANGES``) or a window hop bar
            below its floor (``stance_gate_v2.WINDOW_HOP_KEY_FLOORS``),
            declares the report-only heading probe
            (``hold_probe_spawn_yaw_deg``) beside the heading certificate,
            declares a ``warm_start_log_std`` that is not a finite number,
            declares a retired gate kind or ``[curriculum]`` key
            (:data:`RETIRED_GATE_KINDS`, :data:`RETIRED_CURRICULUM_KEYS`;
            the message names the decision that retired it) or a renamed
            one (:data:`RENAMED_GATE_KINDS`, :data:`RENAMED_CURRICULUM_KEYS`;
            the message names the replacement), declares a
            ``command_tracking/v1`` block its profile's reader refuses
            (``command_tracking_gate.thresholds_from_curriculum``: an
            unknown profile, a missing profile bar, the other profile's key
            or a value outside its rule), or omits the gate declaration
            entirely while advancement is enabled.
    """
    # The retired [curriculum.jax] table first, whatever it carries: no
    # reader applies any key in it, so the whole table is refused by name.
    if _RETIRED_BACKEND_TABLE in curriculum_kwargs:
        raise GateSchemaError(
            f"{_describe(stage)}: [curriculum.{_RETIRED_BACKEND_TABLE}] is refused: it overrode the shared "
            "thresholds for the JAX/MJX trainer, which D-D17 retired, so nothing would enforce it. Remove the "
            "table; the shared [curriculum] thresholds are the stage's only bar."
        )
    # Before the unknown-key and unknown-kind checks, so a retired name is
    # refused with the decision that retired it, and a renamed one with its
    # replacement, rather than as a typo.
    retired = retired_gate_declarations(curriculum_kwargs)
    if retired:
        raise GateSchemaError(f"{_describe(stage)}: " + "; ".join(retired) + ".")
    known = NON_THRESHOLD_CURRICULUM_KEYS | _ALL_THRESHOLD_KEYS
    unknown = sorted(set(curriculum_kwargs) - known)
    if unknown:
        raise GateSchemaError(
            f"{_describe(stage)}: unrecognised [curriculum] key(s) {unknown}. "
            "Unknown keys are rejected rather than ignored, because silently "
            "dropping a misspelled threshold disables it. Add the key to "
            "environments/shared/curriculum/gate_schema.py if it is real."
        )

    # A publication key is validated for every kind, before the gate: it is
    # never a threshold, so it can be neither misplaced nor missing.
    declared_certification_seeds(curriculum_kwargs, stage=stage)
    # Likewise the warm-start key: never a threshold, validated for every kind.
    declared_warm_start_log_std(curriculum_kwargs, stage=stage)

    declared_kind = curriculum_kwargs.get("gate_kind")
    declared_version = curriculum_kwargs.get("gate_schema_version")

    if declared_kind is None:
        if advancement_enabled:
            raise GateSchemaError(
                f"{_describe(stage)}: no gate_kind declared, but advancement is "
                "enabled. A stage with no gate must say so explicitly with "
                'gate_kind = "none/v1", which refuses to advance; it must not '
                "advance by default. See docs/STAGE1_SPLIT_PLAN.md §5.2."
            )
        return "none/v1"

    if declared_kind not in GATE_KINDS:
        raise GateSchemaError(
            f"{_describe(stage)}: unknown gate_kind {declared_kind!r}. "
            f"Known kinds: {sorted(GATE_KINDS)}. An unknown kind is fatal so no "
            "gate reader can silently ignore a gate another one enforces."
        )

    if declared_version is None:
        raise GateSchemaError(
            f"{_describe(stage)}: gate_kind is declared but gate_schema_version "
            "is missing; both are required so a config cannot be read under a "
            "schema it was not written for."
        )
    if declared_version != GATE_SCHEMA_VERSION:
        raise GateSchemaError(
            f"{_describe(stage)}: gate_schema_version {declared_version!r} is not "
            f"supported (this build understands {GATE_SCHEMA_VERSION})."
        )

    allowed = GATE_KINDS[declared_kind]
    misplaced = sorted((set(curriculum_kwargs) & _ALL_THRESHOLD_KEYS) - allowed)
    if misplaced:
        raise GateSchemaError(
            f"{_describe(stage)}: gate_kind {declared_kind!r} does not consume "
            f"threshold field(s) {misplaced}. Leaving them in the config implies "
            "a gate that is not actually enforced."
        )

    missing = sorted(_REQUIRED_THRESHOLD_KEYS[declared_kind] - set(curriculum_kwargs))
    if missing:
        raise GateSchemaError(
            f"{_describe(stage)}: gate_kind {declared_kind!r} is missing required "
            f"threshold field(s) {missing}. Declaring a gate without them fails "
            "open on the SB3 path (StageThreshold defaults to min_avg_reward = "
            '-inf); declare gate_kind = "none/v1" for a non-advancing pilot instead.'
        )

    validate_advancement_counts(stage, curriculum_kwargs)

    if declared_kind in FLOOR_TRUTH_STANCE_GATE_KINDS:
        # A fraction bar outside its range, or a window hop bar below its floor, is a typo, not a strict gate:
        # refused at config load rather than by the post-stage report after a whole training run
        # (StanceV2Thresholds.from_curriculum).
        for key, low, high, why in CRITERION_BAR_RANGES:
            if key not in curriculum_kwargs:
                continue
            raw = curriculum_kwargs[key]
            value = None if isinstance(raw, bool) or not isinstance(raw, (int, float)) else finite_gate_metric(raw)
            if value is None or not low < value < high:
                raise GateSchemaError(
                    f"{_describe(stage)}: {declared_kind} threshold {key} must be a number strictly between "
                    f"{low:g} and {high:g}, not {raw!r}: {why}."
                )
        for key, floor, why in WINDOW_HOP_KEY_FLOORS:
            if key not in curriculum_kwargs:
                continue
            raw = curriculum_kwargs[key]
            value = None if isinstance(raw, bool) or not isinstance(raw, (int, float)) else finite_gate_metric(raw)
            if value is None or value < floor:
                raise GateSchemaError(
                    f"{_describe(stage)}: {declared_kind} threshold {key} must be a number of at least {floor:g}, "
                    f"not {raw!r}: {why}."
                )

    if declared_kind == COMMAND_TRACKING_GATE_KIND:
        # The profile decides which bars are required and which keys belong, so the gate module's own strict
        # reader is the check: refused at config load rather than by the post-stage judge after a training run.
        try:
            thresholds_from_curriculum(curriculum_kwargs)
        except ValueError as exc:
            raise GateSchemaError(f"{_describe(stage)}: {exc}.") from exc

    if declared_kind == STANCE_HEADING_GATE_KIND and "hold_probe_spawn_yaw_deg" in curriculum_kwargs:
        # The maintainer's decision of 2026-10-11 (D-D32): the certificate rolls every seed at every heading,
        # and the report-only probe's whole-scene rows are bit-identical replays of its first 8 seeds at four of
        # them, so declaring both would roll the same episodes twice and warn on what the gate already judged.
        raise GateSchemaError(
            f"{_describe(stage)}: gate_kind {declared_kind!r} rolls the six-heading certificate, which replaces "
            "the report-only heading probe; remove hold_probe_spawn_yaw_deg (a stage without the certificate "
            "keeps the probe)."
        )

    if advancement_enabled and declared_kind == "none/v1":
        raise GateSchemaError(
            f'{_describe(stage)}: gate_kind "none/v1" declares a non-advancing '
            "pilot, so it cannot be used in a run that advances between stages."
        )

    return str(declared_kind)


def validate_gate_configs(
    configs: "Mapping[int | str, Mapping[str, Any]]",
    *,
    advancement_enabled: bool = True,
) -> "dict[int | str, str]":
    """Validate every stage config, returning each stage's gate kind."""
    return {
        stage: validate_gate_config(
            stage,
            cfg.get("curriculum_kwargs", {}),
            advancement_enabled=advancement_enabled,
        )
        for stage, cfg in configs.items()
    }
