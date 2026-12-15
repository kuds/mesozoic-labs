"""One notebook session for model selection, training, reporting and safe Colab shutdown."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from notebook_support.sb3 import marine_training, saved_reports

if TYPE_CHECKING:
    from notebook_support.sb3.curriculum import Curriculum


@dataclass(frozen=True, kw_only=True)
class TrainingConfig:
    """One launch. Only common settings need to appear on the Colab form."""

    species: str
    embodiment: str
    behavior: str = "hold"
    mode: str = "train"
    report_dir: str = ""
    algorithm: str = "ppo"
    seed: int = 42
    use_google_drive: bool = True
    auto_disconnect: bool = True

    n_envs: int = 4
    verbose: int = 0
    total_timesteps: int | None = None
    quick_test: bool = False
    trunk_from: str = "auto"
    retrain_from: str = ""
    run_label: str = ""
    run_id: str = ""
    run_kind: str = "certify"
    critic_phase: bool = False
    resume_stage: str | int | None = None
    repair_media: bool = False
    publish_run: bool = False
    manual_node: str | int | None = None
    manual_load_path: str | None = None
    manual_vecnorm_path: str | None = None
    manual_load_mode: str = "initialize_next_stage"
    manual_timesteps: int | None = None

    checkpoint: str = ""
    checkpoint_every: int | None = None
    eval_seeds: str = "9001 8006"
    workers: int = 2
    record_forces: bool = True
    # Marine only: continue or screen a checkpoint trained on a different plant.
    allow_plant_change: bool = False

    @property
    def checkpoint_interval(self) -> int:
        if self.checkpoint_every is not None:
            return self.checkpoint_every
        return marine_training.DEFAULT_CHECKPOINT_EVERY if self.species in marine_training.SPECIES else 100_000

    @property
    def checkpoint_path(self) -> str:
        return self.manual_load_path or self.checkpoint.strip()

    @property
    def stage_override(self) -> str | int | None:
        return self.manual_node if self.manual_node is not None else self.resume_stage

    @property
    def eval_workers(self) -> int:
        return self.workers

    @property
    def decisions(self) -> int:
        """Older copies of the notebook display this name when printing saved overrides."""
        return marine_training.timestep_budget(self)


@dataclass(frozen=True)
class Stage:
    """One stage in prerequisite order. Its budget applies only if training is needed."""

    id: str
    parent: str | None
    budget: int
    unit: str
    gate: str | None


@dataclass
class Runtime:
    """Keep run re-entry and VM-only data protection across repeated Run all invocations."""

    run_dir: Path | None = None
    active_run_id: str = ""
    vm_disk: bool = False


# Lives as long as the kernel, including across new TrainingSession instances.
_kernel = Runtime()


def log_directory(repo_root: Path, *, in_colab: bool, use_drive: bool) -> Path:
    """Mount Drive only when requested. A failed mount must stop the run."""
    if in_colab and use_drive:
        from google.colab import drive

        drive.mount("/content/drive")
        return Path("/content/drive/MyDrive/mesozoic-labs/logs")
    if in_colab:
        print(
            "WARNING: USE_GOOGLE_DRIVE is False. Results live only on this Colab VM's disk. "
            "Download them before disconnecting. AUTO_DISCONNECT will keep this runtime."
        )
    return repo_root / "logs"


class TrainingSession:
    """Bind a validated choice to its trainer and the artifacts of this invocation."""

    def __init__(self, repo_root: Path, *, in_colab: bool = False, repo_ref: str = "main"):
        self.repo_root = repo_root
        self.in_colab = in_colab
        self.repo_ref = repo_ref
        self.runtime = _kernel
        self.config: TrainingConfig | None = None
        self.action = ""
        self._clear_run()

    def _clear_run(self) -> None:
        self.run_dir: Path | None = None
        self._curriculum: Curriculum | None = None
        self.plan: tuple[Stage, ...] = ()
        self._on_progress: Callable[[str, dict], None] | None = None
        self._next_stage = 0
        self._phase = "configured"
        self._reported = False
        self._finished = False

    def configure_form(self, overrides: dict, **settings) -> None:
        """Keep existing ADVANCED recipes usable alongside the visible Colab controls."""
        self._clear_run()
        self.config = None
        basic = {
            "species",
            "embodiment",
            "behavior",
            "algorithm",
            "seed",
            "mode",
            "report_dir",
            "use_google_drive",
            "auto_disconnect",
        }
        if conflicting := sorted(basic.intersection(overrides)):
            raise ValueError(f"Use the basic settings form for {', '.join(conflicting)}. Remove them from ADVANCED.")
        values = {**settings, **overrides}
        # Old notebook copies always sent decisions=512, even for staged models.
        # Preserve the original meaning without shortening a staged run to 512.
        if "decisions" in values:
            legacy = values.pop("decisions")
            if values["species"] in marine_training.SPECIES:
                if "total_timesteps" in overrides or values.get("total_timesteps") not in (None, ""):
                    raise ValueError("Use TOTAL_TIMESTEPS and remove decisions from ADVANCED.")
                values["total_timesteps"] = legacy
            elif legacy != marine_training.DEFAULT_TIMESTEPS:
                raise ValueError("Use TOTAL_TIMESTEPS for this model and remove decisions from ADVANCED.")
        # Older Colab copies always supplied the checkpoint interval for a single
        # policy, even on a staged run where this form value was unused.
        if (
            "quick_test" in settings
            and "checkpoint_path" not in settings
            and "checkpoint_every" not in overrides
            and values.get("checkpoint_every") == marine_training.DEFAULT_CHECKPOINT_EVERY
            and values["species"] not in marine_training.SPECIES
        ):
            values["checkpoint_every"] = None
        for name in ("total_timesteps", "checkpoint_every"):
            value = values.get(name)
            if isinstance(value, str):
                value = value.strip()
                if value and not value.isdecimal():
                    raise ValueError(f"Enter a whole number for {name.upper()} or leave it blank.")
                values[name] = int(value) if value else None

        # Keep the trainer-specific parameters in one place. An override must
        # never select an action just because a previous form left it filled.
        if "eval_workers" in values:
            workers = values.pop("eval_workers")
            if "workers" in overrides and "eval_workers" in overrides:
                raise ValueError("Use only eval_workers in ADVANCED.")
            if "workers" not in overrides:
                values["workers"] = workers
        path = values.pop("checkpoint_path", "")
        if not isinstance(path, str):
            raise ValueError("CHECKPOINT_PATH must be a policy file path or blank.")
        path = path.strip()
        stage = values.pop("stage_override", None)
        if isinstance(stage, str):
            stage = _stage_ref(stage) if stage.strip() else None
        config = TrainingConfig(**values)
        action = _selected_action(config)
        if stage is not None:
            if action not in ("manual", "resume") or config.species in marine_training.SPECIES:
                raise ValueError("STAGE_OVERRIDE applies only to a manual stage or an in-place resume.")
            if config.stage_override is not None:
                raise ValueError("Use STAGE_OVERRIDE and remove manual_node or resume_stage from ADVANCED.")
            config = replace(config, manual_node=stage) if action == "manual" else replace(config, resume_stage=stage)
        if path:
            if config.checkpoint_path:
                raise ValueError("Use CHECKPOINT_PATH and remove checkpoint or manual_load_path from ADVANCED.")
            if action == "manual":
                config = replace(config, manual_load_path=path)
            elif action in ("train", "resume", "preflight") and config.species in marine_training.SPECIES:
                config = replace(config, checkpoint=path)
            else:
                raise ValueError(
                    "Clear CHECKPOINT_PATH. Use RUN_ID for an in-place resume or manual mode to load a file."
                )
        self.configure(config)

    def configure(self, config: TrainingConfig) -> None:
        """Refuse invalid choices before mounting Drive or creating a run."""
        from environments.shared.model_id import ModelId
        from environments.shared.run_tree import QUICK_TEST, RUN_KINDS
        from environments.shared.species_names import model_display_name, require_model_id

        self._clear_run()
        self.config = None
        self.species_config = None
        self.action = _selected_action(config)
        if config.run_kind not in RUN_KINDS:
            raise ValueError(f"RUN_KIND={config.run_kind!r} is not a run kind. Choose one of {RUN_KINDS}.")
        # Preserve older ADVANCED recipes where quick_test took precedence.
        if config.quick_test or config.run_kind == QUICK_TEST:
            config = replace(config, quick_test=True, run_kind=QUICK_TEST)
        if type(config.checkpoint_interval) is not int or config.checkpoint_interval < 0:
            raise ValueError("CHECKPOINT_EVERY must be a nonnegative integer or blank.")
        if self.action == "view":
            if not Path(config.report_dir).is_absolute():
                raise ValueError("For view, set REPORT_DIR to the absolute path of a saved run.")
        elif config.report_dir:
            raise ValueError("Clear REPORT_DIR to train, or select view to read a saved run.")
        if config.behavior == "auto":
            raise ValueError(
                'BEHAVIOR = "auto" was removed (2026-11-28). Choose one behavior for this session. '
                'Select "hold", "recover", "locomote", "follow_direction" or a supported recipe label.'
            )
        if config.algorithm.lower() not in ("ppo", "sac"):
            raise ValueError("Choose ppo or sac.")
        if config.critic_phase and config.algorithm.lower() != "ppo":
            raise ValueError(
                f"CRITIC_PHASE is a PPO option; ALGORITHM is {config.algorithm!r}: set CRITIC_PHASE = False"
            )

        if config.total_timesteps is not None:
            if type(config.total_timesteps) is not int or config.total_timesteps < 0:
                raise ValueError("TOTAL_TIMESTEPS must be a nonnegative integer or blank.")
            if config.quick_test:
                raise ValueError("Leave TOTAL_TIMESTEPS blank for RUN_KIND = quick_test or select another run kind.")
            if config.manual_timesteps is not None:
                raise ValueError("Use TOTAL_TIMESTEPS and remove manual_timesteps from ADVANCED.")
        if config.species in marine_training.SPECIES:
            if self.action not in ("train", "resume", "view", "preflight"):
                raise ValueError(f"{config.species} supports train, resume from CHECKPOINT_PATH, preflight and view.")
            if self.action == "resume" and (not config.checkpoint.strip() or config.total_timesteps == 0):
                raise ValueError("For resume, provide a trusted CHECKPOINT_PATH and positive TOTAL_TIMESTEPS.")
            marine_training.validate(replace(config, mode="view" if self.action == "view" else "train"))
            self.model_id = ModelId(config.species, config.embodiment)
            self.display_name = f"{config.species.replace('_', ' ').capitalize()} (Anatomical)"
        else:
            from environments.shared.stage_manifest import StageManifestError, load_stage_manifest

            self.model_id = require_model_id(config.species, config.embodiment)
            # Form choices use stage IDs, even when the recipe label differs (e.g. "follow").
            manifest = load_stage_manifest(self.model_id)
            choices = [node.id for node in manifest.deliverables]
            if config.behavior in ("recover", "follow_direction") and config.behavior not in choices:
                raise ValueError(f"{self.model_id} has no {config.behavior!r} stage. Choose from {', '.join(choices)}.")
            target = manifest.resolve_behavior(config.behavior)
            if self.action != "view":
                from environments.shared.species_registry import get_species_config

                if self.action in ("resume", "manual"):
                    stage = target.id if config.stage_override is None else config.stage_override
                    try:
                        entry = manifest.resolve(stage)
                    except StageManifestError as exc:
                        raise ValueError(f"Invalid STAGE_OVERRIDE={stage!r}. {exc}") from exc
                    if self.action == "resume":
                        if entry not in manifest.chain_for(target.id):
                            raise ValueError(f"STAGE_OVERRIDE={stage!r} is outside the chain for {config.behavior!r}.")
                        config = replace(config, resume_stage=stage)
                    else:
                        config = replace(
                            config, manual_node=stage, manual_load_path=_policy_stem(config.manual_load_path)
                        )
                elif self.action == "repair":
                    config = replace(config, repair_media=True)
                elif self.action == "publish":
                    config = replace(config, publish_run=True)
                _check_curriculum_settings(config)
                self.species_config = get_species_config(self.model_id)
            self.display_name = model_display_name(self.model_id)

        self.config = config
        print(f"{self.display_name} • {config.behavior} • {self.action} • {config.algorithm.upper()}")
        if self.action == "view":
            print(f"Reading saved results from {config.report_dir}. No training or disconnect.")
        elif self.action == "preflight":
            print("Checks only. No training or disconnect.")
        elif self.action in ("repair", "publish", "manual"):
            print(f"Only the requested {self.action} action will run. Automatic disconnect is off.")
        if self.action in ("train", "resume", "preflight"):
            if self.species_config is None:
                print("Use CHECKPOINT_PATH to continue a saved policy and EVAL_WORKERS for evaluation.")
            else:
                print("Use RUN_ID to reopen an attempt and N_ENVS for training.")

    def _settings(self) -> TrainingConfig:
        if self.config is None:
            raise RuntimeError("Configure a valid model and behavior in section 2 first.")
        return self.config

    def _require(self, phase: str) -> None:
        """An out-of-order cell must never start or repeat training."""
        self._settings()
        if self._phase != phase:
            raise RuntimeError(
                f"Expected {phase}, current step is {self._phase}. Run the preceding sections in order. "
                "For a new attempt, start at section 2."
            )

    def open_run(self) -> Path | None:
        """Open exactly one run, or locate saved outputs without writing to them."""
        self._clear_run()
        config = self._settings()
        if self.action == "view":
            directory = Path(config.report_dir)
            if directory.is_relative_to("/content/drive"):
                log_directory(self.repo_root, in_colab=self.in_colab, use_drive=True)
            saved_reports.validate_report(directory, self.model_id, config.behavior)
            self.run_dir = directory
        elif self.species_config is None:
            self._log_base = log_directory(self.repo_root, in_colab=self.in_colab, use_drive=config.use_google_drive)
            print(f"Log root: {self._log_base}")
        else:
            from notebook_support.sb3.curriculum import Curriculum

            self._curriculum = Curriculum(self)
            self._curriculum.open_run()
        self._phase = "opened"
        return self.run_dir if self._curriculum is None else self._curriculum.run_dir

    def resolve(self) -> tuple[Stage, ...]:
        """Return the same ordered stages and budgets that the trainer will use."""
        self._require("opened")
        driver = self._curriculum
        if driver is not None:
            driver.resolve()
            self.plan = tuple(
                Stage(
                    node.id,
                    node.warm_start_from,
                    driver.node_budget(node.reference),
                    "timesteps",
                    driver.stage_configs[node.reference]["curriculum_kwargs"].get("gate_kind"),
                )
                for node in driver.chain
            )
        elif self.action != "view":
            config = self._settings()
            unit = "additional timesteps" if config.checkpoint.strip() else "timesteps"
            self.plan = (Stage(config.behavior, None, marine_training.timestep_budget(config), unit, None),)
        self._phase = "resolved"
        return self.plan

    def checkpoint_sources(self) -> dict[str, dict[str, Path]]:
        """Show directories that may supply a stage. Only the trainer decides eligibility."""
        from environments.shared.stage_manifest import find_stage_dir

        self._settings()
        driver = self._curriculum
        if driver is None:
            return {}
        sources = {}
        for node in driver.chain:
            roots = {"current": driver.run_dir}
            if driver.trunk_dir and node != driver.chain[-1]:
                roots["prerequisite"] = driver.trunk_dir
            sources[node.id] = {
                name: path for name, root in roots.items() if (path := find_stage_dir(root, node.reference)).is_dir()
            }
        return sources

    def preflight(self) -> dict | None:
        self._require("resolved")
        checks = None
        if self.action not in ("view", "repair", "publish"):
            if self._curriculum is not None:
                checks = self._curriculum.preflight()
            else:
                checks = marine_training.preflight(
                    self.repo_root, replace(self._settings(), mode="train"), in_colab=self.in_colab
                )
        self._phase = "checked"
        return checks

    def make_env(self):
        """Create an independent instance of the selected task for interactive experiments."""
        config = self._settings()
        if self.action in ("view", "repair", "publish") or self._phase in ("configured", "opened", "resolved"):
            raise RuntimeError("Run preflight for the selected behavior before inspecting its environment.")
        if self._curriculum is not None:
            from environments.shared.config import build_env

            return build_env(self.model_id, self._curriculum.target_node.reference)

        from examples.shared.train_marine import Task

        return Task(config.species, config.behavior).factory()

    def baseline(self) -> dict | None:
        self._require("checked")
        metrics = None
        if self.action not in ("view", "repair", "publish"):
            if self._curriculum is not None:
                metrics = self._curriculum.baseline()
            else:
                metrics = marine_training.baseline(self._settings())
        self._phase = "baseline"
        return metrics

    def progress_for(self, stage_id: str) -> Callable[[dict], None] | None:
        """Bind each trainer's snapshots to its actual stage, including manual and resumed stages."""
        return partial(self._on_progress, stage_id) if self._on_progress is not None else None

    def prepare(self, *, on_progress: Callable[[str, dict], None] | None = None) -> None:
        """Finish setup without taking a training step."""
        self._require("baseline")
        self._on_progress = on_progress
        if self.action == "preflight":
            print("Preflight complete. Select a training mode in section 2 when ready.")
        elif self._curriculum is not None:
            self._curriculum.prepare_trainer()
            if self.action in ("train", "resume"):
                self._curriculum.prepare_plots()
        self._phase = "ready"

    def resume(self, stage: str = "") -> dict | None:
        if self.action != "resume":
            return None
        self._require("ready")
        if self._curriculum is not None:
            if stage.strip():
                self._curriculum.config = replace(self._settings(), resume_stage=_stage_ref(stage))
            self._curriculum.resume()
        elif stage.strip():
            raise ValueError("This model resumes from CHECKPOINT_PATH. Leave STAGE_OVERRIDE empty.")
        else:
            print("Checkpoint selected. Section 6 will continue training into a fresh directory.")
        self._phase = "resumed"
        return self._curriculum.resume_info if self._curriculum is not None else None

    def run_stage(self, stage: Stage) -> dict:
        """Run the next stage once. A failed or partial chain cannot release the runtime."""
        config = self._settings()
        if self.action not in ("train", "resume"):
            raise RuntimeError("Only train and resume can run a training stage.")
        self._require("resumed" if self.action == "resume" else "ready")
        if self._next_stage >= len(self.plan) or self.plan[self._next_stage] is not stage:
            raise RuntimeError("Run the current plan in order, starting with its prerequisites.")
        self._phase = "training"
        driver = self._curriculum
        if driver is not None:
            driver.train_chain((driver.chain[self._next_stage],))
            handoff = driver.node_handoff[stage.id]
            decision = handoff["decision"]
            if decision == "judge" and driver.resume_info and driver.resume_info["stage"] == stage.id:
                decision = "resume"
            result = {
                "decision": decision,
                "source_run": handoff["run_id"],
                "normalization": handoff["vecnorm"],
                "checkpoint": f"{handoff['model']}.zip",
                "reused": handoff["reused"],
                "metrics": dict(driver.node_results.get(stage.id, {})),
            }
            directory = driver.run_dir
        else:
            from environments.shared.file_io import read_json_object

            if self.in_colab and not config.use_google_drive:
                self.runtime.vm_disk = True
            directory = marine_training.train(
                self.repo_root,
                self._log_base,
                replace(config, mode="train"),
                in_colab=self.in_colab,
                on_progress=self.progress_for(stage.id),
            )
            if stage.budget:
                progress = read_json_object(directory / "progress.json") or {}
                decision = "continue" if config.checkpoint.strip() else "train"
            else:
                # Evaluation-only runs have a recorded comparison but no training progress.
                progress = read_json_object(directory / "reports" / "summary.json") or {}
                decision = "evaluate"
            # Keep saved telemetry intact and expose the common unit in the notebook.
            if "total_decisions" in progress:
                progress["total_timesteps"] = progress["total_decisions"]
            selected = progress.get("selected") or {}
            result = {
                "decision": decision,
                "source_run": None,
                "normalization": None,
                "checkpoint": selected.get("checkpoint"),
                "reused": False,
                "metrics": progress,
            }
        self._next_stage += 1
        if self._next_stage == len(self.plan):
            self.run_dir = directory
            self._phase = "complete"
        else:
            self._phase = "resumed" if self.action == "resume" else "ready"
        return result

    def train(self) -> None:
        """Python equivalent of the notebook's stage loop."""
        if self.action in ("train", "resume"):
            self._require("resumed" if self.action == "resume" else "ready")
            for stage in self.plan:
                self.run_stage(stage)
            print(f"Run directory: {self.run_dir}")

    def repair(self) -> None:
        if self.action == "repair":
            self._require("ready")
            assert self._curriculum is not None
            self._curriculum.repair()
            self.run_dir = self._curriculum.run_dir
            self._phase = "complete"

    def publish(self) -> None:
        if self.action == "publish":
            self._require("ready")
            assert self._curriculum is not None
            self._curriculum.publish()
            self.run_dir = self._curriculum.run_dir
            self._phase = "complete"

    def manual(
        self,
        node: str = "",
        load_path: str = "",
        vecnorm_path: str = "",
        load_mode: str = "",
        timesteps: int = 0,
    ) -> None:
        if self.action != "manual":
            return
        self._require("ready")
        assert self._curriculum is not None
        config = self._settings()
        selected = replace(
            config,
            manual_node=_stage_ref(node) if node.strip() else config.manual_node,
            manual_load_path=_policy_stem(load_path) or config.manual_load_path,
            manual_vecnorm_path=vecnorm_path.strip() or config.manual_vecnorm_path,
            manual_load_mode=load_mode or config.manual_load_mode,
            manual_timesteps=timesteps or config.manual_timesteps,
        )
        if selected.manual_timesteps is not None and selected.manual_timesteps <= 0:
            raise ValueError("Set a positive manual budget or leave TOTAL_TIMESTEPS blank.")
        if bool(selected.manual_load_path) != bool(selected.manual_vecnorm_path):
            raise ValueError("Provide both CHECKPOINT_PATH and MANUAL_VECNORM_PATH or leave them both empty.")
        self._curriculum.config = selected
        self._phase = "training"
        self._curriculum.manual()
        self.run_dir = self._curriculum.run_dir
        self._phase = "complete"

    def run(self) -> None:
        """Convenience entry point following the same order as sections 3–7."""
        self.open_run()
        self.resolve()
        self.preflight()
        self.baseline()
        self.prepare()
        self.resume()
        self.train()
        self.repair()
        self.publish()
        self.manual()

    def _reportable(self) -> bool:
        self._reported = False
        if self.config is None:
            raise RuntimeError("Run the selected task before opening the report.")
        if self.action in ("preflight", "repair", "publish", "manual"):
            return False
        if self.run_dir is None:
            raise RuntimeError("Run the selected task before opening the report.")
        return True

    def evaluate(self, n_episodes: int | None = None) -> dict | None:
        """Only a fresh diagnostic evaluation uses the requested episode count."""
        if not self._reportable():
            return None
        if self._curriculum is not None:
            if n_episodes is None:
                return self._curriculum.evaluate_target()
            return self._curriculum.evaluate_target(n_episodes)
        assert self.run_dir is not None
        return saved_reports.display_summary(self.run_dir, self.model_id, self._settings().behavior)

    def plots(self) -> tuple[saved_reports.Media, ...]:
        if not self._reportable():
            return ()
        if self._curriculum is not None:
            return self._curriculum.plots()
        assert self.run_dir is not None
        return saved_reports.plots(self.run_dir, self.model_id, self._settings().behavior)

    def replays(self) -> tuple[saved_reports.Media, ...]:
        if not self._reportable():
            return ()
        if self._curriculum is not None:
            return self._curriculum.replays()
        assert self.run_dir is not None
        return saved_reports.replays(self.run_dir, self.model_id, self._settings().behavior)

    def show_plots(self) -> None:
        if self.action in ("train", "resume", "view"):
            saved_reports.display_media(self.plots(), "plots")

    def show_replays(self) -> None:
        if self.action in ("train", "resume", "view"):
            saved_reports.display_media(self.replays(), "replays")

    def verify(self) -> None:
        if self._reportable():
            if self._curriculum is not None:
                self._curriculum.verify_bundle()
            else:
                assert self.run_dir is not None
                saved_reports.validate_report(self.run_dir, self.model_id, self._settings().behavior)
                print(f"Verified saved results: {self.run_dir}")
            self._reported = True

    def report(self) -> None:
        """The four independently rerunnable report steps in section 8."""
        self.evaluate()
        self.show_plots()
        self.show_replays()
        self.verify()

    def finish(self) -> None:
        """Disconnect only after success and only when no run would be lost."""
        config = self.config
        if self._finished or (config is not None and self.action not in ("train", "resume")):
            return
        if config is None or not self._reported:
            raise RuntimeError("Review results and verify them in section 8 before finishing the session.")
        from environments.shared.notebook_runtime import disconnect_runtime

        disconnect_runtime(
            f"Training finished — behavior {config.behavior!r}.",
            in_colab=self.in_colab,
            auto=config.auto_disconnect,
            flush_drive=self.in_colab and config.use_google_drive and not self.runtime.vm_disk,
        )
        self._finished = True


def _policy_stem(value: str | None) -> str | None:
    """The manual trainer appends .zip when checking the policy and normalization pair."""
    if not value or not value.strip():
        return None
    stem = value.strip().removesuffix(".zip")
    if not stem:
        raise ValueError("CHECKPOINT_PATH must name a policy archive.")
    return stem


def _stage_ref(value: str) -> str | int:
    value = value.strip()
    return int(value) if value.isdecimal() else value


def _selected_action(config: TrainingConfig) -> str:
    """An old ADVANCED recipe and the new mode menu may name the same action."""
    if config.mode not in ("train", "view", "preflight", "resume", "repair", "publish", "manual"):
        raise ValueError("Choose train, view, preflight, resume, repair, publish or manual.")
    requests = {
        "repair": config.repair_media,
        "publish": config.publish_run,
        "resume": config.resume_stage is not None,
        "manual": config.manual_node is not None,
    }
    choices = {name for name, enabled in requests.items() if enabled}
    if config.mode != "train":
        choices.add(config.mode)
    if len(choices) > 1:
        raise ValueError("Choose only one action. Check MODE and clear conflicting ADVANCED options.")
    return next(iter(choices), "train")


def _check_curriculum_settings(config: TrainingConfig) -> None:
    if config.total_timesteps == 0:
        raise ValueError("TOTAL_TIMESTEPS must be positive or blank for a staged run.")
    if config.checkpoint_interval == 0:
        raise ValueError("CHECKPOINT_EVERY must be positive or blank for staged training.")
    options = {
        "checkpoint": "CHECKPOINT_PATH",
        "eval_seeds": "EVAL_SEEDS",
        "workers": "EVAL_WORKERS",
        "record_forces": "RECORD_FORCES",
        "allow_plant_change": "ALLOW_PLANT_CHANGE",
    }
    overrides = [
        options[field.name]
        for field in fields(config)
        if field.name in options and getattr(config, field.name) != field.default
    ]
    if overrides:
        raise ValueError(f"Reset unsupported settings for {config.species} to their defaults: {', '.join(overrides)}.")
    if (config.repair_media or config.publish_run or config.resume_stage is not None) and not config.run_id:
        raise ValueError("Set run_id to the existing run to repair, publish or resume.")
