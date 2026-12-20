"""One managed session for model selection, training, reporting and safe Colab shutdown."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from functools import partial
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from environments.shared import swimmer_config
from notebook_support.sb3 import marine_training, saved_reports

if TYPE_CHECKING:
    from notebook_support.sb3.curriculum import Curriculum


MODES = ("train", "preflight", "resume", "repair", "publish", "manual", "view")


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
    trunk_from: str = "auto"
    retrain_from: str = ""
    run_label: str = ""
    run_id: str = ""
    run_kind: str = "certify"
    critic_phase: bool = False
    stage_override: str | int | None = None
    manual_vecnorm_path: str | None = None
    manual_load_mode: str = "initialize_next_stage"

    checkpoint_path: str = ""
    checkpoint_every: int | None = None
    eval_freq: int | None = None
    eval_seeds: str = " ".join(map(str, swimmer_config.EVAL_SEEDS))
    eval_workers: int = swimmer_config.EVAL_WORKERS
    record_forces: bool = swimmer_config.RECORD_FORCES
    # Marine only: continue or screen a checkpoint trained on a different plant.
    allow_plant_change: bool = False

    @classmethod
    def from_form(cls, **values) -> TrainingConfig:
        """Blank numeric controls use the recipe, while zero is an explicit override."""
        for name in ("total_timesteps", "checkpoint_every", "eval_freq"):
            value = values.get(name)
            if isinstance(value, str):
                value = value.strip()
                if value and not value.isdecimal():
                    raise ValueError(f"Enter a whole number for {name.upper()} or leave it blank.")
                values[name] = int(value) if value else None

        return cls(**values)

    @property
    def checkpoint_interval(self) -> int:
        if self.checkpoint_every is not None:
            return self.checkpoint_every
        if self.species in marine_training.SPECIES:
            return swimmer_config.CHECKPOINT_EVERY
        return 10_000 if self.quick_test else 100_000

    def check_intervals(self) -> None:
        """Validate the save and evaluation settings before allocating storage or a worker."""
        interval = self.checkpoint_interval
        swimmer = self.species in marine_training.SPECIES
        if type(interval) is not int or interval < 0:
            raise ValueError("CHECKPOINT_EVERY must be a nonnegative integer or blank.")
        if not swimmer and interval == 0:
            raise ValueError("CHECKPOINT_EVERY must be positive or blank for staged training.")
        if self.eval_freq is not None:
            if type(self.eval_freq) is not int or self.eval_freq < 1:
                raise ValueError("EVAL_FREQ must be a positive integer or blank.")
            if swimmer and self.eval_freq != interval:
                raise ValueError("Swimmers evaluate each save. Match EVAL_FREQ to CHECKPOINT_EVERY or leave it blank.")

    @property
    def quick_test(self) -> bool:
        from environments.shared.run_tree import QUICK_TEST

        return self.run_kind == QUICK_TEST

    def check_manual_inputs(self) -> None:
        """A manual policy and its normalization must always be supplied together."""
        if bool(self.checkpoint_path) != bool(self.manual_vecnorm_path):
            raise ValueError("Provide both CHECKPOINT_PATH and MANUAL_VECNORM_PATH or leave them both empty.")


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
    from environments.shared.paths import REPOSITORY_ROOT, training_logs_root

    return training_logs_root() if repo_root == REPOSITORY_ROOT else repo_root / "logs"


class TrainingSession:
    """Bind a validated choice to its trainer and the artifacts of this invocation.

    Set ``display_inline=False`` to print text and file paths in a terminal.
    Both modes generate, publish and verify the same artifacts.
    """

    # A managed worker can reserve a fresh directory before the trainer starts.
    swimmer_output: Path | None = None

    def __init__(self, repo_root: Path, *, in_colab: bool = False, display_inline: bool = True):
        self.repo_root = repo_root
        self.in_colab = in_colab
        self.display_inline = display_inline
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
        """Parse the current Colab controls before opening storage."""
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
        unknown = sorted(values.keys() - {field.name for field in fields(TrainingConfig)})
        if unknown:
            raise ValueError(
                f"Unsupported settings {', '.join(unknown)}. Open the notebook matching this checkout and "
                "use MODE, RUN_KIND, STAGE_OVERRIDE, CHECKPOINT_PATH, TOTAL_TIMESTEPS and EVAL_WORKERS."
            )
        self.configure(TrainingConfig.from_form(**values))

    def configure(self, config: TrainingConfig) -> None:
        """Refuse invalid choices before mounting Drive or creating a run."""
        from environments.shared.model_id import ModelId
        from environments.shared.run_tree import CERTIFY, RUN_KINDS
        from environments.shared.species_names import model_display_name, require_model_id

        self._clear_run()
        self.config = None
        self.species_config = None
        if config.mode not in MODES:
            raise ValueError("Choose train, view, preflight, resume, repair, publish or manual.")
        self.action = config.mode
        if config.run_kind not in RUN_KINDS:
            raise ValueError(f"RUN_KIND={config.run_kind!r} is not a run kind. Choose one of {RUN_KINDS}.")
        marine = config.species in marine_training.SPECIES
        stage = config.stage_override
        if isinstance(stage, str):
            stage = _stage_ref(stage) if stage.strip() else None
        if stage is not None and (marine or config.mode not in ("manual", "resume")):
            raise ValueError("STAGE_OVERRIDE applies only to a manual stage or an in-place resume.")
        if not isinstance(config.checkpoint_path, str):
            raise ValueError("CHECKPOINT_PATH must be a policy file path or blank.")
        path = config.checkpoint_path.strip()
        if path and config.mode != "manual" and not (marine and config.mode in ("train", "resume", "preflight")):
            raise ValueError("Clear CHECKPOINT_PATH. Use RUN_ID for an in-place resume or manual mode to load a file.")
        if config.mode == "manual":
            path = _policy_stem(path) or ""
        config = replace(config, stage_override=stage, checkpoint_path=path)
        if not marine:
            config.check_intervals()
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
        if marine:
            if self.action not in ("train", "resume", "view", "preflight"):
                raise ValueError(f"{config.species} supports train, resume from CHECKPOINT_PATH, preflight and view.")
            if self.action == "resume" and (not config.checkpoint_path or config.total_timesteps == 0):
                raise ValueError("For resume, provide a trusted CHECKPOINT_PATH and positive TOTAL_TIMESTEPS.")
            marine_training.validate(replace(config, mode="view" if self.action == "view" else "train"))
            self.model_id = ModelId(config.species, config.embodiment)
            self.display_name = f"{config.species.replace('_', ' ').capitalize()} (Anatomical)"
        else:
            from environments.shared.stage_manifest import StageManifestError, load_stage_manifest

            self.model_id = require_model_id(config.species, config.embodiment)
            # Form choices use stage IDs, even when the recipe label differs (e.g. "follow").
            manifest = load_stage_manifest(self.model_id)
            target = manifest.resolve_behavior(config.behavior)
            if self.action != "view":
                from environments.shared.config import load_all_stages
                from environments.shared.species_registry import get_species_config

                chain = manifest.chain_for(target.id)
                if self.action in ("resume", "manual"):
                    stage = target.id if config.stage_override is None else config.stage_override
                    try:
                        entry = manifest.resolve(stage)
                    except StageManifestError as exc:
                        raise ValueError(f"Invalid STAGE_OVERRIDE={stage!r}. {exc}") from exc
                    if self.action == "manual":
                        chain = (entry,)
                    elif entry not in chain:
                        raise ValueError(f"STAGE_OVERRIDE={stage!r} is outside the chain for {config.behavior!r}.")
                    config = replace(config, stage_override=stage)
                _check_curriculum_settings(config)
                stages = load_all_stages(self.model_id)
                if self.action in ("train", "preflight", "resume", "manual"):
                    for node in chain:
                        if not stages[node.reference][f"{config.algorithm.lower()}_kwargs"]:
                            raise ValueError(
                                f"{self.model_id} has no {config.algorithm.upper()} recipe for {node.id}. "
                                "Choose an algorithm configured for the selected behavior."
                            )
                if config.run_kind == CERTIFY:
                    from environments.shared.seed_plan import validate_curriculum_seeds

                    validate_curriculum_seeds(config.seed, config.n_envs, (stages[node.reference] for node in chain))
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
        if self._curriculum is not None:
            return self._curriculum.run_dir
        return self.run_dir or self.swimmer_output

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
            unit = "additional timesteps" if config.checkpoint_path else "timesteps"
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
                from environments.shared.curriculum.recovery_gate import RECOVERY_GATE_KIND

                checks = self._curriculum.preflight()
                if self.plan and self.plan[-1].gate == RECOVERY_GATE_KIND:
                    with self._selected_env() as env:
                        push = env.perturbation_manifest()
                        checks["recovery_force_n"] = float(push["force_n"]) if push else 0.0
            else:
                checks = marine_training.preflight(
                    self.repo_root, replace(self._settings(), mode="train"), in_colab=self.in_colab
                )
            if checks and "recovery_force_n" in checks:
                force = checks["recovery_force_n"]
                if not isfinite(force) or force <= 0:
                    raise ValueError("Recover requires a finite positive push magnitude.")
                print(f"Recovery push magnitude {force:.4g} N")
        self._phase = "checked"
        return checks

    def make_env(self):
        """Create an independent instance of the selected task for interactive experiments."""
        if self.action in ("view", "repair", "publish") or self._phase in ("configured", "opened", "resolved"):
            raise RuntimeError("Run preflight for the selected behavior before inspecting its environment.")
        return self._selected_env()

    def _selected_env(self):
        config = self._settings()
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
            print("Preflight complete. Select a training mode when ready.")
        elif self._curriculum is not None:
            self._curriculum.prepare_trainer()
            if self.display_inline and self.action in ("train", "resume"):
                self._curriculum.prepare_plots()
        self._phase = "ready"

    def resume(self) -> dict | None:
        if self.action != "resume":
            return None
        self._require("ready")
        if self._curriculum is not None:
            self._curriculum.resume()
        else:
            print("Checkpoint selected. Training will continue in a fresh directory.")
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
                output=self.swimmer_output,
            )
            if stage.budget:
                progress = read_json_object(directory / "progress.json") or {}
                decision = "continue" if config.checkpoint_path else "train"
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
        *,
        vecnorm_path: str = "",
        load_mode: str = "",
    ) -> None:
        if self.action != "manual":
            return
        self._require("ready")
        assert self._curriculum is not None
        config = self._settings()
        selected = replace(
            config,
            manual_vecnorm_path=vecnorm_path.strip() or config.manual_vecnorm_path,
            manual_load_mode=load_mode or config.manual_load_mode,
        )
        selected.check_manual_inputs()
        self._curriculum.config = selected
        self._phase = "training"
        self._curriculum.manual()
        self.run_dir = self._curriculum.run_dir
        self._phase = "complete"

    def run(self) -> None:
        """Convenience entry point following the same order as sections 3–7."""
        if self.action == "manual":
            self._settings().check_manual_inputs()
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
        return saved_reports.display_summary(
            self.run_dir, self.model_id, self._settings().behavior, display_inline=self.display_inline
        )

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
            saved_reports.display_media(self.plots(), "plots", display_inline=self.display_inline)

    def show_replays(self) -> None:
        if self.action in ("train", "resume", "view"):
            saved_reports.display_media(self.replays(), "replays", display_inline=self.display_inline)

    def verify(self) -> None:
        if self._reportable():
            if self._curriculum is not None:
                self._curriculum.verify_bundle()
            else:
                assert self.run_dir is not None
                saved_reports.validate_report(self.run_dir, self.model_id, self._settings().behavior)
                print(f"Verified saved results: {self.run_dir}")
            self._reported = True

    def report(self, *, n_episodes: int | None = None) -> None:
        """Run the four report steps. Only the live diagnostic uses the episode count."""
        self.evaluate(n_episodes)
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


def _check_curriculum_settings(config: TrainingConfig) -> None:
    if type(config.n_envs) is not int or config.n_envs < 1:
        raise ValueError("N_ENVS must be a positive integer.")
    if type(config.seed) is not int or config.seed < 0:
        raise ValueError("SEED must be a nonnegative integer.")
    if config.manual_load_mode not in ("resume_same_stage", "initialize_next_stage"):
        raise ValueError("Choose resume_same_stage or initialize_next_stage for MANUAL_LOAD_MODE.")
    if config.mode != "manual" and (
        config.manual_vecnorm_path or config.manual_load_mode != TrainingConfig.manual_load_mode
    ):
        raise ValueError("MANUAL_VECNORM_PATH and MANUAL_LOAD_MODE apply only to manual mode.")
    if config.total_timesteps == 0:
        raise ValueError("TOTAL_TIMESTEPS must be positive or blank for a staged run.")
    options = {
        "eval_seeds": "EVAL_SEEDS",
        "eval_workers": "EVAL_WORKERS",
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
    if config.mode in ("repair", "publish", "resume") and not config.run_id:
        raise ValueError("Set RUN_ID to the existing run to repair, publish or resume.")
