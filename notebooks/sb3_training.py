"""One notebook session for model selection, training, reporting and safe Colab shutdown."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

from notebooks import marine_training, saved_reports

if TYPE_CHECKING:
    from notebooks.curriculum import Curriculum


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

    decisions: int = 512
    checkpoint: str = ""
    checkpoint_every: int = 16_384
    eval_seeds: str = "9001 8006"
    workers: int = 2
    record_forces: bool = True

    @property
    def maintenance(self) -> bool:
        return self.repair_media or self.publish_run or self.manual_node is not None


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
        self._clear_run()

    def _clear_run(self) -> None:
        self.run_dir: Path | None = None
        self._curriculum: Curriculum | None = None
        self._reported = False
        self._finished = False

    def configure(self, config: TrainingConfig) -> None:
        """Refuse invalid choices before mounting Drive or creating a run."""
        from environments.shared.model_id import ModelId
        from environments.shared.species_names import model_display_name, model_entry, require_model_id

        self._clear_run()
        self.config = None
        self.species_config = None
        if config.mode not in ("train", "view"):
            raise ValueError("Choose train or view.")
        if config.mode == "view":
            if not Path(config.report_dir).is_absolute():
                raise ValueError("For view, set REPORT_DIR to the absolute path of a saved run.")
        elif config.report_dir:
            raise ValueError("Clear REPORT_DIR to train, or select view to read a saved run.")
        if config.behavior == "auto":
            raise ValueError(
                'BEHAVIOR = "auto" was removed (2026-11-28). Choose one behavior. Train hold first, then reuse the '
                "certified hold through TRUNK_FROM for locomote."
            )
        if config.algorithm.lower() not in ("ppo", "sac"):
            raise ValueError("Choose ppo or sac.")
        if config.critic_phase and config.algorithm.lower() != "ppo":
            raise ValueError(
                f"CRITIC_PHASE is a PPO option; ALGORITHM is {config.algorithm!r}: set CRITIC_PHASE = False"
            )

        if config.species in marine_training.SPECIES:
            marine_training.validate(config)
            self.model_id = ModelId(config.species, config.embodiment)
            self.display_name = f"{config.species.replace('_', ' ').capitalize()} (Anatomical)"
        else:
            self.model_id = require_model_id(config.species, config.embodiment)
            choices = [m["deliverable"] for m in model_entry(self.model_id)["deliverable_metrics"]]
            if config.behavior in ("recover", "follow_direction") and config.behavior not in choices:
                raise ValueError(
                    f"{self.model_id} has no {config.behavior!r} stage. Choose from {', '.join(choices)}. "
                    "Use locomote for commanded headings on land."
                )
            from environments.shared.stage_manifest import load_stage_manifest

            load_stage_manifest(self.model_id).resolve_behavior(config.behavior)
            if config.mode == "train":
                from environments.shared.species_registry import get_species_config

                _check_curriculum_settings(config)
                self.species_config = get_species_config(self.model_id)
            self.display_name = model_display_name(self.model_id)

        self.config = config
        print(f"{self.display_name} • {config.behavior} • {config.mode} • {config.algorithm.upper()}")

    def run(self) -> None:
        """Open a saved run read-only, or launch exactly one trainer."""
        self._clear_run()
        config = self.config
        if config is None:
            raise RuntimeError("Configure a valid model and behavior before running.")
        if config.mode == "view":
            directory = Path(config.report_dir)
            if directory.is_relative_to("/content/drive"):
                log_directory(self.repo_root, in_colab=self.in_colab, use_drive=True)
            saved_reports.validate_report(directory, self.model_id, config.behavior)
        elif self.species_config is None:
            log_base = log_directory(self.repo_root, in_colab=self.in_colab, use_drive=config.use_google_drive)
            if self.in_colab and not config.use_google_drive:
                self.runtime.vm_disk = True
            directory = marine_training.train(self.repo_root, log_base, config, in_colab=self.in_colab)
        else:
            from notebooks.curriculum import Curriculum

            self._curriculum = Curriculum(self)
            directory = self._curriculum.train()
        self.run_dir = directory
        print(f"Run directory: {directory}")

    def report(self) -> None:
        """Display only results from the most recent successful run."""
        self._reported = False
        if self.config is None or self.run_dir is None:
            raise RuntimeError("Run the selected task before opening the report.")
        if self._curriculum is None:
            saved_reports.display_report(self.run_dir, self.model_id, self.config.behavior)
        elif not self.config.maintenance:
            self._curriculum.report()
        self._reported = True

    def finish(self) -> None:
        """Disconnect only after success and only when no run would be lost."""
        config = self.config
        if config is None or not self._reported:
            raise RuntimeError("Review results before finishing the session.")
        if self._finished or config.mode == "view" or config.maintenance:
            return
        from environments.shared.notebook_runtime import disconnect_runtime

        disconnect_runtime(
            f"Training finished — behavior {config.behavior!r}.",
            in_colab=self.in_colab,
            auto=config.auto_disconnect,
            flush_drive=self.in_colab and config.use_google_drive and not self.runtime.vm_disk,
        )
        self._finished = True


def _check_curriculum_settings(config: TrainingConfig) -> None:
    options = {"decisions", "checkpoint", "checkpoint_every", "eval_seeds", "workers", "record_forces"}
    overrides = [
        field.name for field in fields(config) if field.name in options and getattr(config, field.name) != field.default
    ]
    if overrides:
        raise ValueError(f"Reset unsupported settings for {config.species} to their defaults: {', '.join(overrides)}.")
    if (
        sum((config.repair_media, config.publish_run, config.manual_node is not None, config.resume_stage is not None))
        > 1
    ):
        raise ValueError("Choose only one of repair_media, publish_run, manual_node or resume_stage.")
    if (config.repair_media or config.publish_run or config.resume_stage is not None) and not config.run_id:
        raise ValueError("Set run_id to the existing run to repair, publish or resume.")
