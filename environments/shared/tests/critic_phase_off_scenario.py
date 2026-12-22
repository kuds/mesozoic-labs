"""The critic phase's off path, run on a code tree: what main's trainer computes with no ``[ppo] critic_phase`` key.

usage: python -I -B critic_phase_off_scenario.py TREE OUT_JSON [--archived-r10 | --explicit-off]
       [--write GOLDEN --source-commit SHA]

Not a test module (pytest does not collect it): ``test_critic_phase_off_path.py`` runs it in a subprocess on the
repository root and compares its output with ``fixtures/critic_phase_off/golden_4c9d5e9b.json``, which this same
script wrote with ``--write`` on a ``git archive`` export of main at 4c9d5e9b, before the critic phase existed.  It
uses only APIs that commit has (``train_base.train``, ``config.load_all_stages``,
``species_registry.get_species_config``), so the golden is main's own behaviour, not this tree's.

Three tiny CPU runs of the notebook's trainer entry (``train_base.train`` with ``report_metrics=False``,
``save_on_interrupt=False``) on the committed T. rex stages, ``torch.set_num_threads(1)``, n_envs 2, seed 42,
n_steps 256, batch_size 128:

- S1: the hold stage from scratch, 1024 steps (2 updates), a periodic checkpoint at 512;
- S2: the locomote stage warm-started from S1's final checkpoint under ``initialize_next_stage`` (the node's
  edge), 1024 steps;
- S3: a same-stage resume of S1's 512-step checkpoint in a copy of S1's stage directory, 512 more steps.

Recorded per run, as ``sha256(dtype | shape | bytes)`` digests ("digests", comparable only in the environment the
golden was made in): before each update the rollout buffer (observations, actions, rewards, episode starts,
values, log-probs, returns, advantages), by wrapping ``PPO.train``; after training every policy parameter, every
optimizer tensor, the VecNormalize statistics, ``num_timesteps`` and ``_n_updates``; and the final checkpoint's
VecNormalize sidecar bytes.  Recorded as plain values ("structure", comparable anywhere): the model, policy,
rollout-buffer and VecNormalize classes, the stage_config.json key sets and recipe digest, the final archive's
``data`` keys and ``policy_kwargs``, and whether ``environments.shared.critic_phase_ppo`` was ever imported.
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

BUFFER_FIELDS = ("observations", "actions", "rewards", "episode_starts", "values", "log_probs", "returns", "advantages")
PHASE_MODULE = "environments.shared.critic_phase_ppo"


#: The [env] keys the r10 LTSB hold recipe (the stance-landing decision of 2026-11-06) added to the T. rex hold
#: config, and the [ppo] keys.
LTSB_ENV_KEYS = (
    "lateral_lean_weight",
    "lateral_lean_tolerance_m",
    "leg_home_pose_reference",
    "stance_stagger_weight",
    "stance_stagger_tolerance_m",
    "stance_cop_band_weight",
)
LTSB_PPO_KEYS = ("symmetry", "symmetry_kappa", "symmetry_sigma_floor", "symmetry_mirror_critic")


def pre_landing_stance(configs: dict[Any, Any]) -> None:
    """Set the T. rex hold stage (``configs[1]``, as ``load_all_stages`` keys it) back to its values before the r10
    LTSB hold recipe (the stance-landing decision of 2026-11-06), in place: no hold options, ``leg_home_pose``
    0.5 / 0.10, stock PPO and the collapse reference 3766.6.  The golden was written at 4c9d5e9b, before it, and on a
    tree before it this changes nothing (test_critic_phase.py pins the pre-landing recipe and each plant's task fingerprint)."""
    stance = configs[1]
    for key in LTSB_ENV_KEYS:
        stance["env_kwargs"].pop(key, None)
    # Restore the settled-width target from before MST-1 Arm M.
    stance["env_kwargs"].pop("stance_terms_gate", None)
    stance["env_kwargs"].update(
        leg_home_pose_weight=0.5,
        leg_home_pose_tolerance=0.10,
        stance_width_weight=0.1,
        stance_width_reference="settled",
    )
    for key in LTSB_PPO_KEYS:
        stance["ppo_kwargs"].pop(key, None)
    stance["curriculum_kwargs"]["collapse_peak_floor_reference"] = 3766.6


def plant_sizes_before_r13(configs: dict[Any, Any]) -> None:
    """Set the T. rex hold and locomote stages back to the lengths, heights and speeds sized on the larger plant that
    physics r13 replaced (plant_versions note 30), in place. The archived r10 plant is scored with them, and the env's
    constructor defaults that r13 re-measured are written out for the same reason."""
    constructor = {"natural_pitch": 0.012, "healthy_z_range": (0.70, 1.55)}
    configs[1]["env_kwargs"].update(
        constructor,
        speed_penalty_threshold=0.10,
        stance_width_tolerance_m=0.05,
        head_clearance_target=0.90,
        head_clearance_tolerance=0.15,
        nosedive_termination_threshold=0.508,
        height_target_tolerance=0.06,
    )
    configs[2]["env_kwargs"].update(constructor, forward_vel_max=2.5)


def digest(value: Any) -> str:
    import numpy as np

    array = np.ascontiguousarray(np.asarray(value))
    header = f"{array.dtype.str}|{array.shape}|".encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def environment() -> dict[str, Any]:
    """What the digests depend on beyond the code: compared field by field before any digest is."""
    import gymnasium
    import mujoco
    import numpy as np
    import stable_baselines3
    import torch

    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "system": platform.system(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_threads": torch.get_num_threads(),
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
        "gymnasium": gymnasium.__version__,
        "stable_baselines3": stable_baselines3.__version__,
    }


def _record(model: Any, updates: list[dict[str, Any]], stage_dir: Path, final: str) -> dict[str, Any]:
    import numpy as np

    digests: dict[str, str] = {}
    for index, update in enumerate(updates):
        for name, value in update.items():
            digests[f"update{index}/{name}"] = digest(value)
    for name, value in model.policy.state_dict().items():
        digests[f"param/{name}"] = digest(value.detach().cpu().numpy())
    for key, state in model.policy.optimizer.state_dict()["state"].items():
        for name, value in state.items():
            digests[f"optimizer/{key}/{name}"] = digest(np.asarray(value))
    venv = model.get_vec_normalize_env()
    for name in ("mean", "var", "count"):
        digests[f"obs_rms/{name}"] = digest(getattr(venv.obs_rms, name))
        digests[f"ret_rms/{name}"] = digest(getattr(venv.ret_rms, name))
    digests["num_timesteps"] = digest(np.int64(model.num_timesteps))
    digests["n_updates"] = digest(np.int64(model._n_updates))
    models = stage_dir / "models"
    digests["sidecar"] = hashlib.sha256((models / f"{final}_vecnorm.pkl").read_bytes()).hexdigest()

    recorded = json.loads((stage_dir / "stage_config.json").read_text())
    with zipfile.ZipFile(models / f"{final}.zip") as archive:
        data = json.loads(archive.read("data"))
    for name in ("policy_class", "rollout_buffer_class"):
        # The classes are pickled by reference: these bytes name the module and the class.
        digests[f"archive/{name}"] = hashlib.sha256(data[name][":serialized:"].encode()).hexdigest()
    structure = {
        "model": type(model).__name__,
        "policy": f"{type(model.policy).__module__}.{type(model.policy).__qualname__}",
        "rollout_buffer": f"{type(model.rollout_buffer).__module__}.{type(model.rollout_buffer).__qualname__}",
        "vec_normalize": f"{type(venv).__module__}.{type(venv).__qualname__}",
        "buffer_obs_shape": list(model.rollout_buffer.obs_shape),
        "updates": len(updates),
        "num_timesteps": int(model.num_timesteps),
        "stage_config_keys": sorted(recorded),
        "run_keys": sorted(recorded.get("run", {})),
        "hyperparameter_keys": sorted(recorded.get("hyperparameters", {})),
        "curriculum_keys": sorted(recorded.get("curriculum", {})),
        "hyperparameters_sha256": recorded.get("run", {}).get("hyperparameters_sha256"),
        "load_mode": recorded.get("run", {}).get("load_mode"),
        "archive_data_keys": sorted(data),
        "archive_policy_module": data["policy_class"].get("__module__"),
        "archive_buffer_module": data["rollout_buffer_class"].get("__module__"),
        "archive_buffer_kwargs": data["rollout_buffer_kwargs"],
        "archive_policy_kwargs": sorted(data["policy_kwargs"]) if isinstance(data.get("policy_kwargs"), dict) else None,
        "model_files": sorted(path.name for path in models.iterdir()),
    }
    return {"digests": digests, "structure": structure}


def archived_plant_identity() -> dict[str, Any]:
    """The r10/r15 identity recorded by the T. rex hold training screen."""
    record = Path(__file__).parent / "fixtures" / "ltsb_stance" / "stance7_r10LTSBpc_s42.json"
    stage = json.loads(record.read_text(encoding="utf-8"))["stage_config"]
    return dict(stage["plant_identity"])


def use_archived_plant(work: Path, species: Any) -> None:
    """Select the measured r10 plant for this isolated trainer process. Every env is still validated in make_env."""
    import gzip

    from environments.shared import train_base
    from environments.shared.plant_contract import PlantIdentity
    from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

    fixture = Path(__file__).parent / "fixtures" / "critic_phase_off"
    source = gzip.decompress((fixture / "tyrannosaurus_rex_anatomical_r10.xml.gz").read_bytes())
    if hashlib.sha256(source).hexdigest() != "99fea80a993a2c6760ab4b32c00fd6993c44ee55bc74f0020f48fe2df41b9459":
        raise ValueError("archived r10 MJCF differs from its recorded source")
    model_path = work / "tyrannosaurus_rex_anatomical_r10.xml"
    model_path.write_bytes(source)
    identity = PlantIdentity.from_mapping(archived_plant_identity())

    class ArchivedTyrannosaurusRex(TyrannosaurusRexAnatomicalEnv):
        MODEL_PATH = model_path
        # Measured r10 reward references and height limits at 4c9d5e9b.
        _SETTLED_PELVIS_HEIGHT_M = 0.9260
        _MIN_HEAD_TIP_HEIGHT_M = 0.12
        _MIN_SKULL_HEIGHT_M = 0.45
        _TAIL_SETTLED_QPOS = (0.00002, 0.0, 0.00006, 0.00018)
        _NECK_SETTLED_QPOS = (0.21401, 0.0, 0.22054)
        _LEG_SETTLED_QPOS = (
            -0.09084374343772902,
            -0.006823512801851125,
            -0.43726937988410725,
            1.3762339038992937,
            -0.09084374343772902,
            0.006823512801851125,
            -0.43726937988410725,
            1.3762339038992937,
        )

    def archived_identity(model_id, *, verify_generated: bool = True) -> PlantIdentity:
        if model_id != identity.model_id:
            raise ValueError(f"no archived plant for {model_id}")
        return identity

    species.env_class = ArchivedTyrannosaurusRex
    train_base.current_plant_identity = archived_identity


def run(tree: Path, work: Path, *, archived_r10: bool = False, explicit_off: bool = False) -> dict[str, Any]:
    sys.path.insert(0, str(tree))
    import numpy as np
    import torch
    from stable_baselines3 import PPO

    from environments.shared import train_base
    from environments.shared.config import load_all_stages
    from environments.shared.model_id import ModelId
    from environments.shared.species_registry import get_species_config

    if not Path(train_base.__file__).resolve().is_relative_to(tree):
        raise SystemExit(f"train_base was imported from {train_base.__file__}, not from {tree}")
    torch.set_num_threads(1)
    model_id = ModelId("tyrannosaurus_rex", "anatomical")
    species = get_species_config(model_id)
    if archived_r10:
        use_archived_plant(work, species)
    committed = load_all_stages(model_id)
    configs = copy.deepcopy(committed)
    pre_landing_stance(configs)
    if archived_r10:
        plant_sizes_before_r13(configs)
        configs[2]["curriculum_kwargs"]["collapse_peak_floor_reference"] = 1092.6
    for stage in (1, 2):
        if explicit_off:
            configs[stage]["ppo_kwargs"]["critic_phase"] = False
        configs[stage]["ppo_kwargs"].update(n_steps=256, batch_size=128)

    updates: list[dict[str, Any]] = []
    original = PPO.train

    def recording_train(self: Any) -> None:
        buffer = self.rollout_buffer
        updates.append({name: np.array(getattr(buffer, name), copy=True) for name in BUFFER_FIELDS})
        original(self)

    PPO.train = recording_train  # type: ignore[method-assign]
    common: dict[str, Any] = {
        "n_envs": 2,
        "seed": 42,
        "eval_freq": 10**9,
        "verbose": 0,
        "algorithm": "ppo",
        "use_tensorboard": False,
        "report_metrics": False,
        "save_on_interrupt": False,
    }
    scenarios: dict[str, Any] = {}

    s1 = work / "s1_hold"
    model = train_base.train(species, configs, 1, 1024, save_freq=512, output_dir=str(s1), **common)
    scenarios["S1"] = _record(model, updates, s1, "stage1_final")

    updates.clear()
    s2 = work / "s2_locomote"
    model = train_base.train(
        species,
        configs,
        2,
        1024,
        save_freq=10**9,
        output_dir=str(s2),
        load_path=str(s1 / "models" / "stage1_final.zip"),
        task_load_mode="initialize_next_stage",
        **common,
    )
    scenarios["S2"] = _record(model, updates, s2, "stage2_final")

    updates.clear()
    s3 = work / "s3_resume"
    shutil.copytree(s1, s3)
    for stale in (s3 / "models").glob("stage1_final*"):
        stale.unlink()
    model = train_base.train(
        species,
        configs,
        1,
        512,
        save_freq=10**9,
        output_dir=str(s3),
        load_path=str(s3 / "models" / "stage1_512_steps.zip"),
        task_load_mode="resume_same_stage",
        **common,
    )
    scenarios["S3"] = _record(model, updates, s3, "stage1_final")

    return {
        "environment": environment(),
        "phase_module_imported": PHASE_MODULE in sys.modules,
        "scenarios": scenarios,
    }


def main(argv: list[str]) -> int:
    tree, out = Path(argv[1]).resolve(), Path(argv[2]).resolve()
    work = out.parent / f"{out.stem}_runs"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    result = run(tree, work, archived_r10="--archived-r10" in argv, explicit_off="--explicit-off" in argv)
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    if "--write" in argv:
        golden = Path(argv[argv.index("--write") + 1])
        source = argv[argv.index("--source-commit") + 1]
        golden.write_text(json.dumps({"source_commit": source, **result}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out}: phase module imported {result['phase_module_imported']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
