"""Short build-branch locomote pilot. Use trusted local hold checkpoint pairs only."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from hardware.triceratops_build.rl import evaluate
from hardware.triceratops_build.rl.trike_checkpoints import params_finite

from .locomote import COMMANDS, STAGE, config, make_env
from .locomote_eval import CASES, trial
from .locomote_transfer import identity_commands, warm_start

STEPS = 40960
RAMP = STEPS // 5
SETTINGS = dict(n_steps=1024, batch_size=512, n_epochs=5, learning_rate=0.0001, max_grad_norm=1.0)


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


class Progress(BaseCallback):
    """Scale future commands only, and monitor the actual requests and terminations."""

    def __init__(self, out):
        super().__init__()
        self.out = out
        self.requests = []
        self.ended = []

    def _on_rollout_start(self):
        start = COMMANDS.cruise_ramp_start_fraction
        fraction = start + (1 - start) * min(1.0, self.num_timesteps / RAMP)
        self.training_env.env_method("set_cruise_fraction", fraction)
        self.model.ent_coef = STAGE["curriculum"]["warmup_ent_coef"] if self.num_timesteps == 0 else 0.0

    def _on_step(self):
        identity_commands(self.training_env)
        for start, info, done in zip(
            self.locals["episode_starts"] if "episode_starts" in self.locals else self.model._last_episode_starts,
            self.locals["infos"],
            self.locals["dones"],
        ):
            if start:
                self.requests.append([info["desired_speed"], info["desired_heading"]])
            if done:
                self.ended.append(info["termination"] or "complete")
        return True

    def _on_rollout_end(self):
        print(f"{self.out.name} {self.num_timesteps}/{STEPS} steps, {len(self.ended)} episodes", flush=True)


def train(folder, hold, guided, seed, refined=False):
    folder.mkdir(parents=True)
    torch.set_num_threads(1)
    vec = VecNormalize(DummyVecEnv([lambda: make_env(guided, training=True, refined=refined) for _ in range(2)]))
    try:
        vec.env_method("set_cruise_fraction", COMMANDS.cruise_ramp_start_fraction)
        model = sb3.PPO(
            "MlpPolicy",
            vec,
            policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), activation_fn=torch.nn.ELU),
            seed=seed,
            device="cpu",
            **SETTINGS,
            clip_range=lambda progress: STAGE["curriculum"]["warmup_clip_range"] if progress >= 0.95 else 0.2,
        )
        source = warm_start(hold, model, vec)
        progress = Progress(folder)
        rec = dict(
            stage="locomote",
            guided=guided,
            refined=refined,
            seed=seed,
            hold=source,
            steps=STEPS,
            envs=2,
            optimizer=SETTINGS,
            ramp_steps=RAMP,
            command=COMMANDS.field_record(),
            config=vec.get_attr("cfg")[0].to_dict(),
            versions=dict(
                python=platform.python_version(),
                mujoco=mujoco.__version__,
                numpy=np.__version__,
                gymnasium=gymnasium.__version__,
                torch=torch.__version__,
                sb3=sb3.__version__,
            ),
        )
        rec["config"]["model_path"] = Path(rec["config"]["model_path"]).name
        write_json(folder / "settings.json", rec)
        model.learn(total_timesteps=STEPS, callback=progress)
        identity_commands(vec)
        if not params_finite(model, vec) or model.num_timesteps != STEPS:
            raise ValueError("Training failed to produce a finite, full-length checkpoint")
        model.save(folder / "policy.zip")
        vec.save(str(folder / "vecnormalize.pkl"))
        rec.update(
            endings=progress.ended,
            requests=progress.requests,
            sha256={
                p: hashlib.sha256((folder / p).read_bytes()).hexdigest() for p in ("policy.zip", "vecnormalize.pkl")
            },
        )
        write_json(folder / "run_record.json", rec)
    finally:
        vec.close()


def load_policy(run_dir, env):
    folder = Path(run_dir)
    rec = json.loads((folder / "run_record.json").read_text())
    expected = config(training=True).to_dict()
    expected["model_path"] = Path(expected["model_path"]).name
    if (
        rec.get("config") != json.loads(json.dumps(expected))
        or rec["stage"] != "locomote"
        or rec["guided"] != env.guided
        or rec.get("refined", False) != env.refined
        or rec["command"] != COMMANDS.field_record()
    ):
        raise ValueError("Wrong locomote stage, command or action interface")
    for name in ("policy.zip", "vecnormalize.pkl"):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != rec["sha256"][name]:
            raise ValueError(f"Bad checkpoint pair in {folder}")
    policy = evaluate.make_policy(folder / "policy.zip", folder / "vecnormalize.pkl", env, True)
    if (
        policy.model.num_timesteps != rec["steps"]
        or policy.model.observation_space != env.observation_space
        or policy.model.action_space != env.action_space
    ):
        raise ValueError("Locomote checkpoint shape or length mismatch")
    return policy


def panel(folder, guided, baseline=False, refined=False):
    with make_env(guided, refined=refined) as env:
        if baseline:
            policy = evaluate.make_policy(None, None, env, True)
        else:
            policy = load_policy(folder, env)
        with (folder / "eval.csv").open("w", newline="") as stream:
            for i, case in enumerate(CASES):
                row = trial(env, policy, *case)
                if i == 0:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(folder.name, *case, row["seconds"], row["avg_mps"], row["tracking_fraction"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guided", action="store_true", help="Add PPO corrections to a four-beat gait")
    parser.add_argument("--refined", action="store_true", help="Use the revised guided roll timing and walking gains")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--hold", type=Path, help="Trusted neutral hold run to initialize PPO")
    group.add_argument("--baseline", action="store_true", help="Evaluate zero leg actions or the gait alone")
    group.add_argument("--eval-only", action="store_true", help="Re-evaluate a trusted run in --out")
    parser.add_argument("--seed", type=int, default=171)
    args = parser.parse_args()
    if args.refined:
        args.guided = True
    if args.hold:
        train(args.out, args.hold, args.guided, args.seed, args.refined)
    elif args.baseline:
        args.out.mkdir(parents=True)
    panel(args.out, args.guided, args.baseline, args.refined)


if __name__ == "__main__":
    main()
