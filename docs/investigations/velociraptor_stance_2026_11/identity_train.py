"""Train the Velociraptor stance on one checkout for the arm C plan's identity check (ARM_C_PLAN.md part 8, step 3).

Trains seed 43 the way the notebook launches the stance (critic phase on; post-training panels, TensorBoard and the
hyperparameter metrics off), on the checkout ``--code`` names, into ``--out``. Then it writes ``<out>.json`` beside the
run directory with sha256 digests of the final policy ``state_dict``, the optimizer ``state_dict`` and the VecNormalize
statistics, and the torch thread count. Two checkouts trained this way are then compared with ``identity_compare.py``.

    OMP_NUM_THREADS=1 python -I identity_train.py --code OLD_CHECKOUT --out runs/ref8k --timesteps 8192 --eval-freq 8192
    OMP_NUM_THREADS=1 python -I identity_train.py --code NEW_CHECKOUT --out runs/new8k --timesteps 8192 --eval-freq 8192

Run it from outside both checkouts, with ``-I``: the checkout is put first on ``sys.path`` and the script refuses to
run if ``environments`` is imported from anywhere else (an editable install can map it to another tree). The stage
config is the checkout's own ``configs/velociraptor_mongoliensis/anatomical/stance.toml``, so another recipe (arm A's)
is checked from a worktree that carries it. The run is bit-for-bit reproducible only at a fixed thread count, so
both sides of a pair need the same ``OMP_NUM_THREADS``.

A same-stage resume: train with ``--save-freq 8192`` so a periodic checkpoint exists, then run again with ``--resume``
and the same ``--out``. That second process loads the newest ``stage1_<steps>_steps.zip`` in place and trains
``--timesteps`` more. With ``--resume-from DIR`` in place of ``--resume`` it loads DIR's newest periodic checkpoint and
writes a fresh ``--out``, as the CLI's default resume does.
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--code", required=True, help="the checkout root to import and read configs from")
    ap.add_argument("--out", required=True, help="the stage directory to write (replaced unless --resume)")
    ap.add_argument("--timesteps", type=int, required=True)
    ap.add_argument("--eval-freq", type=int, required=True)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--save-freq", type=int, default=10**9, help="periodic checkpoint cadence (environment steps)")
    resume = ap.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume",
        action="store_true",
        help="a same-stage resume in place of --out from its newest periodic checkpoint, training --timesteps more",
    )
    resume.add_argument(
        "--resume-from",
        metavar="DIR",
        help="a same-stage resume from DIR's newest periodic checkpoint into a fresh --out, training --timesteps more",
    )
    args = ap.parse_args()
    sys.path.insert(0, args.code)

    import numpy as np
    import torch

    import environments
    from environments.shared import train_base
    from environments.shared.config import load_all_stages
    from environments.shared.model_id import ModelId
    from environments.shared.species_registry import get_species_config

    code = str(Path(environments.__file__).resolve().parent.parent)
    if code != str(Path(args.code).resolve()):
        sys.exit(f"environments was imported from {code}, not from --code {args.code}")
    mid = ModelId("velociraptor_mongoliensis", "anatomical")
    cfg = get_species_config(mid)
    stages = load_all_stages(mid)
    stance_key = next(k for k, v in stages.items() if v.get("name") == "stance")
    stages[stance_key]["ppo_kwargs"]["critic_phase"] = True

    out = Path(args.out)
    load = {}
    if args.resume or args.resume_from:
        src = Path(args.resume_from) if args.resume_from else out
        steps = {
            int(m.group(1)): p
            for p in (src / "models").glob("*_steps.zip")
            if (m := re.fullmatch(r"stage1_(\d+)_steps\.zip", p.name))
        }
        last = max(steps)
        load = dict(
            load_path=str(steps[last]),
            vecnorm_path=str(src / "models" / f"stage1_vecnormalize_{last}_steps.pkl"),
            task_load_mode="resume_same_stage",
        )
        print(f"resuming from {steps[last]}")
    if not args.resume and out.exists():
        shutil.rmtree(out)
    model = train_base.train(
        cfg,
        stages,
        stance_key,
        args.timesteps,
        n_envs=4,
        seed=args.seed,
        eval_freq=args.eval_freq,
        save_freq=args.save_freq,
        verbose=0,
        algorithm="ppo",
        output_dir=str(out),
        use_tensorboard=False,
        report_metrics=False,
        save_on_interrupt=False,
        post_eval_episodes=0,
        **load,
    )

    def sha_state(state):
        h = hashlib.sha256()
        for k, v in sorted(state.items()):
            h.update(str(k).encode())
            if torch.is_tensor(v):
                h.update(v.detach().cpu().numpy().tobytes())
            elif isinstance(v, dict):
                h.update(sha_state(v).encode())
            elif isinstance(v, (list, tuple)):
                h.update(json.dumps(v, default=str).encode())
            else:
                h.update(repr(v).encode())
        return h.hexdigest()

    env = model.get_env()
    res = {
        "code": code,
        "algo_class": type(model).__name__,
        "timesteps": int(model.num_timesteps),
        "policy_sha256": sha_state(model.policy.state_dict()),
        "optimizer_sha256": sha_state(model.policy.optimizer.state_dict()),
        "vecnorm_sha256": hashlib.sha256(
            np.asarray(env.obs_rms.mean).tobytes()
            + np.asarray(env.obs_rms.var).tobytes()
            + np.asarray(env.ret_rms.mean).tobytes()
            + np.asarray(env.ret_rms.var).tobytes()
            + np.asarray([env.obs_rms.count, env.ret_rms.count]).tobytes()
        ).hexdigest(),
        "torch_threads": torch.get_num_threads(),
    }
    (out.parent / (out.name + ".json")).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    env.close()


if __name__ == "__main__":
    main()
