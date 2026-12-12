"""One-seed action-interface check with the alternative gait and PR #728's unmodified robot.

From b69c4c04, run PYTHONPATH=. python /path/to/validation60/pr_motion.py.
This drives a hold env with residuals. The commands do not come from PPO.
No locomotion gate or torque verification is implied.
"""

import json
from dataclasses import replace

import numpy as np
from trials import GAITS, smooth, targets

from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.reporting import stance_report as sr


def main():
    model = ModelId("triceratops_horridus", "robot")
    config = load_stage_config(model, 1)
    env = sr.model_env_class(model)(**config["env_kwargs"])
    assert np.all(env._home_ctrl == 0)
    expected = [f"{c}_{axis}" for c in ("fl", "fr", "rl", "rr") for axis in ("roll", "pitch", "flexion")]
    assert [env.model.actuator(i).name for i in range(12)] == expected
    results = {}
    # Reduce lateral sway and recenter the trot to respect the PR's narrower reach.
    compatible = {
        "small_" + name: replace(GAITS[name], sway=0.015, yaw=np.sign(GAITS[name].yaw) * 0.14)
        for name in ("left", "right", "arc_left", "arc_right")
    }
    compatible["centered_trot"] = replace(GAITS["trot"], offset=0)
    for name, g in {**GAITS, **compatible}.items():
        env.reset(seed=3042)
        trace = []
        for i in range(1000):
            t = i * env.dt
            blend = smooth((t - 0.5) / 1.5) * smooth((18.5 - t) / 1.5)
            action = targets(g, t - 0.5, blend) / env.model.actuator_ctrlrange[:, 1]
            _, _, term, trunc, _ = env.step(np.clip(action, -1, 1))
            rot = env.data.xmat[env.model.body("torso").id]
            trace.append([*env.data.qpos[:2], np.arctan2(rot[3], rot[0]), np.max(np.abs(action)) > 1])
            if term or trunc:
                break
        # First three and final three seconds omitted.
        a = np.array(trace[150:850])
        if term or len(a) < 700:
            results[name] = {"failed_s": t}
            continue
        yaw = np.unwrap(a[:, 2])
        fwd = (np.diff(a[:, 0]) * np.cos(yaw[1:]) + np.diff(a[:, 1]) * np.sin(yaw[1:])).mean() / env.dt
        results[name] = {
            "speed_mps": fwd,
            "yaw_rad_s": (yaw[-1] - yaw[0]) / (env.dt * (len(a) - 1)),
            "any_action_clipped_fraction": a[:, 3].mean(),
            "displacement_m": np.linalg.norm(a[-1, :2] - a[0, :2]),
        }
    env.close()
    print(json.dumps({"seed": 3042, "results": results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
