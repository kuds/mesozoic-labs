"""Shared six-heading paired rollouts for the heading-free observation tests (plant_versions note 18).

``test_heading_free_observation.py`` runs them over a short window in the
shared legs of the test matrix, ``test_heading_free_rollouts.py`` over the
full horizon with an SB3 policy in the SB3 job's full depth.  One seed is
reset in a fresh environment per heading, its whole scene turned
(``SpawnYaw(heading, whole_scene=True)``, the heading probe's own turn), and
stepped under a deterministic policy; with a heading-free observation and
the elliptic friction cone every heading is the same episode, so each trace
must equal 0 degrees' to the contact solver's tolerance.

The tolerances against what was measured on these plants (MuJoCo 3.10.0,
seed 3042, the zero action and the fixed linear policy below, 250 steps):
actions 0 (the float32 actions agree exactly), joint state 2.9e-13, reward
3.0e-12, observation 1.2e-10.  ``ACTION_ATOL`` is
``policy_loading.ACTION_DELTA_ATOL``'s precedent and ``FLOAT32_BUDGET`` the
design's float32 budget for corresponding states.

Behind a network policy the loop can turn the rounding of a rotated state
into a difference in the last bits of the float32 action, which a stable
loop then carries to the end without growing.  The turn leaves float64 noise
of about 1e-13; now and then that puts an observation element on the other
side of a float32 rounding boundary than at 0 degrees, the network reads an
input one ulp apart and, more rarely, returns actions that differ in their
last bits (usually several elements at once, one to twelve, by up to 1.9e-9
at the first such step).  The full-horizon comparison's ``CLOSED_LOOP_*``
bounds admit what the loop then carries and nothing near a leak, which moves
the observation by O(1) from the first step: actions to ``ACTION_ATOL``,
joint state and reward to 1e-6 (the reward's is
``test_heading_free_rollouts.METRIC_ATOL``'s precedent; ``REWARD_ATOL``
bounds the 250-step comparison only), and each observation element to
``float32_ulp_bound`` of 0 degrees' value at its step: four float32 ulps of
that value, or 1e-5 where that is larger (a NaN or infinite observation
fails it).  Rounding to float32 moves a value by at most half an ulp of its
binade, so a float32 difference of more than four ulps needs a float64
difference of at least 3.5 ulps (4 within a binade).  The loop carried at
most 0.95 ulp with one torch thread and 1.03 with four (below), so four ulps
leave about 3.4 times that, where two would leave 1.45.  The ulp term
exceeds 1e-5 only on elements of magnitude 32 or more, here the T-Rex's foot
forces (up to about 650 N: four ulps are 1.2e-4 on forces of 256-512 N and
2.4e-4 on 512-1024 N), and a leak that moves one by more than about 4.8e-7
of its value still fails.  In a scratch copy, eps * sin(world yaw) added to
the T-Rex's projected gravity along z failed the full-horizon test at each
eps tried from 1e-1 to 1e-7 (1e-1, then 1e-3 to 1e-7 by decades; at 1e-8 the
float32 observation does not change), and added to a foot force at 1e-1,
1e-3 and 1e-4 (1e-5 only barely), where from 1e-3 down only the observation
bound sees it behind this policy.  The 250-step comparison keeps the tight
default bounds.

Measured over the full horizon of seeds 3042-3061 behind the frozen PPO
policy of ``test_heading_free_rollouts`` with one torch thread (as earlier
tests leave torch in a full local run; CI's "Heading-free full-horizon
paired rollouts" step runs that file in a process of its own, at torch's
default thread count; MuJoCo 3.10.0, T-Rex physics r9), worst over each
species' 100 turned headings: the T-Rex's actions 1.63e-8, joint state
6.93e-8, reward 2.09e-8 and observation 3.05e-5 (one float32 ulp of a 402 N
foot force; the float64 foot forces behind the observation differed by at
most 0.95 ulp, 2.9e-5 N, and every other element by 9.5e-7), the
compsognathus's 2.70e-8, 3.20e-7, 5.4e-11 and 9.5e-7 (one float32 ulp of its
9.81 m/s^2 accelerometer reading).  A heading whose actions agree stays
within the 250-step comparison's bounds (joint state 4.8e-13, reward
3.1e-12, observation 1.9e-9 over both species).  Which seeds and headings
get an action difference changes with torch's thread count: with one thread
7 of the T-Rex's 20 seeds (3047, 3048, 3051, 3056, 3057, 3060 and 3061; 20
headings) and 8 of the compsognathus's (22 headings, seeds 3042 and 3043
among them), with four the T-Rex's 3044, 3053, 3054, 3057 and 3060 (11
headings; reward 2.45e-8, joint state 9.4e-8, observation one ulp, from
float64 foot forces 1.03 ulp apart at seed 3044, -90 degrees).  Each of those
T-Rex seeds failed the earlier bounds (reward 1e-9, each observation element
1e-5), which the test passed only because its seeds 3042-3043 are not among
them; the compsognathus's rewards and observations stayed within them.  With
torch's default threads both species' actions agreed exactly on seeds
3042-3043 (joint state to 4.5e-13).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from environments.allosaurus_fragilis.anatomical.env import AllosaurusFragilisAnatomicalEnv
from environments.brachiosaurus_altithorax.anatomical.env import BrachiosaurusAltithoraxAnatomicalEnv
from environments.compsognathus_longipes.anatomical.env import CompsognathusLongipesAnatomicalEnv
from environments.compsognathus_longipes.robot.env import CompsognathusLongipesRobotEnv
from environments.dibothrosuchus_elaphros.anatomical.env import DibothrosuchusElaphrosAnatomicalEnv
from environments.shared.config import load_stage_config
from environments.shared.curriculum.stance_heading_gate import HEADING_GRID_DEG
from environments.shared.model_id import ModelId
from environments.shared.reporting.stance_report import SpawnYaw, _apply_spawn_yaw
from environments.triceratops_horridus.anatomical.env import TriceratopsHorridusAnatomicalEnv
from environments.triceratops_horridus.robot.env import TriceratopsHorridusRobotEnv
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv
from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

#: The heading-free models and their environments: the T-Rex, the anatomical Compsognathus and the velociraptor
#: first (plant_versions notes 18 and 21; the velociraptor since policy interface r13, 2026-11-06), every other
#: model since the target-free revision (note 24, decision D-D59), and the Triceratops robot from its first revision
#: (note 25).
HEADING_FREE_ENVS = {
    ModelId("tyrannosaurus_rex", "anatomical"): TyrannosaurusRexAnatomicalEnv,
    ModelId("compsognathus_longipes", "anatomical"): CompsognathusLongipesAnatomicalEnv,
    ModelId("velociraptor_mongoliensis", "anatomical"): VelociraptorMongoliensisAnatomicalEnv,
    ModelId("allosaurus_fragilis", "anatomical"): AllosaurusFragilisAnatomicalEnv,
    ModelId("compsognathus_longipes", "robot"): CompsognathusLongipesRobotEnv,
    ModelId("brachiosaurus_altithorax", "anatomical"): BrachiosaurusAltithoraxAnatomicalEnv,
    ModelId("dibothrosuchus_elaphros", "anatomical"): DibothrosuchusElaphrosAnatomicalEnv,
    ModelId("triceratops_horridus", "anatomical"): TriceratopsHorridusAnatomicalEnv,
    ModelId("triceratops_horridus", "robot"): TriceratopsHorridusRobotEnv,
}
#: The certificate's heading grid, in degrees (``whole_scene_yaw/v1``, D-D32).
HEADINGS_DEG = HEADING_GRID_DEG
FLOAT32_BUDGET = 2e-6
ACTION_ATOL = 1e-6
STATE_ATOL = 1e-9
REWARD_ATOL = 1e-9
CLOSED_LOOP_STATE_ATOL = 1e-6
#: ``test_heading_free_rollouts.METRIC_ATOL``'s precedent: a carried one-ulp action difference moves a reward by
#: about 2e-8 (module docstring).
CLOSED_LOOP_REWARD_ATOL = 1e-6
CLOSED_LOOP_OBSERVATION_ATOL = 1e-5
#: In a closed loop an observation element may also differ by this many float32 ulps of 0 degrees' value
#: (``float32_ulp_bound``): a float32 difference beyond four ulps needs a float64 one of at least 3.5 ulps, about
#: 3.4 times the most the loop carried (module docstring).
CLOSED_LOOP_OBSERVATION_ULPS = 4

#: ``make_policy(env, observation_dim)`` returns a deterministic ``act(observation) -> action``.
PolicyFactory = Callable[[Any, int], Callable[[np.ndarray], np.ndarray]]


def stance_env(model_id: ModelId) -> Any:
    return HEADING_FREE_ENVS[model_id](**load_stage_config(model_id, "hold")["env_kwargs"])


def zero_policy(env: Any, observation_dim: int) -> Callable[[np.ndarray], np.ndarray]:
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    return lambda observation: action


#: The linear policy's weight scale per environment class, small enough to stand the whole horizon.  0.003
#: unless listed: the velociraptor's statue falls past an action noise of about 0.10 (since physics r5, the life-size
#: plant; about 0.07 on r4, the 2026-11-06 cliff panel).  On physics r7 (observation 67) at 0.003 its seed-3042 / 3043
#: actions reach 0.171 / 0.185 and it nosedives at step 102 / 115 (0.002: 0.114 / 0.122, steps 179 / 298); at 0.001
#: they stay under 0.061 and seeds 3042-3043 stand all 1000 steps (r6: 0.177 / 0.175, steps 94 / 103 at 0.003 and
#: under 0.061 at 0.001; r5, observation 71: 0.003 reached 0.20 and nosedived at step 132, 0.001 stayed under 0.073;
#: r4: under 0.045).  The T-Rex's
#: since physics r12 (observation 59): on r13 its seed-3042 / 3043 actions at 0.003 reach 0.095 / 0.103 and it falls
#: at step 195 / 188; at 0.001 they stay under 0.034 and both seeds stand all 1000 steps (0.002 stands them too, under
#: 0.068; on r12 it nosedived seed 3043).
LINEAR_POLICY_GAINS: dict[type, float] = {
    VelociraptorMongoliensisAnatomicalEnv: 0.001,
    TyrannosaurusRexAnatomicalEnv: 0.001,
}


def linear_policy(env: Any, observation_dim: int) -> Callable[[np.ndarray], np.ndarray]:
    """A fixed deterministic linear policy, small enough (``LINEAR_POLICY_GAINS``) to stand the whole horizon."""
    gain = LINEAR_POLICY_GAINS.get(type(env), 0.003)
    weights = np.random.default_rng(7).normal(scale=gain, size=(env.action_space.shape[0], observation_dim))
    return lambda observation: np.tanh(weights @ np.clip(observation, -10.0, 10.0)).astype(np.float32)


def paired_traces(model_id: ModelId, seed: int, make_policy: PolicyFactory, steps: int) -> dict[float, dict[str, Any]]:
    """*seed*'s episode at every heading of the grid, each in a fresh env with its whole scene turned."""
    traces: dict[float, dict[str, Any]] = {}
    for heading in HEADINGS_DEG:
        env = stance_env(model_id)
        try:
            env.reset(seed=seed)
            observation = _apply_spawn_yaw(env, SpawnYaw(heading, whole_scene=True))
            act = make_policy(env, observation.shape[0])
            record: dict[str, list[Any]] = {"actions": [], "joints": [], "rewards": [], "observations": []}
            end = None
            for _ in range(steps):
                action = np.asarray(act(observation), dtype=np.float32)
                observation, reward, terminated, truncated, info = env.step(action)
                record["actions"].append(action)
                record["joints"].append(np.concatenate([env.data.qpos[7:], env.data.qvel[6:]]))
                record["rewards"].append(reward)
                record["observations"].append(observation)
                if terminated or truncated:
                    end = (bool(terminated), bool(truncated), info.get("termination_reason"))
                    break
            traces[heading] = {key: np.asarray(values) for key, values in record.items()}
            traces[heading]["end"] = end
        finally:
            env.close()
    return traces


def float32_ulp_bound(reference: np.ndarray, atol: float, ulps: int) -> np.ndarray:
    """Per element of a float32 *reference*: *ulps* float32 ulps of its value, or *atol* where that is larger."""
    spacing = np.spacing(np.abs(np.asarray(reference, dtype=np.float32))).astype(np.float64)
    return np.maximum(atol, ulps * spacing)


def assert_paired(
    traces: dict[float, dict[str, Any]],
    *,
    state_atol: float = STATE_ATOL,
    reward_atol: float = REWARD_ATOL,
    observation_atol: float = FLOAT32_BUDGET,
    observation_ulps: int = 0,
) -> dict[str, float]:
    """Every heading's trace equals 0 degrees' to solver tolerance; returns the worst differences.

    *state_atol*, *reward_atol* and *observation_atol* bound the joint state,
    the reward and the observation.  With *observation_ulps* each observation
    element is bounded by ``float32_ulp_bound`` of 0 degrees' value at its
    step instead: *observation_ulps* float32 ulps of that value, or
    *observation_atol* where that is larger.  A closed loop behind a network
    policy passes the ``CLOSED_LOOP_*`` bounds.
    """
    reference = traces[0.0]
    worst = {"actions": 0.0, "joints": 0.0, "rewards": 0.0, "observations": 0.0}
    beyond: list[dict[str, float]] = []
    for heading, trace in traces.items():
        assert len(trace["actions"]) == len(reference["actions"]), heading
        assert trace["end"] == reference["end"], heading
        for key in worst:
            worst[key] = max(worst[key], float(np.max(np.abs(trace[key] - reference[key]))))
        if observation_ulps:
            difference = np.abs(trace["observations"] - reference["observations"])
            bound = float32_ulp_bound(reference["observations"], observation_atol, observation_ulps)
            # A NaN difference or bound (a NaN or infinite observation) counts as beyond the bound.
            excess = difference - bound
            excess = np.where(np.isnan(excess), np.inf, excess)
            step, element = np.unravel_index(np.argmax(excess), excess.shape)
            if excess[step, element] > 0.0:
                beyond.append(
                    {
                        "heading": heading,
                        "step": int(step),
                        "element": int(element),
                        "difference": float(difference[step, element]),
                        "reference": float(reference["observations"][step, element]),
                        "bound": float(bound[step, element]),
                    }
                )
    assert worst["actions"] <= ACTION_ATOL, worst
    assert worst["joints"] <= state_atol, worst
    assert worst["rewards"] <= reward_atol, worst
    if observation_ulps:
        assert not beyond, (worst, beyond)
    else:
        assert worst["observations"] <= observation_atol, worst
    return worst
