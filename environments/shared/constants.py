"""Simulation-wide default constants for Mesozoic Labs environments.

Centralises magic numbers that were previously scattered across species
environment files and training scripts.  Per-species constants should
remain in their respective modules; only values shared across two or
more species belong here.
"""

# ---------------------------------------------------------------------------
# Sensor layout (matches MJCF sensor definition order across all species)
# ---------------------------------------------------------------------------
SENSOR_GYRO_START: int = 0
SENSOR_ACCEL_START: int = 3
SENSOR_QUAT_START: int = 6

# ---------------------------------------------------------------------------
# VecNormalize defaults (used by train_base.py)
# ---------------------------------------------------------------------------
DEFAULT_NORM_OBS: bool = True
DEFAULT_NORM_REWARD: bool = True
DEFAULT_CLIP_OBS: float = 10.0
DEFAULT_CLIP_REWARD: float = 50.0

# ---------------------------------------------------------------------------
# Physics defaults
# ---------------------------------------------------------------------------
TAIL_ANGULAR_VEL_MAX: float = 10.0  # rad/s — normalisation ceiling

# ---------------------------------------------------------------------------
# Evaluation protocol
# ---------------------------------------------------------------------------
# First seed of the publication_evaluation seed role; the registered panel
# family is 3042-3081 — see provenance.evaluation_protocols.
PUBLICATION_SEED_START: int = 3042
PUBLICATION_PANEL_EPISODES: int = 40
# First seed of a handoff choice's SELECTION panels (decisions D-D61, D-D80):
# the block the locomote stage, the hold certificate and the recover gate each roll
# their candidate checkpoints on to choose the handoff (it is also the
# recovery calibration's force-screening SELECTION_SEED, which rolls no
# policy).  Disjoint from training (seed + rank), the in-training evaluation
# (seed + 1000) for the run seeds in use, the certification panel (3042-) and
# the fresh audit (7042-), so the draws that choose a handoff never certify it;
# each chooser also checks it against its certification panel.
HANDOFF_SELECTION_SEED_START: int = 2042

# Environment steps between in-training evaluations (EvalCallback): the SB3
# notebook's train_stage, the command line's --eval-freq default and
# train_base's.  100,000 since 2026-11-28 (decision D-D79 (4); 50,000
# before): at 40 episodes every 50,000 steps the in-training evaluation was
# about 45% of an 11M T. rex hold run's wall clock on a Colab L4.  In the
# notebook it judges no gate (every gate is judged after training on its own
# panel), though it ranks the checkpoints the handoff is chosen from; the
# command line's curriculum also advances the hold gates that can pass
# in training (reward_and_length/v1, hold_quality/v1) on it.  The collapse
# backstop's wait, collapse_min_evals, was halved with it (20 -> 10 on the
# eight configs that declare it, 6 declared on the T. rex recover stage) to keep
# its step span; its patience, a count of consecutive low evaluations
# calibrated as a count, was not.  It enters no digest; stage_config.json
# records it as run.eval_freq.
DEFAULT_EVAL_FREQ: int = 100_000

# One shared diagnostic sample for standalone train. Zero skips it.
DEFAULT_POST_EVAL_EPISODES = 50
