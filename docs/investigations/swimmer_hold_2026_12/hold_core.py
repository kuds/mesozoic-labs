"""Hold-behaviour feasibility for the Nanaimoteuthis swimmer made slightly heavier than water.

Shared core: model with gravcomp = 1 - delta, the four action designs (A4, A6p, A6f, A8), a phase-scheduled
linear state-feedback policy, start conditions, episode rollout with the hold metrics, and the search score.
Scratch only; nothing here is part of the repository.
"""

from math import asin, atan2, cos, degrees, pi, radians, sin

import mujoco
import numpy as np

from examples.nanaimoteuthis_haggarti.validate import MODEL_PATH

STROKE_PERIOD = 2.0
FRAME_SKIP = 25  # 25 x 4 ms = 0.1 s decisions
AMP_MAX = 1.25
BIAS_MAX = 0.3
FLAP, FEATHER = 0.76, -0.67  # published stroke: flap 0.76 sin, feather -0.67 cos
DESIGNS = ("A4", "A6p", "A6f", "A8")
N_ACTIONS = {"A4": 4, "A6p": 6, "A6f": 6, "A8": 8}

_MODELS = {}


def make_model(delta, fin_fix=True):
    key = (round(delta, 7), fin_fix)
    if key in _MODELS:
        return _MODELS[key]
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    if fin_fix:  # review item S7 fin coefficients (as sw_common.load(fin_fix=True))
        for g in spec.geoms:
            if g.name in ("left_blade", "right_blade"):
                g.fluid_coefs = [0.5, 0.25, 0.5, 1.0, 0.0]
    m = spec.compile()
    for b in range(m.nbody):
        if m.body_gravcomp[b] > 0:
            m.body_gravcomp[b] = 1.0 - delta
    _MODELS[key] = m
    return m


# ---------------------------------------------------------------- action designs -> ctrl
def actions_to_ctrl(design, a, phase):
    """a: action vector in [-1, 1]. A4 = (flap_L, feather_L, flap_R, feather_R) amplitudes; A6p adds feather
    biases (b_L, b_R); A6f adds flap biases (b_L, b_R); A8 adds flap biases then feather biases."""
    a = np.clip(a, -1.0, 1.0)
    S, C = sin(phase), cos(phase)
    ctrl = np.array(
        [
            AMP_MAX * a[0] * FLAP * S,
            AMP_MAX * a[1] * FEATHER * C,
            AMP_MAX * a[2] * FLAP * S,
            AMP_MAX * a[3] * FEATHER * C,
        ]
    )
    if design == "A6p":
        ctrl[1] += BIAS_MAX * a[4]
        ctrl[3] += BIAS_MAX * a[5]
    elif design == "A6f":
        ctrl[0] += BIAS_MAX * a[4]
        ctrl[2] += BIAS_MAX * a[5]
    elif design == "A8":
        ctrl[0] += BIAS_MAX * a[4]
        ctrl[2] += BIAS_MAX * a[5]
        ctrl[1] += BIAS_MAX * a[6]
        ctrl[3] += BIAS_MAX * a[7]
    return np.clip(ctrl, -1.0, 1.0)


# ---------------------------------------------------------------- policy parametrisation
# Symmetric (common-mode) features, normalised:   1, depth error, CoM vertical velocity, pitch, pitch rate,
#                                                 forward position, forward velocity
# Antisymmetric (differential) features:          roll, roll rate (+ yaw, yaw rate in cruise mode)
# Phase multipliers: 1, S = sin(phase), C = cos(phase).  An A4 amplitude times sin(phase) is how A4 makes a
# mean flap offset; feather times S at double frequency during flapping makes a pitch couple (weld_probe.out).
SYM = ("1", "ez", "vz", "pitch", "q", "xf", "u")
NORM = {
    "ez": 0.25,
    "vz": 0.05,
    "pitch": 5.0,
    "q": 2.0,
    "xf": 1.0,
    "u": 0.05,
    "roll": 5.0,
    "p": 2.0,
    "yaw": 5.0,
    "r": 1.0,
}
CORE = ("1", "ez", "vz", "pitch", "q")
# (channel, phase multiplier) -> symmetric features used
COMMON_LAYOUT = [
    ("flap", "1", SYM),
    ("flap", "S", CORE),
    ("flap", "C", ("1",)),
    ("feather", "1", SYM),
    ("feather", "S", CORE),
    ("feather", "C", CORE),
]
DIFF_LAYOUT = [("flap", "1"), ("flap", "S"), ("feather", "1"), ("feather", "S"), ("feather", "C")]
BIAS_FEATS = ("1", "ez", "vz", "pitch", "q", "xf")


def layout(design, cruise=False):
    anti = ("roll", "p", "yaw", "r") if cruise else ("roll", "p")
    blocks = []  # (kind, channel, phase, features)
    for ch, ph, feats in COMMON_LAYOUT:
        blocks.append(("common", ch, ph, feats))
    for ch, ph in DIFF_LAYOUT:
        blocks.append(("diff", ch, ph, anti))
    biases = {"A4": (), "A6p": ("fbias",), "A6f": ("pbias_flap",), "A8": ("pbias_flap", "fbias")}[design]
    for b in biases:  # fbias = feather (pitch) bias; pbias_flap = flap bias
        blocks.append(("common", b, "1", BIAS_FEATS))
        blocks.append(("diff", b, "1", anti))
    return blocks


def n_params(design, cruise=False):
    return sum(len(b[3]) for b in layout(design, cruise))


def param_names(design, cruise=False):
    out = []
    for kind, ch, ph, feats in layout(design, cruise):
        for f in feats:
            out.append(f"{kind}.{ch}.{ph}.{f}")
    return out


class Policy:
    def __init__(self, design, theta, cruise=False):
        self.design, self.cruise = design, cruise
        self.blocks = layout(design, cruise)
        theta = np.asarray(theta, dtype=float)
        assert len(theta) == n_params(design, cruise), (len(theta), n_params(design, cruise))
        self.w = []
        i = 0
        for kind, ch, ph, feats in self.blocks:
            self.w.append(theta[i : i + len(feats)])
            i += len(feats)

    def act(self, feat, phase):
        S, C = sin(phase), cos(phase)
        mult = {"1": 1.0, "S": S, "C": C}
        val = {}
        for (kind, ch, ph, feats), w in zip(self.blocks, self.w):
            v = mult[ph] * float(np.dot(w, [feat[f] for f in feats]))
            val[(kind, ch)] = val.get((kind, ch), 0.0) + v
        g = lambda k: val.get(k, 0.0)  # noqa: E731
        fl = (g(("common", "flap")) + g(("diff", "flap")), g(("common", "flap")) - g(("diff", "flap")))
        fe = (g(("common", "feather")) + g(("diff", "feather")), g(("common", "feather")) - g(("diff", "feather")))
        a = [fl[0], fe[0], fl[1], fe[1]]
        fb = (
            g(("common", "pbias_flap")) + g(("diff", "pbias_flap")),
            g(("common", "pbias_flap")) - g(("diff", "pbias_flap")),
        )
        pb = (g(("common", "fbias")) + g(("diff", "fbias")), g(("common", "fbias")) - g(("diff", "fbias")))
        if self.design == "A6p":
            a += [pb[0], pb[1]]
        elif self.design == "A6f":
            a += [fb[0], fb[1]]
        elif self.design == "A8":
            a += [fb[0], fb[1], pb[0], pb[1]]
        return np.clip(np.array(a), -1.0, 1.0)


def zero_policy(design):
    return Policy(design, np.zeros(n_params(design)))


def embed(theta_small, design_small, design_big, cruise=False):
    """Copy parameters of a smaller design into a bigger one (bias blocks start at zero)."""
    names_s = param_names(design_small, cruise)
    names_b = param_names(design_big, cruise)
    d = dict(zip(names_s, theta_small))
    return np.array([d.get(n, 0.0) for n in names_b])


# ---------------------------------------------------------------- start conditions
def start_condition(seed):
    """seed 0 = exact spawn pose at rest.  Otherwise: roll, pitch ~ U(+-3 deg); yaw 0; every fin and arm hinge (52)
    ~ U(+-0.05 rad); root linear velocity ~ U(+-0.005 m/s) and angular velocity ~ U(+-0.005 rad/s) per axis (near rest)."""
    if seed == 0:
        return None
    rng = np.random.default_rng(seed)
    return dict(
        roll=rng.uniform(-3, 3),
        pitch=rng.uniform(-3, 3),
        joints=rng.uniform(-0.05, 0.05, 52),
        v=rng.uniform(-0.005, 0.005, 3),
        w=rng.uniform(-0.005, 0.005, 3),
    )


def apply_start(m, d, sc):
    if sc is None:
        mujoco.mj_forward(m, d)
        return
    r, p = radians(sc["roll"]), radians(sc["pitch"])
    qr = np.array([cos(r / 2), sin(r / 2), 0, 0])
    qp = np.array([cos(-p / 2), 0, sin(-p / 2), 0])  # positive pitch = nose up (rotation about -y)
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qp, qr)
    d.qpos[3:7] = q
    d.qpos[7:] += sc["joints"][: m.nq - 7]
    d.qvel[0:3] = sc["v"]
    d.qvel[3:6] = sc["w"]
    mujoco.mj_forward(m, d)


# ---------------------------------------------------------------- state features
def attitude(d, root):
    R = d.xmat[root].reshape(3, 3)
    f = R[:, 0]
    yaw = degrees(atan2(f[1], f[0]))
    pitch = degrees(asin(np.clip(f[2], -1, 1)))  # + nose up
    roll = degrees(asin(np.clip(R[2, 1], -1, 1)))  # + left side up
    tilt = degrees(np.arccos(np.clip(R[2, 2], -1, 1)))  # mantle up axis from vertical
    return yaw, pitch, roll, tilt, R


def features(m, d, root, z0, xy0, cruise_speed=0.0, t=0.0, yaw0=0.0):
    yaw, pitch, roll, tilt, R = attitude(d, root)
    com = d.subtree_com[root]
    mujoco.mj_subtreeVel(m, d)
    v = d.subtree_linvel[root]
    w = d.qvel[3:6]  # free-joint angular velocity, mantle frame
    h = np.array([R[0, 0], R[1, 0]])
    h /= max(np.linalg.norm(h), 1e-9)
    if cruise_speed > 0:  # cruise: position/velocity relative to a reference moving along the initial heading
        hd = np.array([cos(radians(yaw0)), sin(radians(yaw0))])
        xf = float(np.dot(com[:2] - xy0, hd)) - cruise_speed * t
        u = float(np.dot(v[:2], hd)) - cruise_speed
        yaw_err = (yaw - yaw0 + 180) % 360 - 180
    else:
        xf = float(np.dot(com[:2] - xy0, h))
        u = float(np.dot(v[:2], h))
        yaw_err = 0.0
    raw = {
        "1": 1.0,
        "ez": com[2] - z0,
        "vz": v[2],
        "pitch": pitch,
        "q": -degrees(w[1]),
        "xf": xf,
        "u": u,
        "roll": roll,
        "p": degrees(w[0]),
        "yaw": yaw_err,
        "r": degrees(w[2]),
    }
    feat = {k: (float(np.clip(x / NORM[k], -3, 3)) if k in NORM else x) for k, x in raw.items()}
    return feat, raw, tilt


# ---------------------------------------------------------------- episode
def episode(m, policy, start_seed=0, T=40.0, cruise_speed=0.0, stop_ez=None, stop_tilt=None, record=False):
    """Run one episode with 0.1 s decisions.  Returns per-decision arrays and summary metrics.
    stop_ez / stop_tilt end the episode early (search only)."""
    d = mujoco.MjData(m)
    apply_start(m, d, start_condition(start_seed))
    root = m.body("mantle").id
    z0 = float(d.subtree_com[root][2])
    xy0 = d.subtree_com[root][:2].copy()
    yaw0 = attitude(d, root)[0]
    n = int(round(T / (m.opt.timestep * FRAME_SKIP)))
    ez = np.full(n, np.nan)
    tilt = np.full(n, np.nan)
    drift = np.full(n, np.nan)
    amag = np.full(n, np.nan)
    amag4 = np.full(n, np.nan)
    fwd = np.full(n, np.nan)
    yawe = np.full(n, np.nan)
    rows = []
    t_end = n
    for k in range(n):
        t = d.time
        phase = 2 * pi * t / STROKE_PERIOD
        feat, raw, _ = features(m, d, root, z0, xy0, cruise_speed, t, yaw0)
        a = policy.act(feat, phase)
        d.ctrl[:] = actions_to_ctrl(policy.design, a, phase)
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        yaw, pitch, roll, tl, R = attitude(d, root)
        com = d.subtree_com[root]
        ez[k] = com[2] - z0
        tilt[k] = tl
        drift[k] = float(np.linalg.norm(com[:2] - xy0))
        amag[k] = float(np.mean(np.abs(a)))
        amag4[k] = float(np.mean(np.abs(a[:4])))
        hd = np.array([cos(radians(yaw0)), sin(radians(yaw0))])
        fwd[k] = float(np.dot(com[:2] - xy0, hd))
        yawe[k] = (yaw - yaw0 + 180) % 360 - 180
        if record:
            rows.append((d.time, *com, yaw, pitch, roll, tl, *a))
        if (stop_ez is not None and abs(ez[k]) > stop_ez) or (stop_tilt is not None and tl > stop_tilt):
            t_end = k + 1
            break
    if d.warning.number.any():
        warn = int(d.warning.number.sum())
    else:
        warn = 0
    return dict(
        ez=ez[:t_end],
        tilt=tilt[:t_end],
        drift=drift[:t_end],
        amag=amag[:t_end],
        amag4=amag4[:t_end],
        fwd=fwd[:t_end],
        yawe=yawe[:t_end],
        n=n,
        t_end=t_end,
        dt=m.opt.timestep * FRAME_SKIP,
        warn=warn,
        rows=np.array(rows) if record else None,
    )


def hold_time(ep, band, tilt_max=15.0):
    bad = (np.abs(ep["ez"]) > band) | (ep["tilt"] > tilt_max)
    if bad.any():
        return float(np.argmax(bad)) * ep["dt"]
    return ep["t_end"] * ep["dt"] if ep["t_end"] == ep["n"] else (ep["t_end"]) * ep["dt"]


def summarize(ep):
    full = ep["t_end"] == ep["n"]
    out = dict(
        full=full,
        t_end=ep["t_end"] * ep["dt"],
        worst_dz=float(np.max(np.abs(ep["ez"]))),
        worst_tilt=float(np.max(ep["tilt"])),
        drift_end=float(ep["drift"][-1]),
        drift_max=float(np.max(ep["drift"])),
        mean_abs_a=float(np.mean(ep["amag"])),
        mean_abs_a4=float(np.mean(ep["amag4"])),
        warn=ep["warn"],
    )
    for b in (0.25, 0.5, 1.0):
        out[f"held_{b}"] = bool(full and out["worst_dz"] <= b and out["worst_tilt"] <= 15.0)
    return out


# ---------------------------------------------------------------- search score
def score(ep, drift_w=10.0, drift_free=2.0):
    """Higher is better.  Hold time in the 1.0 / 0.5 / 0.25 m bands with tilt <= 15 deg dominates (max 100);
    shaping on mean depth error and tilt (a terminated episode keeps its worst-case error for the rest of the
    40 s); drift_w points per metre of maximum horizontal drift beyond drift_free metres; 2 x mean |action|.
    Station objective: drift_w = 10.  Free objective (swimming allowed): drift_w = 0."""
    T = ep["n"] * ep["dt"]
    s = 30 * hold_time(ep, 1.0) / T + 40 * hold_time(ep, 0.5) / T + 30 * hold_time(ep, 0.25) / T
    n_miss = ep["n"] - ep["t_end"]
    ez = np.concatenate([np.minimum(np.abs(ep["ez"]), 1.5), np.full(n_miss, 1.5)])
    tl = np.concatenate([np.minimum(ep["tilt"], 45.0), np.full(n_miss, 45.0)])
    s -= 10 * float(np.mean(ez)) / 0.5 + 5 * float(np.mean(tl)) / 15.0
    s -= drift_w * max(float(np.max(ep["drift"])) - drift_free, 0.0)
    s -= 2 * float(np.mean(ep["amag"]))
    return s
