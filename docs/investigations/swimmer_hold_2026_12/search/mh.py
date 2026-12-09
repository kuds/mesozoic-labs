"""Measurement harness for the hold study under the complete added-mass model (scratch; not part of the repository).

Adapted from copies of the prior study's files (orig/jh.py, orig/hold_core.py); the originals are untouched.
Every physics step goes through a Plant:
  physics "full"  : full_am.make(delta, "S7", "scaled", True), full_am.step  (the complete model, primary)
  physics "proxy" : today's model, S7 fins, shipped gains, fins' geom_fluid[6:12] zeroed, mujoco.mj_step
                    (the prior study's proxy, jh.make_model(delta, "S7am0"))
  physics "today" : full_am.make(delta, "S7", "scaled", added_mass=False)  (diagnostic only)
0.1 s decisions; ctrl computed once per decision and held for 25 x 4 ms steps (zero-order hold), as jh.py.
Policies: study B's phase-scheduled linear state feedback (hold_core.Policy, A4 = four signed amplitudes) and the
"latched" variant: the policy is evaluated only at stroke boundaries (every 20 decisions = 2 s, phase 0) and its
amplitudes are held for the whole stroke; ctrl is still recomputed every 0.1 s from the held amplitudes and the phase.
Controllers read the full simulator state (CoM depth error and vertical velocity, attitude and rates, forward
position and velocity from spawn), as in the prior study.
"""

import json
import sys
from math import cos, pi, radians, sin
from pathlib import Path

import mujoco
import numpy as np

HF = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, HF)
import full_am  # noqa: E402
import hold_core as hb  # noqa: E402  (copy of study B's hold_core: Policy, features, layouts, start_condition)

MODEL_PATH = str(Path(__file__).resolve().parents[4] / "examples" / "nanaimoteuthis_haggarti" / "model.xml")
NSUB = 25
LATCH = 20  # decisions per stroke (2 s)
_P = {}


class Plant:
    def __init__(self, delta, physics="full", timestep=None):
        self.delta, self.physics = delta, physics
        if physics == "full":
            if timestep is None:
                self.m, self.ctx = full_am.make(delta, "S7", "scaled", True)
            else:
                self.m, self.ctx = full_am._impl.make(
                    delta=delta, fins="S7", gains="scaled", added_mass=True, timestep=timestep
                )
        elif physics == "today":
            self.m, self.ctx = full_am.make(delta, "S7", "scaled", False)
        elif physics == "proxy":
            spec = mujoco.MjSpec.from_file(MODEL_PATH)
            for g in spec.geoms:
                if g.name in ("left_blade", "right_blade"):
                    g.fluid_coefs = [0.5, 0.25, 0.5, 1.0, 0.0]
            m = spec.compile()
            for b in range(m.nbody):
                if m.body_gravcomp[b] > 0:
                    m.body_gravcomp[b] = 1.0 - delta
            for name in ("left_blade", "right_blade"):
                m.geom_fluid[m.geom(name).id, 6:12] = 0
            self.m, self.ctx = m, None
        else:
            raise ValueError(physics)
        self.nsub = int(round(0.1 / self.m.opt.timestep))

    def step(self, d):
        if self.ctx is None:
            mujoco.mj_step(self.m, d)
        else:
            full_am.step(self.m, d, self.ctx)


def plant(delta, physics="full", timestep=None):
    key = (round(delta, 8), physics, timestep)
    if key not in _P:
        _P[key] = Plant(delta, physics, timestep)
    return _P[key]


# ------------------------------------------------------------------ starts (copied from jh.py)
def fresh_start(seed, hard=False):
    rng = np.random.default_rng(seed)
    s = 6.0 if hard else 3.0
    return dict(
        roll=rng.uniform(-s, s),
        pitch=rng.uniform(-s, s),
        yaw=rng.uniform(-180, 180),
        hinge=rng.uniform(-(0.06 if hard else 0.04), (0.06 if hard else 0.04), 52),
        v=rng.uniform(-(0.02 if hard else 0.005), (0.02 if hard else 0.005), 3),
        w=rng.uniform(-(0.01 if hard else 0.005), (0.01 if hard else 0.005), 3),
    )


def apply_start(m, d, sc):
    if sc is not None:
        q = np.zeros(4)
        qz = np.array([cos(radians(sc["yaw"]) / 2), 0, 0, sin(radians(sc["yaw"]) / 2)])
        qy = np.array([cos(-radians(sc["pitch"]) / 2), 0, sin(-radians(sc["pitch"]) / 2), 0])
        qx = np.array([cos(radians(sc["roll"]) / 2), sin(radians(sc["roll"]) / 2), 0, 0])
        t = np.zeros(4)
        mujoco.mju_mulQuat(t, qz, qy)
        mujoco.mju_mulQuat(q, t, qx)
        d.qpos[3:7] = q
        d.qpos[7:] += sc["hinge"][: m.nq - 7]
        d.qvel[0:3] = sc["v"]
        d.qvel[3:6] = sc["w"]
    mujoco.mj_forward(m, d)


def start_from(sspec, m, d):
    kind, seed = sspec
    if kind == "fresh":
        apply_start(m, d, fresh_start(seed))
    elif kind == "B":  # study B's search starts (yaw 0)
        hb.apply_start(m, d, hb.start_condition(seed))
    elif kind == "nominal":
        mujoco.mj_forward(m, d)
    else:
        raise ValueError(sspec)


FRESH = [("fresh", s) for s in range(7001, 7009)]


# ------------------------------------------------------------------ controllers
class PolicyCtl:
    """theta for hold_core.Policy(design); latched: evaluate only at stroke boundaries and hold the amplitudes."""

    def __init__(self, design, theta, latched=False):
        self.design = design
        self.latched = latched
        self.pol = hb.Policy(design, np.asarray(theta, float))
        self.a = None

    def reset(self, m, d, root, com0, yaw0):
        self.z0 = float(com0[2])
        self.xy0 = com0[:2].copy()
        self.yaw0 = yaw0
        self.a = None

    def act(self, m, d, root, k):
        if self.latched and self.a is not None and k % LATCH != 0:
            return self.a
        feat = hb.features(m, d, root, self.z0, self.xy0, 0.0, d.time, self.yaw0)[0]
        self.a = self.pol.act(feat, 2 * pi * d.time / hb.STROKE_PERIOD)
        return self.a

    def ctrl_of(self, a, t):
        return hb.actions_to_ctrl(self.design, a, 2 * pi * t / hb.STROKE_PERIOD)


class ZeroCtl:
    design = "A4"

    def reset(self, *a):
        pass

    def act(self, m, d, root, k):
        return np.zeros(4)

    def ctrl_of(self, a, t):
        return np.zeros(4)


def tilt_deg(R):
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def episode(P, ctl, sspec, T=120.0, stop_ez=None, stop_tilt=None, keep_trace=False):
    """One episode; metrics sampled at every decision boundary after mj_forward (as jh.episode), plus
    dz at 40 s, sink rate at the end, path length, net heading change, chatter and waveform statistics."""
    m = P.m
    d = mujoco.MjData(m)
    start_from(sspec, m, d)
    root = m.body("mantle").id
    com0 = d.subtree_com[root].copy()
    R0 = d.xmat[root].reshape(3, 3)
    yaw0 = float(np.degrees(np.arctan2(R0[1, 0], R0[0, 0])))
    ctl.reset(m, d, root, com0, yaw0)
    n = int(round(T / 0.1))
    dz = np.full(n + 1, np.nan)
    tilt = np.full(n + 1, np.nan)
    drift = np.full(n + 1, np.nan)
    pitch = np.full(n + 1, np.nan)
    yaw = np.full(n + 1, np.nan)
    vz = np.full(n + 1, np.nan)
    xy = np.full((n + 1, 2), np.nan)
    acts = np.full((n, 4 if ctl.design == "A4" else 8), np.nan)
    ctrls = np.full((n, 4), np.nan)
    fmax = 0.0
    nsat = 0
    nsteps = 0
    ok = True
    kend = n
    for k in range(n + 1):
        com = d.subtree_com[root]
        R = d.xmat[root].reshape(3, 3)
        dz[k] = com[2] - com0[2]
        tilt[k] = tilt_deg(R)
        drift[k] = float(np.hypot(*(com[:2] - com0[:2])))
        xy[k] = com[:2] - com0[:2]
        pitch[k] = float(np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1))))
        yaw[k] = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        mujoco.mj_subtreeVel(m, d)
        vz[k] = float(d.subtree_linvel[root][2])
        if k == n:
            break
        if (stop_ez is not None and abs(dz[k]) > stop_ez) or (stop_tilt is not None and tilt[k] > stop_tilt):
            kend = k
            break
        a = ctl.act(m, d, root, k)
        acts[k, : len(a)] = a
        d.ctrl[:] = ctl.ctrl_of(a, d.time)
        ctrls[k] = d.ctrl
        for _ in range(P.nsub):
            P.step(d)
            f = np.abs(d.actuator_force)
            fmax = max(fmax, float(f.max()))
            nsat += int((f >= 1800 - 1e-6).any())
            nsteps += 1
        if not np.isfinite(d.qpos).all():
            ok = False
            kend = k + 1
            break
        mujoco.mj_forward(m, d)
    full = ok and kend == n
    t = np.arange(n + 1) * 0.1
    if not ok:
        dz[kend:] = np.inf
        tilt[kend:] = 180.0
    sl = slice(0, kend + 1 if full or not ok else kend + 1)
    dzv, tv, drv = dz[sl], tilt[sl], drift[sl]
    res = dict(
        T=T,
        full=bool(full),
        t_end=float(t[min(kend, n)]),
        ok=ok,
        worst_dz=float(np.nanmax(np.abs(dzv))),
        worst_tilt=float(np.nanmax(tv)),
        drift_end=float(drv[-1]),
        drift_max=float(np.nanmax(drv)),
        dz_end=float(dzv[-1]),
        pitch_end=float(pitch[sl][-1]),
        vz_end=float(vz[sl][-1]),
        dz_40=float(dz[400]) if (n >= 400 and kend >= 400) else None,
        fmax_frac=fmax / 1800.0,
        sat_share=nsat / max(nsteps, 1),
        warn=int(d.warning.number.sum()),
    )
    nk = max(min(kend, n), 1)
    A = acts[:nk]
    res["mean_abs_a"] = float(np.nanmean(np.abs(A))) if nk else 0.0
    for b in (0.25, 0.5, 1.0):
        res[f"held_{b}"] = bool(full and res["worst_dz"] <= b and res["worst_tilt"] <= 15.0)
        bad = (np.abs(dzv) > b) | (tv > 15.0)
        res[f"exit_{b}"] = float(t[np.argmax(bad)]) if bad.any() else float(t[sl][-1])
    res["inplace"] = bool(res["held_0.5"] and res["drift_max"] <= 2.0)
    res["loiter"] = bool(res["held_0.5"] and res["drift_max"] <= 5.0)
    if full and T >= 40:
        last = t >= T - 20
        res["dz_rate_last20"] = float(np.polyfit(t[last], dz[last], 1)[0])
        res["pitch_rate_last20"] = float(np.polyfit(t[last], pitch[last], 1)[0])
    # waveform / behaviour statistics
    C = ctrls[:nk]
    res["chatter"] = float(np.nanmean(np.abs(np.diff(A, axis=0)))) if nk > 1 else 0.0
    res["flap_mean"] = [float(np.nanmean(C[:, 0])), float(np.nanmean(C[:, 2]))]
    res["flap_rms"] = [float(np.sqrt(np.nanmean(C[:, 0] ** 2))), float(np.sqrt(np.nanmean(C[:, 2] ** 2)))]
    res["feather_mean"] = [float(np.nanmean(C[:, 1])), float(np.nanmean(C[:, 3]))]
    res["feather_rms"] = [float(np.sqrt(np.nanmean(C[:, 1] ** 2))), float(np.sqrt(np.nanmean(C[:, 3] ** 2)))]
    ph = 2 * pi * np.arange(nk) * 0.1 / hb.STROKE_PERIOD
    ref = np.stack([0.76 * np.sin(ph), -0.67 * np.cos(ph)], 1)
    # share of ctrl variance explained by the published waveform shape (per channel, best scale): 1 = pure stroke shape
    ex = []
    for j, rj in ((0, 0), (1, 1), (2, 0), (3, 1)):
        y = C[:, j]
        r = ref[:, rj]
        if np.nanmean(y**2) < 1e-9:
            ex.append(None)
            continue
        beta = float(np.nansum(y * r) / np.nansum(r * r))
        ex.append(float(1 - np.nanmean((y - beta * r) ** 2) / np.nanmean(y**2)))
    res["stroke_shape_r2"] = ex
    seg = np.diff(xy[sl], axis=0)
    res["path_len"] = float(np.nansum(np.hypot(seg[:, 0], seg[:, 1])))
    yu = np.unwrap(np.radians(yaw[sl]))
    res["heading_change_deg"] = float(np.degrees(yu[-1] - yu[0]))
    res["heading_travel_deg"] = float(np.degrees(np.nansum(np.abs(np.diff(yu)))))
    res["pitch_mean"] = float(np.nanmean(pitch[sl]))
    if keep_trace:
        res["trace"] = dict(
            t=t[sl].tolist(),
            dz=dz[sl].tolist(),
            tilt=tilt[sl].tolist(),
            drift=drift[sl].tolist(),
            pitch=pitch[sl].tolist(),
            yaw=yaw[sl].tolist(),
            xy=xy[sl].tolist(),
            acts=A.tolist(),
            ctrls=C.tolist(),
        )
    return res


def aggregate(rows):
    agg = dict(n=len(rows))
    for b in (0.25, 0.5, 1.0):
        agg[f"held_{b}"] = sum(r[f"held_{b}"] for r in rows)
    agg["inplace"] = sum(r["inplace"] for r in rows)
    agg["loiter"] = sum(r["loiter"] for r in rows)
    for k, f in (
        ("worst_dz", max),
        ("worst_tilt", max),
        ("drift_end", max),
        ("drift_max", max),
        ("fmax_frac", max),
        ("sat_share", max),
        ("warn", sum),
    ):
        agg[k] = f(r[k] for r in rows)
    agg["mean_abs_a"] = float(np.mean([r["mean_abs_a"] for r in rows]))
    agg["sat_share_mean"] = float(np.mean([r["sat_share"] for r in rows]))
    agg["min_exit_0.5"] = min(r["exit_0.5"] for r in rows)
    agg["chatter"] = float(np.mean([r["chatter"] for r in rows]))
    return agg


def load_ctl(path_or_spec, latched=False):
    if path_or_spec == "zero":
        return ZeroCtl()
    j = json.load(open(path_or_spec))
    return PolicyCtl(j["design"], j["theta"], latched=latched or bool(j.get("latched", False)))


def run_one(task):
    """task = dict(label, ctl, latched, delta, physics, T, start, timestep, keep_trace)"""
    P = plant(task["delta"], task.get("physics", "full"), task.get("timestep"))
    ctl = load_ctl(task["ctl"], task.get("latched", False))
    r = episode(P, ctl, tuple(task["start"]), T=task.get("T", 120.0), keep_trace=task.get("keep_trace", False))
    r.update({k: v for k, v in task.items() if k != "keep_trace"})
    return r
