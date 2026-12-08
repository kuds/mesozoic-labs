"""Independent judge harness for the hold study under the complete added-mass model (scratch only).

Own episode loop and metrics.  Plants:
  impl "B": full_am.make / full_am.step (the frozen implementation B; timestep override through full_am._impl.make)
  impl "A": implA/amA.make / amA.step (real water mass + lagged anisotropic correction), the other implementation
  impl "today": full_am.make(..., added_mass=False) (MuJoCo as shipped, S7 fins, scaled gains)
Every plant: S7 fins, scaled servo gains, gravcomp = 1 - delta.
Measurement never touches the plant's MjData: at every decision boundary qpos/qvel/time are copied into a separate
MjData of a DRY measurement model (full_am.make(delta, added_mass=False): same kinematic tree, dry masses) and
mj_forward is run there.  So the controllers' features and the metrics use the animal's dry centre of mass for both
implementations (implementation A moves body COMs by adding water mass; this keeps the controller input identical).
Controllers: study B's hold_core.Policy / features / actions_to_ctrl (the controller definition itself), loaded from
the measurement agents' JSON files.  Latching is implemented here: the first four action components (the
amplitudes) are taken at decisions k = 0, 20, 40, ... (t = 0, 2, 4 ... s, stroke phase 0) and held; any bias
components keep updating every 0.1 s.
Starts: jh.py's fresh_start construction (copied), seeds 9001-9008 'fresh' and 8001-8006 'hard'.
"""

import json
import sys
import time as _time
from math import cos, pi, radians, sin
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import added_mass_lagged as amA  # noqa: E402
import full_am  # noqa: E402
import hold_core as hb  # noqa: E402

NSAT = 1800.0
_P = {}


class Plant:
    def __init__(self, impl, delta, dt=0.004):
        self.impl, self.delta, self.dt = impl, delta, dt
        if impl == "B":
            self.m, self.ctx = full_am._impl.make(delta=delta, fins="S7", gains="scaled", added_mass=True, timestep=dt)
            self._step = lambda d: full_am.step(self.m, d, self.ctx)
        elif impl == "A":
            self.m, self.ctx = amA.make(delta, "S7", "scaled", True, timestep=dt)
            self._step = lambda d: amA.step(self.m, d, self.ctx)
        elif impl == "today":
            self.m, self.ctx = full_am._impl.make(delta=delta, fins="S7", gains="scaled", added_mass=False, timestep=dt)
            self._step = lambda d: mujoco.mj_step(self.m, d)
        elif impl == "today_shipped":  # the prior study's plant: today's model, S7 fins, shipped servo gains
            self.m, self.ctx = full_am._impl.make(
                delta=delta, fins="S7", gains="shipped", added_mass=False, timestep=dt
            )
            self._step = lambda d: mujoco.mj_step(self.m, d)
        else:
            raise ValueError(impl)
        assert abs(self.m.opt.timestep - dt) < 1e-12
        # dry measurement model (same tree, dry masses, same delta)
        self.mm, _ = full_am._impl.make(delta=delta, fins="S7", gains="scaled", added_mass=False, timestep=dt)
        assert self.mm.nq == self.m.nq and self.mm.nv == self.m.nv and self.mm.nbody == self.m.nbody
        self.nsub = int(round(0.1 / dt))

    def reset(self):
        if self.impl == "A":
            amA.reset(self.ctx)


def plant(impl, delta, dt=0.004):
    key = (impl, round(delta, 9), dt)
    if key not in _P:
        _P[key] = Plant(impl, delta, dt)
    return _P[key]


# ---------------------------------------------------------------- starts (jh.py construction, copied)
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


def start_of(seed):
    return fresh_start(seed, hard=(8001 <= seed <= 8999))


# ---------------------------------------------------------------- controllers
class Ctl:
    def __init__(self, path):
        self.path = path
        self.const = None
        if path == "zero":
            self.design, self.latched, self.cruise_speed, self.pol = "A4", False, 0.0, None
            return
        if path.startswith("const:"):  # open-loop constant A4 amplitudes, e.g. const:1,1,1,1
            self.design, self.latched, self.cruise_speed, self.pol = "A4", False, 0.0, None
            self.const = np.array([float(x) for x in path[6:].split(",")])
            self.cruise_speed = 0.0
            return
        mask = None
        if "#" in path:  # path#noxf: zero every weight on the forward position from spawn (feature 'xf')
            path, mask = path.split("#")
        j = json.load(open(path))
        des = j["design"]
        self.latched = bool(j.get("latched", False)) or des.endswith("L")
        self.design = des[:-1] if des.endswith("L") else des
        self.cruise_speed = float(j["V"]) if j.get("cruise") else 0.0
        th = np.asarray(j["theta"], float).copy()
        if mask == "noxf":
            names = hb.param_names(self.design, self.cruise_speed > 0)
            th[[i for i, nm in enumerate(names) if nm.endswith(".xf")]] = 0.0
        self.pol = hb.Policy(self.design, th, cruise=self.cruise_speed > 0)

    def act(self, feat, phase):
        if self.const is not None:
            return self.const.copy()
        if self.pol is None:
            return np.zeros(4)
        return self.pol.act(feat, phase)


def tilt_deg(R):
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def episode(impl, delta, ctlpath, seed, T=120.0, dt=0.004, stop_band=None, stop_tilt=None, stop_drift=None, keep=False):
    P = plant(impl, delta, dt)
    P.reset()
    m, mm = P.m, P.mm
    ctl = Ctl(ctlpath)
    d = mujoco.MjData(m)
    apply_start(m, d, start_of(seed))
    dm = mujoco.MjData(mm)

    def measure():
        dm.qpos[:] = d.qpos
        dm.qvel[:] = d.qvel
        dm.time = d.time
        mujoco.mj_forward(mm, dm)

    measure()
    root = mm.body("mantle").id
    com0 = dm.subtree_com[root].copy()
    R0 = dm.xmat[root].reshape(3, 3)
    yaw0 = float(np.degrees(np.arctan2(R0[1, 0], R0[0, 0])))
    hd = np.array([cos(radians(yaw0)), sin(radians(yaw0))])
    n = int(round(T / 0.1))
    rec = {k: [] for k in ("dz", "tilt", "drift", "along", "pitch", "vz", "x", "y")}
    acts = []
    fmax = 0.0
    nsat = 0
    nsteps = 0
    ok = True
    stopped = None
    a_lat = None
    t0 = _time.time()
    for k in range(n + 1):
        com = dm.subtree_com[root].copy()
        R = dm.xmat[root].reshape(3, 3)
        dzk = float(com[2] - com0[2])
        tk = tilt_deg(R)
        drk = float(np.hypot(*(com[:2] - com0[:2])))
        rec["dz"].append(dzk)
        rec["tilt"].append(tk)
        rec["drift"].append(drk)
        rec["along"].append(float(np.dot(com[:2] - com0[:2], hd)))
        rec["pitch"].append(float(np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1)))))
        rec["x"].append(float(com[0] - com0[0]))
        rec["y"].append(float(com[1] - com0[1]))
        mujoco.mj_subtreeVel(mm, dm)
        rec["vz"].append(float(dm.subtree_linvel[root][2]))
        if k == n:
            break
        if (
            (stop_band is not None and abs(dzk) > stop_band)
            or (stop_tilt is not None and tk > stop_tilt)
            or (stop_drift is not None and drk > stop_drift)
        ):
            stopped = k
            break
        phase = 2 * pi * (k * 0.1) / hb.STROKE_PERIOD
        if ctl.pol is None:
            a = ctl.act(None, phase)
        else:
            feat = hb.features(mm, dm, root, float(com0[2]), com0[:2].copy(), ctl.cruise_speed, k * 0.1, yaw0)[0]
            a = np.asarray(ctl.act(feat, phase), float).copy()
            if ctl.latched:
                if k % 20 == 0:
                    a_lat = a[:4].copy()
                a[:4] = a_lat
        acts.append(a.copy())
        d.ctrl[:] = hb.actions_to_ctrl(ctl.design, a, phase)
        for _ in range(P.nsub):
            P._step(d)
            f = float(np.abs(d.actuator_force).max())
            fmax = max(fmax, f)
            nsat += int(f >= NSAT - 1e-6)
            nsteps += 1
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            ok = False
            stopped = k + 1
            break
        measure()
    dz = np.array(rec["dz"])
    tilt = np.array(rec["tilt"])
    drift = np.array(rec["drift"])
    t = np.arange(len(dz)) * 0.1
    full = ok and stopped is None
    out = dict(
        impl=impl,
        delta=delta,
        ctl=ctlpath,
        seed=seed,
        T=T,
        dt=dt,
        full=full,
        ok=ok,
        t_end=float(t[-1]),
        worst_dz=float(np.max(np.abs(dz))),
        worst_tilt=float(np.max(tilt)),
        drift_max=float(np.max(drift)),
        drift_end=float(drift[-1]),
        dz_end=float(dz[-1]),
        fmax_frac=fmax / NSAT,
        sat_share=nsat / max(nsteps, 1),
        warn=int(d.warning.number.sum()),
        wall_s=_time.time() - t0,
    )
    for b in (0.25, 0.5, 1.0):
        bad = (np.abs(dz) > b) | (tilt > 15.0)
        out[f"exit_{b}"] = float(t[np.argmax(bad)]) if bad.any() else None
        out[f"held_{b}"] = bool(full and not bad.any())
    out["inplace"] = bool(out["held_0.5"] and out["drift_max"] <= 2.0)
    out["loiter"] = bool(out["held_0.5"] and out["drift_max"] <= 5.0)
    if stopped is not None:
        why = []
        if stop_band is not None and abs(dz[-1]) > stop_band:
            why.append("band")
        if stop_tilt is not None and tilt[-1] > stop_tilt:
            why.append("tilt")
        if stop_drift is not None and drift[-1] > stop_drift:
            why.append("drift")
        if not ok:
            why.append("nonfinite")
        out["stop_reason"] = ",".join(why)
    if len(dz) > 200:
        last = t >= t[-1] - 20
        out["vz_end_fit"] = float(np.polyfit(t[last], dz[last], 1)[0])
    out["vz_end"] = rec["vz"][-1]
    if acts:
        A = np.array(acts)
        out["mean_abs_a"] = float(np.mean(np.abs(A)))
        out["flip_share"] = float(np.mean(np.sign(A[1:, :4]) != np.sign(A[:-1, :4]))) if len(A) > 1 else 0.0
        out["amp_mean"] = np.mean(np.abs(A[:, :4]), 0).tolist()
    seg = np.hypot(np.diff(rec["x"]), np.diff(rec["y"]))
    out["path_len"] = float(seg.sum())
    a_ = np.array(rec["along"])
    if full and len(a_) > 101:
        out["speed_10_T"] = float((a_[-1] - a_[100]) / (t[-1] - t[100]))
    if ctl.cruise_speed > 0:
        out["cruise_speed"] = ctl.cruise_speed
        if full:
            out["speed_ratio_10_T"] = float((a_[-1] - a_[100]) / (t[-1] - t[100]) / ctl.cruise_speed)
            out["distance"] = float(a_[-1])
    if keep:
        out["trace"] = dict(t=t.tolist(), **{k: v for k, v in rec.items()}, acts=np.array(acts).tolist())
    return out


def run_tasks(path_in, path_out):
    """Each line of path_in: JSON dict of episode() kwargs plus 'label'.  Appends one JSON line per episode."""
    tasks = [json.loads(l) for l in open(path_in) if l.strip()]  # noqa: E741
    for tk in tasks:
        lab = tk.pop("label")
        r = episode(**tk)
        r["label"] = lab
        with open(path_out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(
            f"{lab} impl={r['impl']} d={r['delta']} seed={r['seed']} dt={r['dt']} full={r['full']} t_end={r['t_end']:.1f}"
            f" dz={r['worst_dz']:.3f} tilt={r['worst_tilt']:.1f} drift={r['drift_max']:.2f} inpl={r['inplace']}"
            f" loit={r['loiter']} sat={r['sat_share']:.2f} wall={r['wall_s']:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    run_tasks(sys.argv[1], sys.argv[2])
