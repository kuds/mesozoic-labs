"""Run the study's 500 Hz hard-floor stance-start panels, with extra motor and hinge samples."""

import mujoco
import numpy as np
from designlab.stage1 import metrics

from environments.shared.gait.body_telemetry import joint_stop_totals
from environments.shared.gait.robot_health import FORCE_LIMIT_FRACTION, _Window
from environments.shared.gait.robot_parts import _shoulder_loads

# Save the effective target before the archived servo layer restores d.ctrl.
_original = mujoco.mj_step


def sample_step(m, d, *args, **kw):
    global _requested
    _original(m, d, *args, **kw)
    _requested = (
        m.actuator_gainprm[:, 0] * d.ctrl
        + m.actuator_biasprm[:, 0]
        + m.actuator_biasprm[:, 1] * d.actuator_length
        + m.actuator_biasprm[:, 2] * d.actuator_velocity
    )


class Capture(metrics.Recorder):
    def begin(self, tk, n):
        super().begin(tk, n)
        p = tk.p
        m = p.m
        self.full_qpos = np.empty((n + 1, m.nq))
        self.full_qpos[0] = p.d.qpos
        self.jid = np.array([m.joint(j).id for j in p.joints])
        self.bids = m.jnt_bodyid[self.jid]
        self.mid = m.jnt_range.mean(axis=1)
        self.idx = {j: i for i, j in enumerate(self.jid)}
        self.F, self.V, self.L, self.H, self.R, self.HQ, self.S = np.zeros((7, n, m.nu))
        self.W = np.empty((n, m.nu, 6))
        self.A, self.X = np.empty((2, n, m.nu, 3))

    def step(self, k):
        super().step(k)
        p = self.tk.p
        d, m = p.d, p.m
        self.full_qpos[k + 1] = d.qpos
        self.F[k] = d.actuator_force
        self.V[k] = d.actuator_velocity
        self.L[k], self.H[k] = m.actuator_forcerange.T
        self.R[k] = _requested
        self.HQ[k] = d.qpos[p.qadr] - self.dt * d.qvel[p.dofs]
        if d.nl:
            for r in range(d.ne + d.nf, d.ne + d.nf + d.nl):
                if d.efc_type[r] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT:
                    j = d.efc_id[r]
                    i = self.idx[j]
                    self.S[k, i] = d.efc_force[r] * (1 if self.HQ[k, i] <= self.mid[j] else -1)
        assert d.flg_rnepost
        self.W[k] = d.cfrc_int[self.bids]
        self.A[k] = d.subtree_com[p.trunk] - d.xanchor[self.jid]
        self.X[k] = d.xaxis[self.jid]
        self.used = k + 1


def audit(b, rec, out, base):
    p = b.p
    n = rec.used
    f, v, lo, hi, req, q, s = [a[:n] for a in (rec.F, rec.V, rec.L, rec.H, rec.R, rec.HQ, rec.S)]
    assert np.allclose(np.clip(req, lo, hi), f, atol=1e-7)
    assert np.allclose(f**2, rec.force_sq[:n])
    dt = rec.dt
    assert abs(dt - 0.002) < 1e-9
    # _Window's energy/work calculations are independent of its static limits.
    # Replace all saturation metrics with instantaneous directional bounds below.
    win = _Window(np.full((p.m.nu, 2), np.nan), dt)
    win.add(f, v)
    cap = np.where(f >= 0, hi, -lo)
    near = (cap > 0) & (np.abs(f) >= FORCE_LIMIT_FRACTION * cap)
    clipped = abs(req - f) > 1e-7
    rad, bend = _shoulder_loads(rec.W[:n], rec.A[:n], rec.X[:n])
    stops = joint_stop_totals(s, np.zeros(p.m.nu), dt)
    low, high = p.m.jnt_range[rec.jid].T
    for i, dr in enumerate(p.drives):
        r = win.metrics(i)
        hits = np.diff(near[:, i].astype(int), prepend=0, append=0)
        spans = np.where(hits < 0)[0] - np.where(hits > 0)[0]
        yield dict(
            **base,
            kind="drive",
            name=dr.actuator,
            part=dr.part,
            plan_nm=dr.sustained,
            peak_limit_nm=dr.peak,
            rated_rad_s=dr.rated_speed,
            peak_speed_rad_s=abs(v[:, i]).max(),
            peak_requested_nm=abs(req[:, i]).max(),
            **{
                k: r[k]
                for k in (
                    "duration_s",
                    "peak_nm",
                    "peak_time_s",
                    "speed_at_peak_rad_s",
                    "rms_nm",
                    "rolling_1s_rms_nm",
                    "rolling_5s_rms_nm",
                    "work_j",
                    "torque_squared_n2m2s",
                )
            },
            last10_rms_nm=np.sqrt(np.mean(f[-5000:, i] ** 2)) if n >= 5000 else None,
            near_ms=near[:, i].sum() * 2,
            longest_near_ms=spans.max(initial=0) * 2,
            clipped_ms=clipped[:, i].sum() * 2,
            clipped_after_1s_ms=clipped[500:, i].sum() * 2,
        )
    for i, j in enumerate(p.joints):
        yield dict(
            **base,
            kind="joint",
            name=j,
            duration_s=n * dt,
            radial_peak_N=rad[:, i].max(),
            bending_peak_nm=bend[:, i].max(),
            travel_left_deg=np.degrees(min(q[:, i].min() - low[i], high[i] - q[:, i].max())),
            **{k: a[i] for k, a in stops.items()},
        )
