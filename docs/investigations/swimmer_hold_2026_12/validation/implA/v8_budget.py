"""S3 fin force budget (thrust projected on the instantaneous mantle heading AND on the fixed world x axis;
the body-axis projection picks up <P_fluid . d(heading)/dt> from the body's pitch oscillation) (supplementary): 8-12 s means of the fins' fluid force along the heading (thrust) and the
yaw moment about the mantle origin, shipped fins and gains, 4 ms, straight and left trials.
  total     : MuJoCo's whole fluid force on the two blades (velocity-only added mass + drag + lift)
  am_vel    : MuJoCo's velocity-only added-mass part  (m_A v) x w, (m_A v) x v + (I_A w) x w
  am_acc    : the missing acceleration part -m_A o dv/dt, -I_A o dw/dt (backward difference of the blades'
              geom-frame twists, centred differences of the realized post-step
              states, so the acceleration and the frame rotation are evaluated at the same instant)
  am_full   : am_vel + am_acc
For the complete model, its total fin force is total + am_acc."""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA
import trials

OUT_DIR = Path(__file__).resolve().parent / "out"

res = {}
for am in (False, True):
    for mode in ("straight", "left"):
        m, ctx = amA.make(0.0, fins="shipped", gains="shipped", added_mass=am)
        mf = mujoco.MjModel.from_xml_path(str(amA.MODEL_PATH))  # fluid only on the blades (others: all-zero coefs)
        fins = [mf.geom(n).id for n in amA.FIN_GEOMS]
        for gid in range(mf.ngeom):
            if gid not in fins:
                mf.geom_fluid[gid, 1:] = 0
        s = mujoco.MjData(mf)
        k_f = [int(np.flatnonzero(ctx.g == gid)[0]) for gid in fins]
        mA, IA = ctx.mA[k_f], ctx.IA[k_f]
        d = mujoco.MjData(m)
        amA.reset(ctx)
        dt = m.opt.timestep
        n = round(12.0 / dt)
        ctl = trials.stroke(mode)
        T_, HEAD, TOTF, TOTT, RR, WL, VL, RV = [], [], [], [], [], [], [], []
        for k in range(n):
            ctl(m, d)
            amA.step(m, d, ctx)
            s.qpos[:] = d.qpos
            s.qvel[:] = d.qvel
            mujoco.mj_forward(mf, s)
            R0 = s.xmat[1].reshape(3, 3)
            HEAD.append(R0[:, 0].copy())
            T_.append(d.time)
            TOTF.append(s.qfrc_fluid[:3].copy())
            TOTT.append(R0 @ s.qfrc_fluid[3:6])
            w = s.cvel[mf.geom_bodyid[fins], :3]
            v = s.cvel[mf.geom_bodyid[fins], 3:] + np.cross(w, s.geom_xpos[fins] - s.subtree_com[1])
            R = s.geom_xmat[fins].reshape(-1, 3, 3).copy()
            RR.append(R)
            WL.append(np.einsum("nji,nj->ni", R, w))
            VL.append(np.einsum("nji,nj->ni", R, v))
            RV.append(s.geom_xpos[fins] - s.xpos[1])
        T_, HEAD, TOTF, TOTT, RR, WL, VL, RV = map(np.array, (T_, HEAD, TOTF, TOTT, RR, WL, VL, RV))
        AW = np.zeros_like(WL)
        AV = np.zeros_like(VL)
        AW[1:-1] = (WL[2:] - WL[:-2]) / (2 * dt)
        AV[1:-1] = (VL[2:] - VL[:-2]) / (2 * dt)
        fv = np.cross(mA * VL, WL)
        tv = np.cross(mA * VL, VL) + np.cross(IA * WL, WL)
        fa = -mA * AV
        ta = -IA * AW

        def world(fl, tl):
            F = np.einsum("knij,knj->kni", RR, fl)
            T = np.einsum("knij,knj->kni", RR, tl) + np.cross(RV, F)
            return F.sum(1), T.sum(1)

        Fv, Tv = world(fv, tv)
        Fa, Ta = world(fa, ta)
        rows = np.column_stack(
            [
                T_,
                (TOTF * HEAD).sum(1),
                TOTT[:, 2],
                (Fv * HEAD).sum(1),
                Tv[:, 2],
                (Fa * HEAD).sum(1),
                Ta[:, 2],
                TOTF[:, 0],
                Fv[:, 0],
                Fa[:, 0],
            ]
        )
        a = rows[:-1]
        sel = a[:, 0] > 8.0 - 1e-9
        mean = a[sel, 1:].mean(0)
        key = f"am{am}_{mode}"
        res[key] = dict(
            thrust_total_N=mean[0],
            yaw_total_Nm=mean[1],
            thrust_am_vel_N=mean[2],
            yaw_am_vel_Nm=mean[3],
            thrust_am_acc_N=mean[4],
            yaw_am_acc_Nm=mean[5],
            thrust_am_full_N=mean[2] + mean[4],
            yaw_am_full_Nm=mean[3] + mean[5],
            worldx_total_N=mean[6],
            worldx_am_vel_N=mean[7],
            worldx_am_acc_N=mean[8],
            worldx_am_full_N=mean[7] + mean[8],
        )
        r_ = res[key]
        print(
            f"{'complete' if am else 'shipped ':8s} {mode:8s}: fins' thrust {r_['thrust_total_N']:7.1f} N (MuJoCo total), velocity-only AM "
            f"{r_['thrust_am_vel_N']:+7.1f}, accel part {r_['thrust_am_acc_N']:+7.1f}, complete AM {r_['thrust_am_full_N']:+7.1f} | "
            f"yaw {r_['yaw_total_Nm']:+7.1f} N m, vel-only {r_['yaw_am_vel_Nm']:+6.1f}, complete AM {r_['yaw_am_full_Nm']:+6.1f}\n"
            f"{'':18s}  along fixed world x: total {r_['worldx_total_N']:7.1f}, vel-only {r_['worldx_am_vel_N']:+7.1f}, "
            f"complete AM {r_['worldx_am_full_N']:+7.1f}",
            flush=True,
        )
json.dump(res, open(f"{OUT_DIR}/v8_budget.json", "w"), indent=1)
