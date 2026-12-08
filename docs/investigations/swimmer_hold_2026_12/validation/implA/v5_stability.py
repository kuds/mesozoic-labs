"""Check 5a: 120 s at 4 ms, S7 fins, scaled gains, complete model: published stroke and chattering actions.
Also 12 s of each chattering action at 4 ms vs 0.5 ms (trajectory agreement)."""

import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA
import trials

OUT_DIR = Path(__file__).resolve().parent / "out"

rng = np.random.default_rng(11)
RS4 = rng.choice([-1.0, 1.0], size=(2000, 4))
RS8 = rng.choice([-1.0, 1.0], size=(2000, 8))
CASES = {
    "published_stroke": (trials.stroke("straight"), "stroke"),
    "A4_all_sign_flip_0.1s": (trials.a4_control(lambda k: np.full(4, 1.0 if k % 2 == 0 else -1.0)), "A4"),
    "A4_random_signs_0.1s": (trials.a4_control(lambda k: RS4[k]), "A4"),
    "A8_random_signs_0.1s": (trials.a4_control(lambda k: RS8[k], design="A8"), "A8"),
}


def run(case, delta, dt, seconds):
    ctl, _ = CASES[case]
    m, ctx = amA.make(delta, fins="S7", gains="scaled", added_mass=True, timestep=dt)
    d = mujoco.MjData(m)
    amA.reset(ctx)
    n = round(seconds / dt)
    stride = round(0.1 / dt)
    fins = [m.jnt_qposadr[m.joint(j).id] for j in ("left_flap", "left_pitch", "right_flap", "right_pitch")]
    peak_q = peak_corr = peak_fin = 0.0
    com = []
    t0 = time.time()
    for k in range(n):
        ctl(m, d)
        amA.step(m, d, ctx)
        peak_q = max(peak_q, float(np.abs(d.qvel).max()))
        peak_corr = max(peak_corr, float(np.abs(ctx.last_xfrc[:, :3]).max()))
        peak_fin = max(peak_fin, float(np.abs(d.qpos[fins]).max()))
        if (k + 1) % stride == 0:
            com.append(amA.dry_com(d, ctx))
        if not np.isfinite(d.qvel).all():
            break
    wall = time.time() - t0
    com = np.array(com)
    ok = bool(np.isfinite(d.qpos).all() and not np.any(d.warning.number) and k == n - 1)
    return dict(
        case=case,
        delta=delta,
        dt=dt,
        seconds=seconds,
        stable=ok,
        warnings=int(np.sum(d.warning.number)),
        peak_qvel=peak_q,
        peak_correction_force_N=peak_corr,
        peak_fin_angle_deg=float(np.degrees(peak_fin)),
        final_com=com[-1].tolist(),
        com_trace=com.tolist(),
        us_per_step=wall / n * 1e6,
    )


def main():
    out = []
    for case in CASES:
        for delta in (0.0, 0.005):
            r = run(case, delta, 0.004, 120.0)
            print(
                f"120 s {case:24s} delta={delta}: stable {r['stable']} warnings {r['warnings']} peak|qvel| {r['peak_qvel']:.2f} "
                f"peak corr {r['peak_correction_force_N']:.0f} N  fin max {r['peak_fin_angle_deg']:.1f} deg  "
                f"final dry COM {np.round(r['final_com'], 2)}  {r['us_per_step']:.0f} us/step",
                flush=True,
            )
            r.pop("com_trace")
            out.append(r)
    for case in CASES:
        a = run(case, 0.005, 0.004, 12.0)
        b = run(case, 0.005, 0.0005, 12.0)
        ca, cb = np.array(a["com_trace"]), np.array(b["com_trace"])
        dev = float(np.linalg.norm(ca - cb, axis=1).max())
        span = float(np.linalg.norm(cb - cb[0], axis=1).max())
        print(
            f"12 s {case:24s} delta=0.005: max |COM(4ms)-COM(0.5ms)| {dev * 1e3:.1f} mm over a path of up to {span * 1e3:.0f} mm "
            f"from start; final 4ms {np.round(ca[-1], 3)} 0.5ms {np.round(cb[-1], 3)}",
            flush=True,
        )
        out.append(
            dict(
                case=case,
                compare_12s=True,
                max_com_dev_m=dev,
                max_excursion_m=span,
                final_4ms=ca[-1].tolist(),
                final_05ms=cb[-1].tolist(),
            )
        )
    json.dump(out, open(f"{OUT_DIR}/v5_stability.json", "w"), indent=1)


if __name__ == "__main__":
    main()
