"""Collect all outputs into the numbers used in REPORT.md."""

import glob
import json
import os
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "out"
O = f"{OUT_DIR}/"  # noqa: E741


def J(n):
    p = O + n
    return json.load(open(p)) if os.path.exists(p) else None


def tri(n):
    return J(f"t3_{n}.json")


def pct(a, b):
    return 100 * (a / b - 1)


print("== S4 / trials (forward m, yaw deg, vert exc m, power W mean / last2 / pos, flap peak % of 1800)")
for n in (
    "base_sh_4",
    "am_sh_sh_4",
    "am_sh_sc_4",
    "base_sh_0p5",
    "am_sh_sh_0p5",
    "am_sh_sc_0p5",
    "base_s7_4",
    "base_s7_0p5",
    "am_s7_sc_4",
    "am_s7_sc_0p5",
    "am_sh_sh_4_r25",
    "am_s7_sc_4_r25",
    "am_sh_sh_eul0p25",
    "am_sh_sc_eul0p25",
    "aonly_sh_sh_0p5",
):
    r = tri(n)
    if r is None:
        print(n, "missing")
        continue
    s = r.get("straight")
    l = r.get("left")  # noqa: E741
    rt = r.get("right")

    def f(x, k):
        return x[k] if x else float("nan")

    print(
        f"{n:18s} straight {f(s, 'forward_m'):.3f} m vert {f(s, 'max_vertical_excursion_m'):.3f} P {f(s, 'power_mean_W'):.0f}/{f(s, 'power_mean_last2_W'):.0f}/{f(s, 'power_pos_mean_W'):.0f} flap {100 * f(s, 'flap_peak_Nm') / 1800:.1f}% | "
        f"left {f(l, 'yaw_deg'):+.2f} deg fwd {f(l, 'forward_m'):.3f} lat {f(l, 'lateral_m'):.3f} vert {f(l, 'max_vertical_excursion_m'):.3f} P {f(l, 'power_mean_W'):.0f}/{f(l, 'power_mean_last2_W'):.0f}/{f(l, 'power_pos_mean_W'):.0f} flap {100 * f(l, 'flap_peak_Nm') / 1800:.1f}% | right {f(rt, 'yaw_deg'):+.2f}"
        + (
            f" | locked {r['locked']['max_com_displacement_m']:.1e} fluid_off {r['fluid_off']['max_com_displacement_m'] * 1000:.2f} mm"
            if "locked" in r
            else ""
        )
    )
for b, a in (("base_sh_0p5", "am_sh_sh_0p5"), ("base_sh_4", "am_sh_sh_4"), ("base_sh_0p5", "am_sh_sc_0p5")):
    B, A = tri(b), tri(a)
    if B and A:
        print(
            f"{a} vs {b}: straight {pct(A['straight']['forward_m'], B['straight']['forward_m']):+.1f}%  vert ratio {A['straight']['max_vertical_excursion_m'] / B['straight']['max_vertical_excursion_m']:.2f} / turn {A['left']['max_vertical_excursion_m'] / B['left']['max_vertical_excursion_m']:.2f}  "
            f"power straight {pct(A['straight']['power_mean_W'], B['straight']['power_mean_W']):+.1f}% (last2 {pct(A['straight']['power_mean_last2_W'], B['straight']['power_mean_last2_W']):+.1f}%, pos {pct(A['straight']['power_pos_mean_W'], B['straight']['power_pos_mean_W']):+.1f}%) "
            f"turn {pct(A['left']['power_mean_W'], B['left']['power_mean_W']):+.1f}% (last2 {pct(A['left']['power_mean_last2_W'], B['left']['power_mean_last2_W']):+.1f}%, pos {pct(A['left']['power_pos_mean_W'], B['left']['power_pos_mean_W']):+.1f}%)"
        )
for a, b in (
    ("am_sh_sh_4", "am_sh_sh_0p5"),
    ("am_sh_sc_4", "am_sh_sc_0p5"),
    ("am_s7_sc_4", "am_s7_sc_0p5"),
    ("am_sh_sh_eul0p25", "am_sh_sh_0p5"),
    ("am_sh_sc_eul0p25", "am_sh_sc_0p5"),
    ("am_sh_sh_4_r25", "am_sh_sh_4"),
    ("am_s7_sc_4_r25", "am_s7_sc_4"),
    ("base_sh_4", "base_sh_0p5"),
):
    A, B = tri(a), tri(b)
    if A and B:
        print(
            f"{a} vs {b}: straight {pct(A['straight']['forward_m'], B['straight']['forward_m']):+.2f}%  turn {pct(A['left']['yaw_deg'], B['left']['yaw_deg']):+.2f}%  turn fwd {pct(A['left']['forward_m'], B['left']['forward_m']):+.2f}%"
        )
print("== ideal flow (straight stroke, drag/lift/viscosity off): CoM forward at 2..12 s")
for n in ("ideal_base_4", "ideal_am_4", "ideal_base_0p5", "ideal_am_0p5", "aonly_ideal_0p5"):
    r = tri(n)
    if r:
        print(
            f"{n:16s}",
            " ".join(f"{x:+.3f}" for x in r["ideal"]["forward_at_2s_m"]),
            f"final {r['ideal']['forward_m']:+.3f}",
        )
print("== t5 long runs")
for p in sorted(glob.glob(O + "t5_*.json")):
    r = json.load(open(p))
    mx = r["maxima"]
    print(
        f"{r['name']:22s} ok {r['ok']} t {r['time']:.1f} com {[round(x, 2) for x in r['com_disp_m']]} P {r['mean_power_W']:.0f} sat {r['sat_frac']:.2f} cons {r['constraint_step_frac']:.3f} "
        f"max fin qvel {mx['fin_qvel']:.2f} arm qvel {mx['arm_qvel']:.2f} mantle w {mx['mantle_w']:.2f} com v {mx['com_speed']:.2f} fin ang {mx['fin_angle_deg']:.1f} tilt {mx['tilt_deg']:.1f} |dz| {mx['abs_dz']:.2f} us/step {r['us_per_step']:.0f}"
    )
