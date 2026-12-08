"""Machine-readable summary of the validation numbers (data for the orchestrator)."""

import json
import os
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "out"
O = f"{OUT_DIR}/"  # noqa: E741
J = lambda n: json.load(open(O + n))  # noqa: E731
t1 = J("t1_bitexact.json")
t2 = J("t2_push.json")
t6 = J("t6_neutral.json")
t7 = J("t7_timing.json")
t8 = J("t8_applied_crosscheck.json")
T = lambda n: J(f"t3_{n}.json")  # noqa: E731
b05, a05, s05 = T("base_sh_0p5"), T("am_sh_sh_0p5"), T("am_sh_sc_0p5")
b4, a4, s4 = T("base_sh_4"), T("am_sh_sh_4"), T("am_sh_sc_4")
s7_4, s7_05 = T("am_s7_sc_4"), T("am_s7_sc_0p5")
pct = lambda a, b: 100 * (a / b - 1)  # noqa: E731
summary = {
    "check1_bitexact": {
        "tf1.0": t1["timestep_factor_1.0"]["all_bitwise"],
        "tf0.125": t1["timestep_factor_0.125"]["all_bitwise"],
    },
    "check2_rigid_added_diag": t2["analytic_diag"],
    "check2_push_rigid_complete": t2["push rigid (joints removed) added_mass=True"],
    "check2_push_rigid_dry": t2["push rigid (joints removed) added_mass=False"],
    "check3_S4_0p5ms": {
        "shipped_straight_m": b05["straight"]["forward_m"],
        "complete_straight_m": a05["straight"]["forward_m"],
        "straight_change_pct": pct(a05["straight"]["forward_m"], b05["straight"]["forward_m"]),
        "shipped_turn_deg": [b05["left"]["yaw_deg"], b05["right"]["yaw_deg"]],
        "complete_turn_deg": [a05["left"]["yaw_deg"], a05["right"]["yaw_deg"]],
        "complete_scaled_turn_deg": [s05["left"]["yaw_deg"], s05["right"]["yaw_deg"]],
        "complete_scaled_straight_m": s05["straight"]["forward_m"],
        "vert_ratio_straight": a05["straight"]["max_vertical_excursion_m"]
        / b05["straight"]["max_vertical_excursion_m"],
        "vert_ratio_turn": a05["left"]["max_vertical_excursion_m"] / b05["left"]["max_vertical_excursion_m"],
        "power_change_pct_straight_mean": pct(a05["straight"]["power_mean_W"], b05["straight"]["power_mean_W"]),
        "power_change_pct_turn_mean": pct(a05["left"]["power_mean_W"], b05["left"]["power_mean_W"]),
        "power_change_pct_straight_last2s": pct(
            a05["straight"]["power_mean_last2_W"], b05["straight"]["power_mean_last2_W"]
        ),
        "power_change_pct_turn_last2s": pct(a05["left"]["power_mean_last2_W"], b05["left"]["power_mean_last2_W"]),
        "flap_peak_pct_straight": 100 * a05["straight"]["flap_peak_Nm"] / 1800,
        "flap_peak_pct_turn": 100 * a05["left"]["flap_peak_Nm"] / 1800,
        "validator_checks_complete_0p5": {
            "locked_fins_stay_at_rest": a05["locked"]["max_com_displacement_m"] < 1e-3,
            "no_fluid_no_propulsion": a05["fluid_off"]["max_com_displacement_m"] < 1e-3,
        },
    },
    "check4_ideal_flow_forward_m": {
        k: T(k)["ideal"]["forward_m"]
        for k in ("ideal_base_0p5", "ideal_am_0p5", "ideal_base_4", "ideal_am_4", "aonly_ideal_0p5")
    },
    "check5_4ms_vs_0p5ms_pct": {
        "shipped_fins_shipped_gains": {
            "straight": pct(a4["straight"]["forward_m"], a05["straight"]["forward_m"]),
            "turn": pct(a4["left"]["yaw_deg"], a05["left"]["yaw_deg"]),
        },
        "shipped_fins_scaled_gains": {
            "straight": pct(s4["straight"]["forward_m"], s05["straight"]["forward_m"]),
            "turn": pct(s4["left"]["yaw_deg"], s05["left"]["yaw_deg"]),
        },
        "S7_fins_scaled_gains": {
            "straight": pct(s7_4["straight"]["forward_m"], s7_05["straight"]["forward_m"]),
            "turn": pct(s7_4["left"]["yaw_deg"], s7_05["left"]["yaw_deg"]),
        },
    },
    "S7_scaled_complete_0p5": {"straight_m": s7_05["straight"]["forward_m"], "turn_deg": s7_05["left"]["yaw_deg"]},
    "check5_long_runs": {
        n[3:-5]: {
            k: J(n)[k] for k in ("ok", "com_disp_m", "mean_power_W", "sat_frac", "constraint_step_frac", "maxima")
        }
        for n in sorted(os.listdir(O))
        if n.startswith("t5_") and n.endswith(".json") and "smoke" not in n
    },
    "check6_neutral": t6,
    "qfrc_applied_crosscheck": t8,
    "timing_us_per_step": t7["us_per_step_best_of_3"],
    "refresh_study_4ms": {
        k: {"straight_m": T(k)["straight"]["forward_m"], "turn_deg": T(k)["left"]["yaw_deg"]}
        for k in (
            "am_sh_sh_4",
            "am_sh_sh_4_r2",
            "am_sh_sh_4_r5",
            "am_sh_sh_4_r25",
            "am_sh_sh_4_r25_freshbias",
            "am_s7_sc_4",
            "am_s7_sc_4_r5",
            "am_s7_sc_4_r25",
        )
    },
}
json.dump(summary, open(O + "summary.json", "w"), indent=1)
print(
    json.dumps(
        {
            k: v
            for k, v in summary.items()
            if k not in ("check5_long_runs", "check6_neutral", "qfrc_applied_crosscheck")
        },
        indent=1,
    )
)
