"""Render training history tables and inline the chart pages in a standalone HTML document."""

from __future__ import annotations

import base64
import html
import math
import re
from itertools import groupby
from typing import Any, Mapping, Sequence

from .ledgers import (
    _lr_label,
    _lr_prefixes,
)
from .pages import (
    Page,
)
from .schema import (
    ACTUATOR_FRACTION_COLUMN,
    BAND_PREFIX,
    BAR_KEYS,
    GAIT_LEDGER_PAGE,
    JSON_FILENAME,
    KEY_ACTUATORS,
    LR_PAGE_JOINTS,
    SCHEMA,
)

_CSS = """
:root { --bg:#f9f9f7; --card:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --line:#e1e0d9;
  --accent:#2a78d6; --bad:#d03b3b; color-scheme: light; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#0d0d0d; --card:#1a1a19;
  --ink:#f0efec; --ink2:#c3c2b7; --muted:#898781; --line:#2c2c2a; --accent:#3987e5; --bad:#e66767;
  color-scheme: dark; } }
:root[data-theme="dark"] { --bg:#0d0d0d; --card:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --muted:#898781;
  --line:#2c2c2a; --accent:#3987e5; --bad:#e66767; color-scheme: dark; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1260px; margin:0 auto; padding:24px 16px 48px; }
h1 { font-size:24px; margin:0 0 4px; } h2 { font-size:18px; margin:32px 0 8px; } h3 { font-size:15px; margin:20px 0 6px; }
p, li { color:var(--ink2); max-width:80ch; }
.sub { color:var(--ink2); margin:0 0 16px; }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { text-align:right; padding:4px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }
th:first-child, td:first-child { text-align:left; }
th { color:var(--ink2); font-weight:600; }
.alarm { color:var(--bad); font-weight:600; }
figure { margin:20px 0; background:#ffffff; border:1px solid var(--line); border-radius:8px; padding:8px; }
figure img { max-width:100%; height:auto; display:block; margin:0 auto; }
figcaption { color:#52514e; font-size:13.5px; padding:6px 4px 2px; max-width:110ch; }
code { font-size:12.5px; }
nav a { color:var(--accent); margin-right:12px; font-size:13.5px; }
"""


def _std_order(key: str) -> tuple[int, int, str]:
    """A std column's place: by joint in :data:`KEY_ACTUATORS`' order, right before left."""
    stem = key[len("std_") :]
    joint = next((i for i, k in enumerate(KEY_ACTUATORS) if k in stem), len(KEY_ACTUATORS))
    return joint, 1 if re.match(r"^(l|left)_", stem) else 0, stem


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "–"
        if abs(value) >= 1000 or (value == int(value) and abs(value) >= 1):
            return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:g}"
        return f"{value:.{digits}g}"
    if isinstance(value, int):
        return f"{value:,}"
    return html.escape(str(value))


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


#: The checkpoint table's columns after the counts: ``(row key, header, scale)``; the per-foot ones are added per run.
_TABLE_VALUES: tuple[tuple[str, str, float], ...] = (
    (ACTUATOR_FRACTION_COLUMN, "mean max saturation fraction", 1.0),
    (f"{ACTUATOR_FRACTION_COLUMN}_worst", "max saturation fraction", 1.0),
    ("max_sole_cop_fore_aft", "mean max pad rail", 1.0),
    ("max_sole_cop_fore_aft_worst", "max pad rail", 1.0),
    ("max_sole_tilt_deg", "mean max tilt (deg)", 1.0),
    ("max_sole_tilt_deg_worst", "max tilt (deg)", 1.0),
    ("max_sole_corner_lift_m", "mean max lift (mm)", 1000.0),
    ("max_sole_corner_lift_m_worst", "max lift (mm)", 1000.0),
    ("actuator_force_frac_max", "mean max force fraction", 1.0),
    ("actuator_force_frac_max_worst", "max force fraction", 1.0),
)
_COUNT_HEADERS = {
    "episodes": "episodes",
    "full_horizon": "full horizon",
    "screen_episodes": "screened",
    "clean": "clean",
    "falls": "falls",
    "saturation_episodes": "measured for saturation",
    "saturated": "sat. flags",
    "max_sole_cop_fore_aft_over_bar_n": "pad bar n",
    "max_sole_cop_fore_aft_over_bar": "over pad bar",
    "foot_cop_outside_band_n": "band n",
    "foot_cop_outside_band": "outside band",
    "sole_cop_outside_pad_band_n": "pad band n",
    "sole_cop_outside_pad_band": "outside pad band",
    "max_sole_tilt_deg_over_bar_n": "tilt bar n",
    "max_sole_tilt_deg_over_bar": "over tilt bar",
    "max_sole_corner_lift_m_over_bar_n": "lift bar n",
    "max_sole_corner_lift_m_over_bar": "over lift bar",
}


#: The checkpoint table's head posture and judge columns: ``(row key, header)``, shown where a row has them.
_POSTURE_HEADERS: tuple[tuple[str, str], ...] = (
    ("head_tip_height_mean_m", "mean head tip world z (m)"),
    ("head_tip_height_min_m_worst", "min head tip world z (m)"),
    ("neck_pitch_mean_deg", "mean neck pitch (deg)"),
    ("head_pitch_mean_deg", "mean head pitch (deg)"),
)
_BODY_HEADERS: tuple[tuple[str, str], ...] = (
    ("tail_tip_chord_mean_deg", "tail chord deg"),
    ("legs_work_abs_j", "legs work J"),
)


def _normalization_table(run: Mapping[str, Any]) -> str:
    """The run's normalization drift per checkpoint as HTML (the page's numbers and the three most drifting dims)."""
    record = run.get("obs_normalization")
    if not isinstance(record, Mapping) or not record.get("checkpoints"):
        return ""
    rows = [
        [
            html.escape(str(point.get("name"))),
            _fmt(point.get("timesteps")),
            _fmt(point.get("shift_prev_max")),
            _fmt(point.get("shift_prev_median")),
            _fmt(point.get("scale_prev_max")),
            _fmt(point.get("shift_final_max")),
            _fmt(point.get("bank_change_inf")),
            html.escape(", ".join(f"{d['dim']} {d['shift']:.3g}" for d in point.get("shift_prev_top") or []) or "–"),
        ]
        for point in record["checkpoints"]
    ]
    probe = record.get("probe") or {}
    note = (
        f" The probe's rows equal the pickles cast to float32 at {probe.get('pickle_checks_equal')} of "
        f"{len(probe.get('pickle_checks') or [])} shared steps."
        if probe
        else ""
    )
    return (
        f"<h3>{html.escape(str(run['label']))}: observation normalization drift</h3><p>Observation names: "
        f"{html.escape(str(record.get('labels_source')))}.{html.escape(note)}</p>"
        + _table(
            ["pickle", "step", "shift max", "shift median", "scale max", "from final", "statue row max", "top dims"],
            rows,
        )
    )


def _k3_table(run: Mapping[str, Any]) -> str:
    """The run's judge K3 readout as HTML: the source, each judged checkpoint's falls, K3's checkpoints marked."""
    k3 = run.get("judge_k3")
    if not isinstance(k3, Mapping):
        return ""
    rows = []
    for point in k3.get("checkpoints") or []:
        within = ""
        if point.get("panel_issues"):
            within = "withheld: " + "; ".join(point["panel_issues"])
        elif point.get("k3_slot"):
            within = "; ".join(
                f"{name} {'within' if point.get(key) else 'over'}"
                for name, key in (("joint", "joint_within_bar"), ("own", "own_within_bar"))
            )
        rows.append(
            [
                html.escape(str(point.get("file"))),
                html.escape(str(point.get("judge") or point.get("schema"))),
                _fmt(point.get("timesteps")),
                "K3" if point.get("k3_slot") else "report only",
                f"{point.get('joint_falls')} / {point.get('joint_episodes')}",
                f"{point.get('own_falls')} / {point.get('own_episodes')}",
                html.escape(within or "–"),
            ]
        )
    skipped = "; ".join(f"{entry['file']}: {entry['why']}" for entry in k3.get("skipped") or [])
    parts = [
        f"<h3>{html.escape(str(run['label']))}: judge K3 readout</h3>",
        f"<p>From <code>{html.escape(str(k3.get('source')))}</code>. K3, the stance5 replication judge's criterion "
        f"({html.escape(str(k3.get('criteria_file')))}; the same K3 as stance3's to stance5's): "
        f"{html.escape(str(k3.get('criterion')))}. A readout of the judge's records against K3's bars, never a "
        "verdict: the scorer decides whether a run holds, under the criteria's missing-file and run-handling rules, "
        "which are not applied here. Only verified panels appear on the plots."
        + (f" Skipped: {html.escape(skipped)}." if skipped else "")
        + (f" {html.escape(str(k3['why']))}." if k3.get("why") else "")
        + "</p>",
    ]
    if rows:
        parts.append(
            _table(
                ["judge file", "judge", "checkpoint", "read by", "joint-space falls", "own-sigma falls", "K3 bars"],
                rows,
            )
        )
    return "".join(parts)


def _fmt_named(counts: Any) -> str:
    """A ``flagged_actuators`` entry as table text: ``tail_3_pitch_act + 5; r_ankle_act - 1``, ``none`` or ``–``."""
    if not isinstance(counts, Mapping):
        return "–"
    if not counts:
        return "none"
    return html.escape("; ".join(f"{label} {count}" for label, count in counts.items()))


def _robot_health_table(run: Mapping[str, Any]) -> str:
    """Start a separate set of comparison tables when the hardware profile changes."""
    sections = [f"<h3>{html.escape(str(run['label']))}</h3>"]
    for digest, panels in groupby(run["robot_health"][-6:], key=lambda row: row.get("hardware_digest")):
        if digest:
            sections.append(f"<p>Hardware profile <code>{_fmt(digest)}</code></p>")
        else:
            sections.append("<p>Hardware profile unavailable or predates profile tracking.</p>")
        sections.append(_robot_profile_tables(list(panels)))
    return "".join(sections)


def _robot_profile_tables(panels: Sequence[Mapping[str, Any]]) -> str:
    """Show the drive with the worst limit exposure and the highest RMS drive separately."""
    drive_fields = {
        "actuator": "worst drive",
        "episode": "episode",
        "outcome": "outcome",
        "family": "command",
        "speed_band": "speed band (m/s)",
        "peak_fraction": "peak / cap",
        "first_near_limit_s": "first hit (s)",
        "near_limit_ms": "near limit (ms)",
        "longest_near_limit_ms": "longest (ms)",
    }
    headers = ["step", "measured / total", "affected", *drive_fields.values(), "highest RMS drive", "RMS (N·m)"]
    rows = []
    for panel in panels:
        worst = panel.get("worst") or {}
        rows.append(
            [
                _fmt(panel["timesteps"]),
                f"{_fmt(panel['measured'])} / {_fmt(panel['episodes'])}",
                _fmt(panel["affected"]) if panel["measured"] else "unavailable",
                *[_fmt(worst.get(field)) for field in drive_fields],
                _fmt(panel.get("rms_actuator")),
                _fmt(panel.get("peak_rms_nm")),
            ]
        )
    return (
        _table(headers, rows) + _robot_load_table(panels) + _robot_reference_table(panels) + _robot_power_table(panels)
    )


def _robot_extreme(entry: Mapping[str, Any] | None, *, percent: bool = False) -> str:
    """Keep the source episode and component alongside each independent extreme."""
    if not entry or entry.get("value") is None:
        return "unknown"
    value = entry["value"]
    number = _fmt(value * 100) + "%" if percent else _fmt(value)
    return f"{number}<br><small>{_fmt(entry['name'])} · ep. {_fmt(entry['episode'])}</small>"


def _robot_load_table(panels: Sequence[Mapping[str, Any]]) -> str:
    """Name the component and episode separately for each extreme, keeping absent ratings unknown."""
    if not any(panel.get("loads") for panel in panels):
        return ""
    fields = {
        "demand_peak_nm": "peak demand (N·m)",
        "simulation_headroom": "simulation headroom",
        "motoring_headroom": "motoring headroom (provisional)",
        "rolling_1s_rms_nm": "1 s RMS (N·m)",
        "rolling_1s_headroom": "1 s headroom (provisional)",
        "rolling_5s_rms_nm": "5 s RMS (N·m)",
        "rolling_5s_headroom": "5 s headroom (provisional)",
        "min_travel_deg": "nearest stop (°)",
        "peak_stop_nm": "peak stop torque (N·m)",
        "pushrod_peak_n": "pushrod (N)",
        "bearing_radial_peak_n": "radial bearing load (N)",
        "bending_peak_nm": "bending (N·m)",
        "part_headroom": "part headroom",
    }
    headers = ["step", *fields.values(), "outside speed curve", "measured rows", "rated / measured part rows"]
    rows = []
    for panel in panels:
        loads = panel.get("loads") or {}
        cells = [_fmt(panel["timesteps"])]
        cells.extend(_robot_extreme(loads.get(key), percent=key.endswith("_headroom")) for key in fields)
        count = loads.get("motoring_out_of_range")
        cells.append(_fmt(count) if count is not None else "unknown")
        cells.append(f"{_fmt(loads.get('drives_measured'))} drives<br>{_fmt(loads.get('joints_measured'))} joints")
        cells.append(f"{_fmt(loads.get('parts_rated'))} / {_fmt(loads.get('parts_measured'))}")
        rows.append(cells)
    return (
        "<h4>Drive and part margins</h4><p>Each column shows its own worst case. Negative simulation headroom "
        "means demand exceeded the active cap. The 1 s and 5 s comparisons use provisional continuous ratings. "
        "Part loads are estimates. See the part ledger for geometry and load assumptions. "
        "Part headroom requires a matching load rating. Unknown means a measurement, complete window or rating "
        "was unavailable. These estimates cannot establish hardware safety.</p>" + _table(headers, rows)
    )


def _robot_reference_table(panels: Sequence[Mapping[str, Any]]) -> str:
    """Separate the vendor scenario from estimates based on bench calibration."""
    fields = {
        "reference_copper_mean_w": "mean copper loss (W)",
        "reference_phase_rms_a": "phase RMS (A)",
        "reference_above_rated_speed_ms": "above rated speed (ms)",
    }
    rows = []
    for panel in panels:
        loads = panel.get("loads") or {}
        if any(loads.get(key) for key in fields):
            rows.append([_fmt(panel["timesteps"]), *[_robot_extreme(loads.get(key)) for key in fields]])
    if not rows:
        return ""
    return (
        "<h4>Vendor datasheet scenario (provisional)</h4><p>Approximate values for screening only. "
        "Hardware estimates require independent bench calibration.</p>" + _table(["step", *fields.values()], rows)
    )


def _robot_power_table(panels: Sequence[Mapping[str, Any]]) -> str:
    """Show electrical and thermal estimates only for runs that report their coverage."""
    if not any(panel.get("power") for panel in panels):
        return ""
    fields = {
        "peak_bus_a": "peak discharge (A)",
        "peak_regen_a": "peak regen (A)",
        "peak_sag_v": "peak sag (V)",
        "energy_wh": "max net energy per episode (Wh)",
        "phase_peak_a": "peak phase (A)",
        "case_peak_c": "peak case (°C)",
        "case_headroom_c": "case headroom (°C)",
        "winding_peak_c": "peak winding (°C)",
        "winding_headroom_c": "winding headroom (°C)",
    }
    headers = ["step", "status", "profile", "bus episodes / total", "drive rows", *fields.values()]
    rows = []
    for panel in panels:
        power = panel.get("power") or {}
        status = _fmt(power.get("status") or "unknown")
        if reason := power.get("reason"):
            status += f"<br><small>{_fmt(reason)}</small>"
        profile = power.get("profile_id") or "unknown"
        coverage = "<br>".join(
            f"{_fmt(power.get(key))} {label}"
            for key, label in (("drives_measured", "phase"), ("case_measured", "case"), ("winding_measured", "winding"))
        )
        rows.append(
            [
                _fmt(panel["timesteps"]),
                status,
                f'<abbr title="{_fmt(profile)}">{_fmt(profile[:12])}…</abbr>' if len(profile) > 12 else _fmt(profile),
                f"{_fmt(power.get('bus_measured'))} / {_fmt(panel['episodes'])}",
                coverage,
                *[_robot_extreme(power.get(key)) for key in fields],
            ]
        )
    return (
        "<h4>Power and temperature</h4><p>Estimates use simulated loads and require bench calibration. "
        "Each episode starts at ambient temperature. Negative headroom means the estimated temperature "
        "exceeded the limit. Unknown values lack calibration, measurements or limits. "
        "Bus estimates come from <code>eval_robot_power.csv</code>.</p>" + _table(headers, rows)
    )


def render_html(document: Mapping[str, Any], pages: Sequence[Page], *, json_name: str = JSON_FILENAME) -> str:
    """A self-contained HTML page: the runs, their checkpoint tables, the notes and every page as a base64 PNG."""
    runs = document["runs"]
    title = str(document["title"])
    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{html.escape(title)}</title>",
        f"<style>{_CSS}</style></head><body><main>",
        f"<h1>{html.escape(title)}</h1>",
        '<p class="sub">Training history read back from each stage directory\'s ledgers '
        "(eval_episodes.csv, train_episodes.csv, stage_config.json, progress.json, plant_identity.json, checkpoint files)"
        + (", and the judge files named per run (--judged)" if any(run.get("judge_k3") for run in runs) else "")
        + ". "
        f"Report only: nothing reads this page back. Generated {html.escape(document['generated_at'])}; the numbers "
        f"are in <code>{html.escape(json_name)}</code> ({html.escape(SCHEMA)}).</p>",
        "<nav>" + "".join(f'<a href="#{p.name}">{html.escape(p.title)}</a>' for p in pages) + "</nav>",
        "<h2>Runs</h2>",
    ]
    rows = []
    for run in runs:
        sat = run.get("saturation") or {}
        alarm = sat.get("first_alarm_at")
        measured = any(value is not None for value in run["evaluations"].get("saturated", []))
        named = ((sat.get("runs") or [{}])[0] or {}).get("named")
        rows.append(
            [
                html.escape(str(run["label"])),
                html.escape(str(run.get("group") or "")),
                html.escape(str((run.get("model") or {}).get("display") or "–")),
                _fmt((run.get("body_layout") or {}).get("root_body")),
                _fmt(run.get("horizon_steps")),
                _fmt(run.get("control_dt_s")),
                _fmt(run.get("horizon_s")),
                _fmt(run.get("settle_steps")),
                _fmt(run.get("seed")),
                html.escape(str(run.get("status") or "unknown")),
                _fmt((run["evaluations"].get("timesteps") or [None])[-1]),
                _fmt(run.get("final_step")),
                html.escape(", ".join(str(n) for n in run.get("episodes_per_evaluation") or []) or "–"),
                _fmt(sat.get("first_saturated_episode_at")),
                _fmt(sat.get("first_flagged_at")),
                (
                    f'<span class="alarm">{_fmt(alarm)}{f" ({html.escape(named)})" if named else ""}</span>'
                    if alarm is not None
                    else "none"
                    if measured
                    else "unmeasured"
                ),
                "yes" if run.get("band_active") else "no",
            ]
        )
    parts.append(
        _table(
            [
                "run",
                "group",
                "model",
                "root body",
                "horizon (steps)",
                "control step (s)",
                "horizon (s)",
                "window start (step)",
                "seed",
                "status",
                "last evaluation",
                "final",
                "episodes per evaluation",
                "first saturated episode",
                "first flagged evaluation",
                "saturation alarm",
                "CoP band paid",
            ],
            rows,
        )
    )
    parts.append(
        "<p>Stage directories: "
        + "; ".join(
            f"<code>{html.escape(str(run['label']))}</code> = <code>{html.escape(run['stage_dir'])}</code>"
            for run in runs
        )
        + f". Marked checkpoints (J): {', '.join(f'{s:,}' for s in document['marks']['resolved']) or 'none'}.</p>"
    )
    parts.append("<h2>At the marked, best and last checkpoints</h2>")
    parts.append(
        "<p>Counts come from the in-training screen at the exact step shown. These describe the policy "
        "evaluated before the update. Matching steps alone do not verify a saved policy and normalizer pair. "
        "A dash means that no measurement was available. "
        "The independent judge results appear in their own table when supplied. "
        "The columns <i>over pad bar</i>, "
        "<i>over tilt bar</i> and <i>over lift bar</i> count full-horizon episodes whose own rail value exceeds the "
        "stage's bar; <i>outside band</i> and <i>outside pad band</i> count full-horizon episodes with either foot's "
        "window-mean CoP outside the band's edges; <i>flagged by actuator</i> counts the saturation-flagged episodes by "
        "the actuator each names and its sign (+ every saturated step positive, - negative, +/- both). "
        "For each full-horizon episode we take the maximum over measured feet or actuators. "
        "Mean max averages these values across episodes. Max gives the largest episode value. "
        "CoP in half-lengths (+ toe), tilt in degrees, lift in mm, left minus right in degrees (hip roll: each leg "
        "+ abduction), the head tip in m (its window mean, and the lowest episode's window minimum), the neck and "
        "head pitch in degrees (+ nose down), std in action units for the matching checkpoint.</p>"
    )
    for run in runs:
        table = run.get("checkpoint_table") or []
        if not table:
            continue
        feet = run.get("feet") or []
        present = {key for row in table for key in row}
        cols: list[tuple[str, str, float]] = [
            (key, header, 1.0) for key, header in _COUNT_HEADERS.items() if key in present
        ]
        cols += [("flagged_actuators", "flagged by actuator", 1.0)] if "flagged_actuators" in present else []
        cols += [(key, header, scale) for key, header, scale in _TABLE_VALUES if key in present]
        for suffix, label in (
            ("foot_cop_fore_aft", "foot CoP"),
            ("sole_cop_fore_aft", "pad CoP"),
            ("floor_load_share", "load share"),
            ("floor_duty", "floor duty"),
        ):
            cols += [(f"{f}_{suffix}", f"{label} {f}", 1.0) for f in feet if f"{f}_{suffix}" in present]
        if "floor_load_imbalance" in present:
            cols.append(("floor_load_imbalance", "load imbalance", 1.0))
        for prefix in _lr_prefixes(run.get("left_minus_right_columns") or {}):
            for joint in LR_PAGE_JOINTS:
                field = f"{prefix or 'l_minus_r_'}{joint}_deg"
                if field in present:
                    cols.append((field, f"{_lr_label(prefix)}L-R {joint.replace('_', ' ')}", 1.0))
        cols += [(key, header, 1.0) for key, header in _POSTURE_HEADERS if key in present]
        cols += [(key, header, 1.0) for key, header in _BODY_HEADERS if key in present]
        std_cols = sorted(
            {k for row in table for k in row if k.startswith("std_") and k != "std_checkpoint"}, key=_std_order
        )
        headers = ["at", "in-training screen step"] + [c[1] for c in cols] + [k[4:] + " std" for k in std_cols]
        body = []
        for row in table:
            cells = [
                html.escape(row["at"]),
                html.escape(row["note"]) if "note" in row else _fmt(row["evaluation_timesteps"]),
            ]
            for key, _, scale in cols:
                value = row.get(key)
                if key == "flagged_actuators":
                    cells.append(_fmt_named(value))
                    continue
                cells.append(_fmt(value * scale if isinstance(value, (int, float)) else value))
            cells += [_fmt(row.get(k)) for k in std_cols]
            body.append(cells)
        parts.append(f"<h3>{html.escape(str(run['label']))}</h3>")
        parts.append(_table(headers, body))
    parts += [_k3_table(run) for run in runs if run.get("judge_k3")]
    parts += [_normalization_table(run) for run in runs]
    parts.append(
        "<h2>Gait ledger</h2><p>From the same full-horizon episodes, over each run's last evaluations (page "
        f"<code>{GAIT_LEDGER_PAGE}</code>; every number in the JSON's <code>gait_ledger</code>). Report only: no gate "
        "reads it, and each flag's bar is a choice, not validated.</p>"
    )
    for run in runs:
        ledger = run.get("gait_ledger") or {}
        items = "".join(f"<li>{html.escape(str(line))}</li>" for line in ledger.get("lines") or [])
        parts.append(f"<h3>{html.escape(str(run['label']))}</h3><ul>{items or '<li>none</li>'}</ul>")
    robot_runs = [run for run in runs if run.get("robot_health")]
    if robot_runs:
        parts.append(
            "<h2>Robot drive loads</h2><p>The last six evaluations include startup and early terminations. "
            "Affected episodes reached at least 99% of a simulated drive limit on a physics step. "
            "The worst drive had the longest uninterrupted exposure in a single episode. "
            "The JSON contains the full history from <code>eval_robot_health.csv</code> and any joint "
            "and part ledgers.</p>"
        )
        parts.extend(_robot_health_table(run) for run in robot_runs)
    parts.append("<h2>What these pages do not show</h2><ul>")
    parts += [f"<li>{html.escape(note)}</li>" for note in document["not_recorded"]]
    parts.append("</ul><h2>How the numbers are reduced</h2><ul>")
    parts += [
        f"<li><b>{html.escape(key)}</b>: {html.escape(str(value))}</li>" for key, value in document["rules"].items()
    ]
    parts.append("</ul>")
    bars_rows = []
    for run in runs:
        bars = run.get("bars") or {}
        band = run.get("band") or {}
        bars_rows.append(
            [html.escape(str(run["label"]))]
            + [_fmt(bars.get(k)) for k in BAR_KEYS]
            + [_fmt(band.get(f"{BAND_PREFIX}{k}")) for k in ("weight", "lower", "upper", "pad_lower", "pad_upper")]
            + [html.escape(str(run.get("band_edges_source") or "none"))]
        )
    parts.append("<h3>Declared bars (stage_config.json curriculum) and the CoP band (reward_weights)</h3>")
    parts.append(
        _table(
            [
                "run",
                *BAR_KEYS,
                "band weight",
                "band lower",
                "band upper",
                "pad band lower",
                "pad band upper",
                "edges counted",
            ],
            bars_rows,
        )
    )
    plant_rows = []
    for run in runs:
        plant = run.get("plant") or {}
        names = (run.get("policy_std") or {}).get("actuator_names_source") or "–"
        plant_rows.append(
            f"<li><code>{html.escape(str(run['label']))}</code>: plant {html.escape(str(plant.get('status')))}"
            + (f" ({html.escape(str(plant['why']))})" if plant.get("why") else "")
            + f"; actuator names: {html.escape(str(names))}</li>"
        )
    parts.append("<h3>Plant and actuator names</h3><ul>" + "".join(plant_rows) + "</ul>")
    absent_rows = [
        f"<li><code>{html.escape(str(run['label']))}</code>: {html.escape('; '.join(run.get('absent') or []) or 'nothing')}"
        + (f' <span class="alarm">errors: {html.escape("; ".join(run["errors"]))}</span>' if run.get("errors") else "")
        + "</li>"
        for run in runs
    ]
    parts.append("<h3>Absent from these files</h3><ul>" + "".join(absent_rows) + "</ul>")
    parts.append("<h2>Pages</h2>")
    for page in pages:
        encoded = base64.b64encode(page.png).decode("ascii")
        parts.append(
            f'<figure id="{page.name}"><img alt="{html.escape(page.title)}" src="data:image/png;base64,{encoded}">'
            f"<figcaption><b>{html.escape(page.title)}.</b> {html.escape(page.caption)}</figcaption></figure>"
        )
    parts.append("</main></body></html>")
    return "\n".join(parts)
