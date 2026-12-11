"""Draw the neutral chassis proposal from the same MJCF used by the motion study.

Run with python validation60/plan.py from the build directory. Requires Matplotlib.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl
import mujoco
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

if __package__:
    from .layout import MODEL, repack
else:
    from layout import MODEL, repack

INK = "#132f43"
MUTED = "#436072"
GRID = "#d7e3e7"
TEAL = "#007c78"
HARDWARE = "#b3c2c9"
PACK = "#FFD99A", "#8a4806"
POWER = "#d2ebdf", "#13654e"
LOGIC = "#d8e9fa", "#205580"
STRUCT = "#dbe3e6", "#415a69"
X4 = "#204665", "#10304e"
X6 = TEAL, "#025c54"
W, H = 14, 12.6


class Chassis:
    """Chassis-frame dimensions at zero joint angles, in mm."""

    def __init__(self, proposed):
        root = ET.parse(MODEL).getroot()
        if proposed:
            repack(root)
        m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.m, self.d = m, d
        self.origin = d.body("chassis").xpos
        self.com = (d.body("chassis").subtree_com - self.origin) * 1000

    def center(self, name):
        return 1000 * (self.d.geom(name).xpos - self.origin)

    def bounds(self, name, axis=1):
        g = self.m.geom(name)
        rot = self.d.geom(name).xmat.reshape(3, 3)
        c = self.center(name)
        if g.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            # Project the generator parallel and the radius normal to the cylinder axis.
            u = np.abs(rot[:, 2])
            dim = u * g.size[1] + np.sqrt(np.maximum(0, 1 - u**2)) * g.size[0]
        else:
            assert g.type[0] == mujoco.mjtGeom.mjGEOM_BOX
            dim = np.abs(rot) @ g.size
        a, b = dim[[0, axis]] * 1000
        return c[0] - a, c[axis] - b, 2 * a, 2 * b

    def block(self, ax, name, label, colors, axis=1, size=10, drive=False):
        x, y, w, h = self.bounds(name, axis)
        face, edge = colors
        ax.add_patch(Rectangle((x, y), w, h, fc=face, ec=edge, lw=1.0, zorder=3))
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            color="white" if drive else edge,
            fontsize=size,
            ha="center",
            va="center",
            weight="bold",
            zorder=4,
            linespacing=1.1,
        )

    def bar(self, ax, name, color=HARDWARE, axis=1, **kw):
        g = self.m.geom(name)
        assert g.type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE
        v = self.d.geom(name).xmat.reshape(3, 3)[:, 2] * g.size[1] * 1000
        c = self.center(name)
        pts = np.array((c - v, c + v))[:, [0, axis]]
        # The projected capsules in this diagram are horizontal or vertical.
        assert np.min(np.abs(v[[0, axis]])) < 0.001
        r = g.size[0] * 1000
        ax.add_patch(
            FancyBboxPatch(
                pts.min(axis=0) - r,
                *np.ptp(pts, axis=0) + 2 * r,
                boxstyle=f"round,pad=0,rounding_size={r}",
                fc=color,
                **kw,
            )
        )


def label(fig, x, y, s, size=11, color=INK, bold=False, **kw):
    fig.text(x / W, 1 - y / H, s, va="center", fontsize=size, color=color, weight="bold" if bold else "normal", **kw)


def divider(fig, y):
    fig.add_artist(Line2D([0.45 / W, 1 - 0.45 / W], [1 - y / H] * 2, transform=fig.transFigure, color=GRID, lw=1.2))


def graph(fig, x, top, width, xlim, ylim, dx, dy, axis):
    height = width * np.ptp(ylim) / np.ptp(xlim)
    ax = fig.add_axes([x / W, 1 - (top + height) / H, width / W, height / H], facecolor="#f9fbfc")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xticks(np.arange(np.ceil(xlim[0] / dx) * dx, xlim[1] + 1, dx))
    ax.set_yticks(np.arange(np.ceil(ylim[0] / dy) * dy, ylim[1] + 1, dy))
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=5)
    ax.grid(color=GRID, linewidth=0.55)
    ax.axhline(0, color="#92a9b4", linewidth=0.8, ls=(0, (4, 4)))
    ax.axvline(0, color="#92a9b4", linewidth=0.8, ls=(0, (4, 4)))
    ax.set_ylabel(axis + "  /  mm", fontsize=10, color=MUTED, labelpad=5)
    for side in ax.spines.values():
        side.set_color(GRID)
    return ax


def plan(fig, proposal, original):
    ax = graph(fig, 1.14, 1.62, 8.43, (-400, 400), (-200, 200), 100, 100, "Left   Y")
    for side in ("left", "right"):
        proposal.bar(ax, f"6061_{side}_rail", ec=MUTED, lw=0.75)
        for leg in ("fore", "hind"):
            prefix = f"{side}_{leg}_"
            proposal.bar(ax, prefix + "sole", color="none", ec=MUTED, lw=1, ls=(0, (3, 2)))
            for part in ("boom", "plate"):
                proposal.block(ax, prefix + part, "", STRUCT)
            for joint, code in (("roll", "R"), ("pitch", "P"), ("flexion", "E" if leg == "fore" else "K")):
                is_x6 = code == "E"
                name = prefix + ("x6_" if is_x6 else "x4_") + joint + "_stator"
                proposal.block(ax, name, code, X6 if is_x6 else X4, drive=True, size=11)
    for name in ("pelvic_crossmember", "shoulder_crossmember"):
        proposal.bar(ax, name, ec=MUTED, lw=0.75)
    for i in (1, 2):
        proposal.block(ax, f"gtech_6s_3300_{i}", "6S", PACK)
    proposal.block(ax, "pilz_relay_contactor_watchdog_radio_rx", "Safety bay\nprovisional", POWER, size=9)
    proposal.block(ax, "power_board_diode_or_precharge_clamp", "Power", POWER, size=8)
    wheelbase = proposal.center("left_fore_sole")[0] - proposal.center("left_hind_sole")[0]
    track = proposal.center("left_fore_sole")[1] - proposal.center("right_fore_sole")[1]
    ax.text(
        0,
        144,
        f"{wheelbase:.0f} mm wheelbase\n{track:.0f} mm track",
        fontsize=10,
        ha="center",
        va="center",
        color=MUTED,
        bbox={"facecolor": "#f9fbfc", "edgecolor": "none", "pad": 3},
    )
    ax.text(0, -150, "Dashed outlines show the four soles", fontsize=9, ha="center", va="center", color=MUTED)
    a, b = "left_fore_x4_roll_stator", "left_fore_x4_pitch_stator"
    roll = proposal.center(a)[0] - original.center(a)[0]
    pitch = original.center(b)[1] - proposal.center(b)[1]
    delta = proposal.center("gtech_6s_3300_1") - original.center("gtech_6s_3300_1")
    _, y, _, height = proposal.bounds("gtech_6s_3300_2")
    gap = proposal.bounds("gtech_6s_3300_1")[1] - (y + height)
    label(fig, 9.94, 1.76, "10 × X4", 13, X4[0], True)
    label(fig, 9.94, 2.06, "R   Hip roll      P   Hip pitch", 10.5)
    label(fig, 9.94, 2.31, "K   Hind knee", 10.5)
    label(fig, 9.94, 2.77, "2 × X6", 13, TEAL, True)
    label(fig, 9.94, 3.07, "E   Fore elbow", 10.5)
    label(fig, 9.94, 3.55, "Drive supports", 11.5, INK, True)
    label(fig, 9.94, 3.84, f"Roll drives shift {roll:.0f} mm toward each end", 10, MUTED)
    label(fig, 9.94, 4.08, "on four booms with end plates.", 10, MUTED)
    label(fig, 9.94, 4.32, f"Pitch drives sit {pitch:.0f} mm farther inboard.", 10, MUTED)
    label(fig, 9.94, 4.82, "Battery pair", 11.5, PACK[1], True)
    label(fig, 9.94, 5.11, f"The two 6S packs move {delta[0]:.0f} mm forward", 10, MUTED)
    label(fig, 9.94, 5.35, f"and {-delta[2]:.1f} mm lower. The gap between", 10, MUTED)
    label(fig, 9.94, 5.59, f"the pack envelopes is {gap:.0f} mm.", 10, MUTED)


def elevation(fig, proposal):
    ax = graph(fig, 1.14, 6.91, 12.40, (-230, 230), (-100, 80), 50, 25, "Up   Z")
    for name, title, color, size in (
        ("gtech_6s_3300_1", "2 × 6S packs\nside by side", PACK, 12),
        ("jetson_orin_nano_super_kit", "Jetson Orin Nano", LOGIC, 11),
        ("teensy41_can_carriers_x2", "Teensy + CAN", LOGIC, 10),
        ("nvme_and_vibration_tray", "", STRUCT, 9),
        ("power_board_diode_or_precharge_clamp", "Power board", POWER, 10),
        ("pilz_relay_contactor_watchdog_radio_rx", "Safety hardware\nfit unresolved", POWER, 11),
        ("orion_jr2", "Orion Jr 2\nbattery management", POWER, 11.5),
        ("dc_dc_rails_and_pack_monitor", "DC–DC", POWER, 10),
        ("audio_and_servo_bus_adapter", "Audio", LOGIC, 9),
        ("io_and_sensor_carriers", "I/O", LOGIC, 9),
        ("reserve_small_parts_est", "Reserve", STRUCT, 9),
        ("drive_bay_blowers_and_ducts", "Blowers", STRUCT, 9),
        ("trunk_imu", "IMU", LOGIC, 8),
        ("hall_and_tap_harness", "Hall", POWER, 8),
        ("oak_d_lite", "OAK-D", LOGIC, 8),
        ("removable_service_tray", "SERVICE TRAY", STRUCT, 8),
    ):
        proposal.block(ax, name, title, color, axis=2, size=size)
    ax.text(-130, -30.5, "NVMe and vibration tray", fontsize=9, ha="center", va="center", color=MUTED)
    ax.text(-199, 66, "REAR", ha="left", va="center", color=MUTED, weight="bold", fontsize=9)
    ax.text(148, 66, "FRONT   →", ha="right", va="center", color=MUTED, weight="bold", fontsize=9)


def main():
    mpl.rcParams["font.family"] = "DejaVu Sans"
    fig = Figure(figsize=(W, H), facecolor="white")
    proposal, original = Chassis(True), Chassis(False)
    label(fig, 0.45, 0.29, "MESOZOIC LABS    /    TRICERATOPS    /    60 CM", 10, TEAL, True)
    label(fig, 0.45, 0.70, "Proposed chassis layout", 23, INK, True)
    label(fig, 13.54, 0.29, "NEUTRAL POSE    /    SIMULATION", 10, MUTED, True, ha="right")
    label(
        fig,
        13.54,
        0.70,
        f"{proposal.m.body_mass.sum():.2f} kg model    ·    Centre of mass {proposal.com[0]:.1f} mm forward of origin",
        11,
        INK,
        ha="right",
    )
    divider(fig, 1.03)
    label(fig, 0.45, 1.31, "01    Plan view", 14, INK, True)
    label(fig, 2.53, 1.32, "Leg drives, supports and lower battery shelf", 11, MUTED)
    label(fig, 13.54, 1.32, "Forward   X  /  mm    →", 10, TEAL, True, ha="right")
    plan(fig, proposal, original)
    divider(fig, 6.32)
    label(fig, 0.45, 6.62, "02    Side view", 14, INK, True)
    label(fig, 2.53, 6.63, "Electronics bay with frame and outer shell removed", 11, MUTED)
    label(fig, 13.54, 6.63, "Forward   X  /  mm    →", 10, TEAL, True, ha="right")
    elevation(fig, proposal)
    label(fig, 0.45, 12.25, "Envelope study only.", 10, INK, True)
    label(
        fig,
        2.24,
        12.25,
        "Dimensions are relative to the chassis origin. Confirm plugs, cable bends, cooling paths and mounts in CAD and on the bench.",
        10,
        MUTED,
    )
    fig.savefig(Path(__file__).with_name("plan.png"), dpi=170)


if __name__ == "__main__":
    main()
