"""Check the saved R1 model and results after unpack.py. No archived code is needed."""

import csv
import hashlib
import json
import unittest
from pathlib import Path

import ankle
import checks
import loads
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent


def digest(filename):
    return hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()


def rows(filename):
    with (ROOT / filename).open(newline="") as fp:
        return list(csv.DictReader(fp))


class RevisionTests(unittest.TestCase):
    def test_design(self):
        revision = json.loads((ROOT / "revision.json").read_text())
        cad = json.loads((ROOT / "cad.json").read_text())
        self.assertEqual(digest("input/archived.xml"), revision["original_sha256"])
        self.assertEqual(digest("rex75.xml"), revision["xml_sha256"])
        self.assertEqual(cad["xml_sha256"], revision["xml_sha256"])
        self.assertEqual(digest("rex75.step"), cad["step_sha256"])
        self.assertFalse(cad["overlaps"])
        self.assertIn(revision["xml_sha256"], (ROOT / "viewer.html").read_text())
        model = mj.MjModel.from_xml_path(str(ROOT / "rex75.xml"))
        self.assertEqual(model.nu, 14)
        self.assertAlmostEqual(sum(model.body_mass), revision["mass_kg"])
        for side in ("left", "right"):
            case = model.geom(f"hw_{side}_knee_motor")
            np.testing.assert_allclose(case.pos, model.body(f"{side}_shank").pos, atol=1e-8)
            self.assertEqual(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f"hw_{side}_knee_rod"), -1)

    def test_trajectory_samples(self):
        motion = checks.Check()
        paths = sorted((ROOT / "examples").glob("*.npz"))
        self.assertEqual(len(paths), 2)
        for path in paths:
            with self.subTest(example=path.name), np.load(path) as trace:
                self.assertEqual(str(trace["xml_sha256"]), digest("rex75.xml"))
                q, dt = trace["qpos"], float(trace["dt"])
                self.assertAlmostEqual((len(q) - 1) * dt, 1)
                for _, cols in motion.limbs:
                    links = ankle.solve(q[:, cols])
                    self.assertTrue(links["feasible"].all())
                    np.testing.assert_allclose(
                        np.linalg.norm(links["upper"] - links["lower"], axis=-1),
                        np.broadcast_to(links["lengths"], (len(q), 2)),
                        atol=1e-7,
                    )
                sampled = motion.run(q[::10], np.arange(len(q))[::10] * dt, list(motion.groups), dt)
                for group in sampled["groups"].values():
                    self.assertGreater(group["gap_mm"], 0)
                self.assertGreater(sampled["min_horn_base_or_rod_above_floor_mm"], 0)
                forces = list(loads.loads(path))
                self.assertEqual(len(forces), 4)
                self.assertTrue(all(0 < row["absolute_axial_peak_N"] < row["ideal_pinned_euler_N"] for row in forces))

    def test_ankle_limits(self):
        self.assertEqual(ankle.grid(ankle.FLAT, 0.50, 0.25, 0.005)["infeasible"], 0)
        self.assertGreater(ankle.grid(ankle.FLAT)["infeasible"], 0)

    def test_saved_trials(self):
        count = 0
        for manifest in sorted(ROOT.glob("*_inputs.json")):
            batch = manifest.name.removesuffix("_inputs.json")
            inputs = json.loads(manifest.read_text())
            self.assertEqual(inputs["original"], digest("input/archived.xml"))
            self.assertEqual(inputs["refined"], digest("rex75.xml"))
            episodes = rows(batch + ".csv")
            components = rows(batch + "_loads.csv")
            self.assertEqual(len(components), 28 * len(episodes))
            for row in episodes + components:
                self.assertEqual(row["xml_sha256"], inputs[row["model"]])
            count += len(episodes)
        self.assertEqual(count, 56)
        for batch in ("profile.csv", "profile_brisk.csv"):
            nominal = [row for row in rows(batch) if row["scenario"] == "N"]
            self.assertEqual(len(nominal), 4)
            self.assertTrue(
                all(not row["stage1_failed_terms"] and row["toe_own_swing_ok"] == "True" for row in nominal)
            )
        heavy = [row for row in rows("profile_brisk.csv") if row["scenario"] == "X4high"]
        self.assertEqual(sum(int(row["fell"]) for row in heavy), 4)


if __name__ == "__main__":
    unittest.main()
