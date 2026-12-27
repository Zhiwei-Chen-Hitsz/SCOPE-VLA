"""CPU-only tests for the standalone scene. No simulator or robot connection."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from check import MAPPING, ROOT, verify
from scene import camera_pose, load_cases

sys.path.insert(0, str((ROOT / MAPPING).parent))
from mapper import PiperMap


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = verify()
        cls.mapping = PiperMap(cls.cfg)

    def test_reject_missing_or_changed_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "simulation/scene.sha256"
            path.parent.mkdir()
            with self.assertRaises(FileNotFoundError):
                verify(root)
            manifest = (ROOT / "simulation/scene.sha256").read_text(encoding="ascii")
            path.write_text(manifest[65:], encoding="ascii")
            with self.assertRaises(ValueError):
                verify(root)

    def test_reject_modified_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = Path("simulation/scene.sha256")
            (root / manifest).parent.mkdir()
            (root / manifest).write_bytes((ROOT / manifest).read_bytes())
            (root / MAPPING).parent.mkdir(parents=True)
            (root / MAPPING).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify(root)

    def test_mapping(self):
        real = np.zeros((3, 7))
        real[:, 6] = [0, 0.0421, 0.1]
        sim = self.mapping.to_sim(real)
        np.testing.assert_allclose(sim[0, :6], self.cfg["offset_rad"])
        np.testing.assert_allclose(sim[:, 6], real[:, 6])
        np.testing.assert_allclose(sim[:, 7] - sim[:, 8],
                                   [0, 0.03450015297251611, 0.09441894337980822])
        np.testing.assert_allclose(self.mapping.to_real(sim), real)
        sim[1, 7] += 0.0001
        with self.assertRaises(ValueError):
            self.mapping.to_real(sim)
        np.testing.assert_allclose(self.mapping.to_real(sim, actual=True), real)

    def test_case_poses(self):
        for case in load_cases().values():
            q = np.asarray(case["q"])
            np.testing.assert_allclose(self.mapping.to_real(self.mapping.to_sim(q)), q, atol=1e-9)

    def test_invalid_case_list(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cases.jsonl"
            line = (ROOT / "simulation/cases.jsonl").read_text().splitlines()[0]
            for invalid in (line, line + "\n" + line, line.replace('"q": [', '"q": [NaN,')):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    load_cases(path)

    def test_input_checks(self):
        for bad in ([0]*6, [0]*9, [0]*6+[42.1], [0]*6+[-0.001], [np.nan]*7):
            with self.assertRaises(ValueError):
                self.mapping.to_sim(bad)

    def test_cameras(self):
        for name in ("third", "wrist"):
            calib = self.cfg[name]
            xyz, rot = camera_pose(calib, name == "wrist")
            expected = np.array(calib[:3])
            if name == "wrist":
                expected[2] -= 0.0045
            np.testing.assert_allclose(xyz, expected)
            np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(rot), 1)
            self.assertGreater(calib[6], 0)


if __name__ == "__main__":
    unittest.main()
