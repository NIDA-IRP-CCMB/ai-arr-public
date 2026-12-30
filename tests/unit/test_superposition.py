import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ai_arr.conf_analysis.superposition import align_on_body, kabsch, rmsd_to


class TestSuperposition(unittest.TestCase):
    def setUp(self):
        generator = np.random.default_rng(7)
        self.body = generator.normal(size=(40, 3))
        self.segment = generator.normal(size=(8, 3)) + 5.0
        self.rotation = Rotation.from_euler("xyz", [30, -50, 110], degrees=True).as_matrix()
        self.shift = np.array([3.0, -2.0, 7.5])

    def moved(self, coords):
        return coords @ self.rotation + self.shift

    def test_kabsch_recovers_a_rigid_motion(self):
        R, t, rmsd = kabsch(self.moved(self.body), self.body)
        np.testing.assert_allclose(self.moved(self.body) @ R + t, self.body, atol=1e-10)
        self.assertLess(rmsd, 1e-10)

    def test_segments_follow_their_body(self):
        body = np.stack([self.body, self.moved(self.body)])
        segments = np.stack([self.segment, self.moved(self.segment)])
        aligned = align_on_body(body, segments, self.body)
        np.testing.assert_allclose(aligned[1], self.segment, atol=1e-9)
        np.testing.assert_allclose(rmsd_to(aligned, self.segment), [0.0, 0.0], atol=1e-9)

    def test_a_segment_moved_relative_to_the_body_keeps_its_offset(self):
        displaced = self.segment + np.array([0.0, 0.0, 2.0])
        body = np.stack([self.moved(self.body)])
        aligned = align_on_body(body, np.stack([self.moved(displaced)]), self.body)
        self.assertAlmostEqual(float(rmsd_to(aligned, self.segment)[0]), 2.0, places=9)

    def test_shapes_must_agree(self):
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            align_on_body(np.zeros((2, 40, 3)), np.zeros((3, 8, 3)), self.body)


if __name__ == "__main__":
    unittest.main()
