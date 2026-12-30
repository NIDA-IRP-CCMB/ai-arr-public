import os
import tempfile
import unittest
from pathlib import Path

import torch

from ai_arr.core.trajectory_dataset import ResidueTokenDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TestThreeFrameTrajectoryFixture(unittest.TestCase):
    def test_fixture_trajectory_loading(self):
        dcd_path = str(
            PROJECT_ROOT
            / "tests"
            / "fixtures"
            / "v2rpp_arr2dp_hmr_rep43_3frames.dcd"
        )
        pdb_path = str(PROJECT_ROOT / "data" / "v2rpp_arr2dp_proteinonly.pdb")

        self.assertTrue(os.path.isfile(dcd_path), dcd_path)
        self.assertTrue(os.path.isfile(pdb_path), pdb_path)

        with tempfile.TemporaryDirectory() as cache_dir:
            dataset = ResidueTokenDataset(
                dcd_path=dcd_path,
                pdb_path=pdb_path,
                cache_dir=cache_dir,
            )
            cached_dataset = ResidueTokenDataset(
                dcd_path=dcd_path,
                pdb_path=pdb_path,
                cache_dir=cache_dir,
            )

        self.assertEqual(dataset.trajectory.coordinates.shape, (3, 418, 3))
        self.assertEqual(len(dataset), 3)
        self.assertFalse(dataset.cache_hit)
        self.assertTrue(cached_dataset.cache_hit)
        self.assertEqual(dataset.cache_fingerprint, cached_dataset.cache_fingerprint)
        torch.testing.assert_close(
            dataset[0][0],
            cached_dataset[0][0],
            rtol=0,
            atol=0,
        )


if __name__ == "__main__":
    unittest.main()
