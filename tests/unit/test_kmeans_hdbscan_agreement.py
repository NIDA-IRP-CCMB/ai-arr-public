import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.analysis.v2rpp_arr2_hmr.kmeans_hdbscan_agreement import agreement


class KmeansHdbscanAgreementTest(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.assignments = folder / "assignments.csv"
        self.frames = pd.DataFrame({
            "traj": [41] * 6,
            "frame": range(6),
            "HDBSCAN": [0, 0, 0, 1, 1, -1],
            "HDBSCAN_rank": [0, 0, 0, 1, 1, -1],
            "KMeans": [0, 0, 0, 1, 1, 0],
        })

    def test_ari_and_jaccard_use_their_respective_frame_populations(self):
        self.frames.to_csv(self.assignments, index=False)
        result = agreement(self.assignments)
        self.assertEqual(result["Adjusted Rand index, clustered frames"], 1.0)
        self.assertLess(result["Adjusted Rand index, all frames"], 1.0)
        self.assertEqual(result["Analyzed clusters"], 2)
        self.assertEqual(result["Median best-match Jaccard index"], 0.875)

    def test_duplicate_frame_identities_fail(self):
        self.frames.loc[1, "frame"] = 0
        self.frames.to_csv(self.assignments, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate frame identities"):
            agreement(self.assignments)
