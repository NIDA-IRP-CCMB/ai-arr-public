import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ai_arr.ctail_clustering.matched_fits import by_size
from ai_arr.ctail_clustering.matched_readouts import pair_means
from ai_arr.ctail_clustering.producers import ctail_cluster_pair_rmsd
from ai_arr.ctail_clustering.raw_inputs import expected_rows, system_input
from ai_arr.ctail_clustering.raw_workflow import derive_elbows


class CtailBaselineTests(unittest.TestCase):
    def test_canonical_frames_use_original_replica_indices(self):
        for state, total, burn, end in (("basal", 36210, 400, 4020), ("active", 65860, 1000, 7585)):
            with self.subTest(state=state):
                rows = expected_rows(system_input(state))
                np.testing.assert_array_equal(rows[0], [37, burn])
                np.testing.assert_array_equal(rows[-1], [46, end])
                self.assertEqual(rows.shape, (total, 2))

    def test_elbow_leaves_out_the_tae_count_and_highest_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            scan = Path(directory) / "scan.tsv"
            coordinates = ((50, 10.), (100, 8.), (150, 3.), (200, 2.), (300, 1.), (2500, 0.))
            data = pd.DataFrame(
                [(method, "ctail", "mt", k, mean) for method in ("rmsd", "pca") for k, mean in coordinates],
                columns=("method", "segment", "metric", "k", "mean"),
            )
            data.to_csv(scan, sep="\t", index=False)
            self.assertEqual(derive_elbows(scan, 150), {"rmsd": 200, "pca": 200})
            data.loc[(data.method == "rmsd") & (data.k == 100), "mean"] = np.inf
            data.to_csv(scan, sep="\t", index=False)
            with self.assertRaisesRegex(ValueError, "incomplete elbow scan"):
                derive_elbows(scan, 150)

    def test_ranks_use_size_then_first_frame(self):
        raw = np.array([8, 4, -1, 4, 8, 4, 2, 2])
        np.testing.assert_array_equal(by_size(raw), [2, 1, 0, 1, 2, 1, 3, 3])

    def test_pair_readout_matches_explicit_upper_triangle(self):
        ca = np.random.default_rng(4).normal(size=(7, 412, 3)).astype(np.float32)
        indices = np.array([1, 3, 4, 6])
        segments = (("tail", 357, 418), ("middle", 388, 399))
        prepared = ctail_cluster_pair_rmsd.prep(ca[indices], segments)
        frame = np.arange(len(indices))
        block = ctail_cluster_pair_rmsd.pairs(prepared, frame, frame)
        expected = block[:, :2, frame[:, None] < frame[None, :]].mean(axis=2)
        measured = pair_means(ca, indices, segments)
        np.testing.assert_allclose(
            [[measured["mbt_tail"], measured["tt_tail"]],
             [measured["mbt_middle"], measured["tt_middle"]]], expected,
        )
        with self.assertRaisesRegex(ValueError, "at least two frames"):
            pair_means(ca, indices[:1], segments)
