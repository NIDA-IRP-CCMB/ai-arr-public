"""Three-state prevalence: exact cutoff, weighting, ties, and invalid inputs."""

import unittest

import numpy as np
import pandas as pd

from ai_arr.clustering.polar_core import bridge_state_counts, bridge_state_prevalence


class PolarCorePrevalenceTest(unittest.TestCase):
    def frames(self):
        return pd.DataFrame({"traj": [37] * 6, "frame": list(range(6)),
                             "rank": [0, 0, 1, 1, 1, 1],
                             "d26": [3.0, 4.0, 4.0, 4.0, 4.0, 3.0],
                             "d297": [3.0, 4.0, 4.0, 4.0, 3.0, 4.0]})

    def test_cutoff_three_states_and_single_bridge_identity(self):
        counts = bridge_state_counts(self.frames(), "basal_arr2_hmr").set_index("cluster")
        self.assertEqual(counts.frames.tolist(), [2, 4])
        self.assertEqual(counts.neither_frames.tolist(), [1, 2])
        self.assertEqual(counts.one_frames.tolist(), [0, 2])
        self.assertEqual(counts.both_frames.tolist(), [1, 0])
        self.assertEqual(counts.d26_only_frames.tolist(), [0, 1])
        self.assertEqual(counts.d297_only_frames.tolist(), [0, 1])

    def test_frames_weighted_by_size_clusters_equal_and_half_is_not_majority(self):
        frames = self.frames()
        frames.loc[2, "d26"] = 3.0  # cluster 1 now has 3/4 exactly-one frames
        result = bridge_state_prevalence(bridge_state_counts(frames, "basal_arr2_hmr")).set_index("state")
        self.assertEqual(result.loc["one", "frames"], 3)
        self.assertEqual(result.loc["one", "frame_fraction"], 0.5)
        self.assertEqual(result.loc["one", "majority_clusters"], 1)
        self.assertEqual(result.loc["no_majority", "majority_clusters"], 1)
        self.assertEqual(result.loc["neither", "majority_clusters"], 0)

    def test_invalid_distances_ranks_duplicate_or_missing_frames_fail(self):
        for column, value in (("d26", np.nan), ("d297", np.inf), ("d26", -1),
                              ("rank", -1), ("rank", 0.5)):
            with self.subTest(column=column, value=value):
                frames = self.frames().astype({column: float})
                frames.loc[0, column] = value
                with self.assertRaises(ValueError):
                    bridge_state_counts(frames, "basal_arr2_hmr")
        for frames in (self.frames().iloc[:0], pd.concat([self.frames(), self.frames().iloc[:1]]),
                       self.frames().drop(columns="d26")):
            with self.assertRaises(ValueError):
                bridge_state_counts(frames, "basal_arr2_hmr")

    def test_invalid_count_tables_fail(self):
        counts = bridge_state_counts(self.frames(), "basal_arr2_hmr")
        wrong_total = counts.copy()
        wrong_total.loc[0, "frames"] += 1
        for bad in (counts.iloc[:0], pd.concat([counts, counts.iloc[:1]]), wrong_total,
                    counts.drop(columns="both_frames")):
            with self.assertRaises(ValueError):
                bridge_state_prevalence(bad)


if __name__ == "__main__":
    unittest.main()
