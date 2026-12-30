import unittest

import numpy as np
import pandas as pd

from ai_arr.conf_analysis.crevice_engagement import (
    classify_clusters,
    clusters_by_size,
    crevice_clusters,
)


def _frames(rows):
    """rows: (label, traj, d_374_307, d_375_255, d_392_244)."""
    table = pd.DataFrame(rows, columns=["label", "traj", "d_374_307", "d_375_255", "d_392_244"])
    return table.label.to_numpy(), table.drop(columns="label")


# Cluster 0: back side, crevice. Cluster 1: front side, up but not crevice.
# Cluster 2: down; its replica-37 frame would make it "up" but only replicas
# 41-43 count. Cluster 3: no frame in replicas 41-43. -1: noise.
LABELS, DISTANCES = _frames([
    (0, 41, 18.0, 25.0, 15.0), (0, 42, 20.0, 27.0, 16.0), (0, 43, 19.0, 26.0, 15.5),
    (1, 41, 30.0, 21.0, 20.0), (1, 42, 30.0, 20.0, 19.0),
    (2, 41, 30.0, 30.0, 25.0), (2, 37, 10.0, 10.0, 10.0),
    (3, 37, 10.0, 10.0, 10.0),
    (-1, 41, 10.0, 10.0, 10.0),
])


class TestCreviceEngagement(unittest.TestCase):
    def test_clusters_by_size_orders_largest_first_with_stable_ties(self):
        self.assertEqual(clusters_by_size(LABELS).tolist(), [0, 1, 2, 3])
        self.assertEqual(clusters_by_size(np.array([5, 2, 2, 5, -1, 7])).tolist(), [2, 5, 7])

    def test_classes_use_means_over_the_figure_replicas(self):
        classes = classify_clusters(LABELS, DISTANCES, clusters_by_size(LABELS)).set_index("cluster")
        self.assertEqual(classes.index.tolist(), [0, 1, 2])  # cluster 3 has no figure frames
        self.assertAlmostEqual(classes.loc[0, "mean_d_374_307"], 19.0)
        self.assertEqual(classes.proximal_up.tolist(), [True, True, False])
        self.assertEqual(classes.back_side.tolist(), [True, False, False])
        self.assertEqual(classes.crevice.tolist(), [True, False, False])

    def test_crevice_clusters_among_the_largest(self):
        self.assertEqual(crevice_clusters(LABELS, DISTANCES), ([0], 4))
        self.assertEqual(crevice_clusters(LABELS, DISTANCES, top=1), ([0], 1))

    def test_distances_must_cover_every_labeled_frame(self):
        with self.assertRaisesRegex(ValueError, "8 distance rows for 9 labeled frames"):
            classify_clusters(LABELS, DISTANCES.iloc[:-1], np.array([0]))


    def test_median_classes_over_every_replica(self):
        # one cluster whose mean is pulled over the 22 A cut by one far frame, while most frames are up
        labels = np.array([0, 0, 0, 0, 0])
        distances = pd.DataFrame({"traj": [37, 38, 41, 42, 43], "d_374_307": [15.0, 16.0, 17.0, 18.0, 90.0],
                                  "d_375_255": [40.0] * 5, "d_392_244": [10.0] * 5})
        mean = classify_clusters(labels, distances, np.array([0])).iloc[0]
        median = classify_clusters(labels, distances, np.array([0]), statistic="median", replicas=None).iloc[0]
        self.assertFalse(mean.crevice)  # mean over 41-43: (17 + 18 + 90) / 3
        self.assertTrue(median.crevice and median.back_side)
        self.assertEqual(median.median_d_374_307, 17.0)
        self.assertEqual((median.q25_d_374_307, median.q75_d_374_307), (16.0, 18.0))
        with self.assertRaises(ValueError):
            classify_clusters(labels, distances, np.array([0]), statistic="mode")

    def test_middle_crevice_selection_and_side(self):
        from ai_arr.conf_analysis.crevice_engagement import TAIL_RESIDUES, select_middle_crevice

        # 0: back, middle residue 391 between two loops, placed; 1: front, placed, but only 380 (proximal-II)
        # between the loops; 2: both proximal distances far (no proximal-up), the side still from the shorter,
        # middle 396 between the loops, placed; 3: back, middle between the loops, main-body RMSD 6.0 A (not placed)
        labels = np.repeat([0, 1, 2, 3], 2)
        distances = pd.DataFrame({"traj": [41] * 8,
                                  "d_374_307": [10.0, 12.0, 30.0, 30.0, 44.0, 44.0, 15.0, 15.0],
                                  "d_375_255": [40.0, 40.0, 12.0, 14.0, 63.0, 64.0, 40.0, 40.0],
                                  "d_392_244": [9.0] * 8})
        classes = classify_clusters(labels, distances, np.arange(4), statistic="median", replicas=None)
        n = TAIL_RESIDUES[1] - TAIL_RESIDUES[0] + 1
        shares = {c: np.zeros(n) for c in range(4)}
        shares[0][391 - 357] = 0.9
        shares[1][380 - 357] = 0.8
        shares[1][391 - 357] = 0.4  # below half of the frames
        shares[2][396 - 357] = 0.6
        shares[3][388 - 357] = 0.5
        body = pd.Series([3.0, 2.0, 5.9, 6.0], index=range(4))
        tail = pd.Series([1.0, 1.0, 3.9, 1.0], index=range(4))
        table = select_middle_crevice(classes, shares, (388, 399), body, tail).set_index("cluster")
        self.assertEqual(table.middle_between_loops.tolist(), [True, False, True, True])
        self.assertEqual(table.middle_placed.tolist(), [True, True, True, False])  # 6.0 A is not below 6 A
        self.assertEqual(table.selected.tolist(), [True, False, True, False])
        self.assertEqual(table.side.tolist(), ["back", "front", "back", "back"])
        self.assertFalse(table.loc[2, "proximal_up"])  # the selection does not use the 22 A rule
        self.assertEqual((table.loc[1, "between_loops_first"], table.loc[1, "between_loops_last"]), (380, 380))
        with self.assertRaisesRegex(ValueError, r"clusters \[3\]"):
            select_middle_crevice(classes, {c: shares[c] for c in range(3)}, (388, 399), body, tail)

    def test_footprint_and_contact_median_residue(self):
        from ai_arr.conf_analysis.crevice_engagement import TAIL_RESIDUES, contact_median_residue, footprint

        shares = np.zeros(TAIL_RESIDUES[1] - TAIL_RESIDUES[0] + 1)
        shares[[390 - 357, 391 - 357, 392 - 357]] = [0.5, 1.0, 0.49]
        self.assertEqual(footprint(shares), [390, 391])  # 0.49 is below half of the frames
        self.assertEqual(contact_median_residue(shares), 391)  # 0.5 of 1.99 before 391, 1.5 through it
        shares[390 - 357] = 1.5
        self.assertEqual(contact_median_residue(shares), 390)
        with self.assertRaises(ValueError):
            contact_median_residue(np.zeros_like(shares))

    def test_contact_frequencies_on_the_fixture(self):
        from pathlib import Path

        from ai_arr.conf_analysis.crevice_engagement import TAIL_RESIDUES, contact_frequencies

        root = Path(__file__).resolve().parents[2]
        frames, shares = contact_frequencies([root / "tests" / "fixtures" / "v2rpp_arr2dp_hmr_rep43_3frames.dcd"],
                                             root / "data" / "v2rpp_arr2dp_proteinonly.pdb")
        self.assertEqual(frames, 3)
        self.assertEqual(len(shares), TAIL_RESIDUES[1] - TAIL_RESIDUES[0] + 1)
        self.assertTrue(((shares >= 0) & (shares <= 1)).all())
        self.assertTrue(np.allclose(shares * 3, np.round(shares * 3)))  # whole frames
        _, between = contact_frequencies([root / "tests" / "fixtures" / "v2rpp_arr2dp_hmr_rep43_3frames.dcd"],
                                         root / "data" / "v2rpp_arr2dp_proteinonly.pdb", min_loops=2,
                                         expected_counts=[3])
        self.assertTrue((between <= shares).all())  # touching two loops implies touching one
        with self.assertRaisesRegex(ValueError, "expected 2 cluster frames, read 3"):
            contact_frequencies([root / "tests" / "fixtures" / "v2rpp_arr2dp_hmr_rep43_3frames.dcd"],
                                root / "data" / "v2rpp_arr2dp_proteinonly.pdb", expected_counts=[2])
        with self.assertRaises(ValueError):
            contact_frequencies([], root / "data" / "v2rpp_arr2dp_proteinonly.pdb", min_loops=4)


if __name__ == "__main__":
    unittest.main()
