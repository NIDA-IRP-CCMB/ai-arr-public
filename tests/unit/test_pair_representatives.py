import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ai_arr.clustering.decoupling import group_leaders, pair_representatives, run_pooled


def _pooled(body: dict, tail: dict) -> dict:
    return {key: pd.DataFrame({"cluster": range(len(body[key])), "mean_tail_align_A": tail[key],
                               "mean_body_align_A": body[key]}) for key in body}


# ten clusters; the lowest 20% of each segment is two clusters
BODY = {"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "b": [20.0, 30.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]}
TAIL = {"a": [1.0, 3.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "b": [1.0] * 10}


class PairRepresentativesTest(unittest.TestCase):
    def test_ranks_eligible_clusters_by_contrast(self):
        table = pair_representatives(_pooled(BODY, TAIL), [("a", "b")], min_contrast=0.0)
        # clusters 0 and 1 are the lowest 20% of a, pass the rule, and have b above its median
        self.assertEqual(list(table.cluster), [0, 1])  # a lower by a larger standardized step than b higher
        self.assertEqual(list(table["rank"]), [1, 2])
        self.assertTrue((table.n_eligible == 2).all())
        self.assertGreater(table.contrast.iloc[0], table.contrast.iloc[1])

    def test_low_segment_must_pass_the_deposited_rule(self):
        tail = {**TAIL, "a": [12.0, 3.9] + TAIL["a"][2:]}  # cluster 0: low quantile but fails the rule
        table = pair_representatives(_pooled(BODY, tail), [("a", "b")], min_contrast=0.0)
        self.assertEqual(list(table.cluster), [1])

    def test_contrast_below_the_minimum_is_not_eligible(self):
        contrasts = pair_representatives(_pooled(BODY, TAIL), [("a", "b")], min_contrast=0.0).contrast
        cut = float(contrasts.mean())  # between the two eligible contrasts
        table = pair_representatives(_pooled(BODY, TAIL), [("a", "b")], min_contrast=cut)
        self.assertEqual(list(table.cluster), [0])
        self.assertTrue((table.contrast >= cut).all())
        self.assertIn("high_tail_A", table.columns)

    def test_high_segment_must_fail_the_deposited_rule(self):
        body = {**BODY, "b": [9.0, 30.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]}
        table = pair_representatives(_pooled(body, TAIL), [("a", "b")], min_contrast=0.0)
        # cluster 0: b = 9 A is above the median (5.5 A) but passes the rule (tail 1 A), so b is not high
        self.assertEqual(list(table.cluster), [1])

    def test_situation_without_representative_has_no_rows(self):
        table = pair_representatives(_pooled(BODY, TAIL), [("b", "a")], min_contrast=0.0)
        # the lowest 20% of b (clusters 2 and 3) have a below its median
        self.assertTrue(table.empty)

    def test_rejects_missing_rmsds_and_invalid_situations(self):
        body = {**BODY, "a": [float("nan")] + BODY["a"][1:]}
        with self.assertRaises(ValueError):
            pair_representatives(_pooled(body, TAIL), [("a", "b")])
        with self.assertRaises(ValueError):
            pair_representatives(_pooled(BODY, TAIL), [("a", "a")])


class GroupLeadersTest(unittest.TestCase):
    TABLE = pd.DataFrame({"low_segment": ["d1", "d2", "d2", "d2", "p"], "high_segment": ["p", "p", "p", "p", "d1"],
                          "rank": [1, 1, 2, 3, 1], "cluster": [51, 51, 6, 33, 22],
                          "contrast": [2.75, 3.63, 3.04, 2.78, 4.80]})

    def test_orders_clusters_by_their_largest_contrast_within_the_group(self):
        chosen = group_leaders(self.TABLE, ("d1", "d2"), ("p",), 2)
        self.assertEqual(list(chosen.cluster), [51, 51, 6])  # both rows of b51, then b6; b33 and b22 left out
        self.assertEqual(list(chosen.order), [1, 1, 2])

    def test_too_few_eligible_clusters_is_an_error(self):
        with self.assertRaises(ValueError):
            group_leaders(self.TABLE, ("p",), ("d1", "d2"), 2)


class RunPooledTest(unittest.TestCase):
    def test_all_pairs_tables_give_standard_errors_over_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = SimpleNamespace(folder=Path(tmp) / "p", prefix="p")
            (run.folder / "rmsd").mkdir(parents=True)
            pd.DataFrame({"method": "HDBSCAN", "cluster": [0, 1], "frames": [100, 25], "n_replicas": [10, 3],
                          "pairs": [400, 100], "mean_tail_align_A": [2.0, 3.0], "sd_tail_align_A": [1.0, 0.5],
                          "mean_body_align_A": [5.0, 9.0], "sd_body_align_A": [2.0, 1.0]}).to_csv(
                run.folder / "rmsd" / "p_compute_cluster_tail_rmsd_middle_hdbscan_all_pairs.csv", index=False)
            table = run_pooled(run, ["middle"], all_clusters=True)["middle"]
            pd.testing.assert_frame_equal(table, run_pooled(run.folder, ["middle"], all_clusters=True)["middle"])
            self.assertEqual(list(table.se_tail_align_A), [0.05, 0.05])
            self.assertEqual(list(table.se_body_align_A), [0.1, 0.1])
            with self.assertRaises(FileNotFoundError):  # the within-replica tables are separate files
                run_pooled(run, ["middle"], all_clusters=True, pairs="within")
            with self.assertRaises(ValueError):
                run_pooled(run, ["middle"], all_clusters=True, pairs="some")


if __name__ == "__main__":
    unittest.main()
