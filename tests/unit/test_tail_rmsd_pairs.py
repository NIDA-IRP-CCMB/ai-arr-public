import shutil
import tempfile
import unittest
from pathlib import Path

from ai_arr.clustering.dcd_layout import cluster_dcd_path
from ai_arr.clustering.tail_rmsd_pairs import BODY_SELECTION, body_selection, compute_all_pair_rmsds

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDB = PROJECT_ROOT / "data" / "v2rpp_arr2dp_proteinonly.pdb"
FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "v2rpp_arr2dp_hmr_rep43_3frames.dcd"  # three frames


class AllPairRmsdTest(unittest.TestCase):
    def test_missing_cluster_exports_fail_with_the_input_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "No exported HDBSCAN cluster trajectories") as error:
                compute_all_pair_rmsds(Path(tmp), {"all": "357 to 418"}, str(PDB), workers=1)
            self.assertIn(tmp, str(error.exception))

    def test_pairs_span_replicas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cluster, reps in ((0, (41, 42)), (1, (43,))):
                for rep in reps:
                    path = cluster_dcd_path(root, cluster, rep)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(FIXTURE, path)
            table = compute_all_pair_rmsds(root, {"all": "357 to 418"}, str(PDB), workers=2)
            rows = table.set_index("cluster")
            # cluster 0: six frames from two replicas, 15 pairs, including the 9 across replicas
            self.assertEqual(int(rows.loc[0, "frames"]), 6)
            self.assertEqual(int(rows.loc[0, "replicas"]), 2)
            self.assertEqual(int(rows.loc[0, "all_pairs"]), 15)
            self.assertEqual(int(rows.loc[1, "all_pairs"]), 3)
            # identical copies: the 3 cross-replica pairs of identical frames have zero RMSD, so the
            # all-pairs mean of cluster 0 is (2 x 3 within + 6 cross nonzero) / 15 of the 3-pair mean
            within = rows.loc[1, "all_tail_align_A"]
            self.assertAlmostEqual(rows.loc[0, "all_tail_align_A"], within * 12 / 15, places=6)
            self.assertTrue((table.all_body_align_A >= table.all_tail_align_A - 1e-9).all())


    def test_body_selection_follows_the_target(self):
        self.assertEqual(body_selection("basal_arr2_hmr"), BODY_SELECTION)
        self.assertEqual(body_selection("v2rpp_arr2dp_hmr"), BODY_SELECTION)
        self.assertEqual(body_selection("basal_arr3_hmr"), "protein and chain B and resid 8 to 349 and name CA")

    def test_a_narrower_body_selection_changes_only_the_body_aligned_rmsd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = cluster_dcd_path(root, 0, 43)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(FIXTURE, path)
            ranges = {"all": "357 to 418"}
            full = compute_all_pair_rmsds(root, ranges, str(PDB), workers=1)
            part = compute_all_pair_rmsds(root, ranges, str(PDB), workers=1,
                                          body="protein and chain B and resid 8 to 349 and name CA")
            self.assertAlmostEqual(full.all_tail_align_A[0], part.all_tail_align_A[0], places=9)
            self.assertNotAlmostEqual(full.all_body_align_A[0], part.all_body_align_A[0], places=6)


if __name__ == "__main__":
    unittest.main()
