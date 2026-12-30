import tempfile
import unittest
from pathlib import Path

from ai_arr.clustering.statistics import (
    export_clusters_statistics,
    read_hdbscan_cluster_statistics,
    replica_counts,
)


class HdbscanClusterStatisticsTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.stats_folder = self.folder / "cluster_stats"
        self.stats_folder.mkdir()
        self.prefix = self.stats_folder / "historical-prefix"

    def test_reads_exported_statistics_by_rank(self):
        export_clusters_statistics(
            {"HDBSCAN": [42, 42, 42, 7, -1]},
            [{"traj": replica} for replica in [37, 37, 43, 43, 37]],
            "HDBSCAN",
            self.prefix,
        )
        table = read_hdbscan_cluster_statistics(self.folder)
        self.assertEqual(table["size"].to_dict(), {0: 3, 1: 1})
        self.assertEqual(replica_counts(self.folder, 0), {37: 2, 43: 1})
        self.assertEqual(replica_counts(self.folder, 1), {37: 0, 43: 1})
        with self.assertRaisesRegex(ValueError, "No HDBSCAN cluster rank 42"):
            replica_counts(self.folder, 42)

    def test_rejects_missing_or_ambiguous_csv(self):
        with self.assertRaisesRegex(FileNotFoundError, "found 0"):
            read_hdbscan_cluster_statistics(self.folder)
        for prefix in ("a", "b"):
            (self.stats_folder / f"{prefix}_hdbscan_cluster_statistics.csv").write_text("rank_id,size\n0,3\n")
        with self.assertRaisesRegex(FileNotFoundError, "found 2"):
            read_hdbscan_cluster_statistics(self.folder)

    def test_rejects_duplicate_ranks(self):
        path = self.stats_folder / "run_hdbscan_cluster_statistics.csv"
        path.write_text("rank_id,size\n0,3\n0,2\n")
        with self.assertRaisesRegex(ValueError, "Duplicate HDBSCAN cluster ranks"):
            read_hdbscan_cluster_statistics(self.folder)

    def test_rejects_inconsistent_frame_totals(self):
        path = self.stats_folder / "run_hdbscan_cluster_statistics.csv"
        path.write_text("rank_id,size,traj_37_size,traj_43_size\n0,3,2,0\n")
        with self.assertRaisesRegex(ValueError, "inconsistent total and per-replica frame counts"):
            read_hdbscan_cluster_statistics(self.folder)
