import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_arr.clustering.timing import (
    ClusteringTimingCollector,
    RUNTIME_DISTRIBUTIONS,
    get_runtime_environment,
    timing_record,
)


class TestClusteringTiming(unittest.TestCase):
    def test_runtime_environment_records_cpu_and_package_versions(self):
        with patch(
            "ai_arr.clustering.timing._cpu_model",
            return_value="test CPU",
        ), patch(
            "ai_arr.clustering.timing.metadata.version",
            return_value="1.2.3",
        ):
            environment = get_runtime_environment()

        self.assertEqual(environment["cpu_model"], "test CPU")
        self.assertEqual(
            environment["packages"],
            dict.fromkeys(RUNTIME_DISTRIBUTIONS, "1.2.3"),
        )
        self.assertTrue(environment["python"])
        self.assertTrue(environment["python_executable"])
        self.assertTrue(environment["platform"])

    def test_detail_csv_is_incremental_and_atomically_finalized(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            detail_path = Path(tmpdir) / "timings.csv"
            partial_path = Path(f"{detail_path}.partial")
            collector = ClusteringTimingCollector(
                detail_path=detail_path,
                worker_count=3,
            )
            collector.add(timing_record(
                "umap_fit_transform",
                1.25,
                task="group-1",
                reused_neighbors=True,
            ))

            self.assertTrue(partial_path.is_file())
            self.assertFalse(detail_path.exists())
            collector.finalize()

            self.assertFalse(partial_path.exists())
            with detail_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["operation"], "umap_fit_transform")
            self.assertEqual(rows[0]["task"], "group-1")
            self.assertIn('"reused_neighbors":true', rows[0]["details"])

    def test_no_detail_path_creates_no_artifact(self):
        collector = ClusteringTimingCollector(worker_count=2)
        collector.add(timing_record("hdbscan_fit", 0.5))
        collector.finalize()

        self.assertIsNone(collector.detail_path)
        self.assertEqual(collector.summary.record_count, 1)


if __name__ == "__main__":
    unittest.main()
