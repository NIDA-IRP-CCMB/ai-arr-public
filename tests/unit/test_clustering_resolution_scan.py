import csv
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ai_arr.clustering import resolution_scan
from ai_arr.clustering.search import _atomic_write_dataframe


def _blobs(clusters=8, size=25, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[x, y] for x in range(4) for y in range(2)], dtype=float) * 10
    return np.concatenate([
        center + rng.normal(scale=0.4, size=(size, 2)) for center in centers[:clusters]
    ])


class TestResolutionScan(unittest.TestCase):
    def test_scores_configurations_that_fail_a_gate(self):
        coordinates = _blobs()
        with patch.object(resolution_scan, "get_label_gate_status", return_value="too_much_noise"):
            row = resolution_scan.score_configuration(coordinates, 10, 5, "euclidean")
        # DBCV and both silhouettes are computed although the gate fails.
        self.assertEqual(row["production_gate"], "too_much_noise")
        self.assertTrue(np.isfinite(row["dbcv"]))
        self.assertTrue(np.isfinite(row["silhouette"]))
        self.assertEqual(row["n_clusters"], 8)

    def test_production_gate_status_follows_gate_order(self):
        status = resolution_scan.production_gate_status
        self.assertEqual(status(2, 0, 100, 0.9, 0.9), "too_few_clusters")
        self.assertEqual(status(8, 0, 100, 0.9, 0.5), "modified_silhouette")
        self.assertEqual(status(8, 0, 100, 0.3, 0.9), "silhouette")
        self.assertIsNone(status(8, 0, 100, 0.9, 0.9))

    def test_scan_fits_umap_once_and_orders_the_grid(self):
        coordinates = _blobs()
        with patch.object(resolution_scan, "_fit_umap", return_value=coordinates) as fit:
            table = resolution_scan.resolution_scan(
                np.ones((len(coordinates), 4)),
                (2, 15, 0.0, "euclidean"),
                43,
                [15, 10],
                [5, 3],
                ["euclidean"],
            )
        fit.assert_called_once()
        self.assertEqual(fit.call_args.args[-1], 43)
        self.assertEqual(
            list(table.columns[:5]),
            ["seed", "umap_dim", "umap_n_neighbors", "umap_min_dist", "umap_metric"],
        )
        self.assertEqual(
            list(zip(table.hdbscan_min_cluster_size, table.hdbscan_min_samples)),
            [(10, 3), (10, 5), (15, 3), (15, 5)],
        )
        self.assertEqual(set(table.seed), {43})

    def test_parallel_scan_matches_sequential_scan(self):
        coordinates = _blobs()
        arguments = (np.ones((len(coordinates), 4)), (2, 15, 0.0, "euclidean"), 42,
                     [10], [3, 5], ["euclidean"])
        with patch.object(resolution_scan, "_fit_umap", return_value=coordinates):
            sequential = resolution_scan.resolution_scan(*arguments, n_workers=1)
            parallel = resolution_scan.resolution_scan(*arguments, n_workers=2)
        columns = [c for c in sequential.columns if c != "seconds"]
        pd.testing.assert_frame_equal(sequential[columns], parallel[columns])

    def test_returned_labels_match_each_scored_configuration(self):
        coordinates = _blobs()
        arguments = (np.ones((len(coordinates), 4)), (2, 15, 0.0, "euclidean"), 42,
                     [10, 15], [3], ["euclidean"])
        with patch.object(resolution_scan, "_fit_umap", return_value=coordinates):
            table, labels = resolution_scan.resolution_scan(*arguments, return_labels=True)
            _parallel_table, parallel_labels = resolution_scan.resolution_scan(
                *arguments, n_workers=2, return_labels=True,
            )
            plain = resolution_scan.resolution_scan(*arguments)
        self.assertEqual(set(labels), {(10, 3, "euclidean"), (15, 3, "euclidean")})
        for row in table.itertuples():
            key = (row.hdbscan_min_cluster_size, row.hdbscan_min_samples, row.hdbscan_metric)
            self.assertEqual(labels[key].dtype, np.int32)
            self.assertEqual(len(labels[key]), len(coordinates))
            self.assertEqual(len(set(labels[key].tolist()) - {-1}), row.n_clusters)
            self.assertEqual(int(np.count_nonzero(labels[key] == -1)), row.n_noise)
            np.testing.assert_array_equal(labels[key], parallel_labels[key])
        columns = [c for c in table.columns if c != "seconds"]
        pd.testing.assert_frame_equal(table[columns], plain[columns])

    def test_saved_labels_carry_their_frame_identities(self):
        from scripts.residue_token.scan_hdbscan_resolution import labels_key, write_labels

        labels = {(30, 25, "euclidean"): np.array([0, -1, 1], dtype=np.int32)}
        metadata = [{"traj": 37, "frame": 1000}, {"traj": 37, "frame": 1001},
                    {"traj": 38, "frame": 1000}]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "scan_labels.npz"
            write_labels(path, labels, metadata, (3, 15, 0.0, "euclidean"), 42)
            with np.load(path) as stored:
                np.testing.assert_array_equal(stored[labels_key(30, 25, "euclidean")], [0, -1, 1])
                np.testing.assert_array_equal(stored["traj"], [37, 37, 38])
                np.testing.assert_array_equal(stored["frame"], [1000, 1001, 1000])
                self.assertEqual(int(stored["seed"]), 42)
                self.assertEqual(stored["umap"].tolist(), ["3", "15", "0.0", "euclidean"])
            with self.assertRaisesRegex(ValueError, "different lengths"):
                write_labels(path, labels, metadata[:2], (3, 15, 0.0, "euclidean"), 42)

    def test_rejects_empty_grid_and_invalid_workers(self):
        with patch.object(resolution_scan, "_fit_umap", return_value=_blobs()):
            with self.assertRaisesRegex(ValueError, "grid is empty"):
                resolution_scan.resolution_scan(np.ones((200, 4)), (2, 15, 0.0, "euclidean"),
                                                42, [], [5], ["euclidean"])
            with self.assertRaisesRegex(ValueError, "n_workers"):
                resolution_scan.resolution_scan(np.ones((200, 4)), (2, 15, 0.0, "euclidean"),
                                                42, [10], [5], ["euclidean"], n_workers=0)


class TestResolutionOutputs(unittest.TestCase):
    def test_single_configuration_outputs_are_named_by_configuration(self):
        from scripts.residue_token.scan_hdbscan_resolution import output_tag
        single = types.SimpleNamespace(seed=43, min_cluster_sizes=[20], min_samples=[25],
                                       hdbscan_metrics=["euclidean"])
        grid = types.SimpleNamespace(seed=43, min_cluster_sizes=[20, 25], min_samples=[25],
                                     hdbscan_metrics=["euclidean"])
        self.assertEqual(output_tag(single), "seed_43_mcs_20_ms_25_euclidean")
        self.assertEqual(output_tag(grid), "seed_43")


class TestExplicitDecimals(unittest.TestCase):
    def test_explicit_decimals_override_standard_columns(self):
        table = pd.DataFrame({"dbcv": [0.123456], "noise_ratio": [0.98765], "other": [1.5]})
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "table.csv"
            _atomic_write_dataframe(table, path, extra_float_decimals={"dbcv": 4})
            with path.open(encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))
        self.assertEqual(row["dbcv"], "0.1235")
        self.assertEqual(row["noise_ratio"], "0.988")


if __name__ == "__main__":
    unittest.main()
