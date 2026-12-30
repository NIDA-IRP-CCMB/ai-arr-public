import unittest
import warnings
from unittest.mock import patch

import numpy as np
from hdbscan.validity import validity_index
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from ai_arr.clustering.metrics import (
    get_dbcv_score,
    get_hdbscan_modified_silhouette_score,
    get_hdbscan_silhouette_score,
    get_label_gate_status,
    get_metrics,
    meets_resolution_floors,
    score_hdbscan_labels,
)
from ai_arr.clustering.preprocessing import run_through_pca
from ai_arr.clustering.search import (
    _compute_kmeans_worker,
    _compute_umap_knn_worker,
    _evaluate_hdbscan_configuration,
    _fit_umap,
    _initialize_cluster_worker,
    compute_best_umap_hdbscan,
)


class TestClusteringMetrics(unittest.TestCase):
    def setUp(self):
        self.points = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.2],
                [0.2, 0.0],
                [4.0, 4.0],
                [4.0, 4.2],
                [4.2, 4.0],
                [9.0, 0.0],
            ]
        )
        self.labels = np.array([0, 0, 0, 1, 1, 1, -1])

    def test_silhouette_variants_match_sklearn_definitions(self):
        ordinary = get_hdbscan_silhouette_score(self.points, self.labels)
        modified = get_hdbscan_modified_silhouette_score(self.points, self.labels)

        self.assertTrue(np.isfinite(ordinary))
        self.assertTrue(np.isfinite(modified))
        self.assertNotEqual(ordinary, modified)

    def test_metrics_report_cluster_and_noise_counts(self):
        silhouette, modified, dbcv, cluster_count, noise_count, noise_ratio = get_metrics(
            self.labels, self.points
        )

        self.assertTrue(np.isfinite(silhouette))
        self.assertTrue(np.isfinite(modified))
        self.assertIsNone(dbcv)
        self.assertEqual(cluster_count, 2)
        self.assertEqual(noise_count, 1)
        self.assertAlmostEqual(noise_ratio, 1 / 7)

    def test_one_cluster_has_undefined_silhouettes_without_crashing(self):
        labels = np.zeros(len(self.points), dtype=int)
        silhouette, modified, dbcv, cluster_count, noise_count, noise_ratio = get_metrics(
            labels, self.points
        )

        self.assertIsNone(silhouette)
        self.assertTrue(np.isnan(modified))
        self.assertIsNone(dbcv)
        self.assertEqual((cluster_count, noise_count, noise_ratio), (1, 0, 0.0))

    def test_all_noise_has_undefined_silhouettes_without_crashing(self):
        labels = np.full(len(self.points), -1, dtype=int)
        silhouette, modified, dbcv, cluster_count, noise_count, noise_ratio = get_metrics(
            labels, self.points
        )

        self.assertIsNone(silhouette)
        self.assertTrue(np.isnan(modified))
        self.assertIsNone(dbcv)
        self.assertEqual((cluster_count, noise_count, noise_ratio), (0, 7, 1.0))

    def test_empty_input_has_defined_counts_without_dividing_by_zero(self):
        result = get_metrics(np.array([], dtype=int), np.empty((0, 2)))
        self.assertIsNone(result[0])
        self.assertTrue(np.isnan(result[1]))
        self.assertIsNone(result[2])
        self.assertEqual(result[3:], (0, 0, 0.0))

    def test_modified_silhouette_requires_two_non_noise_clusters(self):
        labels = np.array([0, 0, -1, -1, -1, -1, -1])
        score = get_hdbscan_modified_silhouette_score(self.points, labels)
        self.assertTrue(np.isnan(score))

    def test_resolution_floors(self):
        self.assertTrue(meets_resolution_floors(30, 25))
        self.assertFalse(meets_resolution_floors(29, 25))
        self.assertFalse(meets_resolution_floors(30, 24))
        # An unset min_samples takes min_cluster_size, as in HDBSCAN.
        self.assertTrue(meets_resolution_floors(30, None))
        self.assertTrue(meets_resolution_floors(30, float("nan")))
        self.assertFalse(meets_resolution_floors(24, None))

    def test_evaluation_retains_labels_only_above_the_floors(self):
        rng = np.random.default_rng(0)
        centers = np.array([[x, y] for x in range(4) for y in range(2)], dtype=float) * 20
        points = np.concatenate([
            center + rng.normal(scale=0.5, size=(60, 2)) for center in centers
        ])
        for sizes, retained in (((30, 25), True), ((20, 20), False)):
            with self.subTest(sizes=sizes):
                task = _evaluate_hdbscan_configuration(
                    (2, 15, 0.0, "euclidean", *sizes, "euclidean"),
                    points,
                    retain_labels=True,
                )
                self.assertEqual(task.result["metric_status"], "complete")
                self.assertEqual(task.labels is not None, retained)

    def test_label_gate_threshold_boundaries(self):
        self.assertIsNone(get_label_gate_status(5, 14, 100))
        self.assertEqual(get_label_gate_status(4, 0, 100), "too_few_clusters")
        # There is no upper limit on the number of clusters.
        self.assertIsNone(get_label_gate_status(1251, 0, 100))
        self.assertIsNone(get_label_gate_status(50_000, 14, 100))
        self.assertEqual(get_label_gate_status(5, 15, 100), "too_much_noise")

    def test_sequential_metrics_stop_after_failed_label_gate(self):
        labels = np.repeat(np.arange(4), 25)
        points = np.arange(200, dtype=float).reshape(100, 2)
        with patch(
            "ai_arr.clustering.metrics.get_hdbscan_modified_silhouette_score"
        ) as modified, patch(
            "ai_arr.clustering.metrics.get_hdbscan_silhouette_score"
        ) as ordinary, patch(
            "ai_arr.clustering.metrics.get_dbcv_score"
        ) as dbcv:
            result = score_hdbscan_labels(
                labels,
                points,
                sequential_gates=True,
            )

        modified.assert_not_called()
        ordinary.assert_not_called()
        dbcv.assert_not_called()
        self.assertEqual(result["metric_status"], "too_few_clusters")

    def test_sequential_metrics_stop_at_modified_silhouette_boundary(self):
        labels = np.repeat(np.arange(5), 20)
        points = np.arange(200, dtype=float).reshape(100, 2)
        with patch(
            "ai_arr.clustering.metrics.get_hdbscan_modified_silhouette_score",
            return_value=0.65,
        ) as modified, patch(
            "ai_arr.clustering.metrics.get_hdbscan_silhouette_score"
        ) as ordinary, patch(
            "ai_arr.clustering.metrics.get_dbcv_score"
        ) as dbcv:
            result = score_hdbscan_labels(
                labels,
                points,
                sequential_gates=True,
            )

        modified.assert_called_once()
        ordinary.assert_not_called()
        dbcv.assert_not_called()
        self.assertEqual(result["metric_status"], "modified_silhouette")

    def test_sequential_metrics_stop_at_ordinary_silhouette_boundary(self):
        labels = np.repeat(np.arange(5), 20)
        points = np.arange(200, dtype=float).reshape(100, 2)
        call_order = []
        with patch(
            "ai_arr.clustering.metrics.get_hdbscan_modified_silhouette_score",
            side_effect=lambda *_args: call_order.append("modified") or 0.66,
        ), patch(
            "ai_arr.clustering.metrics.get_hdbscan_silhouette_score",
            side_effect=lambda *_args: call_order.append("ordinary") or 0.45,
        ), patch(
            "ai_arr.clustering.metrics.get_dbcv_score"
        ) as dbcv:
            result = score_hdbscan_labels(
                labels,
                points,
                sequential_gates=True,
            )

        self.assertEqual(call_order, ["modified", "ordinary"])
        dbcv.assert_not_called()
        self.assertEqual(result["metric_status"], "silhouette")

    def test_sequential_metrics_compute_dbcv_only_after_all_gates(self):
        labels = np.repeat(np.arange(5), 20)
        points = np.arange(200, dtype=float).reshape(100, 2)
        call_order = []
        with patch(
            "ai_arr.clustering.metrics.get_hdbscan_modified_silhouette_score",
            side_effect=lambda *_args: call_order.append("modified") or 0.66,
        ), patch(
            "ai_arr.clustering.metrics.get_hdbscan_silhouette_score",
            side_effect=lambda *_args: call_order.append("ordinary") or 0.46,
        ), patch(
            "ai_arr.clustering.metrics.get_dbcv_score",
            side_effect=lambda *_args: call_order.append("dbcv") or 0.7,
        ):
            result = score_hdbscan_labels(
                labels,
                points,
                sequential_gates=True,
            )

        self.assertEqual(call_order, ["modified", "ordinary", "dbcv"])
        self.assertEqual(result["metric_status"], "complete")
        self.assertEqual(result["dbcv"], 0.7)

    def test_dbcv_matches_direct_validity_index_for_unique_points(self):
        expected = validity_index(
            self.points.astype(np.float64),
            self.labels,
            metric="euclidean",
        )

        actual = get_dbcv_score(self.points, self.labels)

        self.assertEqual(actual, expected)

    def test_dbcv_computes_for_consistently_labeled_duplicate_umap_points(self):
        duplicate_points = np.array(
            [[0.0, 0.0], [0.0, 0.0], [2.0, 2.0], [3.0, 3.0]]
        )
        labels = np.array([0, 0, 1, 1])
        with self.assertLogs(level="WARNING") as captured:
            score = get_dbcv_score(duplicate_points, labels)

        self.assertAlmostEqual(score, 0.75)
        self.assertIn(
            "Computing DBCV with exact duplicate UMAP coordinates",
            captured.output[0],
        )

    def test_dbcv_rejects_duplicate_umap_points_with_conflicting_labels(self):
        duplicate_points = np.array(
            [[0.0, 0.0], [0.0, 0.0], [2.0, 2.0], [3.0, 3.0]]
        )
        labels = np.array([0, 1, 0, 1])

        with (
            patch("ai_arr.clustering.metrics.validity_index") as validity_mock,
            self.assertLogs(level="WARNING") as captured,
        ):
            score = get_dbcv_score(duplicate_points, labels)

        self.assertTrue(np.isnan(score))
        validity_mock.assert_not_called()
        self.assertIn("conflicting cluster labels", captured.output[0])

    def test_dbcv_rejects_invalid_library_result(self):
        invalid_scores = (
            (float("nan"), "nonfinite score"),
            (float("inf"), "nonfinite score"),
            (1.01, "out-of-range score"),
            (-1.01, "out-of-range score"),
        )

        for invalid_score, expected_message in invalid_scores:
            with self.subTest(invalid_score=invalid_score), patch(
                "ai_arr.clustering.metrics.validity_index",
                return_value=invalid_score,
            ), self.assertLogs(level="WARNING") as captured:
                score = get_dbcv_score(self.points, self.labels)

            self.assertTrue(np.isnan(score))
            self.assertIn(expected_message, captured.output[0])

    def test_pca_retains_the_requested_variance(self):
        values = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.01, 0.0], [3.0, 0.0, 0.0]]
        )
        transformed = run_through_pca(values, pca_threshold=0.95, seed=42)
        self.assertEqual(transformed.shape, (4, 1))

    def test_kmeans_worker_is_seeded(self):
        points, _ = make_blobs(
            n_samples=60,
            centers=3,
            cluster_std=0.2,
            random_state=13,
        )
        _initialize_cluster_worker(points)
        first = _compute_kmeans_worker((3, 42))
        second = _compute_kmeans_worker((3, 42))

        self.assertEqual(first["k"], 3)
        np.testing.assert_array_equal(first["labels"], second["labels"])
        self.assertAlmostEqual(first["score"], second["score"])
        self.assertGreater(first["score"], 0.8)

    def test_reused_neighbors_reproduce_seeded_umap(self):
        points, _ = make_blobs(
            n_samples=4096,
            centers=6,
            n_features=4,
            cluster_std=0.4,
            random_state=23,
        )
        _initialize_cluster_worker(points)
        for metric in ("euclidean", "cosine"):
            with self.subTest(metric=metric):
                _key, graph, _timing = _compute_umap_knn_worker(
                    (5, metric, 42)
                )
                direct = _fit_umap(
                    points,
                    2,
                    5,
                    0.0,
                    metric,
                    42,
                    n_epochs=10,
                )
                reused = _fit_umap(
                    points,
                    2,
                    5,
                    0.0,
                    metric,
                    42,
                    precomputed_knn=graph,
                    n_epochs=10,
                )

                np.testing.assert_array_equal(reused, direct)

    def test_seeded_umap_hdbscan_smoke(self):
        points, expected_labels = make_blobs(
            n_samples=120,
            centers=6,
            n_features=6,
            cluster_std=0.25,
            random_state=19,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="'force_all_finite' was renamed to 'ensure_all_finite'.*",
                category=FutureWarning,
            )
            _, actual_labels, _, _, _, cluster_count = compute_best_umap_hdbscan(
                points,
                best_umap_params={
                    "n_components": 2,
                    "n_neighbors": 10,
                    "min_dist": 0.0,
                    "metric": "euclidean",
                    "n_jobs": 1,
                },
                best_hdbscan_params={
                    "min_cluster_size": 8,
                    "min_samples": 3,
                    "metric": "euclidean",
                },
                seed=42,
            )

        self.assertEqual(cluster_count, 6)
        self.assertGreater(adjusted_rand_score(expected_labels, actual_labels), 0.95)

    def test_selected_hdbscan_uses_single_core_distance_worker(self):
        coordinates = np.array(
            [[0.0, 0.0], [0.1, 0.0], [3.0, 3.0], [3.1, 3.0]]
        )
        labels = np.array([0, 0, 1, 1])
        reducer = unittest.mock.MagicMock()
        reducer.fit_transform.return_value = coordinates
        clusterer = unittest.mock.MagicMock()
        clusterer.fit_predict.return_value = labels
        metrics = {
            "silhouette": 0.9,
            "modified_silhouette": 0.9,
            "dbcv": 0.8,
            "n_clusters": 2,
            "n_noise": 0,
            "noise_ratio": 0.0,
            "timing_records": [],
        }

        with patch(
            "ai_arr.clustering.search.UMAP", return_value=reducer
        ), patch(
            "ai_arr.clustering.search.hdbscan.HDBSCAN", return_value=clusterer
        ) as hdbscan_type, patch(
            "ai_arr.clustering.search.score_hdbscan_labels",
            return_value=metrics,
        ):
            compute_best_umap_hdbscan(
                coordinates,
                best_umap_params={
                    "n_components": 2,
                    "n_neighbors": 3,
                    "min_dist": 0.0,
                    "metric": "euclidean",
                },
                best_hdbscan_params={
                    "min_cluster_size": 2,
                    "min_samples": 1,
                    "metric": "euclidean",
                },
                seed=42,
            )

        hdbscan_type.assert_called_once_with(
            min_cluster_size=2,
            min_samples=1,
            metric="euclidean",
            core_dist_n_jobs=1,
        )

    def test_selected_reconstruction_uses_scan_umap_helper(self):
        coordinates = np.array(
            [[0.0, 0.0], [0.1, 0.0], [3.0, 3.0], [3.1, 3.0]]
        )
        labels = np.array([0, 0, 1, 1])
        clusterer = unittest.mock.MagicMock()
        clusterer.fit_predict.return_value = labels
        metrics = {
            "silhouette": 0.9,
            "modified_silhouette": 0.9,
            "dbcv": 0.8,
            "n_clusters": 2,
            "n_noise": 0,
            "noise_ratio": 0.0,
            "timing_records": [],
        }

        with patch(
            "ai_arr.clustering.search._fit_umap", return_value=coordinates
        ) as fit_umap, patch(
            "ai_arr.clustering.search.hdbscan.HDBSCAN", return_value=clusterer
        ), patch(
            "ai_arr.clustering.search.score_hdbscan_labels",
            return_value=metrics,
        ):
            compute_best_umap_hdbscan(
                coordinates,
                best_umap_params={
                    "n_components": 2,
                    "n_neighbors": 3,
                    "min_dist": 0.0,
                    "metric": "euclidean",
                },
                best_hdbscan_params={
                    "min_cluster_size": 2,
                    "min_samples": 1,
                    "metric": "euclidean",
                },
                seed=42,
            )

        fit_umap.assert_called_once_with(
            coordinates,
            2,
            3,
            0.0,
            "euclidean",
            42,
        )


if __name__ == "__main__":
    unittest.main()
