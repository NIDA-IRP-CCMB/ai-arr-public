import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ai_arr.clustering import distributed
from ai_arr.clustering.boundary_expansion import (
    SELECTION_POLICY_KEY,
    expand_parameter_grid,
    grid_selection_policy_name,
    require_grid_selection_policy,
    write_parameter_grid,
)
from ai_arr.clustering.metrics import (
    CLUSTER_CAP_POLICY,
    DEFAULT_SELECTION_POLICY,
    FLOORS_POLICY,
    SELECTION_POLICIES,
    activate_selection_policy,
    active_selection_policy,
    get_label_gate_status,
    meets_resolution_floors,
    selection_policy,
)
from ai_arr.clustering.search import (
    _PARAMETER_GRID_KEYS,
    _cached_clustering_result_is_complete,
    _initialize_cluster_worker,
    _load_parameter_grid,
    default_grid_template,
    rank_umap_hdbscan_results,
)
from ai_arr.config import clustering_grid_template, clustering_grid_templates


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class SelectionPolicyTestCase(unittest.TestCase):
    def setUp(self):
        self.addCleanup(activate_selection_policy, DEFAULT_SELECTION_POLICY.name)


class TestSelectionPolicies(SelectionPolicyTestCase):
    def test_default_is_floors_without_a_cluster_limit(self):
        self.assertIs(DEFAULT_SELECTION_POLICY, FLOORS_POLICY)
        self.assertIs(active_selection_policy(), FLOORS_POLICY)
        self.assertIsNone(FLOORS_POLICY.max_clusters)
        self.assertEqual(
            (FLOORS_POLICY.min_hdbscan_min_cluster_size, FLOORS_POLICY.min_hdbscan_min_samples),
            (30, 25),
        )
        self.assertIsNone(get_label_gate_status(50_000, 0, 100))

    def test_cluster_cap_limits_clusters_and_lowers_the_floors(self):
        activate_selection_policy("cluster-cap")
        self.assertIs(active_selection_policy(), CLUSTER_CAP_POLICY)
        self.assertIsNone(get_label_gate_status(1250, 0, 100))
        self.assertEqual(get_label_gate_status(1251, 0, 100), "too_many_clusters")
        # The earlier gate order: too few clusters, too many, then noise.
        self.assertEqual(get_label_gate_status(4, 50, 100), "too_few_clusters")
        self.assertEqual(get_label_gate_status(1251, 50, 100), "too_many_clusters")
        self.assertEqual(get_label_gate_status(5, 15, 100), "too_much_noise")
        self.assertTrue(meets_resolution_floors(5, 5))
        self.assertTrue(meets_resolution_floors(20, 10))
        self.assertFalse(meets_resolution_floors(4, 5))

    def test_unknown_policy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown clustering selection policy"):
            selection_policy("capped")
        with self.assertRaisesRegex(ValueError, "Unknown clustering selection policy"):
            activate_selection_policy("capped")
        self.assertIs(active_selection_policy(), FLOORS_POLICY)

    def test_spawned_worker_initializer_activates_the_parent_policy(self):
        _initialize_cluster_worker(np.zeros((2, 2)), "cluster-cap")
        self.assertIs(active_selection_policy(), CLUSTER_CAP_POLICY)
        _initialize_cluster_worker(np.zeros((2, 2)), "floors")
        self.assertIs(active_selection_policy(), FLOORS_POLICY)


class TestSelectionPolicyTemplates(SelectionPolicyTestCase):
    def test_each_policy_has_a_tracked_grid_template(self):
        self.assertEqual(set(clustering_grid_templates), set(SELECTION_POLICIES))
        self.assertEqual(clustering_grid_templates["floors"], clustering_grid_template)
        for name, template in clustering_grid_templates.items():
            with self.subTest(policy=name):
                params = _load_parameter_grid(PROJECT_ROOT / template)
                self.assertEqual(set(params), set(_PARAMETER_GRID_KEYS))
                policy = selection_policy(name)
                self.assertGreaterEqual(
                    min(params["hdbscan_min_cluster_size"]),
                    policy.min_hdbscan_min_cluster_size,
                )
                self.assertGreaterEqual(
                    min(params["hdbscan_min_samples"]),
                    policy.min_hdbscan_min_samples,
                )

    def test_active_policy_selects_the_template(self):
        self.assertEqual(default_grid_template(), clustering_grid_template)
        activate_selection_policy("cluster-cap")
        self.assertEqual(default_grid_template(), clustering_grid_templates["cluster-cap"])
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = Path(tmpdir) / "protein_tae_test"
            self.assertEqual(
                distributed._parameter_source(prefix),
                Path(clustering_grid_templates["cluster-cap"]),
            )


class TestSelectionPolicyRanking(SelectionPolicyTestCase):
    @staticmethod
    def _results(n_clusters):
        rows = []
        for min_cluster_size, min_samples, clusters, dbcv in (
                (30, 25, n_clusters, 0.70),
                (30, 25, 800, 0.60),
                (20, 10, 1200, 0.65),
        ):
            rows.append({
                "umap_dim": 3,
                "umap_n_neighbors": 15 if clusters != 800 else 10,
                "umap_min_dist": 0.0,
                "umap_metric": "euclidean",
                "hdbscan_min_cluster_size": min_cluster_size,
                "hdbscan_min_samples": min_samples,
                "hdbscan_metric": "euclidean",
                "n_clusters": clusters,
                "n_noise": 10,
                "noise_ratio": 0.01,
                "silhouette": 0.6,
                "m_silhouette": 0.8,
                "dbcv": dbcv,
                "metric_status": "complete",
                "error": None,
            })
        return pd.DataFrame(rows)

    def test_floors_rank_rows_without_a_cluster_limit(self):
        ranked = rank_umap_hdbscan_results(self._results(1500), n_points=1000)
        self.assertEqual(ranked["n_clusters"].tolist(), [1500, 800])

    def test_cluster_cap_excludes_rows_above_the_limit_scored_without_it(self):
        # A row scored completely under the floors may exceed the cap; it must
        # not be selected under the cluster-cap policy.
        activate_selection_policy("cluster-cap")
        ranked = rank_umap_hdbscan_results(self._results(1500), n_points=1000)
        self.assertEqual(ranked["n_clusters"].tolist(), [1200, 800])

    def test_cached_rows_above_the_cap_are_complete_without_rescoring(self):
        row = self._results(1500).iloc[0].copy()
        row[["silhouette", "m_silhouette", "dbcv"]] = np.nan
        row["metric_status"] = "too_many_clusters"
        self.assertFalse(_cached_clustering_result_is_complete(row, n_points=1000))
        self.assertFalse(_cached_clustering_result_is_complete(row))
        activate_selection_policy("cluster-cap")
        self.assertTrue(_cached_clustering_result_is_complete(row, n_points=1000))
        self.assertTrue(_cached_clustering_result_is_complete(row))


class TestSelectionPolicyExpansion(SelectionPolicyTestCase):
    def setUp(self):
        super().setUp()
        self.params = {
            "umap_dims": [3, 4, 5],
            "umap_n_neighbors": [5, 10, 15],
            "umap_min_dist": [0.0],
            "umap_metrics": ["euclidean"],
            "hdbscan_min_cluster_size": [30, 35],
            "hdbscan_min_samples": [25, 30],
            "hdbscan_metrics": ["euclidean"],
        }
        self.best = pd.Series({
            "umap_dim": 4,
            "umap_n_neighbors": 10,
            "umap_min_dist": 0.0,
            "hdbscan_min_cluster_size": 30,
            "hdbscan_min_samples": 25,
        })

    def test_floors_never_expand_below_their_lower_bounds(self):
        expanded, changes = expand_parameter_grid(self.params, self.best)
        self.assertEqual(expanded["hdbscan_min_cluster_size"], [30, 35])
        self.assertEqual(expanded["hdbscan_min_samples"], [25, 30, 35])
        self.assertNotIn("hdbscan_min_cluster_size", changes)

    def test_cluster_cap_expands_down_to_five(self):
        activate_selection_policy("cluster-cap")
        expanded, changes = expand_parameter_grid(self.params, self.best)
        self.assertEqual(expanded["hdbscan_min_cluster_size"], [25, 30])
        self.assertEqual(expanded["hdbscan_min_samples"], [20, 25, 30])
        self.assertIn("hdbscan_min_cluster_size", changes)
        low = self.best.copy()
        low[["hdbscan_min_cluster_size", "hdbscan_min_samples"]] = [5, 5]
        params = {**self.params, "hdbscan_min_cluster_size": [5, 10]}
        expanded, _changes = expand_parameter_grid(params, low)
        self.assertEqual(expanded["hdbscan_min_cluster_size"], [5, 10])
        self.assertEqual(expanded["hdbscan_min_samples"], [5, 10, 15])


class TestSelectionPolicyRecord(SelectionPolicyTestCase):
    def setUp(self):
        super().setUp()
        self.params = _load_parameter_grid(PROJECT_ROOT / clustering_grid_template)

    def test_default_policy_leaves_the_grid_document_unchanged(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "grid.json"
            write_parameter_grid(self.params, path, policy_name="floors")
            self.assertNotIn(SELECTION_POLICY_KEY, json.loads(path.read_text()))
            self.assertEqual(grid_selection_policy_name(path), "floors")
            require_grid_selection_policy(path, "floors")
            with self.assertRaisesRegex(ValueError, "'floors' selection policy"):
                require_grid_selection_policy(path, "cluster-cap")

    def test_cluster_cap_is_recorded_and_kept_by_later_writes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "grid.json"
            write_parameter_grid(self.params, path, policy_name="cluster-cap")
            self.assertEqual(json.loads(path.read_text())[SELECTION_POLICY_KEY], "cluster-cap")
            # Expansion rounds rewrite the grid with preserved metadata.
            write_parameter_grid(self.params, path, metadata={"status": "prepared"})
            self.assertEqual(grid_selection_policy_name(path), "cluster-cap")
            require_grid_selection_policy(path, "cluster-cap")
            with self.assertRaisesRegex(ValueError, "--clustering-policy cluster-cap"):
                require_grid_selection_policy(path, "floors")
            # A new search starts without the earlier search's metadata.
            write_parameter_grid(self.params, path, preserve_metadata=False)
            self.assertEqual(grid_selection_policy_name(path), "floors")

    def test_missing_grid_has_no_recorded_policy(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "grid.json"
            self.assertIsNone(grid_selection_policy_name(path))
            require_grid_selection_policy(path, "cluster-cap")

    def test_distributed_preparation_records_the_policy_of_a_new_search(self):
        activate_selection_policy("cluster-cap")
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = Path(tmpdir) / "protein_tae_test"
            embedding = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding.write_bytes(b"embedding")
            template = PROJECT_ROOT / clustering_grid_templates["cluster-cap"]
            with patch.dict(
                    distributed.clustering_grid_templates,
                    {"cluster-cap": str(template)},
            ):
                manifest = distributed.prepare_distributed_scan(prefix, embedding, 100)
            grid_path = Path(f"{prefix}_umap_hdbscan_full_params.json")
            self.assertEqual(grid_selection_policy_name(grid_path), "cluster-cap")
            self.assertEqual(_load_parameter_grid(grid_path), _load_parameter_grid(template))
            self.assertEqual(len(manifest["shards"]), 27)


if __name__ == "__main__":
    unittest.main()
