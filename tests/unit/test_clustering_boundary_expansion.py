import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from scripts.residue_token import cluster_frame_embedding
from ai_arr.clustering.boundary_expansion import (
    MAX_EXPANSION_ROUNDS,
    expansion_metadata,
    expand_parameter_grid,
    mark_boundary_expansion_complete,
    prepare_boundary_expansion,
    write_parameter_grid,
)
from ai_arr.clustering.search import rank_umap_hdbscan_results


class TestClusteringBoundaryExpansion(unittest.TestCase):
    def setUp(self):
        self.params = {
            "umap_dims": [3, 4, 5],
            "umap_n_neighbors": [5, 10, 15],
            "umap_min_dist": [0.0],
            "umap_metrics": ["correlation", "cosine", "euclidean"],
            "hdbscan_min_cluster_size": [30, 35, 40],
            "hdbscan_min_samples": [25, 30, 35, 40],
            "hdbscan_metrics": ["euclidean", "manhattan"],
        }
        self.best = pd.Series({
            "umap_dim": 3,
            "umap_n_neighbors": 15,
            "umap_min_dist": 0.0,
            "hdbscan_min_cluster_size": 30,
            "hdbscan_min_samples": 30,
        })

    def test_ranking_excludes_historical_two_dimensional_results(self):
        rows = pd.DataFrame([
            {
                "umap_dim": 2,
                "hdbscan_min_cluster_size": 30,
                "hdbscan_min_samples": 25,
                "silhouette": 0.9,
                "m_silhouette": 0.9,
                "dbcv": 0.9,
                "n_clusters": 100,
                "n_noise": 0,
            },
            {
                "umap_dim": 3,
                "hdbscan_min_cluster_size": 30,
                "hdbscan_min_samples": 25,
                "silhouette": 0.8,
                "m_silhouette": 0.8,
                "dbcv": 0.8,
                "n_clusters": 100,
                "n_noise": 0,
            },
        ])

        ranked = rank_umap_hdbscan_results(rows, n_points=1000)

        self.assertEqual(ranked["umap_dim"].tolist(), [3])

    def test_current_boundary_result_produces_486_combinations(self):
        expanded, changes = expand_parameter_grid(self.params, self.best)

        self.assertEqual(expanded["umap_dims"], [3, 4, 5])
        self.assertEqual(expanded["umap_n_neighbors"], [10, 15, 20])
        self.assertEqual(expanded["umap_min_dist"], [0.0])
        # A winner at the min_cluster_size floor keeps the grid at the floor.
        self.assertEqual(expanded["hdbscan_min_cluster_size"], [30, 35, 40])
        self.assertNotIn("hdbscan_min_cluster_size", changes)
        self.assertEqual(expanded["hdbscan_min_samples"], [25, 30, 35])
        total = 1
        for values in expanded.values():
            total *= len(values)
        self.assertEqual(total, 486)
        self.assertNotIn("umap_dims", changes)
        self.assertNotIn("umap_min_dist", changes)

    def test_a_window_does_not_slide_back_onto_values_already_evaluated(self):
        # Both windows share an endpoint. Expanding back to the previous
        # window would repeat an evaluation for the same settings.
        params = {**self.params, "hdbscan_min_cluster_size": [45, 50]}
        best = pd.Series({"umap_dim": 4, "umap_n_neighbors": 10, "umap_min_dist": 0.0, "umap_metric": "cosine",
                          "hdbscan_min_cluster_size": 45, "hdbscan_min_samples": 30, "hdbscan_metric": "euclidean"})
        expanded, changes = expand_parameter_grid(params, best)
        self.assertEqual(expanded["hdbscan_min_cluster_size"], [40, 45])  # without the history it slides back
        evaluated = pd.DataFrame([{**best.to_dict(), "hdbscan_min_cluster_size": 40}])
        expanded, changes = expand_parameter_grid(params, best, evaluated)
        self.assertEqual(expanded["hdbscan_min_cluster_size"], [45, 50])
        self.assertNotIn("hdbscan_min_cluster_size", changes)
        # a value evaluated only with other settings does not count
        elsewhere = pd.DataFrame([{**best.to_dict(), "hdbscan_min_cluster_size": 40, "umap_dim": 5}])
        expanded, _changes = expand_parameter_grid(params, best, elsewhere)
        self.assertEqual(expanded["hdbscan_min_cluster_size"], [40, 45])

    def test_expansion_is_exhausted_when_every_neighbor_of_the_winner_was_evaluated(self):
        params = {"umap_dims": [4, 5, 6], "umap_n_neighbors": [5, 10, 15], "umap_min_dist": [0.0],
                  "umap_metrics": ["cosine"], "hdbscan_min_cluster_size": [35, 40],
                  "hdbscan_min_samples": [25, 30, 35], "hdbscan_metrics": ["euclidean"]}
        best = pd.Series({"umap_dim": 5, "umap_n_neighbors": 10, "umap_min_dist": 0.0, "umap_metric": "cosine",
                          "hdbscan_min_cluster_size": 35, "hdbscan_min_samples": 30, "hdbscan_metric": "euclidean"})
        evaluated = pd.DataFrame([{**best.to_dict(), "hdbscan_min_cluster_size": 30}])
        with tempfile.TemporaryDirectory() as tmpdir:
            grid_path = Path(tmpdir) / "model_umap_hdbscan_full_params.json"
            write_parameter_grid(params, grid_path)
            _params, changes, round_index = prepare_boundary_expansion(params, best, grid_path, evaluated=evaluated)
            self.assertIsNone(round_index)
            self.assertEqual(changes, {})
            self.assertEqual(expansion_metadata(grid_path)["status"], "exhausted")

    def test_min_samples_always_has_three_values_with_floor(self):
        for winner, expected in (
                (25, [25, 30, 35]),
                (30, [25, 30, 35]),
                (35, [30, 35, 40]),
                (45, [40, 45, 50]),
        ):
            with self.subTest(winner=winner):
                best = self.best.copy()
                best["hdbscan_min_samples"] = winner
                expanded, _changes = expand_parameter_grid(self.params, best)
                self.assertEqual(expanded["hdbscan_min_samples"], expected)

    def test_model_grid_advances_until_no_parameter_changes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            grid_path = Path(tmpdir) / "model_umap_hdbscan_full_params.json"
            write_parameter_grid(self.params, grid_path)

            expanded, changes, round_index = prepare_boundary_expansion(
                self.params,
                self.best,
                grid_path,
            )
            self.assertEqual(round_index, 1)
            mark_boundary_expansion_complete(grid_path, 1, selected_round=0)

            interior_best = self.best.copy()
            interior_best["umap_dim"] = 4
            second, second_changes, next_round = prepare_boundary_expansion(
                expanded,
                interior_best,
                grid_path,
            )

            self.assertIsNone(next_round)
            self.assertEqual(second, expanded)
            self.assertEqual(second_changes, {})
            document = json.loads(grid_path.read_text(encoding="utf-8"))
            self.assertEqual(document["umap_min_dist"], [0.0])
            metadata = document["_boundary_expansion"]
            self.assertEqual(metadata["status"], "exhausted")
            self.assertEqual(metadata["completed_rounds"], 1)
            self.assertEqual(metadata["selected_round"], 0)
            self.assertEqual(metadata["upper_boundary_parameters"], [])

    def test_expansion_stops_after_five_completed_rounds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            grid_path = Path(tmpdir) / "model_umap_hdbscan_full_params.json"
            write_parameter_grid(self.params, grid_path)
            params = self.params
            best = self.best.copy()

            for round_index in range(1, MAX_EXPANSION_ROUNDS + 1):
                best["umap_n_neighbors"] = max(params["umap_n_neighbors"])
                params, _changes, prepared_round = prepare_boundary_expansion(
                    params,
                    best,
                    grid_path,
                )
                self.assertEqual(prepared_round, round_index)
                mark_boundary_expansion_complete(
                    grid_path,
                    round_index,
                    selected_round=round_index,
                )

            best["umap_n_neighbors"] = max(params["umap_n_neighbors"])
            stopped, changes, prepared_round = prepare_boundary_expansion(
                params,
                best,
                grid_path,
            )

            self.assertEqual(stopped, params)
            self.assertEqual(changes, {})
            self.assertIsNone(prepared_round)
            metadata = expansion_metadata(grid_path)
            self.assertEqual(metadata["status"], "capped")
            self.assertEqual(metadata["completed_rounds"], MAX_EXPANSION_ROUNDS)
            self.assertIn("umap_n_neighbors", metadata["upper_boundary_parameters"])

    def test_completed_schema_one_run_continues_at_round_two(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            grid_path = Path(tmpdir) / "model_umap_hdbscan_full_params.json"
            metadata = {
                "schema_version": 1,
                "status": "complete",
                "source_best": {},
                "changes": {},
            }
            write_parameter_grid(self.params, grid_path, metadata=metadata)
            best = self.best.copy()
            best["umap_n_neighbors"] = 15

            expanded, changes, round_index = prepare_boundary_expansion(
                self.params,
                best,
                grid_path,
                selected_round=1,
                finalized_selected_round=1,
            )

            self.assertEqual(round_index, 2)
            self.assertEqual(expanded["umap_n_neighbors"], [10, 15, 20])
            self.assertIn("umap_n_neighbors", changes)
            migrated = expansion_metadata(grid_path)
            self.assertEqual(migrated["completed_rounds"], 1)
            self.assertEqual(migrated["migrated_from_status"], "complete")
            self.assertEqual([item["round_index"] for item in migrated["rounds"]], [1, 2])
            self.assertEqual(migrated["rounds"][0]["status"], "complete")
            self.assertEqual(migrated["rounds"][1]["status"], "prepared")

    def test_distributed_finalize_preserves_frame_metadata(self):
        frame_metadata = [
            {"traj": 41, "frame": 0},
            {"traj": 42, "frame": 1},
        ]
        args = types.SimpleNamespace(
            model_prefix="protein_tae_20250101",
            clustering_array_stage="finalize",
            clustering_shard_index=None,
            clustering_round=1,
            clustering_workers=1,
            clustering_timing_details=False,
            re_scan=False,
            target="test_target",
            map_walkers=True,
        )
        timing = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(cluster_frame_embedding, "parse_common_args", return_value=args),
                patch.object(
                    cluster_frame_embedding,
                    "set_path",
                    return_value=str(Path(tmpdir) / args.model_prefix),
                ),
                patch.object(cluster_frame_embedding, "setup_logging"),
                patch.object(
                    cluster_frame_embedding,
                    "_load_normalized_embeddings",
                    return_value=(np.ones((2, 3)), frame_metadata),
                ),
                patch.object(cluster_frame_embedding, "expansion_metadata", return_value={
                    "status": "prepared",
                    "changes": {"umap_dims": {"after": [3, 4, 5]}},
                }),
                patch.object(
                    cluster_frame_embedding,
                    "finalize_distributed_scan",
                ) as finalize,
                patch.object(
                    cluster_frame_embedding.pd,
                    "read_csv",
                    return_value=pd.DataFrame([{"dbcv": 0.7}]),
                ),
                patch.object(
                    cluster_frame_embedding,
                    "load_distributed_candidate",
                    return_value=object(),
                ),
                patch.object(cluster_frame_embedding, "_run_final_clustering") as run_final,
                patch.object(cluster_frame_embedding, "mark_boundary_expansion_finalized"),
                patch.object(
                    cluster_frame_embedding,
                    "ClusteringTimingCollector",
                    return_value=timing,
                ),
                patch.object(cluster_frame_embedding.config, "plot_dir", tmpdir),
            ):
                cluster_frame_embedding.main()

        finalize.assert_called_once()
        self.assertIs(run_final.call_args.args[3], frame_metadata)

    def test_completed_expansion_skips_remerge_during_final_rerun(self):
        args = types.SimpleNamespace(
            model_prefix="protein_tae_20250101",
            clustering_array_stage="finalize",
            clustering_shard_index=None,
            clustering_round=1,
            clustering_workers=1,
            clustering_timing_details=False,
            re_scan=False,
            target="test_target",
            map_walkers=True,
        )
        timing = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(cluster_frame_embedding, "parse_common_args", return_value=args),
                patch.object(
                    cluster_frame_embedding,
                    "set_path",
                    return_value=str(Path(tmpdir) / args.model_prefix),
                ),
                patch.object(cluster_frame_embedding, "setup_logging"),
                patch.object(
                    cluster_frame_embedding,
                    "_load_normalized_embeddings",
                    return_value=(np.ones((2, 3)), [{"traj": 41}, {"traj": 42}]),
                ),
                patch.object(
                    cluster_frame_embedding,
                    "expansion_metadata",
                    return_value={"status": "exhausted", "changes": {"umap_dims": {}}},
                ),
                patch.object(
                    cluster_frame_embedding,
                    "finalize_distributed_scan",
                ) as finalize,
                patch.object(
                    cluster_frame_embedding.pd,
                    "read_csv",
                    return_value=pd.DataFrame([{"dbcv": 0.7}]),
                ),
                patch.object(
                    cluster_frame_embedding,
                    "load_distributed_candidate",
                    return_value=object(),
                ),
                patch.object(cluster_frame_embedding, "_run_final_clustering") as run_final,
                patch.object(cluster_frame_embedding, "mark_boundary_expansion_finalized"),
                patch.object(
                    cluster_frame_embedding,
                    "ClusteringTimingCollector",
                    return_value=timing,
                ),
                patch.object(cluster_frame_embedding.config, "plot_dir", tmpdir),
            ):
                cluster_frame_embedding.main()

        finalize.assert_not_called()
        run_final.assert_called_once()

    def test_finalize_rejects_scan_without_retained_candidate(self):
        args = types.SimpleNamespace(
            model_prefix="protein_tae_20250101",
            clustering_array_stage="finalize",
            clustering_shard_index=None,
            clustering_round=1,
            clustering_workers=1,
            clustering_timing_details=False,
            re_scan=False,
            target="test_target",
            map_walkers=True,
        )
        timing = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(cluster_frame_embedding, "parse_common_args", return_value=args),
                patch.object(
                    cluster_frame_embedding,
                    "set_path",
                    return_value=str(Path(tmpdir) / args.model_prefix),
                ),
                patch.object(cluster_frame_embedding, "setup_logging"),
                patch.object(
                    cluster_frame_embedding,
                    "_load_normalized_embeddings",
                    return_value=(np.ones((2, 3)), [{"traj": 41}, {"traj": 42}]),
                ),
                patch.object(
                    cluster_frame_embedding,
                    "expansion_metadata",
                    return_value={"status": "exhausted", "changes": {}},
                ),
                patch.object(
                    cluster_frame_embedding.pd,
                    "read_csv",
                    return_value=pd.DataFrame([{"dbcv": 0.7}]),
                ),
                patch.object(
                    cluster_frame_embedding,
                    "load_distributed_candidate",
                    return_value=None,
                ),
                patch.object(cluster_frame_embedding, "_run_final_clustering") as run_final,
                patch.object(
                    cluster_frame_embedding,
                    "ClusteringTimingCollector",
                    return_value=timing,
                ),
                patch.object(cluster_frame_embedding.config, "plot_dir", tmpdir),
            ):
                with self.assertRaisesRegex(RuntimeError, "--re_scan"):
                    cluster_frame_embedding.main()

        run_final.assert_not_called()

    def test_explicit_recovery_rebuilds_legacy_winner_before_finalization(self):
        args = types.SimpleNamespace(
            model_prefix="protein_tae_20250101",
            clustering_array_stage="finalize",
            clustering_shard_index=None,
            clustering_round=1,
            clustering_workers=4,
            clustering_timing_details=False,
            recover_missing_clustering_candidate=True,
            re_scan=False,
            target="test_target",
            map_walkers=True,
        )
        timing = MagicMock()
        recovered_candidate = object()

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path_prefix = str(Path(tmpdir) / args.model_prefix)
            embedding_path = f"{model_path_prefix}_frame_embeddings.csv.gz"
            embeddings = np.ones((2, 3))
            with (
                patch.object(cluster_frame_embedding, "parse_common_args", return_value=args),
                patch.object(
                    cluster_frame_embedding,
                    "set_path",
                    return_value=model_path_prefix,
                ),
                patch.object(cluster_frame_embedding, "setup_logging"),
                patch.object(
                    cluster_frame_embedding,
                    "_load_normalized_embeddings",
                    return_value=(embeddings, [{"traj": 41}, {"traj": 42}]),
                ),
                patch.object(
                    cluster_frame_embedding,
                    "expansion_metadata",
                    return_value={"status": "exhausted", "changes": {}},
                ),
                patch.object(
                    cluster_frame_embedding,
                    "finalize_distributed_scan",
                ) as finalize,
                patch.object(
                    cluster_frame_embedding,
                    "recover_distributed_candidate",
                    return_value=recovered_candidate,
                ) as recover,
                patch.object(
                    cluster_frame_embedding.pd,
                    "read_csv",
                    return_value=pd.DataFrame([{"dbcv": 0.7}]),
                ),
                patch.object(cluster_frame_embedding, "prune_distributed_candidates"),
                patch.object(cluster_frame_embedding, "_run_final_clustering") as run_final,
                patch.object(cluster_frame_embedding, "mark_boundary_expansion_finalized"),
                patch.object(
                    cluster_frame_embedding,
                    "ClusteringTimingCollector",
                    return_value=timing,
                ),
                patch.object(cluster_frame_embedding.config, "plot_dir", tmpdir),
            ):
                cluster_frame_embedding.main()

        finalize.assert_not_called()
        recover.assert_called_once_with(
            model_path_prefix,
            embedding_path,
            embeddings,
            seed=cluster_frame_embedding.config_seed,
            n_workers=4,
            timing=timing,
        )
        self.assertIs(run_final.call_args.kwargs["retained_candidate"], recovered_candidate)


if __name__ == "__main__":
    unittest.main()
