import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ai_arr.clustering.boundary_expansion import (
    expansion_metadata,
    mark_boundary_expansion_finalized,
)
from ai_arr.clustering.distributed import (
    NoEligibleConfigurationError,
    _merge_prior_results,
    boundary_expansion_state,
    carried_into_grid_extension,
    distributed_scan_plan,
    finalize_distributed_scan,
    load_distributed_candidate,
    prepare_distributed_boundary_expansion,
    prepare_distributed_scan,
    prune_distributed_candidates,
    recover_distributed_candidate,
    restore_distributed_scan_results,
    run_distributed_shard,
    umap_groups,
)
from ai_arr.clustering.search import RetainedClusteringCandidate, UmapTaskResult


class TestDistributedClustering(unittest.TestCase):
    def setUp(self):
        self.params = {
            "umap_dims": [3],
            "umap_n_neighbors": [5],
            "umap_min_dist": [0.0],
            "umap_metrics": ["cosine", "euclidean"],
            "hdbscan_min_cluster_size": [30],
            "hdbscan_min_samples": [25],
            "hdbscan_metrics": ["euclidean"],
        }

    @staticmethod
    def _result(metric, dbcv):
        return {
            "umap_dim": 3,
            "umap_n_neighbors": 5,
            "umap_min_dist": 0.0,
            "umap_metric": metric,
            "hdbscan_min_cluster_size": 30,
            "hdbscan_min_samples": 25,
            "hdbscan_metric": "euclidean",
            "n_clusters": 6,
            "n_noise": 1,
            "noise_ratio": 0.01,
            "silhouette": 0.7,
            "m_silhouette": 0.8,
            "dbcv": dbcv,
            "metric_status": "complete",
            "error": None,
        }

    def test_umap_groups_are_deterministic(self):
        params = dict(self.params)
        params["umap_dims"] = [3, 2]
        params["umap_n_neighbors"] = [15, 5]
        self.assertEqual(
            umap_groups(params),
            [
                (2, 5, 0.0, "cosine"),
                (2, 5, 0.0, "euclidean"),
                (2, 15, 0.0, "cosine"),
                (2, 15, 0.0, "euclidean"),
                (3, 5, 0.0, "cosine"),
                (3, 5, 0.0, "euclidean"),
                (3, 15, 0.0, "cosine"),
                (3, 15, 0.0, "euclidean"),
            ],
        )

    def test_prepared_scan_resumes_after_output_root_is_renamed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # The old name is deliberate: this fixture exercises root relocation.
            old_root = Path(tmpdir) / "plots"
            run_dir = old_root / "temp_models" / "protein_tae_20250101"
            run_dir.mkdir(parents=True)
            prefix = run_dir / run_dir.name
            Path(f"{prefix}_umap_hdbscan_full_params.json").write_text(json.dumps(self.params))
            embedding = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding.write_bytes(b"generated embeddings")
            prepared = prepare_distributed_scan(prefix, embedding, n_points=100)
            shard = run_dir / "clustering_array" / prepared["shards"][0]["result_file"]
            pd.DataFrame([self._result("cosine", 0.7)]).to_csv(shard, index=False)
            before = {path.relative_to(old_root): path.read_bytes()
                      for path in old_root.rglob("*") if path.is_file()}

            new_root = old_root.rename(Path(tmpdir) / "analysis")
            relocated = new_root / run_dir.relative_to(old_root) / prefix.name
            resumed = prepare_distributed_scan(
                relocated, f"{relocated}_frame_embeddings.csv.gz", n_points=100)

            self.assertEqual(resumed, prepared)
            self.assertEqual({path.relative_to(new_root): path.read_bytes()
                              for path in new_root.rglob("*") if path.is_file()}, before)

    def test_prepare_plan_and_finalize_preserve_exact_ranking(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            model_prefix = run_dir.name
            prefix = run_dir / model_prefix
            grid_path = Path(f"{prefix}_umap_hdbscan_full_params.json")
            grid_path.write_text(json.dumps(self.params), encoding="utf-8")
            embedding_path = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding_path.write_bytes(b"stable-embedding-input")

            shard_count, planned_dir, hdbscan_combinations = distributed_scan_plan(
                prefix
            )
            self.assertEqual(shard_count, 2)
            self.assertEqual(planned_dir, run_dir)
            self.assertEqual(hdbscan_combinations, 1)

            manifest = prepare_distributed_scan(
                prefix,
                embedding_path,
                n_points=100,
            )
            array_dir = run_dir / "clustering_array"
            rows = {
                "cosine": self._result("cosine", 0.7003),
                "euclidean": self._result("euclidean", 0.7004),
            }
            for shard in manifest["shards"]:
                result_path = array_dir / shard["result_file"]
                result_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([rows[shard["umap_metric"]]]).to_csv(
                    result_path,
                    index=False,
                )

            merged, ranked = finalize_distributed_scan(
                prefix,
                embedding_path,
                n_points=100,
            )

            self.assertEqual(len(merged), 2)
            self.assertEqual(ranked.iloc[0]["umap_metric"], "euclidean")
            best_path = Path(f"{prefix}_umap_hdbscan_best_params.csv")
            with best_path.open(newline="") as handle:
                best_row = next(csv.DictReader(handle))
            self.assertEqual(best_row["umap_metric"], "euclidean")
            self.assertEqual(best_row["dbcv"], "0.700")

    def test_restore_accepts_only_metadata_change_to_completed_grid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            grid_path = Path(f"{prefix}_umap_hdbscan_full_params.json")
            grid_path.write_text(json.dumps(self.params), encoding="utf-8")
            embedding_path = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding_path.write_bytes(b"stable-embedding-input")
            manifest = prepare_distributed_scan(
                prefix,
                embedding_path,
                n_points=100,
            )
            for shard in manifest["shards"]:
                result = self._result(shard["umap_metric"], 0.7)
                shard_path = (
                    run_dir
                    / "clustering_array"
                    / shard["result_file"]
                )
                shard_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([result]).to_csv(shard_path, index=False)

            completed_grid = dict(self.params)
            completed_grid["_boundary_expansion"] = {"status": "complete"}
            grid_path.write_text(json.dumps(completed_grid), encoding="utf-8")

            merged, ranked = restore_distributed_scan_results(
                prefix,
                embedding_path,
                n_points=100,
            )

            self.assertEqual(len(merged), 2)
            self.assertEqual(len(ranked), 2)

    def test_restore_rejects_changed_grid_parameters(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            grid_path = Path(f"{prefix}_umap_hdbscan_full_params.json")
            grid_path.write_text(json.dumps(self.params), encoding="utf-8")
            embedding_path = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding_path.write_bytes(b"stable-embedding-input")
            manifest = prepare_distributed_scan(
                prefix,
                embedding_path,
                n_points=100,
            )
            for shard in manifest["shards"]:
                result = self._result(shard["umap_metric"], 0.7)
                shard_path = (
                    run_dir
                    / "clustering_array"
                    / shard["result_file"]
                )
                shard_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([result]).to_csv(shard_path, index=False)

            changed_grid = dict(self.params)
            changed_grid["umap_dims"] = [3, 4]
            changed_grid["_boundary_expansion"] = {"status": "complete"}
            grid_path.write_text(json.dumps(changed_grid), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "do not match"):
                restore_distributed_scan_results(
                    prefix,
                    embedding_path,
                    n_points=100,
                )

    def test_recovery_starts_from_restored_shard_results(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            selected = self._result("cosine", 0.7)
            other = self._result("euclidean", 0.6)
            recovered_row = {**selected, "dbcv": 0.8}
            candidate = RetainedClusteringCandidate(
                key=tuple(recovered_row[column] for column in (
                    "umap_dim",
                    "umap_n_neighbors",
                    "umap_min_dist",
                    "umap_metric",
                    "hdbscan_min_cluster_size",
                    "hdbscan_min_samples",
                    "hdbscan_metric",
                )),
                umap_embeddings=np.ones((100, 2), dtype=np.float32),
                labels=np.arange(100, dtype=np.int64) % 6,
                silhouette=0.7,
                modified_silhouette=0.8,
                dbcv=0.8,
                n_clusters=6,
                result_dbcv=0.8,
            )
            outcome = UmapTaskResult(
                results=[recovered_row],
                log_lines=[],
                timing_records=[],
                timing_summary={},
                candidate=candidate,
            )

            with (
                # Shard restoration is mocked, so its presence check is too.
                patch("ai_arr.clustering.distributed._require_restorable_scan"),
                patch(
                    "ai_arr.clustering.distributed.restore_distributed_scan_results",
                    return_value=(
                        pd.DataFrame([selected, other]),
                        pd.DataFrame([selected, other]),
                    ),
                ) as restore,
                patch(
                    "ai_arr.clustering.distributed.process_umap_parallel_hdbscan",
                    return_value=outcome,
                ) as search,
            ):
                actual = recover_distributed_candidate(
                    prefix,
                    Path(f"{prefix}_frame_embeddings.csv.gz"),
                    np.ones((100, 3)),
                    seed=42,
                    n_workers=2,
                )

            self.assertEqual(actual.key, candidate.key)
            restore.assert_called_once()
            self.assertEqual(search.call_count, 1)
            self.assertEqual(search.call_args.args[0], (3, 5, 0.0, "cosine"))
            self.assertEqual(search.call_args.kwargs["allowed_keys"], {candidate.key})
            best_row = pd.read_csv(
                f"{prefix}_umap_hdbscan_best_params.csv"
            ).iloc[0]
            self.assertEqual(best_row["umap_metric"], "cosine")
            self.assertEqual(best_row["dbcv"], 0.8)

    def test_prepare_records_runtime_environment_once(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            Path(f"{prefix}_umap_hdbscan_full_params.json").write_text(
                json.dumps(self.params),
                encoding="utf-8",
            )
            embedding_path = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding_path.write_bytes(b"stable-embedding-input")
            environment = {
                "cpu_model": "test CPU",
                "packages": {"numpy": "test-version"},
            }

            with patch(
                "ai_arr.clustering.distributed.get_runtime_environment",
                return_value=environment,
            ) as runtime:
                first = prepare_distributed_scan(
                    prefix,
                    embedding_path,
                    n_points=100,
                )
                second = prepare_distributed_scan(
                    prefix,
                    embedding_path,
                    n_points=100,
                )

            self.assertEqual(first["runtime_environment"], environment)
            self.assertEqual(second["runtime_environment"], environment)
            runtime.assert_called_once_with()
            stored = json.loads(
                (run_dir / "clustering_array" / "manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(stored["runtime_environment"], environment)

    def test_rescan_plan_and_prepare_refresh_from_current_template(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            run_grid = Path(f"{prefix}_umap_hdbscan_full_params.json")
            run_grid.write_text(json.dumps(self.params), encoding="utf-8")
            embedding_path = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding_path.write_bytes(b"stable-embedding-input")
            prepare_distributed_scan(prefix, embedding_path, n_points=100)

            replacement = dict(self.params)
            replacement["umap_dims"] = [3, 4]
            replacement["hdbscan_min_cluster_size"] = [30, 35]
            template_path = Path(tmpdir) / "replacement-template.json"
            template_path.write_text(json.dumps(replacement), encoding="utf-8")

            with patch(
                "ai_arr.clustering.distributed.clustering_grid_template",
                template_path,
            ):
                resumed_plan = distributed_scan_plan(prefix)
                replacement_plan = distributed_scan_plan(prefix, re_scan=True)
                manifest = prepare_distributed_scan(
                    prefix,
                    embedding_path,
                    n_points=100,
                    re_scan=True,
                )

            self.assertEqual(resumed_plan[0], 2)
            self.assertEqual(resumed_plan[2], 1)
            self.assertEqual(replacement_plan[0], 4)
            self.assertEqual(replacement_plan[2], 2)
            self.assertEqual(json.loads(run_grid.read_text(encoding="utf-8")), replacement)
            self.assertEqual(len(manifest["shards"]), 4)
            self.assertTrue(all(shard["expected_rows"] == 2 for shard in manifest["shards"]))

    def test_finalize_rejects_an_incomplete_shard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            Path(f"{prefix}_umap_hdbscan_full_params.json").write_text(
                json.dumps(self.params),
                encoding="utf-8",
            )
            embedding_path = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding_path.write_bytes(b"stable-embedding-input")
            manifest = prepare_distributed_scan(
                prefix,
                embedding_path,
                n_points=100,
            )
            first = manifest["shards"][0]
            first_path = run_dir / "clustering_array" / first["result_file"]
            first_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([self._result(first["umap_metric"], 0.7)]).to_csv(
                first_path,
                index=False,
            )

            with self.assertRaisesRegex(ValueError, "Could not load clustering shard"):
                finalize_distributed_scan(prefix, embedding_path, n_points=100)

    def test_prepare_reports_mismatched_manifest_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            Path(f"{prefix}_umap_hdbscan_full_params.json").write_text(
                json.dumps(self.params),
                encoding="utf-8",
            )
            embedding_path = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding_path.write_bytes(b"stable-embedding-input")
            prepare_distributed_scan(prefix, embedding_path, n_points=100)

            embedding_path.write_bytes(b"changed-embedding-input")
            with self.assertRaisesRegex(
                ValueError,
                r"mismatched fields: embedding_size, embedding_sha256",
            ):
                prepare_distributed_scan(prefix, embedding_path, n_points=100)

    def test_shard_uses_one_umap_group_and_full_precision_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            Path(f"{prefix}_umap_hdbscan_full_params.json").write_text(
                json.dumps(self.params),
                encoding="utf-8",
            )
            embedding_path = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding_path.write_bytes(b"stable-embedding-input")
            prepare_distributed_scan(prefix, embedding_path, n_points=100)
            result = pd.DataFrame([self._result("cosine", 0.700123456789)])
            row = result.iloc[0]
            candidate = RetainedClusteringCandidate(
                key=tuple(row[column] for column in (
                    "umap_dim",
                    "umap_n_neighbors",
                    "umap_min_dist",
                    "umap_metric",
                    "hdbscan_min_cluster_size",
                    "hdbscan_min_samples",
                    "hdbscan_metric",
                )),
                umap_embeddings=np.arange(200, dtype=np.float32).reshape(100, 2),
                labels=np.arange(100, dtype=np.int64) % 6,
                silhouette=0.7,
                modified_silhouette=0.8,
                dbcv=0.700123456789,
                n_clusters=6,
                result_dbcv=0.700123456789,
            )
            group_result = UmapTaskResult(
                results=result.to_dict("records"),
                log_lines=[],
                timing_records=[],
                timing_summary={
                    "total_seconds": 1.0,
                    "umap_seconds": 0.1,
                    "hdbscan_seconds": 0.2,
                    "metric_seconds": 0.7,
                    "combination_count": 1,
                    "gate_counts": {"complete": 1},
                },
                candidate=candidate,
            )

            with patch(
                "ai_arr.clustering.distributed.process_umap_parallel_hdbscan",
                return_value=group_result,
            ) as search:
                actual = run_distributed_shard(
                    prefix,
                    embedding_path,
                    np.ones((100, 3)),
                    0,
                    seed=42,
                    n_workers=2,
                )

            self.assertEqual(actual.iloc[0]["dbcv"], 0.700123456789)
            self.assertEqual(search.call_args.args[:2], ((3, 5, 0.0, "cosine"), self.params))
            self.assertEqual(search.call_args.kwargs["n_workers"], 2)
            written = pd.read_csv(
                run_dir / "clustering_array" / "shard_000" / "results.csv"
            )
            self.assertEqual(written.iloc[0]["dbcv"], 0.700123456789)
            loaded = load_distributed_candidate(prefix, row, n_points=100)
            self.assertEqual(loaded.key, candidate.key)
            np.testing.assert_array_equal(
                loaded.umap_embeddings,
                candidate.umap_embeddings,
            )
            np.testing.assert_array_equal(loaded.labels, candidate.labels)

            retained = prune_distributed_candidates(
                prefix,
                best_row=row,
                n_points=100,
            )
            self.assertIsNotNone(retained)
            self.assertTrue(retained.is_file())
            prune_distributed_candidates(prefix)
            self.assertFalse(retained.exists())

    def test_shard_persists_a_completed_combination_before_worker_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            Path(f"{prefix}_umap_hdbscan_full_params.json").write_text(
                json.dumps(self.params),
                encoding="utf-8",
            )
            embedding_path = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding_path.write_bytes(b"stable-embedding-input")
            prepare_distributed_scan(prefix, embedding_path, n_points=100)
            completed = self._result("cosine", 0.700123456789)

            def fail_after_checkpoint(*_args, **kwargs):
                kwargs["result_callback"](completed)
                raise RuntimeError("simulated worker failure")

            with patch(
                "ai_arr.clustering.distributed.process_umap_parallel_hdbscan",
                side_effect=fail_after_checkpoint,
            ), self.assertRaisesRegex(RuntimeError, "simulated worker failure"):
                run_distributed_shard(
                    prefix,
                    embedding_path,
                    np.ones((100, 3)),
                    0,
                    seed=42,
                    n_workers=2,
                )

            written = pd.read_csv(
                run_dir / "clustering_array" / "shard_000" / "results.csv"
            )
            self.assertEqual(written.iloc[0]["dbcv"], 0.700123456789)

    def test_completed_expansion_decides_without_archived_working_directories(self):
        params = {
            "umap_dims": [3, 4, 5],
            "umap_n_neighbors": [5, 10, 15],
            "umap_min_dist": [0.0],
            "umap_metrics": ["euclidean"],
            "hdbscan_min_cluster_size": [30, 35, 40],
            "hdbscan_min_samples": [25, 30, 35],
            "hdbscan_metrics": ["euclidean"],
            "_boundary_expansion": {
                "schema_version": 2,
                "max_rounds": 5,
                "status": "complete",
                "completed_rounds": 1,
                "selected_round": 0,
                "finalized_selected_round": 0,
                "rounds": [],
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            Path(f"{prefix}_umap_hdbscan_full_params.json").write_text(
                json.dumps(params),
                encoding="utf-8",
            )
            embedding_path = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding_path.write_bytes(b"stable-embedding-input")
            best = self._result("euclidean", 0.9)
            best.update({
                "umap_dim": 4,
                "umap_n_neighbors": 10,
                "hdbscan_min_cluster_size": 35,
                "hdbscan_min_samples": 30,
            })
            other = {**best, "umap_dim": 3, "dbcv": 0.8}
            full_path = Path(f"{prefix}_umap_hdbscan_full_params.csv")
            pd.DataFrame([best, other]).to_csv(full_path, index=False)
            pd.DataFrame([best]).to_csv(
                f"{prefix}_umap_hdbscan_best_params.csv",
                index=False,
            )
            full_before = full_path.read_bytes()

            # No clustering_array*/ directories: the scan stage was archived.
            expansion = prepare_distributed_boundary_expansion(
                prefix,
                embedding_path,
                n_points=100,
            )

            self.assertEqual(expansion.action, "complete")
            self.assertEqual(full_path.read_bytes(), full_before)
            self.assertEqual(list(run_dir.glob("clustering_array*")), [])

    def test_recovery_explains_how_to_restore_archived_shards(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            with self.assertRaisesRegex(
                    FileNotFoundError,
                    "protein_tae_20250101_clustering_scan.tar.gz",
            ):
                recover_distributed_candidate(
                    prefix,
                    Path(f"{prefix}_frame_embeddings.csv.gz"),
                    np.ones((100, 3)),
                    seed=42,
                    n_workers=1,
                )

    def test_boundary_round_preserves_and_reranks_initial_results(self):
        params = {
            "umap_dims": [3, 4, 5],
            "umap_n_neighbors": [5, 10, 15],
            "umap_min_dist": [0.0],
            "umap_metrics": ["euclidean"],
            "hdbscan_min_cluster_size": [35, 40, 45],
            "hdbscan_min_samples": [25, 30, 35, 40],
            "hdbscan_metrics": ["euclidean"],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "protein_tae_20250101"
            run_dir.mkdir()
            prefix = run_dir / run_dir.name
            grid_path = Path(f"{prefix}_umap_hdbscan_full_params.json")
            grid_path.write_text(json.dumps(params), encoding="utf-8")
            embedding_path = Path(f"{prefix}_frame_embeddings.csv.gz")
            embedding_path.write_bytes(b"stable-embedding-input")

            best = self._result("euclidean", 0.900123456789)
            best.update({
                "umap_dim": 3,
                "umap_n_neighbors": 15,
                "hdbscan_min_cluster_size": 35,
                "hdbscan_min_samples": 30,
            })
            removed_edge = dict(best)
            removed_edge.update({"umap_n_neighbors": 5, "dbcv": 0.8})
            removed_hdbscan = dict(best)
            removed_hdbscan.update({
                "hdbscan_min_cluster_size": 45,
                "hdbscan_min_samples": 40,
                "dbcv": 0.75,
            })
            pd.DataFrame([best, removed_edge, removed_hdbscan]).to_csv(
                f"{prefix}_umap_hdbscan_full_params.csv",
                index=False,
            )
            pd.DataFrame([best]).to_csv(
                f"{prefix}_umap_hdbscan_best_params.csv",
                index=False,
            )

            expansion = prepare_distributed_boundary_expansion(
                prefix,
                embedding_path,
                n_points=100,
            )
            manifest = expansion.manifest
            hdbscan_combinations = expansion.hdbscan_combinations

            self.assertEqual(expansion.action, "scan")
            self.assertEqual(expansion.round_index, 1)
            self.assertEqual(boundary_expansion_state(prefix), "prepared")
            self.assertEqual(len(manifest["shards"]), 9)
            self.assertEqual(hdbscan_combinations, 9)
            self.assertEqual(expansion.shard_indices, tuple(range(9)))
            expanded = json.loads(grid_path.read_text(encoding="utf-8"))
            self.assertEqual(expanded["umap_dims"], [3, 4, 5])
            self.assertEqual(expanded["umap_n_neighbors"], [10, 15, 20])
            self.assertEqual(expanded["umap_min_dist"], [0.0])
            self.assertEqual(expanded["hdbscan_min_cluster_size"], [30, 35, 40])
            self.assertEqual(expanded["hdbscan_min_samples"], [25, 30, 35])
            for shard in manifest["shards"]:
                seeded_path = (
                    run_dir / "clustering_array_round_1" / shard["result_file"]
                )
                if seeded_path.is_file():
                    seeded = pd.read_csv(seeded_path)
                    self.assertNotIn(45, set(seeded["hdbscan_min_cluster_size"]))
                    self.assertNotIn(40, set(seeded["hdbscan_min_samples"]))
                    self.assertNotIn(5, set(seeded["umap_n_neighbors"]))

            for shard in manifest["shards"]:
                rows = []
                for min_cluster_size in expanded["hdbscan_min_cluster_size"]:
                    for min_samples in expanded["hdbscan_min_samples"]:
                        row = dict(best)
                        row.update({
                            "umap_dim": shard["umap_dim"],
                            "umap_n_neighbors": shard["n_neighbors"],
                            "umap_min_dist": shard["min_dist"],
                            "umap_metric": shard["umap_metric"],
                            "hdbscan_min_cluster_size": min_cluster_size,
                            "hdbscan_min_samples": min_samples,
                            "dbcv": 0.7,
                        })
                        if all(
                                row[key] == best[key]
                                for key in (
                                    "umap_dim",
                                    "umap_n_neighbors",
                                    "hdbscan_min_cluster_size",
                                    "hdbscan_min_samples",
                                )
                        ):
                            row["dbcv"] = 0.9
                        rows.append(row)
                result_path = (
                    run_dir / "clustering_array_round_1" / shard["result_file"]
                )
                result_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(result_path, index=False)

            partial_path = (
                run_dir
                / "clustering_array_round_1"
                / manifest["shards"][0]["result_file"]
            )
            complete_shard = pd.read_csv(partial_path)
            complete_shard.iloc[:-1].to_csv(partial_path, index=False)
            resumed = prepare_distributed_boundary_expansion(
                prefix,
                embedding_path,
                n_points=100,
            )
            self.assertEqual(resumed.action, "scan")
            self.assertEqual(resumed.round_index, 1)
            self.assertEqual(resumed.shard_indices, (0,))
            complete_shard.to_csv(partial_path, index=False)

            merged, ranked = finalize_distributed_scan(
                prefix,
                embedding_path,
                n_points=100,
                round_index=1,
            )

            self.assertEqual(len(merged), 83)
            self.assertEqual(ranked.iloc[0]["dbcv"], 0.900123456789)
            self.assertEqual(ranked.iloc[0]["umap_n_neighbors"], 15)
            self.assertIn(5, set(merged["umap_n_neighbors"]))


class TestSearchWithoutEligibleConfiguration(unittest.TestCase):
    PARAMS = {
        "umap_dims": [3],
        "umap_n_neighbors": [10],
        "umap_min_dist": [0.0],
        "umap_metrics": ["cosine", "euclidean"],
        "hdbscan_min_cluster_size": [30],
        "hdbscan_min_samples": [25],
        "hdbscan_metrics": ["euclidean"],
    }

    @staticmethod
    def _noisy_row(metric, n_noise):
        # Rejected by the noise gate before quality metrics are computed.
        return {
            "umap_dim": 3,
            "umap_n_neighbors": 10,
            "umap_min_dist": 0.0,
            "umap_metric": metric,
            "hdbscan_min_cluster_size": 30,
            "hdbscan_min_samples": 25,
            "hdbscan_metric": "euclidean",
            "n_clusters": 6,
            "n_noise": n_noise,
            "noise_ratio": n_noise / 100,
            "silhouette": np.nan,
            "m_silhouette": np.nan,
            "dbcv": np.nan,
            "metric_status": "too_much_noise",
            "error": None,
        }

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        run_dir = Path(self._tmpdir.name) / "protein_tae_20250101"
        run_dir.mkdir()
        self.prefix = run_dir / run_dir.name
        self.grid_path = Path(f"{self.prefix}_umap_hdbscan_full_params.json")
        self.grid_path.write_text(json.dumps(self.PARAMS), encoding="utf-8")
        self.full_path = Path(f"{self.prefix}_umap_hdbscan_full_params.csv")
        self.best_path = Path(f"{self.prefix}_umap_hdbscan_best_params.csv")
        self.embedding_path = Path(f"{self.prefix}_frame_embeddings.csv.gz")
        self.embedding_path.write_bytes(b"stable-embedding-input")
        self.manifest = prepare_distributed_scan(
            self.prefix,
            self.embedding_path,
            n_points=100,
        )
        self.array_dir = run_dir / "clustering_array"

    def _write_shards(self):
        noise = {"cosine": 18, "euclidean": 20}
        for shard in self.manifest["shards"]:
            metric = shard["umap_metric"]
            path = self.array_dir / shard["result_file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([self._noisy_row(metric, noise[metric])]).to_csv(path, index=False)

    def test_finalize_records_every_row_and_reports_the_considered_population(self):
        self._write_shards()
        self.best_path.write_text("stale\n", encoding="utf-8")

        with self.assertRaisesRegex(
                NoEligibleConfigurationError,
                "No suitable UMAP\\+HDBSCAN configuration found",
        ) as raised:
            finalize_distributed_scan(self.prefix, self.embedding_path, n_points=100)

        self.assertEqual(len(pd.read_csv(self.full_path)), 2)
        self.assertFalse(self.best_path.exists())
        self.assertEqual(raised.exception.summary, {
            "result_rows": 2,
            "considered_rows": 2,
            "metric_status_counts": {"too_much_noise": 2},
            "min_noise_frames": 18,
            "min_noise_ratio": 0.18,
            "max_noise_frames_exclusive": 15,
            "n_points": 100,
        })

    def test_coordinator_records_a_terminal_search_and_is_idempotent(self):
        # Shards are still pending, so the scan itself must be resumed.
        self.assertEqual(boundary_expansion_state(self.prefix), "unavailable")
        self._write_shards()
        # A completed scan whose coordinator has not finished resumes there.
        self.assertEqual(boundary_expansion_state(self.prefix), "needed")

        plan = prepare_distributed_boundary_expansion(
            self.prefix,
            self.embedding_path,
            n_points=100,
        )

        self.assertEqual((plan.action, plan.round_index), ("no_eligible", 0))
        metadata = expansion_metadata(self.grid_path)
        self.assertEqual(metadata["status"], "no_eligible")
        self.assertIsNone(metadata["selected_round"])
        self.assertIsNone(metadata["finalized_selected_round"])
        self.assertEqual(metadata["no_eligible_configuration"]["min_noise_frames"], 18)
        self.assertEqual(boundary_expansion_state(self.prefix), "no_eligible")
        self.assertEqual(len(pd.read_csv(self.full_path)), 2)
        self.assertFalse(self.best_path.exists())

        grid_before = self.grid_path.read_bytes()
        again = prepare_distributed_boundary_expansion(
            self.prefix,
            self.embedding_path,
            n_points=100,
        )
        self.assertEqual((again.action, again.round_index), ("no_eligible", 0))
        self.assertEqual(self.grid_path.read_bytes(), grid_before)


def _extension_row(n_neighbors, min_cluster_size, dbcv, *, status="complete"):
    row = {
        "umap_dim": 3,
        "umap_n_neighbors": n_neighbors,
        "umap_min_dist": 0.0,
        "umap_metric": "euclidean",
        "hdbscan_min_cluster_size": min_cluster_size,
        "hdbscan_min_samples": 25,
        "hdbscan_metric": "euclidean",
        "n_clusters": 700,
        "n_noise": 1,
        "noise_ratio": 0.01,
        "silhouette": 0.7,
        "m_silhouette": 0.8,
        "dbcv": dbcv,
        "metric_status": status,
        "error": None,
    }
    if status == "too_many_clusters":
        # Stopped by the former cluster-count limit before any metric.
        row.update({
            "n_clusters": 1300,
            "silhouette": np.nan,
            "m_silhouette": np.nan,
            "dbcv": np.nan,
        })
    return row


class TestGridExtension(unittest.TestCase):
    OLD_GRID = {
        "umap_dims": [3],
        "umap_n_neighbors": [5, 10],
        "umap_min_dist": [0.0],
        "umap_metrics": ["euclidean"],
        "hdbscan_min_cluster_size": [20, 30],
        "hdbscan_min_samples": [25],
        "hdbscan_metrics": ["euclidean"],
        "_boundary_expansion": {
            "schema_version": 2,
            "max_rounds": 5,
            "status": "exhausted",
            "completed_rounds": 1,
            "selected_round": 0,
            "finalized_selected_round": 0,
            "rounds": [],
        },
    }
    TEMPLATE = {
        "umap_dims": [3],
        "umap_n_neighbors": [10],
        "umap_min_dist": [0.0],
        "umap_metrics": ["euclidean"],
        "hdbscan_min_cluster_size": [30, 35],
        "hdbscan_min_samples": [25],
        "hdbscan_metrics": ["euclidean"],
    }
    # Outside the new grid: one complete winner below the floors and one row
    # stopped by the former cluster limit. Inside it: one complete row and one
    # row stopped by the former cluster limit, which must be rescored.
    PRIOR_ROWS = [
        _extension_row(5, 20, 0.95),
        _extension_row(10, 20, np.nan, status="too_many_clusters"),
        _extension_row(10, 30, 0.7),
        _extension_row(10, 35, np.nan, status="too_many_clusters"),
    ]

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.run_dir = Path(self._tmpdir.name) / "protein_tae_20250101"
        self.run_dir.mkdir()
        self.prefix = self.run_dir / self.run_dir.name
        self.grid_path = Path(f"{self.prefix}_umap_hdbscan_full_params.json")
        self.grid_path.write_text(json.dumps(self.OLD_GRID), encoding="utf-8")
        self.full_path = Path(f"{self.prefix}_umap_hdbscan_full_params.csv")
        pd.DataFrame(self.PRIOR_ROWS).to_csv(self.full_path, index=False)
        self.best_path = Path(f"{self.prefix}_umap_hdbscan_best_params.csv")
        pd.DataFrame(self.PRIOR_ROWS[:1]).to_csv(self.best_path, index=False)
        self.embedding_path = Path(f"{self.prefix}_frame_embeddings.csv.gz")
        self.embedding_path.write_bytes(b"stable-embedding-input")
        template_path = Path(self._tmpdir.name) / "template.json"
        template_path.write_text(json.dumps(self.TEMPLATE), encoding="utf-8")
        template_patch = patch(
            "ai_arr.clustering.distributed.clustering_grid_template",
            template_path,
        )
        template_patch.start()
        self.addCleanup(template_patch.stop)

    def _extend(self):
        return prepare_distributed_scan(
            self.prefix,
            self.embedding_path,
            n_points=100,
            extend_grid=True,
        )

    def test_plan_sizes_the_extension_from_the_template(self):
        self.assertEqual(
            distributed_scan_plan(self.prefix, extend_grid=True),
            (1, self.run_dir, 2),
        )
        self.assertEqual(distributed_scan_plan(self.prefix), (2, self.run_dir, 2))

    def test_extension_keeps_prior_rows_and_rescores_incomplete_ones(self):
        manifest = self._extend()

        self.assertFalse(self.best_path.exists())
        # The new grid starts without the old boundary-expansion state.
        self.assertEqual(
            json.loads(self.grid_path.read_text(encoding="utf-8")),
            self.TEMPLATE,
        )
        extension = manifest["grid_extension"]
        self.assertEqual(extension["prior_result_rows"], 4)
        self.assertEqual(extension["previous_grid"], self.OLD_GRID)
        array_dir = self.run_dir / "clustering_array"
        self.assertEqual(len(pd.read_csv(array_dir / "prior_round_results.csv")), 4)
        shard_path = array_dir / "shard_000" / "results.csv"
        seeded = pd.read_csv(shard_path)
        self.assertEqual(sorted(seeded["hdbscan_min_cluster_size"]), [30, 35])
        self.assertEqual(set(seeded["umap_n_neighbors"]), {10})

        # Preparing again resumes the same extension.
        self.assertEqual(self._extend()["grid_extension"], extension)

        # The scan reuses the complete row and rescores the incomplete one.
        pd.DataFrame([
            self.PRIOR_ROWS[2],
            _extension_row(10, 35, 0.8),
        ]).to_csv(shard_path, index=False)
        merged, ranked = finalize_distributed_scan(
            self.prefix,
            self.embedding_path,
            n_points=100,
        )

        self.assertEqual(len(merged), 4)
        rows = {
            (row.umap_n_neighbors, row.hdbscan_min_cluster_size): row
            for row in merged.itertuples()
        }
        self.assertEqual(rows[(10, 35)].dbcv, 0.8)
        self.assertEqual(rows[(10, 35)].metric_status, "complete")
        self.assertEqual(rows[(5, 20)].dbcv, 0.95)
        self.assertEqual(rows[(10, 20)].metric_status, "too_many_clusters")
        # The prior winner is below the floors and is no longer selected.
        self.assertEqual(ranked["dbcv"].tolist(), [0.8, 0.7])
        self.assertEqual(len(pd.read_csv(self.full_path)), 4)
        self.assertEqual(pd.read_csv(self.best_path).iloc[0]["dbcv"], 0.8)

    def test_only_complete_reused_rows_count_as_carried_into_the_extension(self):
        def carried(row):
            return carried_into_grid_extension(self.prefix, pd.Series(row), n_points=100)

        self.assertFalse(carried(self.PRIOR_ROWS[2]))  # before the extension
        self._extend()
        # Reused without recomputation, so its shard keeps no arrays for it.
        self.assertTrue(carried(self.PRIOR_ROWS[2]))
        # Rescored by the extension, and rows that were never scanned.
        self.assertFalse(carried(_extension_row(10, 35, 0.8)))
        self.assertFalse(carried(_extension_row(15, 30, 0.8)))

    def test_extension_without_expansion_persists_the_ranking_for_finalization(self):
        # The current template brackets the winner, so round 0 ends the search.
        interior = {
            **self.TEMPLATE,
            "umap_n_neighbors": [5, 10, 15],
            "hdbscan_min_cluster_size": [30, 35, 40],
            "hdbscan_min_samples": [25, 30, 35],
        }
        (Path(self._tmpdir.name) / "template.json").write_text(
            json.dumps(interior), encoding="utf-8"
        )
        manifest = self._extend()
        self.assertFalse(self.best_path.exists())
        for shard in manifest["shards"]:
            rows = []
            for min_cluster_size in interior["hdbscan_min_cluster_size"]:
                for min_samples in interior["hdbscan_min_samples"]:
                    winner = (shard["n_neighbors"], min_cluster_size, min_samples) == (10, 35, 30)
                    row = _extension_row(shard["n_neighbors"], min_cluster_size, 0.9 if winner else 0.5)
                    row["hdbscan_min_samples"] = min_samples
                    rows.append(row)
            path = self.run_dir / "clustering_array" / shard["result_file"]
            pd.DataFrame(rows).to_csv(path, index=False)

        expansion = prepare_distributed_boundary_expansion(
            self.prefix,
            self.embedding_path,
            n_points=100,
        )

        self.assertEqual((expansion.action, expansion.round_index), ("finalize", 0))
        best = pd.read_csv(self.best_path).iloc[0]
        self.assertEqual(
            (best["umap_n_neighbors"], best["hdbscan_min_cluster_size"], best["hdbscan_min_samples"]),
            (10, 35, 30),
        )
        self.assertEqual(
            expansion_metadata(self.grid_path)["status"], "exhausted"
        )
        # Until the finalize stage runs, the wrapper must not report completion.
        self.assertEqual(boundary_expansion_state(self.prefix), "needed")
        mark_boundary_expansion_finalized(self.grid_path)
        self.assertEqual(boundary_expansion_state(self.prefix), "complete")

    def test_extension_refuses_unarchived_or_in_progress_searches(self):
        (self.run_dir / "clustering_array_round_1").mkdir()
        with self.assertRaisesRegex(FileExistsError, "Archive a completed scan stage"):
            self._extend()
        (self.run_dir / "clustering_array_round_1").rmdir()

        prepare_distributed_scan(
            self.prefix,
            self.embedding_path,
            n_points=100,
            re_scan=True,
        )
        pd.DataFrame(self.PRIOR_ROWS).to_csv(self.full_path, index=False)
        with self.assertRaisesRegex(FileExistsError, "Archive a completed scan stage"):
            self._extend()

    def test_extension_requires_results_and_excludes_rescan(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            prepare_distributed_scan(
                self.prefix,
                self.embedding_path,
                n_points=100,
                re_scan=True,
                extend_grid=True,
            )
        with self.assertRaisesRegex(ValueError, "initial clustering round"):
            prepare_distributed_scan(
                self.prefix,
                self.embedding_path,
                n_points=100,
                extend_grid=True,
                round_index=1,
            )
        self.full_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "run an ordinary scan"):
            self._extend()


class TestPriorRoundMerge(unittest.TestCase):
    def test_rescored_rows_replace_incomplete_prior_rows(self):
        prior_complete = _extension_row(10, 30, 0.700123456789)
        prior_incomplete = _extension_row(10, 35, np.nan, status="too_many_clusters")
        prior_outside = _extension_row(5, 20, 0.9)
        round_rows = pd.DataFrame([
            _extension_row(10, 30, 0.7),
            _extension_row(10, 35, 0.8),
        ])

        merged = _merge_prior_results(
            round_rows,
            pd.DataFrame([prior_complete, prior_incomplete, prior_outside]),
            n_points=100,
        )

        by_size = merged.set_index("hdbscan_min_cluster_size")["dbcv"]
        # The full-precision complete prior row wins over its seeded copy.
        self.assertEqual(by_size[30], 0.700123456789)
        self.assertEqual(by_size[35], 0.8)
        self.assertEqual(by_size[20], 0.9)
        self.assertEqual(len(merged), 3)


if __name__ == "__main__":
    unittest.main()
