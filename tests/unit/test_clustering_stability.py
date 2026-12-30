import csv
import hashlib
import itertools
import json
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from scripts.residue_token import cluster_frame_embedding
from ai_arr.clustering import stability
from ai_arr.clustering.artifacts import save_cluster_assignments
from ai_arr.clustering.boundary_expansion import EXPANSION_METADATA_KEY
from ai_arr.clustering.search import (
    HdbscanTaskResult,
    _atomic_write_dataframe,
    rank_umap_hdbscan_results,
)


N_POINTS = 60
MODEL_PREFIX = "protein_tae_20250101"
GROUP_ORDER = [
    (3, 15), (4, 15), (5, 15), (3, 10), (4, 10),
    (3, 20), (4, 20), (5, 10), (5, 20),
]
# HDBSCAN (min_cluster_size, min_samples) values at or above the production floors.
CONFIG_ORDER = [
    (35, 30), (35, 25), (30, 30), (40, 30), (35, 35),
    (30, 25), (40, 25), (30, 35), (40, 35),
]
BROAD_WINNER = (3, 15, 0.0, "euclidean", 35, 30, "euclidean")
ROBUST_WINNER = (4, 15, 0.0, "euclidean", 35, 30, "euclidean")
BASE_LABELS = np.repeat(np.arange(6), 10)


def _key(group, config):
    return (group[0], group[1], 0.0, "euclidean", config[0], config[1], "euclidean")


def _result_row(key, dbcv, labels=BASE_LABELS):
    n_noise = int(np.count_nonzero(labels == -1))
    return {
        "umap_dim": key[0],
        "umap_n_neighbors": key[1],
        "umap_min_dist": key[2],
        "umap_metric": key[3],
        "hdbscan_min_cluster_size": key[4],
        "hdbscan_min_samples": key[5],
        "hdbscan_metric": key[6],
        "n_clusters": len(set(labels.tolist()) - {-1}),
        "n_noise": n_noise,
        "noise_ratio": n_noise / len(labels),
        "silhouette": 0.6,
        "m_silhouette": 0.8,
        "dbcv": dbcv,
        "metric_status": "complete",
        "error": None,
    }


def _broad_results():
    rows = []
    for group_index, group in enumerate(GROUP_ORDER):
        for config_index, config in enumerate(CONFIG_ORDER):
            dbcv = 0.5 + 0.01 * (9 - group_index) + 0.001 * (9 - config_index)
            rows.append(_result_row(_key(group, config), round(dbcv, 3)))
    return pd.DataFrame(rows)


def _metadata():
    return [{"traj": 40 + index // 30, "frame": index % 30} for index in range(N_POINTS)]


def _grid(status="exhausted", schema_version=2, selected=0, finalized=0):
    grid = {
        "umap_dims": [3, 4, 5],
        "umap_n_neighbors": [10, 15, 20],
        "umap_min_dist": [0.0],
        "umap_metrics": ["euclidean"],
        "hdbscan_min_cluster_size": [30, 35, 40],
        "hdbscan_min_samples": [25, 30, 35],
        "hdbscan_metrics": ["euclidean"],
    }
    if schema_version == 1:
        grid[EXPANSION_METADATA_KEY] = {"schema_version": 1, "status": status}
    else:
        grid[EXPANSION_METADATA_KEY] = {
            "schema_version": 2,
            "max_rounds": 5,
            "status": status,
            "completed_rounds": 1,
            "selected_round": selected,
            "finalized_selected_round": finalized,
            "rounds": [],
        }
    return grid


def _write_completed_run(root, grid=None, results=None):
    prefix = Path(root) / MODEL_PREFIX
    results = _broad_results() if results is None else results
    _atomic_write_dataframe(results, f"{prefix}_umap_hdbscan_full_params.csv")
    _atomic_write_dataframe(
        rank_umap_hdbscan_results(results, n_points=N_POINTS),
        f"{prefix}_umap_hdbscan_best_params.csv",
    )
    Path(f"{prefix}_umap_hdbscan_full_params.json").write_text(
        json.dumps(grid or _grid(), indent=2),
        encoding="utf-8",
    )
    Path(f"{prefix}_frame_embeddings.csv.gz").write_bytes(b"frame embeddings")
    save_cluster_assignments(
        np.zeros((N_POINTS, 3)),
        {"HDBSCAN": BASE_LABELS, "KMeans": BASE_LABELS},
        _metadata(),
        str(prefix),
        None,
    )
    return prefix


def _file_digests(root):
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in Path(root).rglob("*")
        if path.is_file()
    }


class FakeClustering:
    """Deterministic UMAP/HDBSCAN stand-ins keyed by configuration and seed."""

    def __init__(self):
        self.umap_calls = Counter()
        self.hdbscan_calls = 0
        self.refit_labels = None

    def fit_umap(self, embedding_array, umap_dim, n_neighbors, min_dist, metric, seed, **_):
        self.umap_calls[(int(seed), int(umap_dim), int(n_neighbors))] += 1
        coordinates = np.zeros((len(embedding_array), int(umap_dim)))
        coordinates[:, 0] = seed
        return coordinates

    def labels(self, key, seed):
        labels = BASE_LABELS.copy()
        if key == ROBUST_WINNER and seed in (50, 51):
            labels[seed - 50] = 1
        return labels

    def evaluate(self, key, umap_embeddings, *, retain_labels=False):
        self.hdbscan_calls += 1
        seed = int(umap_embeddings[0, 0])
        key = tuple(value.item() if isinstance(value, np.generic) else value for value in key)
        labels = self.labels(key, seed)
        passed = True
        dbcv = 0.6
        if key == BROAD_WINNER:
            dbcv = 0.9
            passed = seed < 49
        elif key == ROBUST_WINNER:
            dbcv = 0.81 if seed == 47 else 0.8
        if self.refit_labels is not None and self.hdbscan_calls > 150:
            labels = self.refit_labels
        result = _result_row(key, dbcv if passed else None, labels)
        if not passed:
            result.update(silhouette=0.3, metric_status="silhouette")
        return HdbscanTaskResult(
            result=result,
            timing_records=[],
            labels=labels if passed and retain_labels else None,
        )

    def kmeans(self, umap_embeddings, n_clusters, **_):
        self.kmeans_input = umap_embeddings
        self.kmeans_clusters = n_clusters
        return BASE_LABELS.copy(), 0.9

    def patches(self):
        return (
            patch.object(stability, "_fit_umap", side_effect=self.fit_umap),
            patch.object(
                stability,
                "_evaluate_hdbscan_configuration",
                side_effect=self.evaluate,
            ),
            patch.object(stability, "compute_kmeans", side_effect=self.kmeans),
        )


def _thin_second_group(results):
    """Leave the second-ranked UMAP group with two qualified configurations."""
    second = (results["umap_dim"] == 4) & (results["umap_n_neighbors"] == 15)
    kept = results["hdbscan_min_cluster_size"].eq(35) & ~results["hdbscan_min_samples"].eq(35)
    return results[~second | kept].reset_index(drop=True)


class TestStabilityShortlist(unittest.TestCase):
    def test_orders_groups_by_best_dbcv_and_keeps_top_configs(self):
        results = _broad_results()
        historical = _result_row((2, 15, 0.0, "euclidean", 35, 30, "euclidean"), 0.99)
        gated = _result_row((5, 20, 0.0, "euclidean", 35, 30, "euclidean"), 0.98)
        gated["silhouette"] = 0.3
        results = pd.concat(
            [results, pd.DataFrame([historical, gated])],
            ignore_index=True,
        )

        shortlist = stability.select_stability_shortlist(results, n_points=N_POINTS)

        self.assertEqual(shortlist["candidate_id"].tolist(), list(range(15)))
        groups = shortlist[["umap_dim", "umap_n_neighbors"]].drop_duplicates()
        self.assertEqual(
            list(groups.itertuples(index=False, name=None)),
            GROUP_ORDER[:5],
        )
        first_group = shortlist[shortlist["umap_group_index"] == 0]
        self.assertEqual(
            list(first_group[["hdbscan_min_cluster_size", "hdbscan_min_samples"]]
                 .itertuples(index=False, name=None)),
            CONFIG_ORDER[:3],
        )
        self.assertNotIn(2, shortlist["umap_dim"].tolist())

    def test_keeps_available_rows_when_groups_or_configurations_are_few(self):
        results = _broad_results()
        few_groups = results[results["umap_n_neighbors"] == 15]
        shortlist = stability.select_stability_shortlist(few_groups, n_points=N_POINTS)
        self.assertEqual(shortlist["candidate_id"].tolist(), list(range(9)))
        self.assertEqual(
            shortlist.groupby("umap_group_index").size().tolist(),
            [3, 3, 3],
        )

        shortlist = stability.select_stability_shortlist(
            _thin_second_group(results),
            n_points=N_POINTS,
        )
        self.assertEqual(shortlist["candidate_id"].tolist(), list(range(14)))
        self.assertEqual(
            shortlist.groupby("umap_group_index").size().tolist(),
            [3, 2, 3, 3, 3],
        )
        second_group = shortlist[shortlist["umap_group_index"] == 1]
        self.assertEqual(
            list(second_group[["hdbscan_min_cluster_size", "hdbscan_min_samples"]]
                 .itertuples(index=False, name=None)),
            [(35, 30), (35, 25)],
        )
        self.assertEqual(
            list(shortlist[["umap_dim", "umap_n_neighbors"]].drop_duplicates()
                 .itertuples(index=False, name=None)),
            GROUP_ORDER[:5],
        )

    def test_rejects_scan_without_qualified_rows(self):
        results = _broad_results()
        results["silhouette"] = 0.3
        with self.assertRaisesRegex(RuntimeError, "No qualified clustering rows"):
            stability.select_stability_shortlist(results, n_points=N_POINTS)


class TestStabilityMetrics(unittest.TestCase):
    def test_ari_is_computed_over_frames_clustered_in_both_runs(self):
        a = np.array([0, 0, 1, 1, -1, -1, 2, 2])
        b = np.array([5, 5, 6, 6, 7, -1, -1, 8])
        # Frames 0-3 and 7 are clustered in both runs and partitioned identically.
        self.assertEqual(stability.clustered_agreement(a, b), (1.0, 5 / 8))
        score, fraction = stability.clustered_agreement(
            np.array([-1, -1, 0]),
            np.array([0, 1, -1]),
        )
        self.assertTrue(np.isnan(score))
        self.assertEqual(fraction, 0.0)
        with self.assertRaisesRegex(ValueError, "equally long"):
            stability.clustered_agreement(a, b[:-1])

        # Noise is never scored as a cluster: only the noise overlap differs.
        runs = {42: a, 43: np.array([0, 0, 1, 1, -1, 3, 3, -1])}
        mean_ari, mean_fraction, mean_jaccard, pairs = stability.pairwise_stability(runs)
        self.assertEqual(mean_ari, 1.0)
        self.assertEqual(mean_fraction, 5 / 8)
        self.assertEqual(mean_jaccard, 1 / 3)
        self.assertEqual(list(pairs), [(42, 43)])

    def test_uncompared_statistics_are_rounded_only_when_written(self):
        shortlist = pd.DataFrame([{
            "candidate_id": 0,
            "umap_group_index": 0,
            **dict(zip(stability._RESULT_KEY_COLUMNS, _key(GROUP_ORDER[0], CONFIG_ORDER[0]))),
            "dbcv": 0.9,
            "n_clusters": 2,
            "n_noise": 1,
        }])
        # Noise Jaccard 36954 / 100000 = 0.36954 prints as 0.370 when rounded
        # once, but as 0.369 after an intermediate rounding to 0.3695.
        noise_a = np.zeros(100_000, dtype=int)
        noise_b = np.full(100_000, -1)
        noise_a[:36_954] = -1
        jaccard = stability.noise_jaccard(noise_a, noise_b)
        runs = pd.DataFrame([
            {**shortlist.iloc[0].to_dict(), "seed": seed, "passed": 1, "dbcv": 0.9,
             "noise_ratio": 0.5, "n_clusters": 1}
            for seed in (42, 43)
        ])
        summary, _pairwise = stability.summarize_stability(
            shortlist, runs, {0: {42: noise_a, 43: noise_b}}, 2,
        )
        self.assertEqual(summary["mean_noise_jaccard"].iloc[0], jaccard)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "summary.csv"
            stability._atomic_write_dataframe(
                summary, path, extra_float_decimals=stability._SUMMARY_FLOAT_DECIMALS,
            )
            with path.open(encoding="utf-8") as handle:
                written = next(csv.DictReader(handle))
        self.assertEqual(written["mean_noise_jaccard"], f"{jaccard:.3f}")

    def test_noise_jaccard(self):
        self.assertEqual(stability.noise_jaccard([0, 1], [1, 0]), 1.0)
        self.assertAlmostEqual(
            stability.noise_jaccard([-1, -1, 0, 0], [-1, 0, -1, 0]),
            1 / 3,
        )
        self.assertTrue(np.isnan(stability.pairwise_stability({42: BASE_LABELS})[0]))
        self.assertEqual(stability.pairwise_stability({42: BASE_LABELS})[3], {})

    def test_robust_ranking_uses_gate_count_then_metrics_then_parameters(self):
        def row(candidate_id, min_cluster_size, passes, median, lower, ari):
            return {
                "candidate_id": candidate_id,
                "umap_dim": 3,
                "umap_n_neighbors": 10,
                "umap_min_dist": 0.0,
                "umap_metric": "euclidean",
                "hdbscan_min_cluster_size": min_cluster_size,
                "hdbscan_min_samples": 5,
                "hdbscan_metric": "euclidean",
                "pass_count": passes,
                "median_dbcv": median,
                "lower_quartile_dbcv": lower,
                "mean_clustered_ari": ari,
            }

        summary = pd.DataFrame([
            row(0, 10, 7, 0.95, 0.95, 1.0),
            row(1, 20, 8, 0.70, 0.60, 0.90),
            row(2, 15, 10, 0.70, 0.65, 0.80),
            row(3, 30, 9, 0.70, 0.65, 0.85),
            row(4, 25, 9, 0.70, 0.65, 0.85),
        ])

        winner = stability.select_robust_configuration(summary, required_passes=8)
        self.assertEqual(int(winner["candidate_id"]), 4)

        summary.loc[summary["candidate_id"] == 4, "mean_clustered_ari"] = 0.84
        winner = stability.select_robust_configuration(summary, required_passes=8)
        self.assertEqual(int(winner["candidate_id"]), 3)

        with self.assertRaisesRegex(RuntimeError, "at least 11 repetitions"):
            stability.select_robust_configuration(summary, required_passes=11)

    def test_ranking_treats_differences_beyond_four_decimals_as_ties(self):
        def row(candidate_id, min_cluster_size, median):
            return {
                "candidate_id": candidate_id,
                "umap_dim": 3,
                "umap_n_neighbors": 10,
                "umap_min_dist": 0.0,
                "umap_metric": "euclidean",
                "hdbscan_min_cluster_size": min_cluster_size,
                "hdbscan_min_samples": 5,
                "hdbscan_metric": "euclidean",
                "pass_count": 10,
                "median_dbcv": median,
                "lower_quartile_dbcv": 0.6,
                "mean_clustered_ari": 0.8,
            }

        # Equal at four decimals: the earlier parameter key wins.
        summary = pd.DataFrame([row(0, 20, 0.676949), row(1, 10, 0.676901)])
        winner = stability.select_robust_configuration(summary, required_passes=8)
        self.assertEqual(int(winner["candidate_id"]), 1)

        # Different at four decimals: the larger rounded median wins.
        summary = pd.DataFrame([row(0, 20, 0.676951), row(1, 10, 0.676949)])
        winner = stability.select_robust_configuration(summary, required_passes=8)
        self.assertEqual(int(winner["candidate_id"]), 0)

    def test_medoid_prefers_mean_ari_then_dbcv_then_lower_seed(self):
        runs = pd.DataFrame({
            "seed": [42, 43, 44, 45],
            "dbcv": [0.60, 0.70, 0.70, 0.90],
        })
        pairwise = {
            (42, 43): 0.9, (42, 44): 0.9, (42, 45): 0.5,
            (43, 44): 0.9, (43, 45): 0.5, (44, 45): 0.5,
        }

        medoid = stability.select_medoid(runs, pairwise)

        self.assertEqual(medoid["seed"], 43)
        self.assertEqual(medoid["mean_peer_ari"], round(2.3 / 3, 4))
        with self.assertRaisesRegex(RuntimeError, "Missing pairwise"):
            stability.select_medoid(runs, {(42, 43): 0.9})

    def test_medoid_ties_beyond_four_decimals_go_to_the_lower_seed(self):
        runs = pd.DataFrame({"seed": [42, 43], "dbcv": [0.70001, 0.70004]})

        medoid = stability.select_medoid(runs, {(42, 43): 0.9})

        self.assertEqual(medoid["seed"], 42)
        self.assertEqual(medoid["dbcv"], 0.7)


class TestCompletedBroadScanRequirement(unittest.TestCase):
    def test_accepts_terminal_and_settled_one_round_expansions(self):
        for grid in (_grid(), _grid(status="capped"), _grid(status="complete", schema_version=1)):
            with self.subTest(status=grid[EXPANSION_METADATA_KEY]["status"]):
                with tempfile.TemporaryDirectory() as tmpdir:
                    prefix = _write_completed_run(tmpdir, grid)
                    self.assertEqual(
                        stability.require_completed_broad_scan(prefix),
                        BROAD_WINNER,
                    )

    def test_a_window_whose_slide_target_was_scanned_has_reached_its_stopping_condition(self):
        grid = _grid(status="complete", schema_version=1)
        grid["umap_n_neighbors"] = [15, 20, 25]  # 10, below the winner's 15, is in the results
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir, grid)
            stability.require_completed_broad_scan(prefix)

    def test_rejects_unfinished_or_unfinalized_broad_scans(self):
        pending = _grid(status="complete", schema_version=1)
        pending["umap_n_neighbors"] = [15, 20, 25]
        # the winner (n_neighbors 15) sits at the lower edge, and 10 was never scanned
        unscanned_neighbor = _broad_results().query("umap_n_neighbors != 10")
        cases = (
            (pending, "has not reached its stopping condition", unscanned_neighbor),
            (_grid(status="prepared"), "found status 'prepared'", None),
            (_grid(selected=1, finalized=0), "do not reflect the selected", None),
        )
        for grid, message, results in cases:
            with self.subTest(message=message):
                with tempfile.TemporaryDirectory() as tmpdir:
                    prefix = _write_completed_run(tmpdir, grid, results)
                    with self.assertRaisesRegex(RuntimeError, message):
                        stability.require_completed_broad_scan(prefix)

        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            Path(f"{prefix}_umap_cluster_assignments.csv").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "assignments"):
                stability.require_completed_broad_scan(prefix)


class TestStabilitySelectionStage(unittest.TestCase):
    def _run(self, prefix, fake, *, target=None, map_walkers=True):
        umap_patch, hdbscan_patch, kmeans_patch = fake.patches()
        with umap_patch, hdbscan_patch, kmeans_patch:
            return stability.run_stability_selection(
                prefix,
                f"{prefix}_frame_embeddings.csv.gz",
                np.ones((N_POINTS, 8)),
                _metadata(),
                target,
                clustering_workers=1,
                map_walkers=map_walkers,
            )

    def test_no_history_robust_export_preserves_broad_frame_keys(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            self._run(prefix, FakeClustering(), target="example_hmr", map_walkers=False)
            robust = pd.read_csv(stability.robust_assignments_path(prefix))
            self.assertTrue(robust["unsorted_traj"].isna().all())
            self.assertEqual(robust[["traj", "frame"]].to_dict("records"), _metadata())

    def _assert_decimals(self, path, decimals):
        with open(path, encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertTrue(rows)
        for column, places in decimals.items():
            for value in (row[column] for row in rows):
                if value:
                    self.assertRegex(value, rf"^-?\d+\.\d{{{places}}}$", (path, column))

    def test_robust_outputs_follow_the_scan_until_its_shortlist_changes(self):
        from ai_arr.clustering.diagnostic_archive import retire_stale_stability_selection

        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            self.assertIsNone(stability.stability_outputs_follow_scan(prefix, n_points=N_POINTS))
            self._run(prefix, FakeClustering())
            stability_archive = Path(f"{prefix}_clustering_stability.tar.gz")
            stability_archive.write_bytes(b"archive")
            full = Path(f"{prefix}_umap_hdbscan_full_params.csv")

            # an extension that adds rows below the shortlist leaves the robust selection valid
            results = pd.read_csv(full)
            extra = [_result_row(_key(group, (45, 30)), 0.10) for group in GROUP_ORDER]
            _atomic_write_dataframe(pd.concat([results, pd.DataFrame(extra)]), full)
            self.assertTrue(retire_stale_stability_selection(prefix, n_points=N_POINTS))
            self.assertTrue(stability.stability_selection_outputs_exist(prefix))
            self.assertTrue(stability_archive.is_file())

            # a new row that enters the shortlist makes it stale
            best = [_result_row(_key(GROUP_ORDER[-1], (45, 30)), 0.99)]
            _atomic_write_dataframe(pd.concat([pd.read_csv(full), pd.DataFrame(best)]), full)
            self.assertFalse(stability.stability_outputs_follow_scan(prefix, n_points=N_POINTS))
            self.assertFalse(retire_stale_stability_selection(prefix, n_points=N_POINTS))
            self.assertFalse(stability.stability_selection_outputs_exist(prefix))
            self.assertFalse(stability_archive.exists())

    def test_selects_medoid_without_modifying_broad_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            broad_digests = _file_digests(tmpdir)
            fake = FakeClustering()

            candidate = self._run(prefix, fake)

            after = _file_digests(tmpdir)
            self.assertEqual(
                {name: after[name] for name in broad_digests},
                broad_digests,
            )
            # Each shortlisted UMAP group is fitted once per seed and shared by
            # its three HDBSCAN configurations; the medoid is refitted once.
            expected_fits = Counter({
                (seed, dim, neighbors): 1
                for seed in range(42, 52)
                for dim, neighbors in GROUP_ORDER[:5]
            })
            expected_fits[(47, 4, 15)] += 1
            self.assertEqual(fake.umap_calls, expected_fits)
            self.assertEqual(fake.hdbscan_calls, 151)

            self.assertEqual(candidate.key, ROBUST_WINNER)
            np.testing.assert_array_equal(fake.kmeans_input, candidate.umap_embeddings)
            self.assertEqual(fake.kmeans_clusters, 6)

            runs = pd.read_csv(f"{prefix}_umap_hdbscan_stability_runs.csv")
            self.assertEqual(len(runs), 150)
            self.assertEqual(sorted(set(runs["seed"])), list(range(42, 52)))
            summary = pd.read_csv(f"{prefix}_umap_hdbscan_stability_summary.csv")
            self.assertEqual(len(summary), 15)
            broad = summary[summary["candidate_id"] == 0].iloc[0]
            self.assertEqual(int(broad["pass_count"]), 7)
            self.assertEqual(summary["scan_seed_reproduced"].tolist(), [1] * 15)
            selected = summary[summary["selected_configuration"] == 1]
            self.assertEqual(selected["candidate_id"].tolist(), [3])
            self.assertEqual(float(selected["median_dbcv"].iloc[0]), 0.8)
            self.assertLess(float(selected["mean_clustered_ari"].iloc[0]), 1.0)
            self.assertEqual(summary["mean_clustered_fraction"].tolist(), [1.0] * 15)
            # Every candidate names its representative run; the selected one is used.
            self.assertTrue(summary["representative_seed"].notnull().all())
            self.assertEqual(int(selected["representative_seed"].iloc[0]), 47)
            self.assertEqual(float(selected["representative_dbcv"].iloc[0]), 0.81)
            self.assertEqual(int(selected["representative_n_clusters"].iloc[0]), 6)
            self.assertEqual(float(broad["representative_dbcv"]), 0.9)
            self.assertEqual(int(broad["representative_seed"]), 42)

            self._assert_decimals(
                f"{prefix}_umap_hdbscan_stability_summary.csv",
                {"broad_dbcv": 3, "pass_rate": 3, "median_dbcv": 4,
                 "lower_quartile_dbcv": 4, "mean_clustered_ari": 4,
                 "mean_clustered_fraction": 3, "mean_noise_jaccard": 3,
                 "representative_mean_clustered_ari": 4, "representative_dbcv": 3,
                 "representative_noise_ratio": 3, "umap_min_dist": 3},
            )
            self._assert_decimals(
                f"{prefix}_umap_hdbscan_stability_runs.csv",
                {"dbcv": 3, "silhouette": 3, "m_silhouette": 3, "noise_ratio": 3},
            )
            self._assert_decimals(
                f"{prefix}_umap_hdbscan_robust_best_params.csv",
                {"dbcv": 3, "median_dbcv": 4, "representative_mean_clustered_ari": 4,
                 "mean_clustered_fraction": 3, "mean_noise_jaccard": 3},
            )

            best = pd.read_csv(f"{prefix}_umap_hdbscan_robust_best_params.csv").iloc[0]
            self.assertEqual(int(best["selected_seed"]), 47)
            self.assertEqual(int(best["broad_winner_selected"]), 0)

            with np.load(f"{prefix}_umap_hdbscan_stability_labels.npz") as stored:
                self.assertEqual(stored["labels"].shape, (147, N_POINTS))
                for candidate_id, seed, labels in zip(
                        stored["candidate_ids"],
                        stored["seeds"],
                        stored["labels"],
                ):
                    key = tuple(
                        summary.loc[
                            summary["candidate_id"] == candidate_id,
                            stability._RESULT_KEY_COLUMNS,
                        ].iloc[0]
                    )
                    np.testing.assert_array_equal(labels, fake.labels(key, int(seed)))

            loaded = stability.load_stability_candidate(prefix, n_points=N_POINTS)
            self.assertEqual(loaded.key, ROBUST_WINNER)
            np.testing.assert_array_equal(loaded.labels, candidate.labels)
            np.testing.assert_array_equal(loaded.umap_embeddings, candidate.umap_embeddings)

            robust = pd.read_csv(stability.robust_assignments_path(prefix))
            broad_assignments = pd.read_csv(f"{prefix}_umap_cluster_assignments.csv")
            self.assertEqual(len(robust), N_POINTS)
            pd.testing.assert_frame_equal(
                robust[["traj", "frame", "unsorted_traj"]],
                broad_assignments[["traj", "frame", "unsorted_traj"]],
            )
            np.testing.assert_array_equal(robust["HDBSCAN"], candidate.labels)

            rerun = FakeClustering()
            self._run(prefix, rerun)
            self.assertEqual(rerun.umap_calls, Counter())
            self.assertEqual(
                stability.stability_selection_state(
                    prefix,
                    f"{prefix}_frame_embeddings.csv.gz",
                    N_POINTS,
                ),
                "complete",
            )

    def test_resume_reuses_shards_and_tolerates_grid_metadata_updates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            embedding_path = f"{prefix}_frame_embeddings.csv.gz"
            plan = stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)
            self.assertEqual(plan.shard_count, 50)
            self.assertEqual(plan.pending_indices, tuple(range(50)))

            fake = FakeClustering()
            umap_patch, hdbscan_patch, kmeans_patch = fake.patches()
            with umap_patch, hdbscan_patch, kmeans_patch:
                stability.run_pending_stability_shards(
                    prefix,
                    embedding_path,
                    np.ones((N_POINTS, 8)),
                    shard_indices=range(7),
                    n_workers=1,
                )

            grid_path = Path(f"{prefix}_umap_hdbscan_full_params.json")
            grid = json.loads(grid_path.read_text(encoding="utf-8"))
            grid[EXPANSION_METADATA_KEY]["note"] = "workflow metadata update"
            grid_path.write_text(json.dumps(grid), encoding="utf-8")

            plan = stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)
            self.assertEqual(plan.pending_indices, tuple(range(7, 50)))
            with self.assertRaisesRegex(ValueError, "different policy fields: seeds"):
                stability.prepare_stability_selection(
                    prefix,
                    embedding_path,
                    N_POINTS,
                    seeds=range(42, 50),
                )

            full_path = Path(f"{prefix}_umap_hdbscan_full_params.csv")
            full_path.write_text(full_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "full_results_sha256"):
                stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)

    def test_partial_stability_check_resumes_after_output_root_is_renamed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Preserve old-root state rather than rebuilding it at the new location.
            old_root = Path(tmpdir) / "plots"
            old_root.mkdir()
            prefix = _write_completed_run(old_root)
            embedding = f"{prefix}_frame_embeddings.csv.gz"
            prepared = stability.prepare_stability_selection(prefix, embedding, N_POINTS)
            fake = FakeClustering()
            umap_patch, hdbscan_patch, kmeans_patch = fake.patches()
            with umap_patch, hdbscan_patch, kmeans_patch:
                stability.run_pending_stability_shards(
                    prefix, embedding, np.ones((N_POINTS, 8)), shard_indices=[0], n_workers=1)
            before = _file_digests(old_root)

            new_root = old_root.rename(Path(tmpdir) / "analysis")
            relocated = new_root / prefix.name
            resumed = stability.prepare_stability_selection(
                relocated, f"{relocated}_frame_embeddings.csv.gz", N_POINTS)

            self.assertEqual(resumed.shard_count, prepared.shard_count)
            self.assertEqual(resumed.pending_indices, tuple(range(1, prepared.shard_count)))
            self.assertEqual(_file_digests(new_root), before)

    def test_manifest_records_a_non_default_selection_policy(self):
        from ai_arr.clustering.metrics import activate_selection_policy

        self.addCleanup(activate_selection_policy, "floors")
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            embedding_path = f"{prefix}_frame_embeddings.csv.gz"
            manifest_path = Path(prefix).parent / "clustering_stability" / "manifest.json"
            stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)
            self.assertNotIn("selection_policy", json.loads(manifest_path.read_text()))
            activate_selection_policy("cluster-cap")
            with self.assertRaisesRegex(ValueError, "different policy fields: selection_policy"):
                stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)

        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            embedding_path = f"{prefix}_frame_embeddings.csv.gz"
            manifest_path = Path(prefix).parent / "clustering_stability" / "manifest.json"
            stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)
            self.assertEqual(
                json.loads(manifest_path.read_text())["selection_policy"],
                "cluster-cap",
            )
            stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)
            activate_selection_policy("floors")
            with self.assertRaisesRegex(ValueError, "different policy fields: selection_policy"):
                stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)

    def test_partial_shortlist_sizes_manifest_and_validates_on_resume(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            results = _thin_second_group(
                _broad_results().query("umap_n_neighbors == 15")
            )
            prefix = _write_completed_run(tmpdir, results=results)
            embedding_path = f"{prefix}_frame_embeddings.csv.gz"

            plan = stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)

            self.assertEqual(plan.shard_count, 30)
            manifest = stability._read_manifest(prefix)
            self.assertEqual(manifest["shortlist_group_count"], 3)
            self.assertEqual(manifest["shortlist_candidate_count"], 8)
            self.assertEqual(manifest["umap_group_count"], 5)
            self.assertEqual(manifest["hdbscan_configs_per_group"], 3)
            self.assertEqual(
                [len(shard["candidate_ids"]) for shard in manifest["shards"][:3]],
                [3, 2, 3],
            )
            self.assertEqual(
                stability.prepare_stability_selection(
                    prefix,
                    embedding_path,
                    N_POINTS,
                ).pending_indices,
                tuple(range(30)),
            )

            manifest["shortlist_candidate_count"] = 9
            stability._atomic_write_json(manifest, stability._manifest_path(prefix))
            with self.assertRaisesRegex(ValueError, "8 rows; expected 9"):
                stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)

            manifest["shortlist_candidate_count"] = 8
            manifest["hdbscan_configs_per_group"] = 2
            stability._atomic_write_json(manifest, stability._manifest_path(prefix))
            with self.assertRaisesRegex(ValueError, "manifest limits"):
                stability._load_shortlist(prefix, manifest)

    def test_rejects_corrupt_shards_and_irreproducible_medoid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            embedding_path = f"{prefix}_frame_embeddings.csv.gz"
            stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)
            fake = FakeClustering()
            umap_patch, hdbscan_patch, kmeans_patch = fake.patches()
            with umap_patch, hdbscan_patch, kmeans_patch:
                stability.run_pending_stability_shards(
                    prefix,
                    embedding_path,
                    np.ones((N_POINTS, 8)),
                    shard_indices=range(50),
                    n_workers=1,
                )
                fake.refit_labels = np.roll(BASE_LABELS, 1)
                with self.assertRaisesRegex(RuntimeError, "did not reproduce"):
                    stability.finalize_stability_selection(
                        prefix,
                        embedding_path,
                        np.ones((N_POINTS, 8)),
                    )
            for path in stability._stability_output_paths(prefix):
                self.assertFalse(path.exists(), path)

            labels_path = stability._shard_labels_path(prefix, 0)
            with np.load(labels_path) as stored:
                ids = stored["candidate_ids"]
                labels = stored["labels"]
            stability._atomic_write_npz(labels_path, candidate_ids=ids[:1], labels=labels[:1])
            with self.assertRaisesRegex(ValueError, "do not match passing rows"):
                stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)

    def test_array_shards_match_single_process_selection(self):
        with tempfile.TemporaryDirectory() as single_dir, \
                tempfile.TemporaryDirectory() as array_dir:
            single_prefix = _write_completed_run(single_dir)
            single = self._run(single_prefix, FakeClustering())

            prefix = _write_completed_run(array_dir)
            embedding_path = f"{prefix}_frame_embeddings.csv.gz"
            embeddings = np.ones((N_POINTS, 8))
            plan = stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)
            fake = FakeClustering()
            umap_patch, hdbscan_patch, kmeans_patch = fake.patches()
            with umap_patch, hdbscan_patch, kmeans_patch:
                # One call per shard, as separate Slurm array tasks run them.
                for index in plan.pending_indices:
                    stability.run_pending_stability_shards(
                        prefix,
                        embedding_path,
                        embeddings,
                        shard_indices=(index,),
                        n_workers=1,
                    )
                # A retried task finds a valid checkpoint and recomputes nothing.
                fits_before_retry = sum(fake.umap_calls.values())
                stability.run_pending_stability_shards(
                    prefix,
                    embedding_path,
                    embeddings,
                    shard_indices=(0,),
                    n_workers=1,
                )
                self.assertEqual(sum(fake.umap_calls.values()), fits_before_retry)

                candidate = stability.complete_stability_selection(
                    prefix,
                    embedding_path,
                    embeddings,
                    _metadata(),
                    None,
                    clustering_workers=1,
                )

            self.assertEqual(candidate.key, single.key)
            np.testing.assert_array_equal(candidate.labels, single.labels)
            for suffix in (
                    "_umap_hdbscan_stability_runs.csv",
                    "_umap_hdbscan_stability_summary.csv",
                    "_umap_hdbscan_robust_best_params.csv",
            ):
                pd.testing.assert_frame_equal(
                    pd.read_csv(f"{prefix}{suffix}"),
                    pd.read_csv(f"{single_prefix}{suffix}"),
                )
            pd.testing.assert_frame_equal(
                pd.read_csv(stability.robust_assignments_path(prefix)),
                pd.read_csv(stability.robust_assignments_path(single_prefix)),
            )

    def test_parallel_shard_configurations_match_sequential_evaluation(self):
        rng = np.random.default_rng(0)
        # Six separated blobs satisfy the production gates (at least five clusters).
        centers = np.array([[x, y] for x in (0.0, 10.0, 20.0) for y in (0.0, 10.0)])
        coordinates = np.concatenate([
            center + rng.normal(scale=0.4, size=(60, 2)) for center in centers
        ])
        keys = [
            (2, 15, 0.0, "euclidean", size, samples, "euclidean")
            for size, samples in ((30, 25), (30, 30), (35, 25))
        ]

        sequential = stability._evaluate_shard_configurations(keys, coordinates, 1)
        parallel = stability._evaluate_shard_configurations(keys, coordinates, 3)

        self.assertEqual(len(parallel), len(keys))
        for expected, observed in zip(sequential, parallel):
            pd.testing.assert_series_equal(
                pd.Series(observed.result, dtype=object),
                pd.Series(expected.result, dtype=object),
            )
            if expected.labels is None:
                self.assertIsNone(observed.labels)
            else:
                np.testing.assert_array_equal(observed.labels, expected.labels)
        self.assertTrue(any(result.labels is not None for result in sequential))

    def test_shard_and_hdbscan_parallelism_are_exclusive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            embedding_path = f"{prefix}_frame_embeddings.csv.gz"
            stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)
            with self.assertRaisesRegex(ValueError, "cannot also use parallel HDBSCAN"):
                stability.run_pending_stability_shards(
                    prefix,
                    embedding_path,
                    np.ones((N_POINTS, 8)),
                    shard_indices=range(2),
                    n_workers=2,
                    hdbscan_workers=3,
                )

    def test_selection_requires_every_shard_and_rejects_bad_indices(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            embedding_path = f"{prefix}_frame_embeddings.csv.gz"
            embeddings = np.ones((N_POINTS, 8))
            stability.prepare_stability_selection(prefix, embedding_path, N_POINTS)
            fake = FakeClustering()
            umap_patch, hdbscan_patch, kmeans_patch = fake.patches()
            with umap_patch, hdbscan_patch, kmeans_patch:
                with self.assertRaisesRegex(ValueError, "between 0 and 49"):
                    stability.run_pending_stability_shards(
                        prefix,
                        embedding_path,
                        embeddings,
                        shard_indices=(50,),
                        n_workers=1,
                    )
                stability.run_pending_stability_shards(
                    prefix,
                    embedding_path,
                    embeddings,
                    shard_indices=range(49),
                    n_workers=1,
                )
                with self.assertRaisesRegex(RuntimeError, "Stability shard 49 is incomplete"):
                    stability.complete_stability_selection(
                        prefix,
                        embedding_path,
                        embeddings,
                        _metadata(),
                        None,
                        clustering_workers=1,
                    )
            for path in stability._stability_output_paths(prefix):
                self.assertFalse(path.exists(), path)

    def test_rescan_reset_removes_only_stability_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            broad_digests = _file_digests(tmpdir)
            self._run(prefix, FakeClustering())

            stability.reset_stability_selection(prefix)

            self.assertEqual(_file_digests(tmpdir), broad_digests)


class TestStabilityEntryPoint(unittest.TestCase):
    def _args(self, stage, re_scan=False):
        return types.SimpleNamespace(
            model_prefix=MODEL_PREFIX,
            clustering_array_stage=stage,
            clustering_shard_index=None,
            clustering_round=0,
            clustering_workers=1,
            clustering_timing_details=False,
            re_scan=re_scan,
            recover_missing_clustering_candidate=False,
            target="test_target",
            map_walkers=True,
        )

    def test_stability_stage_runs_only_robust_selection(self):
        frame_metadata = _metadata()
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch.object(
                    cluster_frame_embedding,
                    "parse_common_args",
                    return_value=self._args("stability"),
                ),
                patch.object(
                    cluster_frame_embedding,
                    "set_path",
                    return_value=str(Path(tmpdir) / MODEL_PREFIX),
                ),
                patch.object(cluster_frame_embedding, "setup_logging"),
                patch.object(
                    cluster_frame_embedding,
                    "_load_normalized_embeddings",
                    return_value=(np.ones((N_POINTS, 3)), frame_metadata),
                ),
                patch.object(cluster_frame_embedding, "run_stability_selection") as run,
                patch.object(cluster_frame_embedding, "reset_stability_selection") as reset,
                patch.object(cluster_frame_embedding, "_run_final_clustering") as run_final,
                patch.object(
                    cluster_frame_embedding,
                    "mark_boundary_expansion_finalized",
                ) as mark_finalized,
                patch.object(
                    cluster_frame_embedding,
                    "archive_completed_clustering",
                ) as archive,
                patch.object(
                    cluster_frame_embedding,
                    "ClusteringTimingCollector",
                    return_value=MagicMock(),
                ),
                patch.object(cluster_frame_embedding.config, "plot_dir", tmpdir),
            ):
                cluster_frame_embedding.main()

        run.assert_called_once()
        self.assertIs(run.call_args.args[3], frame_metadata)
        self.assertEqual(run.call_args.args[4], "test_target")
        self.assertTrue(run.call_args.kwargs["map_walkers"])
        reset.assert_not_called()
        run_final.assert_not_called()
        mark_finalized.assert_not_called()
        archive.assert_called_once_with(str(Path(tmpdir) / MODEL_PREFIX))

    def _run_main(self, args, tmpdir, frame_metadata, **patched):
        patches = [
            patch.object(cluster_frame_embedding, "parse_common_args", return_value=args),
            patch.object(
                cluster_frame_embedding,
                "set_path",
                return_value=str(Path(tmpdir) / MODEL_PREFIX),
            ),
            patch.object(cluster_frame_embedding, "setup_logging"),
            patch.object(
                cluster_frame_embedding,
                "_load_normalized_embeddings",
                return_value=(np.ones((N_POINTS, 3)), frame_metadata),
            ),
            patch.object(
                cluster_frame_embedding,
                "ClusteringTimingCollector",
                return_value=MagicMock(),
            ),
            patch.object(cluster_frame_embedding.config, "plot_dir", tmpdir),
        ]
        mocks = {}
        for name in patched:
            patcher = patch.object(cluster_frame_embedding, name)
            patches.append(patcher)
        started = [patcher.start() for patcher in patches]
        try:
            for name, mock in zip(patched, started[-len(patched):]):
                mock.side_effect = patched[name]
                mocks[name] = mock
            cluster_frame_embedding.main()
        finally:
            for patcher in reversed(patches):
                patcher.stop()
        return mocks

    def test_stability_shard_stage_runs_only_its_shard(self):
        args = self._args("stability-shard")
        args.clustering_shard_index = 7
        args.clustering_workers = 3
        with tempfile.TemporaryDirectory() as tmpdir:
            mocks = self._run_main(
                args,
                tmpdir,
                _metadata(),
                run_pending_stability_shards=None,
                complete_stability_selection=None,
                run_stability_selection=None,
            )
        run = mocks["run_pending_stability_shards"]
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs["shard_indices"], (7,))
        self.assertEqual(run.call_args.kwargs["n_workers"], 1)
        self.assertEqual(run.call_args.kwargs["hdbscan_workers"], 3)
        mocks["complete_stability_selection"].assert_not_called()
        mocks["run_stability_selection"].assert_not_called()

    def test_changing_history_mode_cannot_overwrite_existing_assignments(self):
        for table in ("cluster", "robust_cluster"):
            for first, second, map_walkers in (("7", "3", False), ("", "", True), ("7", "", True)):
                with self.subTest(table=table, ids=(first, second)), tempfile.TemporaryDirectory() as tmpdir:
                    path = Path(tmpdir) / f"{MODEL_PREFIX}_umap_{table}_assignments.csv"
                    path.write_text(f"traj,frame,unsorted_traj\n42,0,{first}\n42,1,{second}\n")
                    original = _file_digests(tmpdir)
                    args = self._args(None, re_scan=True)
                    args.map_walkers = map_walkers
                    with self.assertRaisesRegex(ValueError, "--no-exchange-history"):
                        self._run_main(args, tmpdir, _metadata())
                    self.assertEqual(_file_digests(tmpdir), original)

    def test_stability_shard_stage_requires_shard_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "stability-shard stage requires"):
                self._run_main(
                    self._args("stability-shard"),
                    tmpdir,
                    _metadata(),
                    run_pending_stability_shards=None,
                )

    def test_stability_finalize_stage_selects_without_running_shards(self):
        frame_metadata = _metadata()
        args = self._args("stability-finalize")
        args.map_walkers = False
        with tempfile.TemporaryDirectory() as tmpdir:
            mocks = self._run_main(
                args,
                tmpdir,
                frame_metadata,
                run_pending_stability_shards=None,
                complete_stability_selection=None,
            )
        complete = mocks["complete_stability_selection"]
        complete.assert_called_once()
        self.assertIs(complete.call_args.args[3], frame_metadata)
        self.assertEqual(complete.call_args.args[4], "test_target")
        self.assertFalse(complete.call_args.kwargs["map_walkers"])
        mocks["run_pending_stability_shards"].assert_not_called()

    def test_stability_prepare_prints_pending_shards(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = _write_completed_run(tmpdir)
            args = self._args("stability-prepare")
            args.map_walkers = False
            with (
                patch.object(cluster_frame_embedding, "parse_common_args", return_value=args),
                patch.object(cluster_frame_embedding, "set_path", return_value=str(prefix)),
                patch.object(
                    cluster_frame_embedding,
                    "load_embeddings_from_csv",
                    return_value=(np.ones((N_POINTS, 3)), _metadata()),
                ),
                patch("builtins.print") as printed,
            ):
                cluster_frame_embedding.main()
                self.assertEqual(
                    printed.call_args.args[0],
                    "50\t3\t" + ",".join(str(index) for index in range(50)),
                )
                self.assertTrue(stability._manifest_path(prefix).is_file())

                fake = FakeClustering()
                umap_patch, hdbscan_patch, kmeans_patch = fake.patches()
                with umap_patch, hdbscan_patch, kmeans_patch:
                    stability.run_pending_stability_shards(
                        prefix,
                        f"{prefix}_frame_embeddings.csv.gz",
                        np.ones((N_POINTS, 8)),
                        shard_indices=range(48),
                        n_workers=1,
                    )
                cluster_frame_embedding.main()
                self.assertEqual(printed.call_args.args[0], "50\t3\t48,49")

    def test_stability_stage_rejects_rescan(self):
        with (
            patch.object(
                cluster_frame_embedding,
                "parse_common_args",
                return_value=self._args("stability", re_scan=True),
            ),
            patch.object(cluster_frame_embedding, "set_path") as set_path,
        ):
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                cluster_frame_embedding.main()
        set_path.assert_not_called()

    def test_prepare_rescan_resets_stability_state(self):
        with (
            patch.object(
                cluster_frame_embedding,
                "parse_common_args",
                return_value=self._args("plan", re_scan=True),
            ),
            patch.object(cluster_frame_embedding, "set_path", return_value="run/prefix"),
            patch.object(cluster_frame_embedding, "reset_stability_selection") as reset,
            patch.object(
                cluster_frame_embedding,
                "distributed_scan_plan",
                return_value=(1, Path("run"), 1),
            ),
        ):
            cluster_frame_embedding.main()
        reset.assert_not_called()

        with (
            patch.object(
                cluster_frame_embedding,
                "parse_common_args",
                return_value=self._args("prepare", re_scan=True),
            ),
            patch.object(cluster_frame_embedding, "set_path", return_value="run/prefix"),
            patch.object(
                cluster_frame_embedding,
                "reset_stability_selection",
                side_effect=RuntimeError("stop"),
            ) as reset,
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                cluster_frame_embedding.main()
        reset.assert_called_once_with("run/prefix")


if __name__ == "__main__":
    unittest.main()
