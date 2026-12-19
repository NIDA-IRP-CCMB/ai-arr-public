"""Exercise walker assignment with small generated sorted exchange histories."""

from contextlib import chdir
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from ai_arr import config
from ai_arr.clustering.artifacts import (
    load_cluster_assignments, save_cluster_assignments, unsorted_trajectories,
)
from scripts.residue_token import cluster_frame_embedding as clustering


class TestClusteringMapping(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.target = "example_hmr"
        data_root = self.root / "raw-data"
        self.history = data_root / self.target / "sorted_history" / f"{self.target}_rep42.sort.history"
        self.history.parent.mkdir(parents=True)
        self.history.write_text("125000 18 310.0 310.0 -1.0\n250000 27 310.0 310.0 -1.0\n")
        self.enterContext(chdir(self.root))
        self.enterContext(patch.object(config, "raw_data_dir", str(data_root)))
        self.enterContext(patch.object(config, "raw_data_layout", "normalized"))

        self.coordinates = np.array([[1.0, 2.0], [3.0, 4.0]])
        self.labels = {"HDBSCAN": np.array([0, -1]), "KMeans": np.array([0, 0])}
        self.metadata = [{"traj": 42, "frame": 1}, {"traj": 42, "frame": 0}]
        self.prefix = str(self.root / "model")

    def test_history_option_changes_only_walker_ids(self):
        mapped = pd.read_csv(save_cluster_assignments(
            self.coordinates, self.labels, self.metadata, self.prefix, self.target,
        ))
        self.assertEqual(mapped["unsorted_traj"].tolist(), [27, 18])
        self.history.parent.rename(self.root / "unavailable")
        prefix = str(self.root / "without_history")
        with patch("ai_arr.clustering.artifacts.sorted_history_directory") as lookup:
            output = save_cluster_assignments(
                self.coordinates, self.labels, self.metadata, prefix, self.target, map_walkers=False,
            )
            lookup.assert_not_called()
        unmapped = pd.read_csv(output)
        self.assertTrue(unmapped["unsorted_traj"].isna().all())
        pd.testing.assert_frame_equal(mapped.drop(columns="unsorted_traj"), unmapped.drop(columns="unsorted_traj"))
        coordinates, labels, metadata = load_cluster_assignments(prefix)
        np.testing.assert_array_equal(coordinates, self.coordinates)
        for name, values in self.labels.items():
            np.testing.assert_array_equal(labels[name], values)
        self.assertEqual(metadata, self.metadata)

    def test_default_export_rejects_incomplete_histories_before_writing(self):
        for replica, error in ((41, FileNotFoundError), (42, ValueError)):
            with self.subTest(replica=replica), self.assertRaises(error):
                save_cluster_assignments(
                    self.coordinates, self.labels, [self.metadata[0], {"traj": replica, "frame": 2}],
                    self.prefix, self.target,
                )
            self.assertFalse(Path(f"{self.prefix}_umap_cluster_assignments.csv").exists())

    def test_clustering_command_maps_walkers_by_default_and_can_omit_them(self):
        for flags in ([], ["--no-exchange-history"]):
            prefix = str(self.root / ("unmapped" if flags else "mapped"))
            with (
                self.subTest(flags=flags),
                patch("sys.argv", ["cluster", "--target", self.target, *flags]),
                patch.object(clustering, "umap_clustering", return_value=(
                    self.labels["HDBSCAN"], self.coordinates, 0, 0, 0, 1,
                )),
                patch.object(clustering, "compute_kmeans", return_value=(self.labels["KMeans"], 0)),
            ):
                args = clustering.parse_common_args("cluster", clustering.add_clustering_array_arguments)
                clustering._run_final_clustering(args, prefix, self.coordinates, self.metadata, Mock())
                walkers = pd.read_csv(f"{prefix}_umap_cluster_assignments.csv")["unsorted_traj"]
                if flags:
                    self.assertTrue(walkers.isna().all())
                else:
                    self.assertEqual(walkers.tolist(), [27, 18])

    def test_missing_history_file_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            unsorted_trajectories(self.target, [41], [0])

    def test_frame_outside_the_history_is_an_error(self):
        for frame in (-1, 2):
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, "beyond its history"):
                unsorted_trajectories(self.target, [42], [frame])

    def test_explicit_history_directory_overrides_configured_directory(self):
        override = self.root / "other"
        override.mkdir()
        (override / self.history.name).write_text("125000 5 310.0 310.0 -1.0\n")
        self.assertEqual(unsorted_trajectories(self.target, [42], [0], history_dir=override), [5])

    def test_existing_checkout_history_directory_is_used_as_a_single_dataset(self):
        local = self.root / "data" / self.target / "sorted_history"
        local.mkdir(parents=True)
        with self.assertRaises(FileNotFoundError):
            unsorted_trajectories(self.target, [42], [0])
        (local / self.history.name).write_text("125000 9 310.0 310.0 -1.0\n")
        self.assertEqual(unsorted_trajectories(self.target, [42], [0]), [9])
