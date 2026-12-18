"""Exercise walker assignment with small generated sorted exchange histories."""

from contextlib import chdir
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ai_arr import config
from ai_arr.clustering.artifacts import save_cluster_assignments, unsorted_trajectories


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

    def test_assignment_file_uses_external_history_in_requested_frame_order(self):
        output = save_cluster_assignments(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            {"HDBSCAN": np.array([0, 0]), "KMeans": np.array([0, 0])},
            [{"traj": 42, "frame": 1}, {"traj": 42, "frame": 0}],
            str(self.root / "model"),
            self.target,
        )
        result = pd.read_csv(output)
        self.assertEqual(result["unsorted_traj"].tolist(), [27, 18])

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
