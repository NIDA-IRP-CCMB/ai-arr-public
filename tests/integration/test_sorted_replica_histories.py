"""Check frame ordering and walker assignments in the supplied exchange histories."""

import unittest

import numpy as np

from ai_arr.clustering.artifacts import unsorted_trajectories
from tests.sorted_replicas import EXPECTED_FRAMES, SORTED_REPLICAS, sorted_history


class TestSortedReplicaHistories(unittest.TestCase):
    def test_sorted_histories(self):
        for target, n_frames in EXPECTED_FRAMES.items():
            with self.subTest(target=target):
                reference_steps = None
                walker_columns = []
                temperatures = []
                for replica in SORTED_REPLICAS:
                    path = sorted_history(target, replica)
                    data = np.loadtxt(path)
                    self.assertEqual(data.shape, (n_frames, 5), str(path))
                    self.assertTrue(np.isfinite(data).all(), str(path))
                    steps, walkers, temperature = data[:, :3].T
                    if reference_steps is None:
                        reference_steps = steps
                    # Timestep numbers can repeat at simulation restarts.
                    np.testing.assert_array_equal(steps, reference_steps, err_msg=str(path))
                    np.testing.assert_array_equal(walkers, np.floor(walkers), err_msg=str(path))
                    self.assertTrue(((walkers >= 0) & (walkers < 200)).all(), str(path))
                    mapped = unsorted_trajectories(target, [replica] * n_frames, range(n_frames))
                    np.testing.assert_array_equal(mapped, walkers, err_msg=str(path))
                    self.assertTrue((temperature == temperature[0]).all(), str(path))
                    walker_columns.append(walkers)
                    temperatures.append(temperature[0])

                self.assertTrue((np.diff(temperatures) > 0).all(), target)
                # A walker can occupy only one temperature at a given frame.
                per_frame = np.sort(np.column_stack(walker_columns), axis=1)
                self.assertTrue((np.diff(per_frame, axis=1) > 0).all(), target)

    def test_first_active_replica_42_frame_is_from_walker_52(self):
        self.assertEqual(unsorted_trajectories("v2rpp_arr2dp_hmr", [42], [0]), [52])
