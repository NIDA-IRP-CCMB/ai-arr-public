"""Compare supplied sorted trajectories with their exchange histories and topologies."""

from pathlib import Path
import sys
import unittest

import numpy as np
from vmd import molecule, vmdnumpy

from ai_arr.config import DynamicConfig
from tests.sorted_replicas import (
    EXPECTED_FRAMES, PROJECT_ROOT, SORTED_REPLICAS, dcd_frames, sorted_history,
)


class TestSortedReplicaTrajectories(unittest.TestCase):
    def test_files_and_history_lengths(self):
        layout = DynamicConfig()
        for target in EXPECTED_FRAMES:
            layout.real_target = target
            for replica in SORTED_REPLICAS:
                with self.subTest(target=target, replica=replica):
                    path = Path(layout.dcd_path(replica))
                    self.assertTrue(path.is_file(), str(path))
                    self.assertGreater(path.stat().st_size, 0, str(path))
                    # Opening a cloud-backed DCD on macOS can download the full file.
                    if sys.platform != "darwin" or replica == 43:
                        with sorted_history(target, replica).open() as handle:
                            frames = sum(1 for line in handle if line.strip())
                        self.assertEqual(dcd_frames(path), frames, str(path))

    def test_last_frame_loads_with_topology(self):
        layout = DynamicConfig()
        for target, frames in EXPECTED_FRAMES.items():
            with self.subTest(target=target, replica=43):
                layout.real_target = target
                path = layout.dcd_path(43)
                molid = molecule.load("pdb", str(PROJECT_ROOT / layout.pdb_path))
                try:
                    molecule.read(molid, "dcd", path, first=frames - 1, last=frames - 1, waitfor=-1)
                    self.assertEqual(molecule.numframes(molid), 2, path)
                    coords = vmdnumpy.timestep(molid, 1)
                    self.assertEqual(coords.shape, (molecule.numatoms(molid), 3), path)
                    self.assertTrue(np.isfinite(coords).all(), path)
                finally:
                    molecule.delete(molid)
