"""Check sorted trajectories and their topologies without exchange histories."""

from pathlib import Path
import unittest

import numpy as np
from vmd import molecule, vmdnumpy

from ai_arr.config import DynamicConfig
from tests.sorted_replicas import (
    EXPECTED_FRAMES, PROJECT_ROOT, SORTED_REPLICAS, dcd_frames, should_read_dcd_header,
)


class TestSortedReplicaTrajectories(unittest.TestCase):
    def test_files_and_frame_counts(self):
        layout = DynamicConfig()
        for target, frames in EXPECTED_FRAMES.items():
            layout.real_target = target
            for replica in SORTED_REPLICAS:
                with self.subTest(target=target, replica=replica):
                    path = Path(layout.dcd_path(replica))
                    self.assertTrue(path.is_file(), str(path))
                    self.assertGreater(path.stat().st_size, 0, str(path))
                    if should_read_dcd_header(replica):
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
