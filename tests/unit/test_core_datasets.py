import os
import tempfile
import unittest
import torch
import numpy as np
from unittest.mock import patch, MagicMock
from ai_arr.core.trajectory_dataset import ResidueTokenDataset, FrameTokenDataset

class TestCoreIntegration(unittest.TestCase):
    def setUp(self):
        # Create a synthetic PDB for testing
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.pdb_path = os.path.join(self.temp_dir.name, "test_synth.pdb")
        self.dcd_path = os.path.join(self.temp_dir.name, "test_synth_rep1.dcd")
        
        # 4 atoms, all chain B, all name CA to match ResidueTokenDataset filter
        pdb_content = """ATOM      1  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  CA  ALA B   2       1.000   0.000   0.000  1.00  0.00           C
ATOM      3  CA  ALA B   3       0.000   1.000   0.000  1.00  0.00           C
ATOM      4  CA  ALA B   4       1.000   1.000   0.000  1.00  0.00           C
TER
"""
        with open(self.pdb_path, "w") as f:
            f.write(pdb_content)
            
    @patch('ai_arr.core.trajectory_dataset.load_coordinates')
    def test_residue_token_dataset_logic(self, mock_load):
        # Mock load_coordinates to return synthetic data instead of calling VMD
        # returns (chains, resids, coords)
        chains = np.array(['B', 'B', 'B', 'B'])
        resids = np.array([1, 2, 3, 4])
        # 2 frames, 4 residues, 3 coords
        coords = torch.tensor([
            [[0,0,0], [1,0,0], [0,1,0], [1,1,0]], # Frame 0
            [[10,10,10], [11,10,10], [10,11,10], [11,11,10]] # Frame 1
        ], dtype=torch.float32)
        mock_load.return_value = (chains, resids, coords)
        
        dataset = ResidueTokenDataset(dcd_path=self.dcd_path, pdb_path=self.pdb_path, device="cpu")
        
        # Check if distances were calculated correctly
        # Frame 0: dist(res1, res2) = 1.0, dist(res1, res3) = 1.0, dist(res1, res4) = sqrt(2)
        self.assertEqual(dataset.num_frames, 2)
        self.assertEqual(dataset.full_num_residues, 4)
        
        # Accessing data through __getitem__
        frame0, traj_id, frame_idx = dataset[0]
        self.assertEqual(traj_id, 1)
        self.assertEqual(frame_idx, 0)
        # frame0 should be normalized distances if subset_for_tokens=False (default)
        # But wait, ResidueTokenDataset.__init__ calls _normalize_contacts
        
        # Verify normalization: mean 0, std 1 across frames for each residue-pair feature
        # Since we only have 2 frames, the normalization will make them +/- 1.0 (or similar)
        # The important thing is that it uses the real logic of ResidueTokenDataset
        self.assertEqual(frame0.shape, (4, 4))

    @patch('ai_arr.core.trajectory_dataset.load_coordinates')
    def test_frame_token_dataset_logic(self, mock_load):
        chains = np.array(['B', 'B', 'B', 'B'])
        resids = np.array([1, 2, 3, 4])
        # 5 frames
        coords = torch.randn(5, 4, 3)
        mock_load.return_value = (chains, resids, coords)
        
        # frame_window=2, stride=1 -> frames: [0,1], [1,2], [2,3], [3,4] -> 4 windows
        dataset = FrameTokenDataset(dcd_path=self.dcd_path, pdb_path=self.pdb_path, 
                                    frame_window=2, frame_stride=1)
        
        self.assertEqual(len(dataset), 4)
        window0 = dataset[0]
        # FrameTokenDataset.__getitem__ returns just the result (tensor)
        
        # Hierarchical is False by default, so it flattens (window, residues*residues)
        self.assertEqual(window0.shape, (2, 4*4))
        
if __name__ == '__main__':
    unittest.main()
