import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ai_arr.core.trajectory_dataset import (
    FrameTokenDataset,
    MultiFrameTokenDataset,
    MultiResidueTokenDataset,
    ResidueTokenDataset,
    compute_ca_pairwise_distances,
    load_coordinates,
    parse_filename,
)


class TestTrajectoryFunctions(unittest.TestCase):
    def test_parse_filename(self):
        self.assertEqual(
            parse_filename("/tmp/v2rpp_arr2dp_hmr_rep143_wrapped.dcd"),
            ("v2rpp_arr2dp_hmr", 143),
        )
        with self.assertRaisesRegex(ValueError, "does not conform"):
            parse_filename("trajectory.dcd")

    def test_pairwise_distances_are_exact_and_symmetric(self):
        coordinates = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
        )
        distances = compute_ca_pairwise_distances(coordinates)
        expected = torch.tensor(
            [[[0.0, 1.0, 1.0], [1.0, 0.0, 2.0**0.5], [1.0, 2.0**0.5, 0.0]]]
        )

        torch.testing.assert_close(distances, expected)
        torch.testing.assert_close(distances, distances.transpose(1, 2))

    def test_load_coordinates_selects_the_requested_chains_and_exclusion(self):
        class FakeSelection:
            def __init__(self, query):
                self.query = query
                self.frame = 0
                self.chain = ["B", "V"] if "B V" in query else ["B"]
                self.resid = list(range(1, len(self.chain) + 1))

            @property
            def x(self):
                return [float(self.frame + i) for i in range(len(self.chain))]

            @property
            def y(self):
                return [1.0] * len(self.chain)

            @property
            def z(self):
                return [2.0] * len(self.chain)

            def __len__(self):
                return len(self.chain)

        class FakeMolecule:
            def __init__(self):
                self.read_calls = []
                self.deleted = []

            @staticmethod
            def load(file_type, path):
                self.assertEqual(file_type, "pdb")
                self.assertEqual(path, "structure.pdb")
                return 7

            @staticmethod
            def delframe(mol_id, first, last):
                self.assertEqual((mol_id, first, last), (7, 0, -1))

            def read(self, mol_id, file_type, path, first, waitfor):
                self.read_calls.append((mol_id, file_type, path, first, waitfor))

            @staticmethod
            def numframes(mol_id):
                self.assertEqual(mol_id, 7)
                return 2

            def delete(self, mol_id):
                self.deleted.append(mol_id)

        fake_molecule = FakeMolecule()
        selections = []

        def fake_atomsel(query, molid):
            self.assertEqual(molid, 7)
            selections.append(query)
            return FakeSelection(query)

        fake_vmd = types.SimpleNamespace(molecule=fake_molecule, atomsel=fake_atomsel)
        with patch.dict("sys.modules", {"vmd": fake_vmd}):
            b_chains, _, b_coordinates = load_coordinates(
                "structure.pdb", "trajectory.dcd", load_v=False, device="cpu", exclusion=3
            )
            bv_chains, _, bv_coordinates = load_coordinates(
                "structure.pdb", "trajectory.dcd", load_v=True, device="cpu", exclusion=4
            )

        self.assertEqual(selections, ["chain B and name CA", "chain B V and name CA"])
        self.assertEqual(fake_molecule.read_calls[0], (7, "dcd", "trajectory.dcd", 3, -1))
        self.assertEqual(fake_molecule.read_calls[1], (7, "dcd", "trajectory.dcd", 4, -1))
        self.assertEqual(b_chains.tolist(), ["B"])
        self.assertEqual(bv_chains.tolist(), ["B", "V"])
        self.assertEqual(b_coordinates.shape, (2, 1, 3))
        self.assertEqual(bv_coordinates.shape, (2, 2, 3))
        self.assertEqual(fake_molecule.deleted, [7, 7])


class TestResidueTokenDatasetContract(unittest.TestCase):
    @staticmethod
    def _coordinates():
        return torch.tensor(
            [
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0], [9.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [7.0, 0.0, 0.0], [12.0, 0.0, 0.0]],
            ]
        )

    @patch("ai_arr.core.trajectory_dataset.load_coordinates")
    def test_subset_excludes_chain_v_and_preserves_frame_metadata(self, load):
        load.return_value = (
            np.array(["B", "B", "B", "V"]),
            np.array([1, 2, 3, 1]),
            self._coordinates(),
        )

        dataset = ResidueTokenDataset(
            "sample_rep7.dcd",
            "sample.pdb",
            exclusion=11,
            num_residues_subset=2,
            subset_for_tokens=True,
            load_v=True,
        )

        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset[0][0].shape, (2, 4))
        self.assertEqual(dataset[0][1:], (7, 11))
        self.assertEqual(dataset[2][1:], (7, 13))
        load.assert_called_once_with("sample.pdb", "sample_rep7.dcd", True, "cpu", 11)

    @patch("ai_arr.core.trajectory_dataset.load_coordinates")
    def test_tokens_are_the_last_chain_b_residues_before_chain_v(self, load):
        from sklearn.preprocessing import StandardScaler

        coordinates = self._coordinates()
        load.return_value = (np.array(["B", "B", "B", "V"]), np.array([1, 2, 3, 1]), coordinates)
        dataset = ResidueTokenDataset("sample_rep7.dcd", "sample.pdb", num_residues_subset=2,
                                      subset_for_tokens=True, load_v=True)
        contacts = compute_ca_pairwise_distances(coordinates)
        rows = contacts[:, 1:3, :]  # chain-B residues 2 and 3, the two before chain V
        expected = StandardScaler().fit_transform(rows.reshape(-1, 4).numpy()).reshape(3, 2, 4)
        for frame in range(3):
            np.testing.assert_allclose(dataset[frame][0].numpy(), expected[frame], rtol=1e-5, atol=1e-5)

    @patch("ai_arr.core.trajectory_dataset.load_coordinates")
    def test_subset_larger_than_residue_count_is_rejected(self, load):
        load.return_value = (
            np.array(["B", "B", "B", "V"]),
            np.array([1, 2, 3, 1]),
            self._coordinates(),
        )
        with self.assertRaisesRegex(ValueError, "cannot be greater"):
            ResidueTokenDataset(
                "sample_rep7.dcd",
                "sample.pdb",
                num_residues_subset=5,
            )


class TestFrameTokenDatasetContract(unittest.TestCase):
    def setUp(self):
        self.coordinates = torch.randn(5, 4, 3)
        self.contacts = torch.arange(5 * 4 * 4, dtype=torch.float32).reshape(5, 4, 4)
        self.load_patch = patch(
            "ai_arr.core.trajectory_dataset.load_coordinates",
            return_value=(np.array(["B"] * 4), np.arange(1, 5), self.coordinates),
        )
        self.distance_patch = patch(
            "ai_arr.core.trajectory_dataset.compute_ca_pairwise_distances",
            return_value=self.contacts,
        )
        self.normalize_patch = patch.object(
            FrameTokenDataset,
            "_normalize_contacts",
            autospec=True,
            side_effect=lambda _self, contacts, subset_for_tokens=False: contacts,
        )
        self.load_patch.start()
        self.distance_patch.start()
        self.normalize_patch.start()

    def tearDown(self):
        self.normalize_patch.stop()
        self.distance_patch.stop()
        self.load_patch.stop()

    def test_window_starts_and_flattened_contents(self):
        expected_starts = {
            (2, 1): [0, 1, 2, 3],
            (2, 2): [0, 2],
            (5, 1): [0],
        }
        for (window, stride), starts in expected_starts.items():
            with self.subTest(window=window, stride=stride):
                dataset = FrameTokenDataset(
                    "sample_rep3.dcd",
                    "sample.pdb",
                    frame_window=window,
                    frame_stride=stride,
                )
                self.assertEqual(dataset._frame_window_starts, starts)
                torch.testing.assert_close(
                    dataset[0],
                    self.contacts[:window].reshape(window, 16),
                )

    def test_hierarchical_window_preserves_residue_axes(self):
        dataset = FrameTokenDataset(
            "sample_rep3.dcd",
            "sample.pdb",
            frame_window=2,
            frame_stride=2,
            hierarchical=True,
        )
        self.assertEqual(dataset[0].shape, (2, 4, 4))
        torch.testing.assert_close(dataset[1], self.contacts[2:4])

    def test_invalid_window_parameters_are_rejected(self):
        for window, stride in ((0, 1), (1, 0), (6, 1)):
            with self.subTest(window=window, stride=stride):
                with self.assertRaises(ValueError):
                    FrameTokenDataset(
                        "sample_rep3.dcd",
                        "sample.pdb",
                        frame_window=window,
                        frame_stride=stride,
                    )

    def test_disabling_contacts_is_rejected_explicitly(self):
        with self.assertRaisesRegex(ValueError, "contacts"):
            FrameTokenDataset(
                "sample_rep3.dcd",
                "sample.pdb",
                include_contacts=False,
                include_coords=True,
            )


class FakeSingleTrajectory:
    def __init__(self, dcd_path, **_kwargs):
        self.replica = int(Path(dcd_path).name.split("rep", 1)[1].split("_", 1)[0])
        self.values = [(self.replica, index) for index in range(self.replica % 3 + 1)]

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


class TestMultiTrajectoryDatasets(unittest.TestCase):
    @staticmethod
    def _make_files(directory):
        for name in (
            "target_rep1_wrapped.dcd",
            "target_rep2_wrapped.dcd",
            "target_rep3_wrapped.dcd",
            "target_rep4_wrapped.dcd",
            "not_a_replica.dcd",
            "notes.txt",
        ):
            (directory / name).touch()

    def test_residue_dataset_range_list_and_all_selection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            self._make_files(directory)
            cases = (
                ({"rep_start": 1, "rep_end": 2}, [1, 2]),
                ({"rep_list": [4, 1]}, [1, 4]),
            )

            for arguments, expected_replicas in cases:
                with self.subTest(arguments=arguments), patch(
                    "ai_arr.core.trajectory_dataset.ResidueTokenDataset",
                    FakeSingleTrajectory,
                ):
                    dataset = MultiResidueTokenDataset(
                        pdb_path="sample.pdb",
                        data_dir=str(directory),
                        **arguments,
                    )
                    self.assertEqual(
                        [single.replica for single in dataset.datasets],
                        expected_replicas,
                    )

    def test_residue_dataset_requires_replica_selection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            self._make_files(directory)
            with self.assertRaisesRegex(ValueError, "rep_start"):
                MultiResidueTokenDataset(
                    pdb_path="sample.pdb",
                    data_dir=str(directory),
                )

    def test_residue_dataset_global_indices_cross_boundaries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            self._make_files(directory)
            with patch(
                "ai_arr.core.trajectory_dataset.ResidueTokenDataset",
                FakeSingleTrajectory,
            ):
                dataset = MultiResidueTokenDataset(
                    pdb_path="sample.pdb",
                    data_dir=str(directory),
                    rep_list=[1, 2, 4],
                )

            self.assertEqual(dataset.cumulative_frame_counts, [0, 2, 5, 7])
            self.assertEqual(dataset[0], (1, 0))
            self.assertEqual(dataset[1], (1, 1))
            self.assertEqual(dataset[2], (2, 0))
            self.assertEqual(dataset[4], (2, 2))
            self.assertEqual(dataset[5], (4, 0))
            self.assertEqual(dataset[6], (4, 1))
            with self.assertRaises(IndexError):
                _ = dataset[7]

    def test_residue_dataset_forwards_cache_options_to_every_replica(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            self._make_files(directory)
            with patch(
                "ai_arr.core.trajectory_dataset.ResidueTokenDataset",
                side_effect=FakeSingleTrajectory,
            ) as single_trajectory:
                MultiResidueTokenDataset(
                    pdb_path="sample.pdb",
                    data_dir=str(directory),
                    rep_list=[1, 2],
                    cache_dir="/tmp/residue-cache",
                    rebuild_cache=True,
                )

            self.assertEqual(single_trajectory.call_count, 2)
            for call in single_trajectory.call_args_list:
                self.assertEqual(call.kwargs["cache_dir"], "/tmp/residue-cache")
                self.assertTrue(call.kwargs["rebuild_cache"])

    def test_missing_requested_replica_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            self._make_files(directory)
            with patch(
                "ai_arr.core.trajectory_dataset.ResidueTokenDataset",
                FakeSingleTrajectory,
            ), self.assertRaisesRegex(FileNotFoundError, "5"):
                MultiResidueTokenDataset(
                    pdb_path="sample.pdb",
                    data_dir=str(directory),
                    rep_list=[1, 5],
                )

    def test_frame_dataset_range_and_global_indices(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            self._make_files(directory)
            with patch(
                "ai_arr.core.trajectory_dataset.FrameTokenDataset",
                FakeSingleTrajectory,
            ):
                dataset = MultiFrameTokenDataset(
                    pdb_path="sample.pdb",
                    data_dir=str(directory),
                    rep_start=2,
                    rep_end=4,
                )

            self.assertEqual([single.replica for single in dataset.datasets], [2, 3, 4])
            self.assertEqual(dataset.cumulative_frame_counts, [0, 3, 4, 6])
            self.assertEqual(dataset[2], (2, 2))
            self.assertEqual(dataset[3], (3, 0))
            self.assertEqual(dataset[4], (4, 0))
            with self.assertRaises(IndexError):
                _ = dataset[6]

    def test_frame_dataset_rejects_missing_or_reversed_replica_ranges(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            self._make_files(directory)
            with patch(
                "ai_arr.core.trajectory_dataset.FrameTokenDataset",
                FakeSingleTrajectory,
            ):
                with self.assertRaisesRegex(FileNotFoundError, "5"):
                    MultiFrameTokenDataset(
                        pdb_path="sample.pdb",
                        data_dir=str(directory),
                        rep_start=2,
                        rep_end=5,
                    )
                with self.assertRaisesRegex(ValueError, "rep_end"):
                    MultiFrameTokenDataset(
                        pdb_path="sample.pdb",
                        data_dir=str(directory),
                        rep_start=4,
                        rep_end=2,
                    )


if __name__ == "__main__":
    unittest.main()
