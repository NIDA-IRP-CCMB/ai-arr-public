import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ai_arr.core.transformer_autoencoder_protein import TransformerAutoEncoder
from ai_arr.residue_modules.analysis import (
    accumulate_analysis_attention_from_dataset,
    accumulate_attention_from_dataset,
    accumulate_pma_attention_from_dataset,
    bootstrap_residue_module_consensus,
    cap_attention_values,
    cluster_residue_modules,
    residue_clustering_metrics,
    residue_distance_matrix,
    slot_utilization_and_redundancy_metrics,
    validate_attention_matrix,
    validate_attention_stack,
)
from tests.torch_devices import get_test_device


DEVICE = get_test_device()


class TestResidueClustering(unittest.TestCase):
    def setUp(self):
        self.block_attention = np.array(
            [
                [0.60, 0.35, 0.03, 0.02],
                [0.35, 0.60, 0.02, 0.03],
                [0.03, 0.02, 0.60, 0.35],
                [0.02, 0.03, 0.35, 0.60],
            ]
        )

    def assert_expected_pairs(self, labels):
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])

    def test_symmetrized_clustering_recovers_block_modules(self):
        self.assert_expected_pairs(
            cluster_residue_modules(
                self.block_attention,
                n_modules=2,
                symmetrize=True,
            )
        )

    def test_profile_clustering_recovers_block_modules(self):
        self.assert_expected_pairs(
            cluster_residue_modules(
                self.block_attention,
                n_modules=2,
                symmetrize=False,
            )
        )

    def test_symmetrized_distance_uses_cosine_between_symmetric_profiles(self):
        attention = np.array(
            [
                [0.50, 0.40, 0.10],
                [0.20, 0.70, 0.10],
                [0.30, 0.10, 0.60],
            ]
        )
        profiles = 0.5 * (attention + attention.T)
        norms = np.linalg.norm(profiles, axis=1)
        expected = 1.0 - (profiles @ profiles.T) / np.outer(norms, norms)
        np.fill_diagonal(expected, 0.0)

        distance = residue_distance_matrix(attention, symmetrize=True)
        np.testing.assert_allclose(distance, expected, atol=1e-15)

    def test_asymmetric_distance_retains_directional_profile_cosine(self):
        attention = np.array(
            [
                [0.50, 0.40, 0.10],
                [0.20, 0.70, 0.10],
                [0.30, 0.10, 0.60],
            ]
        )
        profiles = np.concatenate([attention, attention.T], axis=1)
        profiles = profiles / (profiles.sum(axis=1, keepdims=True) + 1e-12)
        norms = np.linalg.norm(profiles, axis=1)
        expected = 1.0 - (profiles @ profiles.T) / np.outer(norms, norms)
        np.fill_diagonal(expected, 0.0)

        distance = residue_distance_matrix(attention, symmetrize=False)
        np.testing.assert_allclose(distance, expected, atol=1e-15)

    def test_symmetrized_distance_rejects_zero_profiles(self):
        with self.assertRaisesRegex(ValueError, "nonzero norm"):
            residue_distance_matrix(np.zeros((3, 3)), symmetrize=True)

    def test_invalid_attention_and_module_count_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, "square 2D"):
            validate_attention_matrix(np.ones((2, 3)))
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_attention_matrix(np.array([[1.0, np.nan], [0.0, 1.0]]))
        with self.assertRaisesRegex(ValueError, "between 1 and 4"):
            cluster_residue_modules(self.block_attention, n_modules=5)

    def test_clustering_metrics_report_separation_and_fragmentation(self):
        contiguous = residue_clustering_metrics(
            self.block_attention,
            np.array([0, 0, 1, 1]),
            symmetrize=False,
        )
        self.assertGreater(contiguous.silhouette, 0)
        self.assertEqual(contiguous.cluster_count, 2)
        self.assertEqual(contiguous.contiguous_blocks, 2)
        self.assertEqual(contiguous.excess_blocks, 0)

        fragmented = residue_clustering_metrics(
            self.block_attention,
            np.array([0, 1, 0, 1]),
            symmetrize=False,
        )
        self.assertEqual(fragmented.contiguous_blocks, 4)
        self.assertEqual(fragmented.excess_blocks, 2)

    def test_clustering_metrics_handle_undefined_silhouette_and_invalid_labels(self):
        metrics = residue_clustering_metrics(
            self.block_attention,
            np.zeros(4, dtype=int),
        )
        self.assertIsNone(metrics.silhouette)
        with self.assertRaisesRegex(ValueError, "match attention rows"):
            residue_clustering_metrics(self.block_attention, np.array([0, 1]))
        with self.assertRaisesRegex(ValueError, "integers"):
            residue_clustering_metrics(
                self.block_attention,
                np.array([0.0, 0.0, 1.0, 1.0]),
            )


class TestPmaMetrics(unittest.TestCase):
    def test_utilization_comes_from_final_slot_mixer_weights(self):
        residue_attention = np.array(
            [[0.7, 0.2, 0.1], [0.1, 0.7, 0.2], [0.2, 0.1, 0.7]]
        )
        mixer_weights = np.array([0.8, 0.15, 0.05])
        metrics = slot_utilization_and_redundancy_metrics(
            residue_attention,
            mixer_weights,
            dead_threshold=0.1,
        )
        np.testing.assert_allclose(metrics["p"], mixer_weights)
        self.assertAlmostEqual(metrics["N_eff"], 1.0 / np.sum(mixer_weights**2))
        self.assertAlmostEqual(metrics["N_eff_frac"], metrics["N_eff"] / 3)
        self.assertAlmostEqual(metrics["dead_rate"], 1 / 3)

    def test_single_slot_has_finite_zero_redundancy(self):
        metrics = slot_utilization_and_redundancy_metrics(
            np.array([[0.2, 0.8]]),
            np.array([1.0]),
        )
        self.assertEqual(metrics["max_sim_mean"], 0.0)
        self.assertEqual(metrics["max_sim_std"], 0.0)

    def test_invalid_metric_inputs_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, r"shape \(2,\)"):
            slot_utilization_and_redundancy_metrics(
                np.ones((2, 3)),
                np.ones(3),
            )
        with self.assertRaisesRegex(ValueError, "positive total"):
            slot_utilization_and_redundancy_metrics(
                np.ones((2, 3)),
                np.zeros(2),
            )
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            slot_utilization_and_redundancy_metrics(
                np.ones((2, 3)),
                np.ones(2),
                dead_threshold=2,
            )


class TestAttentionAccumulation(unittest.TestCase):
    def test_pma_accumulation_matches_one_full_batch(self):
        torch.manual_seed(41)
        model = TransformerAutoEncoder(
            input_dim=4,
            num_tokens=3,
            d_model=8,
            nhead=2,
            num_layers=1,
            dim_feedforward=16,
            dropout=0.0,
            readout="pma",
            r=2,
            use_latent_layer=True,
            latent_dim=3,
        ).to(DEVICE).eval()
        inputs = torch.randn(3, 3, 4)
        dataloader = DataLoader(TensorDataset(inputs), batch_size=2, shuffle=False)

        residue_average, mixer_average = accumulate_pma_attention_from_dataset(
            model,
            dataloader,
        )
        self.assertEqual(residue_average.device.type, DEVICE.type)
        with torch.no_grad():
            _, residue_attention = model(inputs.to(DEVICE), return_pma_attention=True)
            expected_residue = residue_attention / (
                residue_attention.sum(dim=-1, keepdim=True) + 1e-12
            )
            expected_mixer = model.last_slot_mixer_attn / (
                model.last_slot_mixer_attn.sum(dim=-1, keepdim=True) + 1e-12
            )
        torch.testing.assert_close(
            residue_average,
            expected_residue.mean(dim=0),
        )
        torch.testing.assert_close(mixer_average, expected_mixer.mean(dim=0))

    def test_non_pma_cls_attention_is_sliced_and_renormalized(self):
        class FakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(()))
                self.readout = "cls"
                self.num_tokens = 2

            def encode_for_analysis(self, inputs):
                attention = torch.tensor(
                    [[[[[0.8, 0.1, 0.1], [0.2, 0.2, 0.6], [0.2, 0.3, 0.5]]]]],
                    dtype=inputs.dtype,
                ).expand(inputs.shape[0], -1, -1, -1, -1)
                return torch.zeros(inputs.shape[0], 2), attention

        model = FakeModel()
        inputs = torch.ones(2, 2, 1)
        average, pma = accumulate_analysis_attention_from_dataset(model, [inputs])
        expected = torch.tensor([[0.25, 0.75], [0.375, 0.625]])
        torch.testing.assert_close(average, expected)
        self.assertIsNone(pma)

    def test_max_batches_limits_consumed_attention(self):
        class FakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(()))
                self.readout = "mean"
                self.num_tokens = 2

            def encode_for_analysis(self, inputs):
                base = torch.eye(2) if inputs[0, 0, 0] == 1 else torch.ones(2, 2)
                attention = base.reshape(1, 1, 1, 2, 2)
                return torch.zeros(1, 2), attention

        class CountingBatches:
            def __init__(self, batches):
                self.batches = iter(batches)
                self.yielded = 0

            def __iter__(self):
                return self

            def __next__(self):
                batch = next(self.batches)
                self.yielded += 1
                return batch

        first = torch.ones(1, 2, 1)
        second = torch.full((1, 2, 1), 2.0)
        batches = CountingBatches([first, second])
        average = accumulate_attention_from_dataset(
            FakeModel(),
            batches,
            max_batches=1,
        )
        torch.testing.assert_close(average, torch.eye(2))
        self.assertEqual(batches.yielded, 1)

    def test_empty_data_and_invalid_max_batches_fail(self):
        model = TransformerAutoEncoder(
            input_dim=2,
            num_tokens=2,
            d_model=4,
            nhead=2,
            num_layers=1,
            dim_feedforward=8,
            dropout=0.0,
            readout="mean",
            use_latent_layer=False,
        )
        with self.assertRaisesRegex(ValueError, "empty dataloader"):
            accumulate_attention_from_dataset(model, [])
        with self.assertRaisesRegex(ValueError, "max_batches"):
            accumulate_attention_from_dataset(model, [], max_batches=0)
        with self.assertRaisesRegex(ValueError, "readout must be 'pma'"):
            accumulate_pma_attention_from_dataset(model, [])


class TestEnsembleCalculations(unittest.TestCase):
    def test_cap_returns_a_copy_without_mutating_raw_values(self):
        raw = np.array([[[0.02, 0.08], [0.10, 0.01]]], dtype=np.float32)
        capped = cap_attention_values(raw, 0.06)
        np.testing.assert_allclose(capped, [[[0.02, 0.06], [0.06, 0.01]]])
        self.assertEqual(float(raw.max()), np.float32(0.10))

    def test_bootstrap_consensus_is_deterministic_and_retains_member_population(self):
        block = np.array(
            [
                [0.6, 0.35, 0.03, 0.02],
                [0.35, 0.6, 0.02, 0.03],
                [0.03, 0.02, 0.6, 0.35],
                [0.02, 0.03, 0.35, 0.6],
            ]
        )
        stack = np.stack([block, block * 0.95, block * 1.05])

        first = bootstrap_residue_module_consensus(
            stack,
            module_counts=(2,),
            symmetrize=True,
            iterations=40,
            seed=17,
        )
        second = bootstrap_residue_module_consensus(
            stack,
            module_counts=(2,),
            symmetrize=True,
            iterations=40,
            seed=17,
        )

        self.assertEqual(first.member_count, 3)
        self.assertEqual(first.iterations, 40)
        self.assertEqual(first.seed, 17)
        self.assertEqual(first.selected.n_modules, 2)
        self.assertEqual(first.selected.silhouette_wins, 40)
        np.testing.assert_array_equal(
            first.selected.consensus_labels,
            second.selected.consensus_labels,
        )
        np.testing.assert_array_equal(
            first.selected.boundary_support,
            second.selected.boundary_support,
        )
        self.assertEqual(
            first.selected.consensus_labels[0],
            first.selected.consensus_labels[1],
        )
        self.assertEqual(
            first.selected.consensus_labels[2],
            first.selected.consensus_labels[3],
        )

    def test_bootstrap_scans_counts_and_reports_boundary_support(self):
        stack = np.stack([np.eye(6), np.eye(6) + 0.01])
        result = bootstrap_residue_module_consensus(
            stack,
            module_counts=(2, 3),
            symmetrize=True,
            iterations=10,
            seed=3,
        )

        self.assertEqual(
            [candidate.n_modules for candidate in result.candidates],
            [2, 3],
        )
        self.assertEqual(
            sum(candidate.silhouette_wins for candidate in result.candidates),
            10,
        )
        for candidate in result.candidates:
            self.assertEqual(candidate.consensus_labels.shape, (6,))
            self.assertEqual(candidate.boundary_support.shape, (5,))
            self.assertTrue(
                np.all(
                    (0 <= candidate.boundary_support)
                    & (candidate.boundary_support <= 1)
                )
            )

    def test_invalid_stack_and_bootstrap_parameters_fail(self):
        with self.assertRaisesRegex(ValueError, "members, N, N"):
            validate_attention_stack(np.ones((2, 3)))
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_attention_stack(np.full((1, 2, 2), np.nan))
        with self.assertRaisesRegex(ValueError, "iterations"):
            bootstrap_residue_module_consensus(
                np.ones((1, 2, 2)),
                module_counts=(1,),
                symmetrize=True,
                iterations=0,
            )
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            bootstrap_residue_module_consensus(
                np.ones((1, 2, 2)),
                module_counts=(),
                symmetrize=True,
            )
        with self.assertRaisesRegex(ValueError, "only integers"):
            bootstrap_residue_module_consensus(
                np.ones((1, 2, 2)),
                module_counts=(1.5,),
                symmetrize=True,
            )
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            bootstrap_residue_module_consensus(
                np.ones((1, 2, 2)),
                module_counts=(1,),
                symmetrize=True,
                seed=-1,
            )


if __name__ == "__main__":
    unittest.main()
