import unittest

import torch

from ai_arr.utils.utils_tae import (
    _build_rect_separation_weight,
    _weighted_mse_rect,
    batch_pearson_corr,
    make_rect_separation_weighted_mse,
    make_rect_separation_weighted_mse_only,
    mse_loss,
)
from tests.torch_devices import get_test_device


DEVICE = get_test_device()


class TestRectangularWeightedLoss(unittest.TestCase):
    def test_weight_matrix_uses_global_residue_separation(self):
        weights = _build_rect_separation_weight(
            T=2,
            R=4,
            token_start=1,
            device=DEVICE,
            dtype=torch.float32,
            ramp={0: 0.2, 1: 0.4},
            row_head_decay={},
            plateau_start=2,
            normalize_mean=False,
        )

        expected = torch.tensor(
            [[0.4, 0.2, 0.4, 1.0], [1.0, 0.4, 0.2, 0.4]],
            dtype=torch.float32, device=DEVICE,
        )
        torch.testing.assert_close(weights, expected)

    def test_row_decay_tail_scale_and_mean_normalization(self):
        # This test specifically checks float64 precision, unsupported by MPS.
        weights = _build_rect_separation_weight(
            T=3,
            R=8,
            token_start=3,
            device="cpu",
            dtype=torch.float64,
            ramp={0: 0.5, 1: 0.75},
            row_head_decay={0: 0.25, 2: 0.5},
            plateau_start=2,
            col_tail_scale=2.0,
            normalize_mean=True,
        )

        self.assertEqual(weights.dtype, torch.float64)
        self.assertAlmostEqual(weights.mean().item(), 1.0, places=10)
        self.assertLess(weights[0].mean().item(), weights[1].mean().item())

    def test_weighted_mse_matches_manual_calculation(self):
        target = torch.zeros(2, 2, 2, device=DEVICE)
        reconstruction = torch.tensor(
            [[[1.0, 2.0], [3.0, 4.0]], [[2.0, 1.0], [0.0, 3.0]]], device=DEVICE
        )
        weights = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=DEVICE)

        actual = _weighted_mse_rect(reconstruction, target, weights)
        per_sample = ((reconstruction.square() * weights).sum(dim=(1, 2)) / weights.sum())
        torch.testing.assert_close(actual, per_sample.mean())

    def test_lazy_weighted_mse_reuses_its_weight_matrix(self):
        criterion = make_rect_separation_weighted_mse_only(
            token_start=0,
            ramp={0: 0.5},
            plateau_start=1,
        )
        target = torch.zeros(2, 2, 3, device=DEVICE)

        first = criterion(torch.ones_like(target), target)
        first_weight = criterion.get_weight()
        second = criterion(torch.full_like(target, 2.0), target)

        self.assertIs(first_weight, criterion.get_weight())
        torch.testing.assert_close(first, torch.tensor(1.0, device=DEVICE))
        torch.testing.assert_close(second, torch.tensor(4.0, device=DEVICE))

    def test_tail_huber_only_changes_the_tail_block(self):
        target = torch.zeros(1, 5, 8, device=DEVICE)
        reconstruction = torch.full_like(target, 2.0)
        mse_criterion = make_rect_separation_weighted_mse(
            token_start=2,
            ramp={0: 1.0},
            plateau_start=0,
            use_tail_huber=False,
        )
        huber_criterion = make_rect_separation_weighted_mse(
            token_start=2,
            ramp={0: 1.0},
            plateau_start=0,
            use_tail_huber=True,
            huber_beta=1.0,
        )

        mse_loss_value = mse_criterion(reconstruction, target)
        huber_loss_value = huber_criterion(reconstruction, target)

        self.assertLess(huber_loss_value.item(), mse_loss_value.item())
        self.assertIsNotNone(huber_criterion.get_weight())

    def test_zero_weights_produce_a_finite_zero_loss(self):
        reconstruction = torch.ones(1, 2, 2, device=DEVICE)
        target = torch.zeros_like(reconstruction)
        actual = _weighted_mse_rect(reconstruction, target, torch.zeros(2, 2, device=DEVICE))
        torch.testing.assert_close(actual, torch.tensor(0.0, device=DEVICE))
        self.assertTrue(torch.isfinite(actual))

    def test_mse_loss_matches_pytorch(self):
        reconstruction = torch.tensor([[1.0, 3.0], [2.0, -1.0]], device=DEVICE)
        target = torch.tensor([[0.0, 1.0], [2.0, 1.0]], device=DEVICE)
        torch.testing.assert_close(
            mse_loss(reconstruction, target),
            torch.nn.functional.mse_loss(reconstruction, target),
        )


class TestBatchPearsonCorrelation(unittest.TestCase):
    def test_unweighted_positive_and_negative_correlations(self):
        values = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], device=DEVICE)
        torch.testing.assert_close(batch_pearson_corr(values, values), torch.tensor(1.0, device=DEVICE))
        torch.testing.assert_close(batch_pearson_corr(-values, values), torch.tensor(-1.0, device=DEVICE))

    def test_weighted_correlation_matches_manual_calculation(self):
        predicted = torch.tensor([[[1.0, 4.0], [2.0, 8.0]]], device=DEVICE)
        target = torch.tensor([[[2.0, 1.0], [5.0, 7.0]]], device=DEVICE)
        weights = torch.tensor([[1.0, 0.5], [2.0, 3.0]], device=DEVICE)

        flat_predicted = predicted.flatten()
        flat_target = target.flatten()
        flat_weights = weights.flatten()
        weight_sum = flat_weights.sum()
        pred_mean = (flat_predicted * flat_weights).sum() / weight_sum
        target_mean = (flat_target * flat_weights).sum() / weight_sum
        covariance = (
            (flat_predicted - pred_mean)
            * (flat_target - target_mean)
            * flat_weights
        ).sum() / weight_sum
        pred_variance = (((flat_predicted - pred_mean).square() * flat_weights).sum() / weight_sum)
        target_variance = (((flat_target - target_mean).square() * flat_weights).sum() / weight_sum)
        expected = covariance / (pred_variance.sqrt() * target_variance.sqrt())

        torch.testing.assert_close(
            batch_pearson_corr(predicted, target, weights),
            expected,
        )


if __name__ == "__main__":
    unittest.main()
