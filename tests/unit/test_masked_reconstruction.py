import random
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from ai_arr.utils.utils_tae import (
    _weighted_mse_rect,
    diagnostic_batch_indices,
    expand_decoder_mask,
    finalize_reconstruction_metrics,
    mask_aware_weighted_mse,
    reconstruction_metric_components,
    sample_validation_decoder_mask,
    should_run_mask_diagnostics,
    validate_masked_training_config,
)
from tests.torch_devices import get_test_device


DEVICE = get_test_device()


class TestMaskedReconstructionLoss(unittest.TestCase):
    def setUp(self):
        self.target = torch.zeros(1, 2, 2, device=DEVICE)
        self.reconstruction = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], device=DEVICE)
        self.spatial_weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=DEVICE)
        self.feature_mask = torch.tensor([[[True, False], [False, True]]], device=DEVICE)

    def test_full_loss_matches_existing_weighted_mse(self):
        expected = _weighted_mse_rect(
            self.reconstruction,
            self.target,
            self.spatial_weight,
        )

        actual = mask_aware_weighted_mse(
            self.reconstruction,
            self.target,
            self.spatial_weight,
            self.feature_mask,
            reconstruction_loss="full",
        )

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_masked_only_and_weighted_losses_match_hand_calculation(self):
        masked_only = mask_aware_weighted_mse(
            self.reconstruction,
            self.target,
            self.spatial_weight,
            self.feature_mask,
            reconstruction_loss="masked_only",
        )
        expected_masked_only = torch.tensor((1.0 * 1.0 + 16.0 * 4.0) / (1.0 + 4.0), device=DEVICE)
        torch.testing.assert_close(masked_only, expected_masked_only)

        weighted = mask_aware_weighted_mse(
            self.reconstruction,
            self.target,
            self.spatial_weight,
            self.feature_mask,
            reconstruction_loss="weighted",
            masked_loss_factor=3.0,
        )
        numerator = 1.0 * 1.0 * 3.0 + 4.0 * 2.0 + 9.0 * 3.0 + 16.0 * 4.0 * 3.0
        denominator = 1.0 * 3.0 + 2.0 + 3.0 + 4.0 * 3.0
        torch.testing.assert_close(weighted, torch.tensor(numerator / denominator, device=DEVICE))

    def test_token_mask_expands_across_features(self):
        token_mask = torch.tensor([[[True], [False]]], device=DEVICE)

        expanded = expand_decoder_mask(token_mask, self.target)

        expected = torch.tensor([[[True, True], [False, False]]], device=DEVICE)
        torch.testing.assert_close(expanded, expected, rtol=0, atol=0)

    def test_invalid_loss_inputs_are_rejected(self):
        no_hidden = torch.zeros_like(self.feature_mask)
        with self.assertRaisesRegex(ValueError, "no weighted hidden"):
            mask_aware_weighted_mse(
                self.reconstruction,
                self.target,
                self.spatial_weight,
                no_hidden,
                reconstruction_loss="masked_only",
            )
        with self.assertRaisesRegex(ValueError, "> 1"):
            mask_aware_weighted_mse(
                self.reconstruction,
                self.target,
                self.spatial_weight,
                self.feature_mask,
                reconstruction_loss="weighted",
                masked_loss_factor=1.0,
            )
        with self.assertRaisesRegex(ValueError, "feature dimension"):
            expand_decoder_mask(torch.zeros(1, 2, 3, device=DEVICE), self.target)

        invalid_calls = (
            ("reconstruction", lambda: mask_aware_weighted_mse(
                self.reconstruction[..., :1], self.target, self.spatial_weight,
                self.feature_mask, "full",
            )),
            ("reconstruction_loss", lambda: mask_aware_weighted_mse(
                self.reconstruction, self.target, self.spatial_weight,
                self.feature_mask, "unknown",
            )),
            ("finite", lambda: mask_aware_weighted_mse(
                self.reconstruction, self.target, self.spatial_weight,
                self.feature_mask, "full", float("nan"),
            )),
            ("must be 1", lambda: mask_aware_weighted_mse(
                self.reconstruction, self.target, self.spatial_weight,
                self.feature_mask, "masked_only", 2.0,
            )),
            ("must be 1", lambda: mask_aware_weighted_mse(
                self.reconstruction, self.target, self.spatial_weight,
                self.feature_mask, "full", 2.0,
            )),
            ("spatial_weight", lambda: mask_aware_weighted_mse(
                self.reconstruction, self.target, torch.ones(2, 1, device=DEVICE),
                self.feature_mask, "full",
            )),
            ("required", lambda: expand_decoder_mask(None, self.target)),
            ("must have shape", lambda: expand_decoder_mask(torch.zeros(2, device=DEVICE), self.target)),
            ("batch/token", lambda: expand_decoder_mask(torch.zeros(2, 2, 1, device=DEVICE), self.target)),
        )
        for message, call in invalid_calls:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    call()

    def test_reconstruction_metrics_cover_masked_visible_and_all_masked(self):
        metrics = finalize_reconstruction_metrics(
            reconstruction_metric_components(
                self.reconstruction,
                self.target,
                self.feature_mask,
            )
        )
        self.assertEqual(metrics["total_count"], 4)
        self.assertEqual(metrics["masked_count"], 2)
        self.assertEqual(metrics["visible_count"], 2)
        self.assertAlmostEqual(metrics["total_mse"], 7.5)
        self.assertAlmostEqual(metrics["masked_mse"], 8.5)
        self.assertAlmostEqual(metrics["visible_mse"], 6.5)
        self.assertAlmostEqual(metrics["mask_fraction"], 0.5)

        all_masked = finalize_reconstruction_metrics(
            reconstruction_metric_components(
                self.reconstruction,
                self.target,
                torch.ones_like(self.feature_mask),
            )
        )
        self.assertIsNone(all_masked["visible_mse"])
        self.assertEqual(all_masked["visible_count"], 0)


class TestMaskConfigurationAndScheduling(unittest.TestCase):
    def test_training_configuration_validation(self):
        unmasked = SimpleNamespace(decoder_input_mode="input", decoder_mask_prob=0.0)
        self.assertFalse(validate_masked_training_config(unmasked, "full", 1.0))
        with self.assertRaisesRegex(ValueError, "requires active"):
            validate_masked_training_config(unmasked, "masked_only", 1.0)

        masked = SimpleNamespace(decoder_input_mode="masked_input", decoder_mask_prob=0.3)
        self.assertTrue(validate_masked_training_config(masked, "weighted", 2.0))
        with self.assertRaisesRegex(ValueError, "> 1"):
            validate_masked_training_config(masked, "weighted", 1.0)

        invalid_configs = (
            (SimpleNamespace(decoder_input_mode="input", decoder_mask_prob=0.0), "unknown", 1.0, "reconstruction_loss"),
            (SimpleNamespace(decoder_input_mode="input", decoder_mask_prob=0.0), "full", float("inf"), "finite"),
            (SimpleNamespace(decoder_input_mode="input", decoder_mask_prob=0.2), "full", 1.0, "requires"),
            (SimpleNamespace(decoder_input_mode="masked_input", decoder_mask_prob=0.0), "full", 1.0, "requires"),
            (SimpleNamespace(decoder_input_mode="input", decoder_mask_prob=0.0), "weighted", 2.0, "requires active"),
            (masked, "full", 2.0, "must be 1"),
        )
        for model, loss, factor, message in invalid_configs:
            with self.subTest(loss=loss, factor=factor, message=message):
                with self.assertRaisesRegex(ValueError, message):
                    validate_masked_training_config(model, loss, factor)

    def test_diagnostic_batch_indices_span_loader(self):
        self.assertEqual(diagnostic_batch_indices(26, 4), {0, 8, 17, 25})
        self.assertEqual(diagnostic_batch_indices(3, 4), {0, 1, 2})
        self.assertEqual(diagnostic_batch_indices(0, 4), set())

    def test_diagnostic_schedule_uses_displayed_epochs_and_final_epoch(self):
        kwargs = {
            "num_epochs": 200,
            "start_epoch": 50,
            "interval": 10,
            "early_stop_counter": 0,
            "patience": 15,
        }
        self.assertFalse(should_run_mask_diagnostics(epoch_number=49, **kwargs))
        self.assertTrue(should_run_mask_diagnostics(epoch_number=50, **kwargs))
        self.assertTrue(should_run_mask_diagnostics(epoch_number=60, **kwargs))
        self.assertTrue(should_run_mask_diagnostics(epoch_number=200, **kwargs))
        self.assertFalse(should_run_mask_diagnostics(epoch_number=51, **kwargs))

        self.assertTrue(should_run_mask_diagnostics(
            epoch_number=195,
            num_epochs=195,
            start_epoch=50,
            interval=10,
        ))
        self.assertTrue(should_run_mask_diagnostics(
            epoch_number=177,
            num_epochs=200,
            start_epoch=50,
            interval=10,
            early_stop_counter=14,
            patience=15,
        ))

    def test_validation_mask_is_repeatable_and_does_not_advance_global_rngs(self):
        reference = torch.zeros(2, 5, 6)
        random.seed(73)
        np.random.seed(73)
        torch.manual_seed(73)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state().clone()

        first_generator = torch.Generator(device="cpu")
        first_generator.manual_seed(91)
        first = sample_validation_decoder_mask(
            reference,
            "feature",
            0.3,
            first_generator,
        )

        self.assertEqual(random.getstate(), python_state)
        current_numpy_state = np.random.get_state()
        self.assertEqual(current_numpy_state[0], numpy_state[0])
        np.testing.assert_array_equal(current_numpy_state[1], numpy_state[1])
        self.assertEqual(current_numpy_state[2:], numpy_state[2:])
        torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)

        repeated_generator = torch.Generator(device="cpu")
        repeated_generator.manual_seed(91)
        repeated = sample_validation_decoder_mask(
            reference,
            "feature",
            0.3,
            repeated_generator,
        )
        different_generator = torch.Generator(device="cpu")
        different_generator.manual_seed(92)
        different = sample_validation_decoder_mask(
            reference,
            "feature",
            0.3,
            different_generator,
        )

        torch.testing.assert_close(first, repeated, rtol=0, atol=0)
        self.assertFalse(torch.equal(first, different))

    def test_generated_validation_mask_hides_at_least_one_value_per_sample(self):
        reference = torch.zeros(3, 1, 1)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(101)

        mask = sample_validation_decoder_mask(
            reference,
            "feature",
            0.0,
            generator,
        )

        self.assertTrue(mask.reshape(3, -1).any(dim=1).all())

        token_mask = sample_validation_decoder_mask(
            torch.zeros(3, 2, 4),
            "token",
            0.0,
            generator,
        )
        self.assertEqual(token_mask.shape, (3, 2, 1))
        self.assertTrue(token_mask.reshape(3, -1).any(dim=1).all())

        with self.assertRaisesRegex(ValueError, "granularity"):
            sample_validation_decoder_mask(reference, "block", 0.3, generator)
        with self.assertRaisesRegex(ValueError, "probability"):
            sample_validation_decoder_mask(reference, "feature", 1.1, generator)


if __name__ == "__main__":
    unittest.main()
