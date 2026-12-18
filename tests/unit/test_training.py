import re
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from ai_arr.core.transformer_autoencoder_protein import TransformerAutoEncoder
from ai_arr.utils.utils_tae import (
    get_dataloader,
    run_epoch,
    should_run_mask_diagnostics,
    train_autoencoder,
    train_autoencoder_only,
)
from tests.torch_devices import get_test_device


DEVICE = str(get_test_device())


class ScaleAutoEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.5, device=DEVICE))

    def forward(self, inputs, return_latent=False):
        reconstruction = inputs * self.scale
        if return_latent:
            latent = reconstruction.mean(dim=1)
            return reconstruction, latent
        return reconstruction


class IdentityScaler:
    @staticmethod
    def scale(loss):
        return loss

    @staticmethod
    def unscale_(optimizer):
        return None

    @staticmethod
    def step(optimizer):
        optimizer.step()

    @staticmethod
    def update():
        return None


class TestTrainingUtilities(unittest.TestCase):
    def setUp(self):
        self.samples = torch.linspace(0.1, 2.4, steps=24).reshape(6, 2, 2)

    def test_get_dataloader_honors_batching_and_drop_last(self):
        dataset = TensorDataset(self.samples, torch.arange(6))
        loader = get_dataloader(dataset, batch_size=4, shuffle=False, num_workers=0)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="'pin_memory' argument is set as true but no accelerator is found.*",
                category=UserWarning,
            )
            batches = list(loader)

        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0][0].shape, (4, 2, 2))
        torch.testing.assert_close(batches[0][0], self.samples[:4])

    def test_train_autoencoder_only_updates_parameters(self):
        model = ScaleAutoEncoder()
        loader = DataLoader(self.samples, batch_size=2, shuffle=False)
        initial_scale = model.scale.detach().clone()

        losses = train_autoencoder_only(model, loader, num_epochs=3, lr=0.05, device=DEVICE)

        self.assertEqual(len(losses), 3)
        self.assertTrue(all(torch.isfinite(torch.tensor(losses))))
        self.assertFalse(torch.equal(model.scale.detach(), initial_scale))
        self.assertLess(losses[-1], losses[0])

    def test_train_autoencoder_only_accepts_tuple_batches(self):
        model = ScaleAutoEncoder()
        loader = DataLoader(TensorDataset(self.samples, torch.arange(6)), batch_size=2)

        losses = train_autoencoder_only(model, loader, num_epochs=1, lr=0.01, device=DEVICE)

        self.assertEqual(len(losses), 1)

    def test_run_epoch_trains_and_clips_gradients(self):
        model = ScaleAutoEncoder()
        loader = DataLoader(self.samples, batch_size=2, shuffle=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        initial_scale = model.scale.detach().clone()

        with patch("torch.nn.utils.clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip:
            loss, correlation, latent_variance = run_epoch(
                loader,
                model,
                optimizer,
                IdentityScaler(),
                torch.nn.functional.mse_loss,
                grad_clip=0.1,
                device=DEVICE,
                train=True,
            )

        self.assertFalse(torch.equal(model.scale.detach(), initial_scale))
        self.assertEqual(clip.call_count, len(loader))
        self.assertTrue(torch.isfinite(torch.tensor([loss, correlation, latent_variance])).all())

    def test_run_epoch_evaluation_does_not_update_parameters(self):
        model = ScaleAutoEncoder()
        loader = DataLoader(self.samples, batch_size=2, shuffle=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        initial_scale = model.scale.detach().clone()

        metrics = run_epoch(
            loader,
            model,
            optimizer,
            IdentityScaler(),
            torch.nn.functional.mse_loss,
            grad_clip=0.1,
            device=DEVICE,
            train=False,
        )

        torch.testing.assert_close(model.scale.detach(), initial_scale)
        self.assertEqual(len(metrics), 3)
        self.assertFalse(model.training)

    def test_train_autoencoder_stops_after_patience_is_exhausted(self):
        loader = DataLoader(self.samples, batch_size=6, shuffle=False)

        def constant_loss(reconstruction, target):
            return reconstruction.sum() * 0 + 1.0

        constant_loss.get_weight = lambda: torch.ones(2, 2)

        for epoch_limit in (None, 7):
            with self.subTest(stop_after_epochs=epoch_limit), patch(
                "ai_arr.utils.utils_tae.make_rect_separation_weighted_mse",
                return_value=constant_loss,
            ):
                train_losses, validation_losses = train_autoencoder(
                    ScaleAutoEncoder(),
                    train_loader=loader,
                    val_loader=loader,
                    num_epochs=10,
                    lr=0.0,
                    patience=2,
                    device=DEVICE,
                    stop_after_epochs=epoch_limit,
                )

            self.assertEqual(train_losses, [1.0, 1.0, 1.0])
            self.assertEqual(validation_losses, [1.0, 1.0, 1.0])

    def test_train_autoencoder_saves_improving_checkpoint_after_burn_in(self):
        loader = DataLoader(self.samples, batch_size=6, shuffle=False)
        for planned_epochs, epoch_limit in ((47, None), (200, 47)):
            with self.subTest(num_epochs=planned_epochs, stop_after_epochs=epoch_limit):
                model = ScaleAutoEncoder()
                calls = {"count": 0}

                def decreasing_loss(reconstruction, target):
                    calls["count"] += 1
                    epoch = (calls["count"] - 1) // 2
                    return reconstruction.sum() * 0 + (100.0 - epoch)

                decreasing_loss.get_weight = lambda: torch.ones(2, 2)

                with tempfile.TemporaryDirectory() as tmpdir:
                    prefix = str(Path(tmpdir) / "checkpoint")
                    with patch(
                        "ai_arr.utils.utils_tae.make_rect_separation_weighted_mse",
                        return_value=decreasing_loss,
                    ), patch("ai_arr.utils.utils_tae.save_model_and_config") as save:
                        train_losses, validation_losses = train_autoencoder(
                            model,
                            train_loader=loader,
                            val_loader=loader,
                            num_epochs=planned_epochs,
                            lr=0.0,
                            patience=5,
                            model_prefix=prefix,
                            device=DEVICE,
                            stop_after_epochs=epoch_limit,
                        )

                self.assertEqual(len(train_losses), 47)
                self.assertEqual(len(validation_losses), 47)
                save.assert_called_once()
                self.assertIs(save.call_args.args[0], model)
                self.assertEqual(save.call_args.kwargs["filepath_prefix"], prefix)
                self.assertEqual(save.call_args.kwargs["training_metadata"]["reconstruction_loss"], "full")

    def test_train_autoencoder_adds_checkpoint_provenance(self):
        model = ScaleAutoEncoder()
        loader = DataLoader(self.samples, batch_size=6, shuffle=False)

        def decreasing_loss(reconstruction, target):
            decreasing_loss.calls += 1
            epoch = (decreasing_loss.calls - 1) // 2
            return reconstruction.sum() * 0 + (100.0 - epoch)

        decreasing_loss.calls = 0
        decreasing_loss.get_weight = lambda: torch.ones(2, 2)
        provenance = {
            "seed": 59,
            "model_index": 17,
            "train_replicas": [35, 36],
            "validation_replicas": [45, 46],
        }

        with patch(
            "ai_arr.utils.utils_tae.make_rect_separation_weighted_mse",
            return_value=decreasing_loss,
        ), patch("ai_arr.utils.utils_tae.save_model_and_config") as save:
            train_autoencoder(
                model,
                train_loader=loader,
                val_loader=loader,
                num_epochs=47,
                lr=0.0,
                patience=5,
                checkpoint_metadata=provenance,
                device=DEVICE,
            )

        metadata = save.call_args.kwargs["training_metadata"]
        for key, value in provenance.items():
            self.assertEqual(metadata[key], value)

    def test_train_autoencoder_rejects_reserved_checkpoint_metadata(self):
        model = ScaleAutoEncoder()
        loader = DataLoader(self.samples, batch_size=6, shuffle=False)

        with self.assertRaisesRegex(ValueError, "reconstruction_loss"):
            train_autoencoder(
                model,
                train_loader=loader,
                num_epochs=1,
                checkpoint_metadata={"reconstruction_loss": "masked_only"},
                device=DEVICE,
            )

    @staticmethod
    def _small_transformer(device=DEVICE, **kwargs):
        return TransformerAutoEncoder(
            input_dim=4,
            num_tokens=3,
            d_model=8,
            nhead=2,
            num_layers=1,
            dim_feedforward=12,
            dropout=0.1,
            readout="mean",
            use_latent_layer=True,
            latent_dim=3,
            **kwargs,
        ).to(device)

    @staticmethod
    def _simple_weighted_criterion(*_args, **_kwargs):
        weight = torch.ones(3, 4)

        def criterion(reconstruction, target):
            return torch.nn.functional.mse_loss(reconstruction, target)

        criterion.get_weight = lambda: weight
        return criterion

    def test_bounded_epoch_matches_full_run_without_changing_default(self):
        samples = torch.linspace(-1.0, 1.0, steps=48).reshape(4, 3, 4)
        outcomes = {}
        for name, stopping in (
                ("default", {}),
                ("explicit_none", {"stop_after_epochs": None}),
                ("full_budget", {"stop_after_epochs": 3}),
                ("first_epoch", {"stop_after_epochs": 1}),
        ):
            torch.manual_seed(521)
            model = self._small_transformer(device="cpu")
            train_loader = DataLoader(samples, batch_size=2, shuffle=True)
            validation_loader = DataLoader(samples, batch_size=2, shuffle=False)
            first_epoch = {}

            def capture_epoch(message, *_args, **_kwargs):
                if message.startswith("Epoch 1/"):
                    first_epoch["log"] = message
                    first_epoch["state"] = {
                        key: value.detach().clone() for key, value in model.state_dict().items()
                    }

            with patch(
                "ai_arr.utils.utils_tae.make_rect_separation_weighted_mse",
                side_effect=self._simple_weighted_criterion,
            ), patch("ai_arr.utils.utils_tae.logging.info", side_effect=capture_epoch):
                torch.manual_seed(523)
                losses = train_autoencoder(
                    model,
                    train_loader,
                    val_loader=validation_loader,
                    num_epochs=3,
                    lr=1e-3,
                    device="cpu",
                    **stopping,
                )
            state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            outcomes[name] = losses, state, first_epoch

        full_losses, full_state, full_first_epoch = outcomes["default"]
        self.assertEqual([len(values) for values in full_losses], [3, 3])
        for name in ("explicit_none", "full_budget"):
            losses, state, _ = outcomes[name]
            self.assertEqual(losses, full_losses)
            for key in full_state:
                torch.testing.assert_close(state[key], full_state[key], rtol=0, atol=0)

        bounded_losses, bounded_state, bounded_first_epoch = outcomes["first_epoch"]
        self.assertEqual(bounded_losses, tuple(values[:1] for values in full_losses))
        self.assertEqual(bounded_first_epoch["log"], full_first_epoch["log"])
        self.assertIn("Epoch 1/3", bounded_first_epoch["log"])
        for key in bounded_state:
            torch.testing.assert_close(
                bounded_state[key], full_first_epoch["state"][key], rtol=0, atol=0,
            )

    def test_bounded_training_preserves_scheduler_and_diagnostic_budget(self):
        samples = torch.linspace(-1.0, 1.0, steps=48).reshape(4, 3, 4)
        loader = DataLoader(samples, batch_size=2, shuffle=False)
        model = self._small_transformer(
            device="cpu", decoder_input_mode="masked_input", decoder_mask_prob=0.5,
        )
        real_cosine = torch.optim.lr_scheduler.CosineAnnealingLR
        real_sequential = torch.optim.lr_scheduler.SequentialLR
        schedulers = []

        def record_scheduler(*args, **kwargs):
            scheduler = real_sequential(*args, **kwargs)
            schedulers.append(scheduler)
            return scheduler

        with patch(
            "ai_arr.utils.utils_tae.make_rect_separation_weighted_mse",
            side_effect=self._simple_weighted_criterion,
        ), patch(
            "ai_arr.utils.utils_tae._build_rect_separation_weight",
            return_value=torch.ones(3, 4),
        ), patch(
            "torch.optim.lr_scheduler.CosineAnnealingLR", wraps=real_cosine,
        ) as cosine, patch(
            "torch.optim.lr_scheduler.SequentialLR", side_effect=record_scheduler,
        ), patch(
            "ai_arr.utils.utils_tae.should_run_mask_diagnostics", wraps=should_run_mask_diagnostics,
        ) as diagnostics, self.assertLogs(level="INFO") as messages:
            losses = train_autoencoder(
                model,
                loader,
                val_loader=loader,
                num_epochs=200,
                lr=1e-3,
                diagnostic_start_epoch=1,
                diagnostic_interval=10,
                device="cpu",
                stop_after_epochs=1,
            )

        self.assertEqual([len(values) for values in losses], [1, 1])
        self.assertEqual([call.kwargs["T_max"] for call in cosine.call_args_list], [150, 30, 20])
        self.assertEqual(schedulers[0].last_epoch, 1)
        diagnostics.assert_called_once()
        self.assertEqual(diagnostics.call_args.kwargs["num_epochs"], 200)
        self.assertNotIn("Latent ablation", "\n".join(messages.output))

    def test_invalid_epoch_limit_fails_before_training(self):
        loader = DataLoader(self.samples, batch_size=2, shuffle=False)
        for epoch_limit in (0, -1, 4, 1.0, "1", True, False):
            with self.subTest(stop_after_epochs=epoch_limit), patch(
                "ai_arr.utils.utils_tae.optim.Adam",
            ) as optimizer, self.assertRaisesRegex(ValueError, "stop_after_epochs"):
                train_autoencoder(
                    ScaleAutoEncoder(), loader, num_epochs=3,
                    device=DEVICE, stop_after_epochs=epoch_limit,
                )
            optimizer.assert_not_called()

    def test_explicitly_disabled_masking_reproduces_default_training(self):
        # Preserve the exact CPU initialization/dropout RNG regression.
        samples = torch.linspace(-1.0, 1.0, steps=48).reshape(4, 3, 4)
        default_loader = DataLoader(samples, batch_size=2, shuffle=False)
        explicit_loader = DataLoader(samples, batch_size=2, shuffle=False)
        torch.manual_seed(211)
        default_model = self._small_transformer(device="cpu")
        torch.manual_seed(211)
        explicit_model = self._small_transformer(
            device="cpu",
            decoder_input_mode="input",
            decoder_mask_prob=0.0,
            decoder_mask_granularity="feature",
        )

        with patch(
            "ai_arr.utils.utils_tae.make_rect_separation_weighted_mse",
            side_effect=self._simple_weighted_criterion,
        ), patch("ai_arr.utils.utils_tae.should_run_mask_diagnostics") as diagnostics:
            torch.manual_seed(307)
            default_losses = train_autoencoder(
                default_model,
                default_loader,
                val_loader=default_loader,
                num_epochs=3,
                lr=1e-3,
                device="cpu",
            )
            torch.manual_seed(307)
            explicit_losses = train_autoencoder(
                explicit_model,
                explicit_loader,
                val_loader=explicit_loader,
                num_epochs=3,
                lr=1e-3,
                device="cpu",
            )

        self.assertEqual(default_losses, explicit_losses)
        diagnostics.assert_not_called()
        for key, value in default_model.state_dict().items():
            torch.testing.assert_close(value, explicit_model.state_dict()[key], rtol=0, atol=0)

    def test_masked_only_training_and_validation_run_on_synthetic_data(self):
        samples = torch.linspace(-1.0, 1.0, steps=48).reshape(4, 3, 4)
        loader = DataLoader(samples, batch_size=2, shuffle=False)
        torch.manual_seed(401)
        model = self._small_transformer(
            decoder_input_mode="masked_input",
            decoder_mask_prob=0.5,
            decoder_mask_granularity="feature",
        )
        initial_mask_value = model.decoder_mask_value.detach().clone()

        with patch(
            "ai_arr.utils.utils_tae.make_rect_separation_weighted_mse",
            side_effect=self._simple_weighted_criterion,
        ), patch(
            "ai_arr.utils.utils_tae._build_rect_separation_weight",
            return_value=torch.ones(3, 4),
        ), self.assertLogs(level="INFO") as messages:
            train_losses, validation_losses = train_autoencoder(
                model,
                loader,
                val_loader=loader,
                num_epochs=2,
                lr=1e-3,
                reconstruction_loss="masked_only",
                diagnostic_start_epoch=1,
                diagnostic_interval=1,
                device=DEVICE,
            )

        self.assertEqual(len(train_losses), 2)
        self.assertEqual(len(validation_losses), 2)
        self.assertTrue(torch.isfinite(torch.tensor(train_losses + validation_losses)).all())
        self.assertFalse(torch.equal(initial_mask_value, model.decoder_mask_value.detach()))
        combined_log = "\n".join(messages.output)
        self.assertIn("Masked validation epoch 2/2", combined_log)
        self.assertIn("Latent ablation epoch 2/2", combined_log)
        self.assertIn("Epoch timing 2/2", combined_log)

        validation_match = re.search(
            r"Masked validation epoch 2/2: total_mse=([0-9.]+)",
            combined_log,
        )
        ablation_match = re.search(
            r"Latent ablation epoch 2/2: .*normal_full_mse=([0-9.]+), "
            r"zero_latent_full_mse=([0-9.]+), "
            r"shuffled_latent_full_mse=([0-9.]+), zero_full/normal_full=([0-9.]+), "
            r"shuffle_full/normal_full=([0-9.]+)",
            combined_log,
        )
        self.assertIsNotNone(validation_match)
        self.assertIsNotNone(ablation_match)
        normal_full, zero_full, shuffle_full, zero_ratio, shuffle_ratio = map(
            float,
            ablation_match.groups(),
        )
        self.assertAlmostEqual(normal_full, float(validation_match.group(1)), places=6)
        self.assertAlmostEqual(zero_ratio, zero_full / normal_full, places=3)
        self.assertAlmostEqual(shuffle_ratio, shuffle_full / normal_full, places=3)

    def test_token_masking_trains_and_validates(self):
        samples = torch.linspace(-1.0, 1.0, steps=48).reshape(4, 3, 4)
        loader = DataLoader(samples, batch_size=2, shuffle=False)
        torch.manual_seed(409)
        model = self._small_transformer(
            decoder_input_mode="masked_input",
            decoder_mask_prob=1.0,
            decoder_mask_granularity="token",
        )

        with patch(
            "ai_arr.utils.utils_tae.make_rect_separation_weighted_mse",
            side_effect=self._simple_weighted_criterion,
        ), patch(
            "ai_arr.utils.utils_tae._build_rect_separation_weight",
            return_value=torch.ones(3, 4),
        ):
            train_losses, validation_losses = train_autoencoder(
                model,
                loader,
                val_loader=loader,
                num_epochs=1,
                lr=1e-3,
                reconstruction_loss="weighted",
                masked_loss_factor=2.0,
                device=DEVICE,
            )

        self.assertEqual(len(train_losses), 1)
        self.assertEqual(len(validation_losses), 1)
        self.assertTrue(torch.isfinite(torch.tensor(train_losses + validation_losses)).all())

    def test_full_objective_with_masked_decoder_trains(self):
        samples = torch.linspace(-1.0, 1.0, steps=48).reshape(4, 3, 4)
        loader = DataLoader(samples, batch_size=2, shuffle=False)
        model = self._small_transformer(
            decoder_input_mode="masked_input",
            decoder_mask_prob=0.5,
            decoder_mask_granularity="feature",
        )

        with patch(
            "ai_arr.utils.utils_tae.make_rect_separation_weighted_mse",
            side_effect=self._simple_weighted_criterion,
        ):
            train_losses, validation_losses = train_autoencoder(
                model,
                loader,
                num_epochs=1,
                lr=1e-3,
                reconstruction_loss="full",
                device=DEVICE,
            )

        self.assertEqual(len(train_losses), 1)
        self.assertEqual(validation_losses, [])
        self.assertTrue(torch.isfinite(torch.tensor(train_losses)).all())

    def test_singleton_validation_batch_runs_without_shuffle_diagnostic(self):
        samples = torch.linspace(-1.0, 1.0, steps=12).reshape(1, 3, 4)
        loader = DataLoader(samples, batch_size=1, shuffle=False)
        model = self._small_transformer(
            decoder_input_mode="masked_input",
            decoder_mask_prob=1.0,
            decoder_mask_granularity="feature",
        )

        with patch(
            "ai_arr.utils.utils_tae.make_rect_separation_weighted_mse",
            side_effect=self._simple_weighted_criterion,
        ), patch(
            "ai_arr.utils.utils_tae._build_rect_separation_weight",
            return_value=torch.ones(3, 4),
        ), self.assertLogs(level="INFO") as messages:
            train_losses, validation_losses = train_autoencoder(
                model,
                loader,
                val_loader=loader,
                num_epochs=1,
                lr=1e-3,
                reconstruction_loss="masked_only",
                diagnostic_start_epoch=1,
                diagnostic_interval=1,
                device=DEVICE,
            )

        self.assertEqual(len(train_losses), 1)
        self.assertEqual(len(validation_losses), 1)
        self.assertNotIn("Latent ablation", "\n".join(messages.output))

    def test_train_autoencoder_scheduler_transitions(self):
        model = ScaleAutoEncoder()
        loader = DataLoader(self.samples, batch_size=6, shuffle=False)
        learning_rates = []
        real_adam = torch.optim.Adam

        class RecordingAdam(real_adam):
            def step(self, closure=None):
                learning_rates.append(self.param_groups[0]["lr"])
                return super().step(closure)

        def constant_loss(reconstruction, target):
            return reconstruction.sum() * 0 + 1.0

        constant_loss.get_weight = lambda: torch.ones(2, 2)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"The epoch parameter in `scheduler.step\(\)` was not necessary.*",
                category=UserWarning,
            )
            with patch("ai_arr.utils.utils_tae.optim.Adam", RecordingAdam), patch(
                "ai_arr.utils.utils_tae.make_rect_separation_weighted_mse",
                return_value=constant_loss,
            ):
                train_losses, validation_losses = train_autoencoder(
                    model,
                    train_loader=loader,
                    num_epochs=200,
                    lr=1e-3,
                    device=DEVICE,
                )

        self.assertEqual(len(train_losses), 200)
        self.assertEqual(validation_losses, [])
        self.assertEqual(len(learning_rates), 200)
        self.assertAlmostEqual(learning_rates[0], 1e-3)
        self.assertAlmostEqual(learning_rates[150], 6e-4)
        self.assertAlmostEqual(learning_rates[180], 5e-4)
        self.assertLess(learning_rates[-1], 4.01e-4)
        self.assertTrue(all(a >= b for a, b in zip(learning_rates, learning_rates[1:])))


if __name__ == "__main__":
    unittest.main()
