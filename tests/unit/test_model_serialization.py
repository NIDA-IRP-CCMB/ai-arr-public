import json
import tempfile
import unittest
from pathlib import Path

import torch

from ai_arr.core.transformer_autoencoder_protein import TransformerAutoEncoder
from ai_arr.utils.utils_tae import load_model_and_config, save_model_and_config
from tests.torch_devices import get_test_device


DEVICE = get_test_device()


class TestModelSerialization(unittest.TestCase):
    @staticmethod
    def _make_model():
        return TransformerAutoEncoder(
            input_dim=6,
            num_tokens=5,
            d_model=8,
            nhead=2,
            num_layers=2,
            dim_feedforward=16,
            dropout=0.0,
            readout="pma",
            r=5,
            use_latent_layer=True,
            latent_dim=3,
        ).eval()

    def test_save_load_round_trip_preserves_config_state_and_output(self):
        torch.manual_seed(31)
        model = self._make_model().to(DEVICE)
        inputs = torch.randn(2, 5, 6, device=DEVICE)
        expected = model(inputs)

        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = str(Path(tmpdir) / "model")
            save_model_and_config(model, prefix)

            with open(f"{prefix}.json") as handle:
                saved_config = json.load(handle)
            loaded = load_model_and_config(prefix, device=DEVICE)
            portable = load_model_and_config(prefix, device="cpu")

        expected_config = {
            "input_dim": 6,
            "num_tokens": 5,
            "d_model": 8,
            "use_latent_layer": True,
            "latent_dim": 3,
            "nhead": 2,
            "num_layers": 2,
            "dim_feedforward": 16,
            "dropout": 0.0,
            "readout": "pma",
            "r": 5,
            "decoder_input_mode": "input",
            "decoder_mask_prob": 0.0,
            "decoder_mask_granularity": "feature",
        }
        for key, value in expected_config.items():
            self.assertEqual(saved_config[key], value)

        for key, value in model.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0, atol=0)
            torch.testing.assert_close(portable.state_dict()[key], value.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(loaded(inputs), expected, rtol=0, atol=0)
        self.assertEqual(loaded.input_proj.weight.device.type, DEVICE.type)
        self.assertEqual(portable.input_proj.weight.device.type, "cpu")
        self.assertFalse(loaded.training)

    def test_masked_model_round_trip_preserves_mask_configuration_and_output(self):
        torch.manual_seed(43)
        model = TransformerAutoEncoder(
            input_dim=6,
            num_tokens=5,
            d_model=8,
            nhead=2,
            num_layers=1,
            dim_feedforward=16,
            dropout=0.0,
            readout="mean",
            use_latent_layer=True,
            latent_dim=3,
            decoder_input_mode="masked_input",
            decoder_mask_prob=0.3,
            decoder_mask_granularity="feature",
        ).to(DEVICE).eval()
        inputs = torch.randn(2, 5, 6, device=DEVICE)
        mask = torch.zeros_like(inputs, dtype=torch.bool)
        mask[..., ::2] = True
        expected = model(inputs, decoder_mask=mask)

        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = str(Path(tmpdir) / "model")
            save_model_and_config(
                model,
                prefix,
                training_metadata={
                    "reconstruction_loss": "masked_only",
                    "masked_loss_factor": 1.0,
                    "diagnostic_start_epoch": 50,
                    "diagnostic_interval": 10,
                    "diagnostic_batches": 4,
                    "diagnostic_mask_seed": 42,
                },
            )
            saved_config = json.loads(Path(f"{prefix}.json").read_text())
            loaded = load_model_and_config(prefix, device=DEVICE)

        self.assertEqual(loaded.decoder_input_mode, "masked_input")
        self.assertEqual(loaded.decoder_mask_prob, 0.3)
        self.assertEqual(loaded.decoder_mask_granularity, "feature")
        self.assertEqual(saved_config["reconstruction_loss"], "masked_only")
        self.assertEqual(saved_config["diagnostic_interval"], 10)
        torch.testing.assert_close(loaded(inputs, decoder_mask=mask), expected, rtol=0, atol=0)

    def test_historical_json_without_mask_fields_loads_strictly(self):
        torch.manual_seed(47)
        model = self._make_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = str(Path(tmpdir) / "model")
            save_model_and_config(model, prefix)
            config_path = Path(f"{prefix}.json")
            saved_config = json.loads(config_path.read_text())
            for key in (
                    "decoder_input_mode",
                    "decoder_mask_prob",
                    "decoder_mask_granularity",
            ):
                del saved_config[key]
            config_path.write_text(json.dumps(saved_config))

            loaded = load_model_and_config(prefix, device="cpu", strict=True)

        self.assertEqual(loaded.decoder_input_mode, "input")
        self.assertFalse(hasattr(loaded, "decoder_mask_value"))
        self.assertEqual(model.state_dict().keys(), loaded.state_dict().keys())

    def test_missing_files_are_reported(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = str(Path(tmpdir) / "missing")
            with self.assertRaises(FileNotFoundError):
                load_model_and_config(prefix, device="cpu")

    def test_missing_config_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = str(Path(tmpdir) / "model")
            model = self._make_model()
            save_model_and_config(model, prefix)
            config_path = Path(f"{prefix}.json")
            saved_config = json.loads(config_path.read_text())
            del saved_config["readout"]
            config_path.write_text(json.dumps(saved_config))

            with self.assertRaises(KeyError):
                load_model_and_config(prefix, device="cpu")

    def test_missing_state_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = str(Path(tmpdir) / "model")
            model = self._make_model()
            save_model_and_config(model, prefix)
            state = torch.load(f"{prefix}.pth", map_location="cpu")
            del state["input_proj.weight"]
            torch.save(state, f"{prefix}.pth")

            with self.assertRaises(RuntimeError):
                load_model_and_config(prefix, device="cpu")

    def test_unexpected_state_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = str(Path(tmpdir) / "model")
            model = self._make_model()
            save_model_and_config(model, prefix)
            state = torch.load(f"{prefix}.pth", map_location="cpu")
            state["obsolete.weight"] = torch.ones(1)
            torch.save(state, f"{prefix}.pth")

            with self.assertRaises(RuntimeError):
                load_model_and_config(prefix, device="cpu")

    def test_legacy_loading_requires_explicit_non_strict_mode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = str(Path(tmpdir) / "model")
            model = self._make_model()
            save_model_and_config(model, prefix)
            state = torch.load(f"{prefix}.pth", map_location="cpu")
            del state["input_proj.weight"]
            state["obsolete.weight"] = torch.ones(1)
            torch.save(state, f"{prefix}.pth")

            with self.assertLogs(level="WARNING") as messages:
                loaded = load_model_and_config(prefix, device="cpu", strict=False)

        self.assertIsInstance(loaded, TransformerAutoEncoder)
        self.assertIn("input_proj.weight", "\n".join(messages.output))
        self.assertIn("obsolete.weight", "\n".join(messages.output))


if __name__ == "__main__":
    unittest.main()
