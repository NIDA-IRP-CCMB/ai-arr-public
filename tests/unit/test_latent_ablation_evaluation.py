import tempfile
import unittest

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from tests.torch_devices import get_test_device

from scripts.residue_token.evaluate_latent_ablation import (
    discover_checkpoint_prefixes,
    evaluate_loader,
    input_layout,
    token_count,
    validate_checkpoint_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _AblationModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.received_devices = []

    def forward(self, x, *, decoder_mask, latent_ablation):
        del decoder_mask
        self.received_devices.append(x.device.type)
        if latent_ablation == "normal":
            return x
        if latent_ablation == "zero":
            return torch.zeros_like(x)
        return x.roll(shifts=1, dims=0)


class TestLatentAblationEvaluation(unittest.TestCase):
    def test_evaluate_loader_uses_all_elements_for_full_mse(self):
        values = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3) / 10
        device = get_test_device()
        model = _AblationModel()
        metrics = evaluate_loader(
            model,
            DataLoader(TensorDataset(values), batch_size=4, shuffle=False),
            device=str(device),
        )

        self.assertEqual(model.received_devices, [device.type] * 3)
        self.assertEqual(metrics.sample_count, 4)
        self.assertEqual(metrics.element_count, 24)
        self.assertEqual(metrics.normal_full_mse, 0.0)
        # CPU and accelerator float32 sums may differ by a rounding step.
        torch.testing.assert_close(
            metrics.zero_latent_full_mse,
            values.square().mean().item(),
            rtol=1e-6,
            atol=1e-7,
        )
        torch.testing.assert_close(
            metrics.shuffled_latent_full_mse,
            (values.roll(shifts=1, dims=0) - values).square().mean().item(),
            rtol=1e-6,
            atol=1e-7,
        )

    def test_checkpoint_discovery_requires_matching_weights(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "run" / "checkpoints"
            checkpoint_dir.mkdir(parents=True)
            config = checkpoint_dir / "protein_tae_35.json"
            config.write_text("{}")
            with self.assertRaisesRegex(FileNotFoundError, "Missing checkpoint weights"):
                discover_checkpoint_prefixes(Path(tmpdir), 35)
            config.with_suffix(".pth").write_bytes(b"weights")
            self.assertEqual(
                discover_checkpoint_prefixes(Path(tmpdir), 35),
                [config.with_suffix("")],
            )

    def test_checkpoint_split_metadata_must_match_requested_split(self):
        config = {
            "model_index": 35,
            "train_replicas": [37, 38],
            "validation_replicas": [35, 36],
            "decoder_input_mode": "masked_input",
            "use_latent_layer": True,
        }
        validate_checkpoint_config(
            config,
            model_index=35,
            train_replicas=[37, 38],
            validation_replicas=[35, 36],
        )
        with self.assertRaisesRegex(ValueError, "train_replicas"):
            validate_checkpoint_config(
                config,
                model_index=35,
                train_replicas=[39],
                validation_replicas=[35, 36],
            )

    def test_legacy_unmasked_checkpoint_is_supported(self):
        validate_checkpoint_config(
            {
                "use_latent_layer": True,
            },
            model_index=None,
            train_replicas=[37, 38],
            validation_replicas=[35, 36],
        )

    def test_input_layout_follows_checkpoint_width(self):
        data = PROJECT_ROOT / "data"
        active = data / "v2rpp_arr2dp_proteinonly.pdb"
        basal = data / "basal_arr2_proteinonly.pdb"
        self.assertEqual(input_layout([{"input_dim": 447}, {"input_dim": 447}], active), (447, True))
        self.assertEqual(input_layout([{"input_dim": 418}], active), (418, False))
        self.assertEqual(input_layout([{"input_dim": 418}], basal), (418, False))

    def test_input_layout_rejects_mixed_or_unknown_widths(self):
        basal = PROJECT_ROOT / "data" / "basal_arr2_proteinonly.pdb"
        with self.assertRaisesRegex(ValueError, "mix input widths"):
            input_layout([{"input_dim": 447}, {"input_dim": 418}], basal)
        with self.assertRaisesRegex(ValueError, "Unsupported input width"):
            input_layout([{"input_dim": 400}], basal)
        with self.assertRaisesRegex(ValueError, "Unsupported input width"):
            input_layout([{"input_dim": 447}], basal)

    def test_token_count_is_shared_by_the_checkpoints(self):
        self.assertEqual(token_count([{"num_tokens": 60}, {"num_tokens": 60}]), 60)
        self.assertEqual(token_count([{"num_tokens": 62}]), 62)
        with self.assertRaisesRegex(ValueError, "mix token counts"):
            token_count([{"num_tokens": 62}, {"num_tokens": 60}])
        with self.assertRaises(KeyError):
            token_count([{}])


if __name__ == "__main__":
    unittest.main()
