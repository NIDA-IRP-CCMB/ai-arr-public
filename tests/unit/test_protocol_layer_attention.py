import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from ai_arr.residue_modules.analysis import accumulate_analysis_attention_from_dataset
from ai_arr.residue_modules.layer_variability import layer_statistics
from ai_arr.residue_modules.workflow import save_ensemble_artifact
from scripts.residue_token import compute_layer_attention
from tests.torch_devices import get_test_device


class LayerModel(nn.Module):
    num_tokens = 2
    readout = "mean"

    def __init__(self, flip):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.flip = flip

    def encode_for_analysis(self, inputs):
        return None, inputs.flip([-1]) if self.flip else inputs


class TestProtocolLayerAttention(unittest.TestCase):
    def test_command_replays_members_and_preserves_output_if_names_change(self):
        models = [LayerModel(flip).to(get_test_device()) for flip in (False, True)]
        data = torch.arange(1, 49, dtype=torch.float32).reshape(3, 2, 2, 2, 2)
        batches = data.split(2)
        pooled = [accumulate_analysis_attention_from_dataset(m, batches)[0].cpu().numpy() for m in models]
        with TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "protein_tae_20260101_000000"
            names = [prefix.name + suffix for suffix in ("_0", "_1")]
            archive = prefix.with_name(f"{prefix.name}_ensemble_mean_raw_attn_data.npz")
            save_ensemble_artifact(archive, pooled, residue_offset=357, symmetrize=False, member_names=names)
            with (
                patch.object(sys, "argv", ["compute_layer_attention.py", "--cap_attention", "1"]),
                patch.object(compute_layer_attention, "set_path", return_value=str(prefix)),
                patch.object(compute_layer_attention, "load_model_dataset", return_value=(batches, models, names, 357)),
            ):
                compute_layer_attention.main()
                output = prefix.with_name(f"{prefix.name}_ensemble_layer_attention.npz")
                with np.load(output, allow_pickle=False) as arrays:
                    self.assertEqual(arrays["layers"].tolist(), ["all", "1", "2"])
                    self.assertEqual(arrays["members"].tolist(), names)
                    self.assertEqual(arrays["residues"].tolist(), [357, 358])
                    # Independently calculate the head and frame means of each model's maps.
                    first = (data / data.sum(dim=-1, keepdim=True)).numpy().astype(np.float64).mean(axis=(0, 2))
                    maps = np.stack((first, first[..., ::-1]))
                    np.testing.assert_allclose(arrays["mean_attention"][1:], maps.mean(axis=0), atol=1e-7)
                    np.testing.assert_allclose(arrays["sd"][1:], maps.std(axis=0, ddof=1), atol=1e-7)
                    np.testing.assert_allclose(arrays["cv"][1:], maps.std(axis=0, ddof=1) / maps.mean(axis=0), atol=1e-7)
                    np.testing.assert_allclose(arrays["mean_attention"][0], np.mean(pooled, axis=0), atol=1e-7)
                previous = output.read_bytes()
                models.reverse()
                with self.assertRaisesRegex(ValueError, "pooled attention differs"):
                    compute_layer_attention.main()
                models.reverse()
                names.reverse()
                with self.assertRaisesRegex(ValueError, "does not match saved attention member"):
                    compute_layer_attention.main()
                self.assertEqual(output.read_bytes(), previous)

    def test_single_member_and_mismatched_layers(self):
        pooled = np.array([[[0.02, 0.08], [0.08, 0.02]]])
        mean, sd, cv = layer_statistics(pooled, pooled[:, None], cap=0.06)
        np.testing.assert_array_equal(mean[0], np.minimum(pooled[0], 0.06))
        self.assertTrue(np.isnan(sd).all())
        self.assertTrue(np.isnan(cv).all())
        with self.assertRaisesRegex(ValueError, "Layer maps must have shape"):
            layer_statistics(pooled, np.ones((2, 1, 2, 2)), cap=0.06)
