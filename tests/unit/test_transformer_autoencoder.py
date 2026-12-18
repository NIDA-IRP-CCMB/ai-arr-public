import unittest
from unittest.mock import patch

import torch

from ai_arr.core.transformer_autoencoder_protein import (
    PMA,
    TransformerAutoEncoder,
    TransformerAutoEncoderOld,
    mix_slots_to_latent,
)
from tests.torch_devices import get_test_device


DEVICE = get_test_device()


class TestPMA(unittest.TestCase):
    def test_output_and_attention_shapes(self):
        torch.manual_seed(11)
        pooling = PMA(d_model=8, r=5, nhead=2).to(DEVICE).eval()
        values = torch.randn(2, 5, 8, device=DEVICE)

        output = pooling(values)

        self.assertEqual(output.shape, (2, 5, 8))
        self.assertEqual(pooling.last_attn.shape, (2, 5, 5))
        torch.testing.assert_close(
            pooling.last_attn.sum(dim=-1),
            torch.ones(2, 5, device=DEVICE),
            rtol=1e-5,
            atol=1e-6,
        )


class TestTransformerAutoEncoder(unittest.TestCase):
    @staticmethod
    def _make_model(readout="mean", use_latent_layer=True, r=5, **kwargs):
        return TransformerAutoEncoder(
            input_dim=6,
            num_tokens=5,
            d_model=8,
            nhead=2,
            num_layers=2,
            dim_feedforward=16,
            dropout=0.0,
            readout=readout,
            r=r,
            use_latent_layer=use_latent_layer,
            latent_dim=3 if use_latent_layer else None,
            **kwargs,
        ).to(DEVICE)

    def setUp(self):
        torch.manual_seed(17)
        self.inputs = torch.randn(2, 5, 6, device=DEVICE)

    @staticmethod
    def _pre_refactor_reconstruction(model, inputs):
        batch_size, num_tokens, _ = inputs.shape
        input_tokens = model.input_proj(inputs) + model.pos_embedding
        if model.readout == "cls":
            cls = model.cls_token.expand(batch_size, 1, model.d_model)
            hidden = torch.cat([cls + model.cls_pos, input_tokens], dim=1)
        else:
            hidden = input_tokens

        for layer in model.encoder_layers:
            hidden = layer(hidden)

        if model.readout == "cls":
            latent = mix_slots_to_latent(
                hidden[:, 0:1, :],
                model.win_token,
                model.slot_mha,
                model.latent_encoder if model.use_latent_layer else None,
            )
        elif model.readout == "mean":
            pooled = hidden.mean(dim=1)
            latent = model.latent_encoder(pooled) if model.use_latent_layer else pooled
        else:
            slots = model.space_readout(hidden)
            latent = mix_slots_to_latent(
                slots,
                model.win_token,
                model.slot_mha,
                model.latent_encoder if model.use_latent_layer else None,
            )

        memory = model.latent_decoder(latent) if model.use_latent_layer else latent
        memory = memory.unsqueeze(1).expand(batch_size, num_tokens, -1)
        return model.output_proj(model.decoder(input_tokens, memory))

    def test_supported_readouts_and_latent_options(self):
        for readout in ("mean", "cls", "pma"):
            for use_latent_layer in (False, True):
                with self.subTest(readout=readout, use_latent_layer=use_latent_layer):
                    model = self._make_model(readout, use_latent_layer).eval()
                    reconstruction, latent = model(self.inputs, return_latent=True)

                    self.assertEqual(reconstruction.shape, (2, 5, 6))
                    self.assertEqual(latent.shape, (2, 3 if use_latent_layer else 8))
                    self.assertTrue(torch.isfinite(reconstruction).all())
                    self.assertTrue(torch.isfinite(latent).all())

    def test_attention_return_combinations(self):
        for readout in ("mean", "cls", "pma"):
            with self.subTest(readout=readout):
                model = self._make_model(readout).eval()
                sequence_length = 6 if readout == "cls" else 5

                reconstruction, attention = model(self.inputs, return_attention=True)
                self.assertEqual(reconstruction.shape, (2, 5, 6))
                self.assertEqual(attention.shape, (2, 2, 2, sequence_length, sequence_length))

                reconstruction, latent, attention = model(
                    self.inputs,
                    return_latent=True,
                    return_attention=True,
                )
                self.assertEqual(reconstruction.shape, (2, 5, 6))
                self.assertEqual(latent.shape, (2, 3))
                self.assertEqual(attention.shape, (2, 2, 2, sequence_length, sequence_length))

    def test_pma_attention_return_combinations(self):
        model = self._make_model("pma", r=5).eval()

        reconstruction, pma_attention = model(self.inputs, return_pma_attention=True)
        self.assertEqual(reconstruction.shape, (2, 5, 6))
        self.assertEqual(pma_attention.shape, (2, 5, 5))
        self.assertEqual(model.last_slot_mixer_attn.shape, (2, 5))
        torch.testing.assert_close(
            model.last_slot_mixer_attn.sum(dim=-1),
            torch.ones(2, device=DEVICE),
            rtol=1e-5,
            atol=1e-6,
        )

        reconstruction, latent, attention, pma_attention = model(
            self.inputs,
            return_latent=True,
            return_attention=True,
            return_pma_attention=True,
        )
        self.assertEqual(reconstruction.shape, (2, 5, 6))
        self.assertEqual(latent.shape, (2, 3))
        self.assertEqual(attention.shape, (2, 2, 2, 5, 5))
        self.assertEqual(pma_attention.shape, (2, 5, 5))

    def test_encoder_only_analysis_matches_forward_without_decoding(self):
        for readout in ("mean", "cls", "pma"):
            with self.subTest(readout=readout):
                model = self._make_model(readout).eval()
                if readout == "pma":
                    _, expected_latent, expected_attention, expected_pma = model(
                        self.inputs,
                        return_latent=True,
                        return_attention=True,
                        return_pma_attention=True,
                    )
                    expected_mixer = model.last_slot_mixer_attn.clone()
                    with patch.object(
                        model.decoder,
                        "forward",
                        side_effect=AssertionError("decoder must not run"),
                    ):
                        latent, attention, pma_attention = model.encode_for_analysis(
                            self.inputs,
                            return_pma_attention=True,
                        )
                    torch.testing.assert_close(pma_attention, expected_pma)
                    torch.testing.assert_close(
                        model.last_slot_mixer_attn,
                        expected_mixer,
                    )
                else:
                    _, expected_latent, expected_attention = model(
                        self.inputs,
                        return_latent=True,
                        return_attention=True,
                    )
                    with patch.object(
                        model.decoder,
                        "forward",
                        side_effect=AssertionError("decoder must not run"),
                    ):
                        latent, attention = model.encode_for_analysis(self.inputs)

                torch.testing.assert_close(latent, expected_latent)
                torch.testing.assert_close(attention, expected_attention)

    def test_refactored_forward_matches_pre_refactor_sequence_exactly(self):
        for readout in ("mean", "cls", "pma"):
            with self.subTest(readout=readout):
                model = self._make_model(readout).eval()
                with torch.no_grad():
                    expected = self._pre_refactor_reconstruction(model, self.inputs)
                    actual = model(self.inputs)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_pma_attention_is_rejected_for_other_readouts(self):
        for readout in ("mean", "cls"):
            with self.subTest(readout=readout):
                model = self._make_model(readout).eval()
                with self.assertRaisesRegex(ValueError, "PMA attention"):
                    model(self.inputs, return_pma_attention=True)

    def test_invalid_readout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "readout"):
            self._make_model("median")

    def test_wrong_token_count_is_rejected(self):
        model = self._make_model().eval()
        with self.assertRaisesRegex(AssertionError, "Expected num_tokens=5"):
            model(torch.randn(2, 4, 6, device=DEVICE))

    def test_eval_is_repeatable(self):
        model = self._make_model("pma").eval()
        first = model(self.inputs)
        second = model(self.inputs)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_backward_produces_finite_gradients(self):
        for readout in ("mean", "cls", "pma"):
            with self.subTest(readout=readout):
                model = self._make_model(readout)
                loss = model(self.inputs).square().mean()
                loss.backward()

                gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
                self.assertTrue(gradients)
                self.assertTrue(all(gradient is not None for gradient in gradients))
                self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))

    def test_explicit_unmasked_configuration_preserves_initialization_and_rng(self):
        torch.manual_seed(101)
        default_model = self._make_model()
        default_rng_state = torch.get_rng_state().clone()

        torch.manual_seed(101)
        explicit_model = self._make_model(
            decoder_input_mode="input",
            decoder_mask_prob=0.0,
            decoder_mask_granularity="feature",
        )
        explicit_rng_state = torch.get_rng_state().clone()

        self.assertFalse(hasattr(default_model, "decoder_mask_value"))
        self.assertEqual(default_model.state_dict().keys(), explicit_model.state_dict().keys())
        for key, value in default_model.state_dict().items():
            torch.testing.assert_close(value, explicit_model.state_dict()[key], rtol=0, atol=0)
        torch.testing.assert_close(default_rng_state, explicit_rng_state, rtol=0, atol=0)
        default_model.eval()
        explicit_model.eval()
        torch.testing.assert_close(
            default_model(self.inputs),
            explicit_model(self.inputs),
            rtol=0,
            atol=0,
        )

    def test_feature_mask_changes_decoder_but_not_encoder_latent(self):
        model = self._make_model(
            decoder_input_mode="masked_input",
            decoder_mask_prob=0.3,
            decoder_mask_granularity="feature",
        ).eval()
        first_mask = torch.zeros_like(self.inputs, dtype=torch.bool)
        first_mask[:, :, 0] = True
        second_mask = torch.zeros_like(self.inputs, dtype=torch.bool)
        second_mask[:, :, 1] = True

        first_reconstruction, first_latent, returned_mask = model(
            self.inputs,
            return_latent=True,
            decoder_mask=first_mask,
            return_decoder_mask=True,
        )
        second_reconstruction, second_latent = model(
            self.inputs,
            return_latent=True,
            decoder_mask=second_mask,
        )

        torch.testing.assert_close(returned_mask, first_mask, rtol=0, atol=0)
        torch.testing.assert_close(first_latent, second_latent, rtol=0, atol=0)
        self.assertFalse(torch.equal(first_reconstruction, second_reconstruction))

    def test_token_mask_is_returned_without_feature_expansion(self):
        model = self._make_model(
            decoder_input_mode="masked_input",
            decoder_mask_prob=0.5,
            decoder_mask_granularity="token",
        ).eval()
        token_mask = torch.tensor([
            [True, False, False, True, False],
            [False, True, False, False, True],
        ], device=DEVICE)

        reconstruction, returned_mask = model(
            self.inputs,
            decoder_mask=token_mask,
            return_decoder_mask=True,
        )

        self.assertEqual(reconstruction.shape, self.inputs.shape)
        self.assertEqual(returned_mask.shape, (2, 5, 1))
        torch.testing.assert_close(returned_mask.squeeze(-1), token_mask, rtol=0, atol=0)

    def test_generated_training_mask_hides_at_least_one_value_per_sample(self):
        model = self._make_model(
            decoder_input_mode="masked_input",
            decoder_mask_prob=1e-12,
            decoder_mask_granularity="feature",
        )
        model.train()

        with patch("torch.rand_like", return_value=torch.ones_like(self.inputs)):
            _, decoder_mask = model(self.inputs, return_decoder_mask=True)

        self.assertTrue(decoder_mask.reshape(self.inputs.shape[0], -1).any(dim=1).all())

    def test_mask_value_and_model_parameters_receive_finite_gradients(self):
        model = self._make_model(
            decoder_input_mode="masked_input",
            decoder_mask_prob=0.5,
            decoder_mask_granularity="feature",
        )
        mask = torch.zeros_like(self.inputs, dtype=torch.bool)
        mask[..., ::2] = True

        reconstruction = model(self.inputs, decoder_mask=mask)
        reconstruction.square().mean().backward()

        self.assertIsNotNone(model.decoder_mask_value.grad)
        self.assertTrue(torch.isfinite(model.decoder_mask_value.grad).all())
        self.assertGreater(model.decoder_mask_value.grad.abs().sum().item(), 0.0)

    def test_latent_ablation_is_deterministic_and_validated(self):
        model = self._make_model(
            decoder_input_mode="masked_input",
            decoder_mask_prob=0.5,
        ).eval()
        mask = torch.ones_like(self.inputs, dtype=torch.bool)
        rng_state = torch.get_rng_state().clone()

        normal = model(self.inputs, decoder_mask=mask)
        zero = model(self.inputs, decoder_mask=mask, latent_ablation="zero")
        shuffled = model(self.inputs, decoder_mask=mask, latent_ablation="shuffle")

        self.assertEqual(normal.shape, zero.shape)
        self.assertEqual(normal.shape, shuffled.shape)
        self.assertFalse(torch.equal(normal, zero))
        self.assertFalse(torch.equal(normal, shuffled))
        torch.testing.assert_close(torch.get_rng_state(), rng_state, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "latent_ablation"):
            model(self.inputs, decoder_mask=mask, latent_ablation="invalid")
        with self.assertRaisesRegex(ValueError, "permutation"):
            model(
                self.inputs,
                decoder_mask=mask,
                latent_ablation="shuffle",
                latent_permutation=torch.tensor([0, 0], device=DEVICE),
            )

    def test_mask_and_ablation_configuration_errors_are_visible(self):
        with self.assertRaisesRegex(ValueError, "decoder_input_mode"):
            self._make_model(decoder_input_mode="unknown")
        with self.assertRaisesRegex(ValueError, "decoder_mask_granularity"):
            self._make_model(decoder_mask_granularity="block")
        with self.assertRaisesRegex(ValueError, "decoder_mask_prob"):
            self._make_model(decoder_mask_prob=1.1)

        unmasked = self._make_model().eval()
        with self.assertRaisesRegex(ValueError, "decoder_mask"):
            unmasked(self.inputs, decoder_mask=torch.zeros_like(self.inputs, dtype=torch.bool))

        feature_masked = self._make_model(
            decoder_input_mode="masked_input",
            decoder_mask_prob=0.5,
            decoder_mask_granularity="feature",
        ).eval()
        with self.assertRaisesRegex(ValueError, "feature decoder_mask"):
            feature_masked(self.inputs, decoder_mask=torch.zeros(2, 5, 1, dtype=torch.bool, device=DEVICE))

        token_masked = self._make_model(
            decoder_input_mode="masked_input",
            decoder_mask_prob=0.5,
            decoder_mask_granularity="token",
        ).eval()
        with self.assertRaisesRegex(ValueError, "token decoder_mask"):
            token_masked(self.inputs, decoder_mask=torch.zeros_like(self.inputs, dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, "input_dim"):
            token_masked(torch.zeros(2, 5, 7, device=DEVICE))
        with self.assertRaisesRegex(ValueError, "latent_permutation"):
            token_masked(
                self.inputs,
                decoder_mask=torch.ones(2, 5, 1, dtype=torch.bool, device=DEVICE),
                latent_permutation=torch.tensor([1, 0], device=DEVICE),
            )
        with self.assertRaisesRegex(ValueError, "one index per sample"):
            token_masked(
                self.inputs,
                decoder_mask=torch.ones(2, 5, 1, dtype=torch.bool, device=DEVICE),
                latent_ablation="shuffle",
                latent_permutation=torch.tensor([0], device=DEVICE),
            )
        with self.assertRaisesRegex(ValueError, "at least two samples"):
            token_masked(
                self.inputs[:1],
                decoder_mask=torch.ones(1, 5, 1, dtype=torch.bool, device=DEVICE),
                latent_ablation="shuffle",
            )

        without_latent = self._make_model(
            use_latent_layer=False,
            decoder_input_mode="masked_input",
            decoder_mask_prob=0.5,
        ).eval()
        with self.assertRaisesRegex(ValueError, "latent ablation"):
            without_latent(
                self.inputs,
                decoder_mask=torch.ones_like(self.inputs, dtype=torch.bool),
                latent_ablation="zero",
            )

    def test_mix_slots_with_and_without_projection(self):
        torch.manual_seed(23)
        slots = torch.randn(2, 5, 8, device=DEVICE)
        query = torch.nn.Parameter(torch.randn(1, 1, 8, device=DEVICE))
        attention = torch.nn.MultiheadAttention(8, 2, batch_first=True).to(DEVICE)

        unprojected = mix_slots_to_latent(slots, query, attention, None)
        unprojected_with_attention, slot_attention = mix_slots_to_latent(
            slots,
            query,
            attention,
            None,
            return_attention=True,
        )
        projected = mix_slots_to_latent(slots, query, attention, torch.nn.Linear(8, 3).to(DEVICE))

        self.assertEqual(unprojected.shape, (2, 8))
        self.assertEqual(projected.shape, (2, 3))
        self.assertEqual(slot_attention.shape, (2, 5))
        torch.testing.assert_close(unprojected_with_attention, unprojected)
        torch.testing.assert_close(
            slot_attention.sum(dim=-1),
            torch.ones(2, device=DEVICE),
            rtol=1e-5,
            atol=1e-6,
        )


class TestTransformerAutoEncoderOldCompatibility(unittest.TestCase):
    @staticmethod
    def _make_model(use_latent_layer):
        return TransformerAutoEncoderOld(
            input_dim=6,
            num_tokens=5,
            d_model=8,
            nhead=2,
            num_layers=2,
            dim_feedforward=16,
            dropout=0.0,
            use_latent_layer=use_latent_layer,
            latent_dim=3 if use_latent_layer else None,
        ).to(DEVICE)

    def test_return_contract_with_and_without_bottleneck(self):
        torch.manual_seed(37)
        inputs = torch.randn(2, 5, 6, device=DEVICE)
        for use_latent_layer in (False, True):
            with self.subTest(use_latent_layer=use_latent_layer):
                model = self._make_model(use_latent_layer).eval()
                reconstruction, latent, attention = model(
                    inputs,
                    return_latent=True,
                    return_attention=True,
                )

                self.assertEqual(reconstruction.shape, (2, 5, 6))
                self.assertEqual(latent.shape, (2, 3 if use_latent_layer else 8))
                self.assertEqual(attention.shape, (2, 2, 2, 5, 5))
                self.assertEqual(len(model.get_attention_maps()), 2)

    def test_individual_optional_returns_and_token_validation(self):
        model = self._make_model(use_latent_layer=False).eval()
        inputs = torch.randn(2, 5, 6, device=DEVICE)

        reconstruction, latent = model(inputs, return_latent=True)
        self.assertEqual((reconstruction.shape, latent.shape), ((2, 5, 6), (2, 8)))
        reconstruction, attention = model(inputs, return_attention=True)
        self.assertEqual((reconstruction.shape, attention.shape), ((2, 5, 6), (2, 2, 2, 5, 5)))
        self.assertEqual(model(inputs).shape, (2, 5, 6))

        with self.assertRaisesRegex(AssertionError, "Expected num_tokens=5"):
            model(torch.randn(2, 4, 6, device=DEVICE))


if __name__ == "__main__":
    unittest.main()
