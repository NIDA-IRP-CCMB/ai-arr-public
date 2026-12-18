import argparse
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ai_arr import config
from scripts.residue_token import generate_frame_embedding


class TestGenerateFrameEmbedding(unittest.TestCase):
    def test_overwrite_argument_defaults_false_and_can_be_enabled(self):
        parser = argparse.ArgumentParser()
        generate_frame_embedding.add_frame_embedding_arguments(parser)

        defaults = parser.parse_args([])
        self.assertFalse(defaults.overwrite_frame_embeddings)
        self.assertIsNone(defaults.embedding_model_index)
        self.assertFalse(defaults.select_embedding_model_by_reconstruction)
        self.assertEqual(defaults.residue_cache_dir, config.residue_cache_dir)
        self.assertFalse(defaults.no_residue_cache)
        self.assertFalse(defaults.rebuild_residue_cache)
        self.assertTrue(
            parser.parse_args(["--overwrite_frame_embeddings"]).overwrite_frame_embeddings
        )

    def test_existing_embedding_is_skipped_by_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_prefix = str(Path(tmpdir) / "model")
            Path(f"{model_prefix}_frame_embeddings.csv.gz").write_bytes(b"existing")
            args = types.SimpleNamespace(overwrite_frame_embeddings=False)
            move_mock = MagicMock()
            load_mock = MagicMock()
            save_mock = MagicMock()
            setup_logging_mock = MagicMock()
            original_log = Path(tmpdir) / "model_generate_frame_embedding.log"
            original_log.write_text("original generation log")

            with (
                patch.dict(
                    generate_frame_embedding.__dict__,
                    {
                        "parse_common_args": MagicMock(return_value=args),
                        "set_path": MagicMock(return_value=model_prefix),
                        "setup_logging": setup_logging_mock,
                        "check_move_files": move_mock,
                        "discover_model_prefixes": MagicMock(return_value=["model_0"]),
                        "load_model_dataset": load_mock,
                        "extract_and_save_frame_embeddings": save_mock,
                    },
                ),
                patch.object(generate_frame_embedding.config, "plot_dir", tmpdir),
                patch.object(generate_frame_embedding.config, "model_prefix", "model"),
            ):
                generate_frame_embedding.main()

            move_mock.assert_not_called()
            load_mock.assert_not_called()
            save_mock.assert_not_called()
            setup_logging_mock.assert_called_once_with(
                str(Path(tmpdir) / "model_generate_frame_embedding_skipped.log")
            )
            self.assertEqual(original_log.read_text(), "original generation log")

    def test_overwrite_regenerates_existing_embedding(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_prefix = str(Path(tmpdir) / "model")
            Path(f"{model_prefix}_frame_embeddings.csv.gz").write_bytes(b"existing")
            args = types.SimpleNamespace(
                overwrite_frame_embeddings=True,
                embedding_model_index=0,
                select_embedding_model_by_reconstruction=False,
            )
            model = MagicMock()
            model.parameters.return_value = iter([
                types.SimpleNamespace(device="cpu")
            ])
            dataloader = MagicMock()
            move_mock = MagicMock()
            load_mock = MagicMock(
                return_value=(dataloader, [model], ["model_0"], 0)
            )
            save_mock = MagicMock()
            evaluate_mock = MagicMock()

            with (
                patch.dict(
                    generate_frame_embedding.__dict__,
                    {
                        "parse_common_args": MagicMock(return_value=args),
                        "set_path": MagicMock(return_value=model_prefix),
                        "setup_logging": MagicMock(),
                        "check_move_files": move_mock,
                        "discover_model_prefixes": MagicMock(return_value=["model_0"]),
                        "load_model_dataset": load_mock,
                        "evaluate_reconstruction_balance": evaluate_mock,
                        "extract_and_save_frame_embeddings": save_mock,
                    },
                ),
                patch.object(generate_frame_embedding.config, "plot_dir", tmpdir),
                patch.object(generate_frame_embedding.config, "model_prefix", "model"),
            ):
                generate_frame_embedding.main()

            move_mock.assert_called_once_with(model_prefix)
            load_mock.assert_called_once_with(args, model_prefix, model_index=0)
            save_mock.assert_called_once_with(model, dataloader, model_prefix)
            evaluate_mock.assert_not_called()

    def test_multiple_models_require_an_explicit_selection(self):
        args = types.SimpleNamespace(
            embedding_model_index=None,
            select_embedding_model_by_reconstruction=False,
        )
        with self.assertRaisesRegex(ValueError, "Discovered 2 checkpoints"):
            generate_frame_embedding.resolve_embedding_model_index(
                args, ["model_0", "model_1"]
            )

    def test_explicit_selection_resolves_member_index(self):
        args = types.SimpleNamespace(
            embedding_model_index=1,
            select_embedding_model_by_reconstruction=False,
        )
        self.assertEqual(
            generate_frame_embedding.resolve_embedding_model_index(
                args, ["model_0", "model_1"]
            ),
            1,
        )

    def test_historical_reconstruction_selection_is_opt_in(self):
        models = [MagicMock(), MagicMock()]
        metrics = [
            {"L_tail": 0.4, "tail_over_body_ratio": 0.7, "row_loss": [], "col_loss": []},
            {"L_tail": 0.2, "tail_over_body_ratio": 0.8, "row_loss": [], "col_loss": []},
        ]
        with patch.object(
            generate_frame_embedding,
            "evaluate_reconstruction_balance",
            side_effect=metrics,
        ), patch.object(generate_frame_embedding, "print_recon_summary"):
            selected, index = generate_frame_embedding.select_embedding_model_by_reconstruction(
                MagicMock(), models, ["model_0", "model_1"]
            )
        self.assertIs(selected, models[1])
        self.assertEqual(index, 1)


if __name__ == "__main__":
    unittest.main()
