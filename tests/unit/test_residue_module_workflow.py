import json
import os
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ai_arr.core.transformer_autoencoder_protein import TransformerAutoEncoder
from ai_arr.residue_modules.analysis import (
    BootstrapModuleCandidate,
    BootstrapModuleResult,
)
import ai_arr.residue_modules.workflow as workflow
from tests.torch_devices import get_test_device


DEVICE = get_test_device()


class TestEnsembleArtifacts(unittest.TestCase):
    def test_save_and_load_preserves_schema_and_values(self):
        matrices = np.stack([np.eye(3), np.full((3, 3), 0.25)])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "attention.npz")
            saved_stack, saved_mean = workflow.save_ensemble_artifact(
                path,
                matrices,
                residue_offset=357,
                symmetrize=True,
                member_names=["model_0", "model_1"],
            )
            artifact = workflow.load_ensemble_artifact(path)
            with np.load(path) as raw:
                self.assertEqual(
                    set(raw.files),
                    {
                        "attn_stack",
                        "avg_attn",
                        "residue_offset",
                        "symmetrize",
                        "num_tokens",
                        "source",
                        "members",
                    },
                )

        np.testing.assert_array_equal(artifact.attention_stack, saved_stack)
        np.testing.assert_array_equal(artifact.average_attention, saved_mean)
        self.assertEqual(artifact.residue_offset, 357)
        self.assertEqual(artifact.member_names, ("model_0", "model_1"))

    def test_legacy_average_only_artifact_remains_supported(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "legacy.npz")
            np.savez_compressed(path, avg_attn=np.eye(3), residue_offset=12)
            artifact = workflow.load_ensemble_artifact(path)
        self.assertIsNone(artifact.attention_stack)
        np.testing.assert_array_equal(artifact.average_attention, np.eye(3))
        self.assertEqual(artifact.residue_offset, 12)
        self.assertEqual(artifact.member_names, ())

    def test_legacy_stack_without_members_gets_stable_fallback_names(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "legacy-stack.npz")
            np.savez_compressed(path, attn_stack=np.stack([np.eye(2), np.eye(2)]))
            artifact = workflow.load_ensemble_artifact(path)
        self.assertEqual(artifact.member_names, ("member[0]", "member[1]"))

    def test_malformed_artifact_fails_at_load_boundary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = os.path.join(tmpdir, "missing.npz")
            np.savez_compressed(missing_path, residue_offset=1)
            with self.assertRaisesRegex(ValueError, "neither attn_stack nor avg_attn"):
                workflow.load_ensemble_artifact(missing_path)

            names_path = os.path.join(tmpdir, "names.npz")
            np.savez_compressed(
                names_path,
                attn_stack=np.stack([np.eye(2), np.eye(2)]),
                members=np.array(["only_one"]),
            )
            with self.assertRaisesRegex(ValueError, "member names"):
                workflow.load_ensemble_artifact(names_path)

            tokens_path = os.path.join(tmpdir, "tokens.npz")
            np.savez_compressed(
                tokens_path,
                avg_attn=np.eye(2),
                num_tokens=3,
            )
            with self.assertRaisesRegex(ValueError, "num_tokens"):
                workflow.load_ensemble_artifact(tokens_path)


class TestWorkflowUtilities(unittest.TestCase):
    def test_override_model_prefix_restores_value_after_failure(self):
        old_prefix = workflow.config.model_prefix
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with workflow.override_model_prefix("temporary"):
                self.assertEqual(workflow.config.model_prefix, "temporary")
                raise RuntimeError("failed")
        self.assertEqual(workflow.config.model_prefix, old_prefix)

    def test_pymol_selections_compress_ranges_and_split_chains(self):
        commands = workflow.pymol_residue_selections(
            np.array([0, 0, 1, 1]),
            num_residues=4,
            residue_offset=417,
        )
        self.assertEqual(
            commands,
            [
                "color red, c. B & i. 417:418 & n. CA",
                "color green, c. V & i. 343:344 & n. CA",
            ],
        )

    def test_pymol_selections_reject_noncontiguous_labels(self):
        with self.assertRaisesRegex(ValueError, "contiguous"):
            workflow.pymol_residue_selections(
                np.array([0, 2]),
                num_residues=2,
                residue_offset=1,
            )

    def test_archive_initial_member_plots_validates_then_removes_loose_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            member_names = ("model_0", "model_1")
            for index, name in enumerate(member_names):
                (directory / f"{name}_ctail_attention.png").write_bytes(
                    f"png-{index}".encode()
                )
            ensemble_plot = directory / "model_ensemble_ctail_attention.png"
            ensemble_plot.write_bytes(b"ensemble")

            with patch.object(workflow.config, "plot_dir", tmpdir):
                archive_path = workflow.archive_initial_member_plots(member_names)

            self.assertEqual(
                archive_path,
                directory / workflow.INITIAL_MEMBER_PLOTS_ARCHIVE,
            )
            self.assertTrue(ensemble_plot.is_file())
            for name in member_names:
                self.assertFalse(
                    (directory / f"{name}_ctail_attention.png").exists()
                )
            with zipfile.ZipFile(archive_path) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(
                    archive.namelist(),
                    [f"{name}_ctail_attention.png" for name in member_names],
                )
                self.assertEqual(
                    archive.read("model_0_ctail_attention.png"), b"png-0"
                )

    def test_archive_initial_member_plots_keeps_files_when_member_is_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            existing = directory / "model_0_ctail_attention.png"
            existing.write_bytes(b"png-0")

            with (
                patch.object(workflow.config, "plot_dir", tmpdir),
                self.assertRaisesRegex(FileNotFoundError, "model_1"),
            ):
                workflow.archive_initial_member_plots(("model_0", "model_1"))

            self.assertTrue(existing.is_file())
            self.assertFalse(
                (directory / workflow.INITIAL_MEMBER_PLOTS_ARCHIVE).exists()
            )


class TestModelAnalysisWorkflow(unittest.TestCase):
    def test_module_detection_uses_one_encoder_only_dataset_pass(self):
        torch.manual_seed(43)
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

        class CountingBatches:
            def __init__(self, batches):
                self.batches = batches
                self.iterations = 0

            def __iter__(self):
                self.iterations += 1
                return iter(self.batches)

        inputs = torch.randn(3, 3, 4)
        batches = CountingBatches([(inputs[:2],), (inputs[2:],)])
        def reject_decoder(_module, _inputs):
            raise AssertionError("decoder must not run")

        decoder_hook = model.decoder.register_forward_pre_hook(reject_decoder)
        try:
            with patch.object(
                workflow,
                "identify_residue_modules_from_attention",
                return_value=np.array([0, 0, 1]),
            ):
                labels, attention = workflow.run_module_detection_from_dataset(
                    model,
                    batches,
                    n_modules=2,
                    plot=False,
                )
        finally:
            decoder_hook.remove()
        self.assertEqual(batches.iterations, 1)
        np.testing.assert_array_equal(labels, np.array([0, 0, 1]))
        self.assertEqual(attention.shape, (3, 3))

    def test_initial_pass_saves_named_stack_and_arithmetic_mean(self):
        args = types.SimpleNamespace(
            cap_attention=0.06,
            n_modules=None,
            symmetrize=True,
        )
        models = [types.SimpleNamespace(num_tokens=2), types.SimpleNamespace(num_tokens=2)]
        labels = np.array([0, 1])
        matrices = [np.eye(2, dtype=np.float32), np.full((2, 2), 0.5, dtype=np.float32)]
        with tempfile.TemporaryDirectory() as tmpdir:
            obsolete_paths = [
                Path(tmpdir) / f"protein_tae_test_ensemble_ctail_attention{kind}.png"
                for kind in ("_cv", "_std")
            ]
            for path in obsolete_paths:
                path.write_bytes(b"obsolete")
            with (
                patch.object(workflow.config, "plot_dir", tmpdir),
                patch.object(workflow.config, "model_prefix", "protein_tae_test"),
                patch("ai_arr.residue_modules.workflow.check_move_files"),
                patch("ai_arr.residue_modules.workflow.setup_logging"),
                patch(
                    "ai_arr.residue_modules.workflow.load_model_dataset",
                    return_value=(object(), models, ["/models/model_0", "/models/model_1"], 357),
                ),
                patch.object(
                    workflow,
                    "run_module_detection_from_dataset",
                    side_effect=[(labels, matrices[0]), (labels, matrices[1])],
                ) as detect_modules,
                patch.object(
                    workflow,
                    "identify_residue_modules_from_attention",
                    return_value=labels,
                ) as identify_modules,
                patch.object(
                    workflow,
                    "plot_ensemble_attention_summary",
                    side_effect=lambda *args, **kwargs: Path(
                        kwargs["save_path"]
                    ).write_bytes(b"combined"),
                ) as combined_plot,
                patch.object(workflow, "log_pymol_residue_selections"),
                patch.object(workflow, "archive_initial_member_plots") as archive_plots,
            ):
                workflow.run_selected_pass(args, "/models/model", reprocess=False)
            artifact = workflow.load_ensemble_artifact(
                os.path.join(
                    tmpdir,
                    "protein_tae_test_ensemble_mean_raw_attn_data.npz",
                )
            )
            obsolete_removed = all(not path.exists() for path in obsolete_paths)
        self.assertEqual(artifact.member_names, ("model_0", "model_1"))
        self.assertEqual(
            [call.kwargs["n_modules"] for call in detect_modules.call_args_list],
            [7, 7],
        )
        self.assertEqual(identify_modules.call_args.kwargs["n_modules"], 7)
        self.assertFalse(identify_modules.call_args.kwargs["plot"])
        combined_plot.assert_called_once()
        self.assertEqual(
            set(combined_plot.call_args.args[2]),
            {"symmetrized"},
        )
        np.testing.assert_array_equal(
            combined_plot.call_args.args[2]["symmetrized"],
            labels,
        )
        self.assertEqual(
            combined_plot.call_args.args[3],
            {"symmetrized": "symmetrized"},
        )
        self.assertEqual(
            combined_plot.call_args.kwargs["mode_order"],
            ("symmetrized",),
        )
        self.assertEqual(combined_plot.call_args.kwargs["attention_vmax"], 0.027)
        self.assertTrue(obsolete_removed)
        archive_plots.assert_called_once_with(["model_0", "model_1"])
        np.testing.assert_array_equal(artifact.attention_stack, np.stack(matrices))
        np.testing.assert_array_equal(
            artifact.average_attention,
            np.mean(np.stack(matrices), axis=0),
        )

    def test_initial_pass_rejects_model_prefix_count_mismatch(self):
        args = types.SimpleNamespace(
            cap_attention=0.06,
            n_modules=2,
            symmetrize=True,
        )
        with (
            patch("ai_arr.residue_modules.workflow.check_move_files"),
            patch("ai_arr.residue_modules.workflow.setup_logging"),
            patch(
                "ai_arr.residue_modules.workflow.load_model_dataset",
                return_value=(object(), [types.SimpleNamespace(num_tokens=2)], [], 1),
            ),
            self.assertRaisesRegex(ValueError, "count does not match"),
        ):
            workflow.run_selected_pass(args, "/models/model", reprocess=False)


class TestReprocessingWorkflow(unittest.TestCase):
    @staticmethod
    def _args(cap_attention=0.06, n_modules=2):
        return types.SimpleNamespace(
            symmetrize=True,
            n_modules=n_modules,
            cap_attention=cap_attention,
        )

    def _write_artifact(self, directory, stack, members=None):
        prefix = "protein_tae_test"
        values = {
            "attn_stack": stack,
            "avg_attn": stack.mean(axis=0),
            "residue_offset": 1,
        }
        if members is not None:
            values["members"] = np.asarray(members)
        np.savez_compressed(
            os.path.join(directory, f"{prefix}_ensemble_mean_raw_attn_data.npz"),
            **values,
        )
        return prefix

    @staticmethod
    def _bootstrap_result(labels, *, member_count=2, iterations=40, seed=42):
        labels = np.asarray(labels)
        candidate = BootstrapModuleCandidate(
            n_modules=len(np.unique(labels)),
            consensus_labels=labels,
            boundary_support=np.asarray(labels[:-1] != labels[1:], dtype=float),
            stability=0.9,
            silhouette_mean=0.5,
            silhouette_std=0.02,
            silhouette_wins=iterations,
        )
        return BootstrapModuleResult(
            iterations=iterations,
            seed=seed,
            member_count=member_count,
            selected=candidate,
            candidates=(candidate,),
        )

    def test_reprocess_uses_cap_and_combines_mode_specific_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = self._write_artifact(
                tmpdir,
                np.full((2, 4, 4), 0.1),
                ["model_0", "model_1"],
            )
            obsolete_paths = []
            for diagnostic in ("", "_cv", "_std"):
                for mode in ("asymmetric", "symmetrized"):
                    path = Path(tmpdir) / (
                        f"{prefix}_ensemble_ctail_attention{diagnostic}_"
                        f"{mode}_reprocessed.png"
                    )
                    path.write_bytes(b"obsolete")
                    obsolete_paths.append(path)
            old_combined = Path(tmpdir) / (
                f"{prefix}_ensemble_ctail_attention_"
                "diagnostics_reprocessed.png"
            )
            old_combined.write_bytes(b"obsolete")
            obsolete_paths.append(old_combined)

            def save_combined(*args, **kwargs):
                Path(kwargs["save_path"]).write_bytes(b"combined")

            with (
                patch.object(workflow.config, "plot_dir", tmpdir),
                patch.object(workflow.config, "model_prefix", prefix),
                patch("ai_arr.residue_modules.workflow.setup_logging"),
                patch.object(
                    workflow,
                    "bootstrap_residue_module_consensus",
                    return_value=self._bootstrap_result(
                        [0, 0, 1, 1],
                        iterations=40,
                    ),
                ) as bootstrap,
                patch.object(
                    workflow,
                    "plot_ensemble_attention_summary",
                    side_effect=save_combined,
                ) as combined_plot,
                patch.object(
                    workflow,
                    "plot_consensus_partition_comparison",
                ) as consensus_plot,
                patch.object(workflow, "log_pymol_residue_selections"),
            ):
                workflow.run_selected_pass(
                    types.SimpleNamespace(
                        symmetrize=True,
                        n_modules=2,
                        cap_attention=0.04,
                        module_bootstrap_iterations=40,
                        module_bootstrap_seed=42,
                    ),
                    "unused",
                    reprocess=True,
                )
            with open(
                os.path.join(
                    tmpdir,
                    f"{prefix}_ensemble_module_bootstrap.json",
                )
            ) as handle:
                summary = json.load(handle)
            obsolete_removed = all(not path.exists() for path in obsolete_paths)
        self.assertEqual(bootstrap.call_count, 2)
        for bootstrap_call in bootstrap.call_args_list:
            np.testing.assert_allclose(bootstrap_call.args[0], 0.04)
        self.assertEqual(
            [call.kwargs["symmetrize"] for call in bootstrap.call_args_list],
            [True, False],
        )
        self.assertEqual(
            [call.kwargs["module_counts"] for call in bootstrap.call_args_list],
            [(2,), (2,)],
        )
        self.assertEqual(summary["member_count"], 2)
        self.assertEqual(summary["member_names"], ["model_0", "model_1"])
        self.assertEqual(summary["bootstrap_iterations"], 40)
        self.assertFalse(summary["outlier_filtering"])
        self.assertEqual(set(summary["modes"]), {"symmetrized", "asymmetric"})
        self.assertEqual(
            summary["modes"]["symmetrized"]["candidates"][0][
                "boundary_support"
            ][1],
            {"after_residue": 2, "in_consensus": True, "support": 1.0},
        )
        combined_plot.assert_called_once()
        self.assertEqual(
            set(combined_plot.call_args.args[2]),
            {"symmetrized", "asymmetric"},
        )
        self.assertEqual(
            set(combined_plot.call_args.args[3]),
            {"symmetrized", "asymmetric"},
        )
        np.testing.assert_allclose(combined_plot.call_args.args[0], 0.04)
        np.testing.assert_allclose(combined_plot.call_args.args[1], 0.0)
        self.assertEqual(
            os.path.basename(combined_plot.call_args.kwargs["save_path"]),
            f"{prefix}_ensemble_ctail_attention_reprocessed.png",
        )
        self.assertEqual(
            combined_plot.call_args.kwargs["mode_order"],
            ("asymmetric", "symmetrized"),
        )
        self.assertTrue(obsolete_removed)
        consensus_plot.assert_called_once()
        self.assertEqual(
            set(consensus_plot.call_args.args[0]),
            {"symmetrized", "asymmetric"},
        )
        self.assertEqual(
            os.path.basename(consensus_plot.call_args.kwargs["save_path"]),
            f"{prefix}_ensemble_module_consensus_partitions.png",
        )

    def test_omitted_module_count_bootstraps_full_scan_for_each_mode(self):
        bootstrap_result = self._bootstrap_result(
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
            member_count=3,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = self._write_artifact(
                tmpdir,
                np.stack([np.eye(10), np.eye(10), np.eye(10)]),
            )
            with (
                patch.object(workflow.config, "plot_dir", tmpdir),
                patch.object(workflow.config, "model_prefix", prefix),
                patch("ai_arr.residue_modules.workflow.setup_logging"),
                patch.object(
                    workflow,
                    "bootstrap_residue_module_consensus",
                    return_value=bootstrap_result,
                ) as bootstrap,
                patch.object(
                    workflow,
                    "plot_ensemble_attention_summary",
                    side_effect=lambda *args, **kwargs: Path(
                        kwargs["save_path"]
                    ).write_bytes(b"combined"),
                ),
                patch.object(workflow, "log_pymol_residue_selections"),
            ):
                workflow.run_selected_pass(
                    self._args(n_modules=None),
                    "unused",
                    reprocess=True,
                )

        self.assertEqual(
            [call.kwargs["module_counts"] for call in bootstrap.call_args_list],
            [tuple(range(5, 13)), tuple(range(5, 13))],
        )
        self.assertEqual(
            {call.kwargs["local_correction"] for call in bootstrap.call_args_list},
            {"observed_expected"},
        )
        self.assertEqual({call.kwargs["exponent"] for call in bootstrap.call_args_list}, {1.0})

    def test_reprocess_bootstraps_and_plots_combined_dispersion_from_every_member(self):
        baseline = np.full((4, 4), 0.005)
        np.fill_diagonal(baseline, 0.04)
        outlier = np.fliplr(baseline)
        stack = np.stack([baseline, baseline, outlier])
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = self._write_artifact(
                tmpdir,
                stack,
                ["model_0", "model_1", "model_2"],
            )
            with (
                patch.object(workflow.config, "plot_dir", tmpdir),
                patch.object(workflow.config, "model_prefix", prefix),
                patch("ai_arr.residue_modules.workflow.setup_logging"),
                patch.object(
                    workflow,
                    "bootstrap_residue_module_consensus",
                    return_value=self._bootstrap_result(
                        [0, 0, 1, 1],
                        member_count=3,
                    ),
                ) as bootstrap,
                patch.object(
                    workflow,
                    "plot_ensemble_attention_summary",
                    side_effect=lambda *args, **kwargs: Path(
                        kwargs["save_path"]
                    ).write_bytes(b"combined"),
                ) as combined_plot,
                patch.object(workflow, "log_pymol_residue_selections"),
                patch.object(workflow.logging, "info") as log_info,
            ):
                workflow.run_selected_pass(self._args(), "unused", reprocess=True)
        self.assertEqual(bootstrap.call_count, 2)
        for bootstrap_call in bootstrap.call_args_list:
            np.testing.assert_array_equal(bootstrap_call.args[0], stack)
        combined_plot.assert_called_once()
        np.testing.assert_allclose(combined_plot.call_args.args[0], stack.mean(axis=0))
        np.testing.assert_allclose(
            combined_plot.call_args.args[1],
            stack.std(axis=0, ddof=0),
        )
        all_member_calls = [
            item
            for item in log_info.call_args_list
            if item.args and str(item.args[0]).startswith("Loaded attn_stack")
        ]
        self.assertEqual(len(all_member_calls), 1)
        self.assertEqual(all_member_calls[0].args[2], 3)

    def test_reprocess_plot_failure_is_logged_and_propagated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = self._write_artifact(
                tmpdir,
                np.stack([np.eye(4), np.eye(4)]),
            )
            with (
                patch.object(workflow.config, "plot_dir", tmpdir),
                patch.object(workflow.config, "model_prefix", prefix),
                patch("ai_arr.residue_modules.workflow.setup_logging"),
                patch.object(
                    workflow,
                    "bootstrap_residue_module_consensus",
                    return_value=self._bootstrap_result([0, 0, 1, 1]),
                ),
                patch.object(
                    workflow,
                    "plot_ensemble_attention_summary",
                    side_effect=RuntimeError("plot failed"),
                ),
                patch.object(workflow.logging, "exception") as log_exception,
                self.assertRaisesRegex(RuntimeError, "plot failed"),
            ):
                workflow.run_selected_pass(self._args(), "unused", reprocess=True)
        self.assertIn("Failed to reprocess ensemble", log_exception.call_args.args[0])

    def test_invalid_attention_cap_fails_before_workflow_side_effects(self):
        with (
            patch("ai_arr.residue_modules.workflow.setup_logging") as setup,
            self.assertRaisesRegex(ValueError, "positive finite"),
        ):
            workflow.run_selected_pass(
                self._args(cap_attention=np.nan),
                "unused",
                reprocess=True,
            )
        setup.assert_not_called()

    def test_invalid_bootstrap_controls_fail_before_workflow_side_effects(self):
        for field, value, message in (
            ("module_bootstrap_iterations", 0, "positive integer"),
            ("module_bootstrap_seed", -1, "nonnegative integer"),
        ):
            args = self._args()
            setattr(args, field, value)
            with (
                self.subTest(field=field),
                patch("ai_arr.residue_modules.workflow.setup_logging") as setup,
                self.assertRaisesRegex(ValueError, message),
            ):
                workflow.run_selected_pass(args, "unused", reprocess=True)
            setup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
