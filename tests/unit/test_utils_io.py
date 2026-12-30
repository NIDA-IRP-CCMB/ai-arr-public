import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ai_arr import config
from ai_arr.utils.utils_io import (
    add_residue_masking_arguments,
    add_residue_training_arguments,
    check_move_files,
    discover_model_prefixes,
    ensure_output_dirs,
    load_model_dataset,
    parse_common_args,
    resolve_model_prefix,
    set_path,
    validate_residue_masking_arguments,
    validate_residue_training_arguments,
)


class TestCommonArguments(unittest.TestCase):
    def test_defaults(self):
        with patch.object(sys, "argv", ["program"]):
            args = parse_common_args("test")

        self.assertFalse(args.single_run)
        self.assertEqual(args.use_sorted, config.use_sorted)
        self.assertIsNone(args.trajs)
        self.assertIsNone(args.vtrajs)
        self.assertEqual(args.num_residues, 62)
        self.assertTrue(args.load_v)
        self.assertEqual(args.exclusion, 0)
        self.assertEqual(args.window_size, 50)
        self.assertEqual(args.stride, 25)
        self.assertEqual(args.cap_attention, 0.06)
        self.assertEqual(args.clustering_workers, config.clustering_workers)
        self.assertFalse(args.clustering_timing_details)
        self.assertFalse(hasattr(args, "decoder_input_mode"))

    def test_representative_overrides_and_unknown_arguments(self):
        argv = [
            "program",
            "--single_run",
            "--use_sorted",
            "--trajs",
            "40",
            "49",
            "--vtrajs",
            "38",
            "39",
            "--num_residues",
            "55",
            "--target",
            "basal_arr2_hmr",
            "--no-load_v",
            "--model_prefix",
            "R42_model",
            "--exclusion",
            "100",
            "--window_size",
            "20",
            "--stride",
            "10",
            "--d_model",
            "64",
            "--readout",
            "cls",
            "--r",
            "3",
            "--n_modules",
            "7",
            "--cap_attention",
            "0.04",
            "--clustering-workers",
            "4",
            "--clustering-timing-details",
            "--unknown-from-caller",
            "value",
        ]
        with patch.object(sys, "argv", argv):
            args = parse_common_args("test")

        self.assertTrue(args.single_run)
        self.assertTrue(args.use_sorted)
        self.assertEqual(args.trajs, [40, 49])
        self.assertEqual(args.vtrajs, [38, 39])
        self.assertEqual(args.num_residues, 55)
        self.assertEqual(args.target, "basal_arr2_hmr")
        self.assertFalse(args.load_v)
        self.assertEqual(args.model_prefix, "R42_model")
        self.assertEqual(args.exclusion, 100)
        self.assertEqual((args.window_size, args.stride), (20, 10))
        self.assertEqual((args.d_model, args.readout, args.r), (64, "cls", 3))
        self.assertEqual(args.n_modules, 7)
        self.assertEqual(args.cap_attention, 0.04)
        self.assertEqual(args.clustering_workers, 4)
        self.assertTrue(args.clustering_timing_details)

    def test_clustering_workers_must_be_positive(self):
        with patch.object(sys, "argv", ["program", "--clustering-workers", "0"]):
            with self.assertRaises(SystemExit):
                parse_common_args("test")

    def test_module_count_default_is_deferred_to_analysis_workflow(self):
        with patch.object(sys, "argv", ["program"]):
            common_args = parse_common_args("test")
            analysis_args = parse_common_args("test", n_modules_default=None)

        self.assertEqual(common_args.n_modules, 6)
        self.assertIsNone(analysis_args.n_modules)

    def test_residue_masking_defaults_are_explicitly_unmasked(self):
        with patch.object(sys, "argv", ["program"]):
            args = parse_common_args("test", configure_parser=add_residue_masking_arguments)

        validate_residue_masking_arguments(args)
        self.assertEqual(args.decoder_input_mode, "input")
        self.assertEqual(args.decoder_mask_prob, 0.0)
        self.assertEqual(args.decoder_mask_granularity, "feature")
        self.assertEqual(args.reconstruction_loss, "full")
        self.assertEqual(args.masked_loss_factor, 1.0)
        self.assertEqual(args.diagnostic_start_epoch, 50)
        self.assertEqual(args.diagnostic_interval, 10)
        self.assertEqual(args.diagnostic_batches, 4)

    def test_residue_masking_overrides_are_parsed_and_validated(self):
        argv = [
            "program",
            "--decoder_input_mode", "masked_input",
            "--decoder_mask_prob", "0.3",
            "--decoder_mask_granularity", "token",
            "--reconstruction_loss", "weighted",
            "--masked_loss_factor", "2.5",
            "--diagnostic_start_epoch", "60",
            "--diagnostic_interval", "20",
            "--diagnostic_batches", "3",
            "--diagnostic_mask_seed", "17",
        ]
        with patch.object(sys, "argv", argv):
            args = parse_common_args("test", configure_parser=add_residue_masking_arguments)

        validate_residue_masking_arguments(args)
        self.assertEqual(args.decoder_input_mode, "masked_input")
        self.assertEqual(args.decoder_mask_prob, 0.3)
        self.assertEqual(args.decoder_mask_granularity, "token")
        self.assertEqual(args.reconstruction_loss, "weighted")
        self.assertEqual(args.masked_loss_factor, 2.5)
        self.assertEqual(args.diagnostic_start_epoch, 60)
        self.assertEqual(args.diagnostic_interval, 20)
        self.assertEqual(args.diagnostic_batches, 3)
        self.assertEqual(args.diagnostic_mask_seed, 17)

    def test_residue_cache_defaults_and_overrides(self):
        with patch.object(sys, "argv", ["program"]):
            defaults = parse_common_args(
                "test",
                configure_parser=add_residue_training_arguments,
            )
        validate_residue_training_arguments(defaults)
        self.assertEqual(defaults.residue_cache_dir, config.residue_cache_dir)
        self.assertFalse(defaults.no_residue_cache)
        self.assertFalse(defaults.rebuild_residue_cache)
        self.assertIsNone(defaults.model_index)
        self.assertEqual(defaults.model_seed_base, config.seed)
        self.assertIsNone(defaults.run_id)

        argv = [
            "program",
            "--residue-cache-dir", "/tmp/custom-residue-cache",
            "--rebuild-residue-cache",
        ]
        with patch.object(sys, "argv", argv):
            overridden = parse_common_args(
                "test",
                configure_parser=add_residue_training_arguments,
            )
        validate_residue_training_arguments(overridden)
        self.assertEqual(overridden.residue_cache_dir, "/tmp/custom-residue-cache")
        self.assertTrue(overridden.rebuild_residue_cache)

        with patch.object(
            sys,
            "argv",
            ["program", "--no-residue-cache", "--rebuild-residue-cache"],
        ):
            invalid = parse_common_args(
                "test",
                configure_parser=add_residue_training_arguments,
            )
        with self.assertRaisesRegex(ValueError, "cannot be used"):
            validate_residue_training_arguments(invalid)

    def test_residue_ensemble_arguments_are_parsed_and_validated(self):
        argv = [
            "program",
            "--num_models", "66",
            "--model-index", "17",
            "--model-seed-base", "1000",
            "--run-id", "masked_20260913",
        ]
        with patch.object(sys, "argv", argv):
            args = parse_common_args(
                "test",
                configure_parser=add_residue_training_arguments,
            )

        validate_residue_training_arguments(args)
        self.assertEqual(args.num_models, 66)
        self.assertEqual(args.model_index, 17)
        self.assertEqual(args.model_seed_base, 1000)
        self.assertEqual(args.run_id, "masked_20260913")

    def test_invalid_residue_ensemble_arguments_fail(self):
        cases = (
            (["--num_models", "0"], "num_models"),
            (["--num_models", "2", "--model_index", "2"], "model_index"),
            (["--model_seed_base", "-1"], "model_seed_base"),
            (["--run_id", "../escape"], "run_id"),
            (["--trajs", "35", "44"], "specified together"),
            (["--vtrajs", "45", "46"], "specified together"),
            (["--trajs", "35", "40", "44", "--vtrajs", "45", "46"], "start and end"),
            ([
                "--trajs", "35", "44",
                "--vtrajs", "45", "46",
                "--model_index", "0",
            ], "cannot be combined"),
        )
        for arguments, message in cases:
            with self.subTest(arguments=arguments):
                with patch.object(sys, "argv", ["program", *arguments]):
                    args = parse_common_args(
                        "test",
                        configure_parser=add_residue_training_arguments,
                    )
                with self.assertRaisesRegex(ValueError, message):
                    validate_residue_training_arguments(args)

    def test_invalid_residue_masking_combinations_fail(self):
        cases = (
            (["--decoder_mask_prob", "1.1"], "between 0 and 1"),
            (["--decoder_input_mode", "input", "--decoder_mask_prob", "0.3"], "requires"),
            (["--decoder_input_mode", "masked_input"], "requires"),
            (["--reconstruction_loss", "masked_only"], "requires"),
            (["--reconstruction_loss", "weighted", "--masked_loss_factor", "2"], "active"),
            (["--masked_loss_factor", "2"], "must be 1"),
            ([
                "--decoder_input_mode", "masked_input",
                "--decoder_mask_prob", "0.3",
                "--reconstruction_loss", "weighted",
            ], "> 1"),
            (["--diagnostic_start_epoch", "0"], "positive"),
            (["--diagnostic_interval", "0"], "positive"),
            (["--diagnostic_batches", "0"], "positive"),
        )
        for arguments, message in cases:
            with self.subTest(arguments=arguments):
                with patch.object(sys, "argv", ["program", *arguments]):
                    args = parse_common_args("test", configure_parser=add_residue_masking_arguments)
                with self.assertRaisesRegex(ValueError, message):
                    validate_residue_masking_arguments(args)


class TestModelPrefixSelection(unittest.TestCase):
    def test_explicit_prefix_and_legacy_tags(self):
        cases = (
            ("R42_model", "42"),
            ("R007_model", "007"),
            ("R42model", "unknown"),
            ("protein_R42_model", "unknown"),
            ("Rmulti_model", "multi"),
            ("protein_tae", "unknown"),
        )
        for prefix, expected_tag in cases:
            with self.subTest(prefix=prefix):
                args = types.SimpleNamespace(model_prefix=prefix)
                self.assertEqual(resolve_model_prefix(args, None), (prefix, expected_tag))

    def test_latest_model_is_selected_by_documented_creation_time(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for name in ("older.pth", "newer.pth", "ignore.json"):
                (Path(tmpdir) / name).touch()
            creation_times = {
                str(Path(tmpdir) / "older.pth"): 10,
                str(Path(tmpdir) / "newer.pth"): 20,
            }
            args = types.SimpleNamespace(model_prefix=None)
            with patch("os.path.getctime", side_effect=lambda path: creation_times[path]):
                self.assertEqual(resolve_model_prefix(args, tmpdir), ("newer", "unknown"))

    def test_missing_model_directory_or_models_is_rejected(self):
        args = types.SimpleNamespace(model_prefix=None)
        with self.assertRaisesRegex(ValueError, "model_dir"):
            resolve_model_prefix(args, None)
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(AssertionError, "No model files"):
                resolve_model_prefix(args, tmpdir)

    def test_numbered_models_are_sorted_numerically(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "protein_tae_test"
            checkpoint_dir = Path(tmpdir) / "checkpoints"
            checkpoint_dir.mkdir()
            for index in range(11):
                (checkpoint_dir / f"{base.name}_{index}.pth").touch()
                (checkpoint_dir / f"{base.name}_{index}.json").write_text("{}")

            prefixes = discover_model_prefixes(str(base))

        self.assertEqual(
            [Path(prefix).name for prefix in prefixes],
            [f"protein_tae_test_{index}" for index in range(11)],
        )


class FakeDataset:
    def __init__(self, chains, first_resid=1):
        chains = np.asarray(chains)
        # residues numbered from first_resid in chain B and from 1 in chain V, as in the structures
        resids = np.concatenate([np.arange(first_resid, first_resid + np.count_nonzero(chains == "B")),
                                 np.arange(1, np.count_nonzero(chains == "V") + 1)])
        self.datasets = [types.SimpleNamespace(chains=chains, resids=resids)]

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return np.zeros((1, 1))


class TestLoadModelDataset(unittest.TestCase):
    def setUp(self):
        self.original_target = config.dynamic_config.real_target
        self.original_exclusion = config.exclusion

    def tearDown(self):
        config.dynamic_config.real_target = self.original_target
        config.exclusion = self.original_exclusion

    def _load(
        self,
        trajs,
        input_dim,
        chains,
        *,
        residue_cache_dir="/cache/residue-tokens",
        no_residue_cache=False,
        rebuild_residue_cache=False,
        num_tokens=5,
        first_resid=1,
    ):
        args = types.SimpleNamespace(
            target="basal_arr2_hmr",
            trajs=trajs,
            exclusion=9,
            residue_cache_dir=residue_cache_dir,
            no_residue_cache=no_residue_cache,
            rebuild_residue_cache=rebuild_residue_cache,
        )
        model = types.SimpleNamespace(input_dim=input_dim, num_tokens=num_tokens)
        dataset = FakeDataset(chains, first_resid=first_resid)
        with patch(
            "ai_arr.utils.utils_io.discover_model_prefixes",
            return_value=["model_1", "model_2"],
        ), patch(
            "ai_arr.utils.utils_io.load_model_and_config",
            side_effect=[model, model],
        ), patch(
            "ai_arr.utils.utils_io.MultiResidueTokenDataset",
            return_value=dataset,
        ) as dataset_type, patch(
            "ai_arr.utils.utils_io.DataLoader",
            return_value="loader",
        ):
            result = load_model_dataset(args, "model")
        return result, dataset_type

    def test_two_trajectory_ids_form_an_inclusive_range(self):
        (loader, models, prefixes, offset), dataset_type = self._load(
            [3, 5], config.total_residues_b, ["B"] * config.total_residues_b
        )

        self.assertEqual(loader, "loader")
        self.assertEqual(len(models), 2)
        self.assertEqual(prefixes, ["model_1", "model_2"])
        self.assertEqual(offset, config.total_residues_b - 5 + 1)
        kwargs = dataset_type.call_args.kwargs
        self.assertEqual((kwargs["rep_start"], kwargs["rep_end"]), (3, 5))
        self.assertFalse(kwargs["load_v"])
        self.assertEqual(kwargs["exclusion"], 9)
        self.assertEqual(kwargs["cache_dir"], "/cache/residue-tokens")
        self.assertFalse(kwargs["rebuild_cache"])

    def test_loads_only_the_requested_model_member(self):
        args = types.SimpleNamespace(
            target="basal_arr2_hmr",
            trajs=[3],
            exclusion=0,
            residue_cache_dir="/cache/residue-tokens",
            no_residue_cache=False,
            rebuild_residue_cache=False,
        )
        model = types.SimpleNamespace(
            input_dim=config.total_residues_b,
            num_tokens=5,
        )
        dataset = FakeDataset(["B"] * config.total_residues_b)
        with patch(
            "ai_arr.utils.utils_io.discover_model_prefixes",
            return_value=["model_0", "model_1"],
        ), patch(
            "ai_arr.utils.utils_io.load_model_and_config",
            return_value=model,
        ) as load_model, patch(
            "ai_arr.utils.utils_io.MultiResidueTokenDataset",
            return_value=dataset,
        ), patch(
            "ai_arr.utils.utils_io.DataLoader",
            return_value="loader",
        ):
            _loader, models, prefixes, _offset = load_model_dataset(
                args, "model", model_index=1
            )

        load_model.assert_called_once_with("model_1")
        self.assertEqual(models, [model])
        self.assertEqual(prefixes, ["model_1"])

    def test_cache_bypass_and_rebuild_are_forwarded(self):
        (_, _, _, _), bypassed_type = self._load(
            [3],
            config.total_residues_b,
            ["B"] * config.total_residues_b,
            no_residue_cache=True,
        )
        self.assertIsNone(bypassed_type.call_args.kwargs["cache_dir"])

        (_, _, _, _), rebuilt_type = self._load(
            [3],
            config.total_residues_b,
            ["B"] * config.total_residues_b,
            rebuild_residue_cache=True,
        )
        self.assertTrue(rebuilt_type.call_args.kwargs["rebuild_cache"])

    def test_cache_cannot_be_bypassed_and_rebuilt_together(self):
        with self.assertRaisesRegex(ValueError, "cannot be used"):
            self._load(
                [3],
                config.total_residues_b,
                ["B"] * config.total_residues_b,
                no_residue_cache=True,
                rebuild_residue_cache=True,
            )

    def test_one_trajectory_id_forms_a_single_replica_range(self):
        (_, _, _, _), dataset_type = self._load(
            [7], config.total_residues_b, ["B"] * config.total_residues_b
        )
        kwargs = dataset_type.call_args.kwargs
        self.assertEqual((kwargs["rep_start"], kwargs["rep_end"]), (7, 7))

    def test_invalid_trajectory_argument_counts_are_rejected(self):
        for trajs in (None, [], [1, 2, 3], [3, 2]):
            with self.subTest(trajs=trajs):
                with self.assertRaisesRegex(ValueError, "trajs"):
                    self._load(trajs, config.total_residues_b, ["B"] * config.total_residues_b)

    def test_offset_is_the_first_token_residue_of_a_shorter_chain(self):
        # beta-arrestin 2: 409 chain-B residues, a 60-residue tail from H350
        (_, _, _, offset), dataset_type = self._load([1, 2], 409, ["B"] * 409, num_tokens=60)
        self.assertFalse(dataset_type.call_args.kwargs["load_v"])
        self.assertEqual(offset, 350)

    def test_offset_follows_the_structure_residue_numbers(self):
        (_, _, _, offset), _ = self._load([1, 2], 10, ["B"] * 10, num_tokens=4, first_resid=101)
        self.assertEqual(offset, 107)

    def test_bv_model_loads_chain_v_and_computes_offset(self):
        chains = ["B"] * config.total_residues_b + ["V"] * (
            config.total_residues_bv - config.total_residues_b
        )
        (_, _, _, offset), dataset_type = self._load(
            [1, 2], config.total_residues_bv, chains
        )

        self.assertTrue(dataset_type.call_args.kwargs["load_v"])
        self.assertEqual(offset, config.total_residues_b - 5 + 1)


class TestOutputPaths(unittest.TestCase):
    def setUp(self):
        self.original_model_prefix = config.model_prefix
        self.original_plot_dir = config.plot_dir
        self.original_model_dir = config.model_dir
        self.original_model_import_plot_subdir = config.model_import_plot_subdir

    def tearDown(self):
        config.model_prefix = self.original_model_prefix
        config.plot_dir = self.original_plot_dir
        config.model_dir = self.original_model_dir
        config.model_import_plot_subdir = self.original_model_import_plot_subdir

    def test_ensure_output_dirs_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            first = Path(tmpdir) / "first"
            second = Path(tmpdir) / "second"
            ensure_output_dirs(str(first), str(second))
            ensure_output_dirs(str(first), str(second))
            self.assertTrue(first.is_dir())
            self.assertTrue(second.is_dir())

    def test_set_path_finds_one_level_model_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_directory = root / "group" / "protein_tae"
            model_directory.mkdir(parents=True)
            config.plot_dir = str(root)
            args = types.SimpleNamespace(model_prefix="protein_tae")

            result = set_path(args)

            self.assertEqual(config.plot_dir, str(model_directory))
            self.assertEqual(result, str(model_directory / "protein_tae"))

    def test_set_path_preserves_existing_direct_model_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_directory = root / "protein_tae"
            model_directory.mkdir()
            config.plot_dir = str(root)
            config.model_import_plot_subdir = "temp_models"
            args = types.SimpleNamespace(model_prefix="protein_tae")

            result = set_path(args)

            self.assertEqual(config.plot_dir, str(model_directory))
            self.assertEqual(result, str(model_directory / "protein_tae"))
            self.assertFalse((root / "temp_models").exists())

    def test_set_path_uses_explicit_target_instead_of_the_dynamic_singleton(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            config.plot_dir = str(root)
            config.model_import_plot_subdir = "temp_models"
            args = types.SimpleNamespace(model_prefix="protein_tae", target="basal_arr3_hmr")
            with patch.object(config.dynamic_config, "real_target", "basal_arr2_hmr"):
                result = set_path(args)

            directory = root / "temp_models" / "basal_arr3_hmr" / "protein_tae"
            self.assertEqual(config.plot_dir, str(directory))
            self.assertEqual(result, str(directory / "protein_tae"))
            self.assertTrue(directory.is_dir())

    def test_set_path_legacy_caller_without_target_uses_the_configured_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            config.plot_dir = str(root)
            config.model_import_plot_subdir = "temp_models"
            with patch.object(config.dynamic_config, "real_target", "basal_arr3_hmr"):
                result = set_path(types.SimpleNamespace(model_prefix="protein_tae"))

            directory = root / "temp_models" / "v2rpp_arr2_hmr" / "protein_tae"
            self.assertEqual(result, str(directory / "protein_tae"))
            self.assertTrue(directory.is_dir())

    def test_set_path_unknown_new_target_fails_before_creating_a_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            config.plot_dir = str(root)
            config.model_import_plot_subdir = "temp_models"
            with self.assertRaisesRegex(ValueError, "known target"):
                set_path(types.SimpleNamespace(model_prefix="protein_tae", target="unknown"))
            self.assertEqual(list(root.iterdir()), [])

    def test_analysis_root_discovers_checkpoints_through_unchanged_storage_symlink(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "analysis"
            root.mkdir()
            storage = Path(tmpdir) / "external-results"
            model_prefix = "protein_tae_20250101"
            run_dir = storage / "active" / model_prefix
            checkpoints = run_dir / "checkpoints"
            checkpoints.mkdir(parents=True)
            weights = checkpoints / f"{model_prefix}_0.pth"
            weights.write_bytes(b"generated checkpoint")
            (checkpoints / f"{model_prefix}_0.json").write_text("{}")
            link = root / "temp_models"
            link.symlink_to(storage, target_is_directory=True)
            config.plot_dir = str(root)

            prefix = set_path(types.SimpleNamespace(model_prefix=model_prefix))
            expected = root / "temp_models" / "active" / model_prefix

            self.assertEqual(config.plot_dir, str(expected))
            self.assertEqual(prefix, str(expected / model_prefix))
            self.assertEqual(discover_model_prefixes(prefix),
                             [str(expected / "checkpoints" / f"{model_prefix}_0")])
            self.assertEqual(link.readlink(), storage)
            self.assertEqual(Path(prefix).parent.resolve(), run_dir.resolve())
            self.assertEqual(weights.read_bytes(), b"generated checkpoint")

    def test_set_path_ignores_model_directories_below_underscore_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            legacy_directory = root / "__legacy" / "protein_tae"
            legacy_directory.mkdir(parents=True)
            config.plot_dir = str(root)
            config.model_import_plot_subdir = "temp_models"
            args = types.SimpleNamespace(model_prefix="protein_tae")

            result = set_path(args)

            expected_directory = root / "temp_models" / "v2rpp_arr2_hmr" / "protein_tae"
            self.assertEqual(config.plot_dir, str(expected_directory))
            self.assertEqual(result, str(expected_directory / "protein_tae"))
            self.assertTrue(legacy_directory.is_dir())

    def test_set_path_ignores_nested_underscore_plot_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "active" / "_legacy" / "protein_tae").mkdir(parents=True)
            config.plot_dir = str(root)
            config.model_import_plot_subdir = "temp_models"
            args = types.SimpleNamespace(model_prefix="protein_tae")

            result = set_path(args)

            expected_directory = root / "temp_models" / "v2rpp_arr2_hmr" / "protein_tae"
            self.assertEqual(config.plot_dir, str(expected_directory))
            self.assertEqual(result, str(expected_directory / "protein_tae"))

    def test_models_run_is_imported_to_temp_models_and_organized(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "models"
            destination = root / "analysis"
            source.mkdir()
            destination.mkdir()
            run_id = "20250101"
            model_prefix = f"protein_tae_{run_id}"
            for index in range(2):
                (source / f"{model_prefix}_{index}.pth").write_text(f"weights-{index}")
                (source / f"{model_prefix}_{index}.json").write_text(
                    json.dumps(
                        {
                            "model_index": index,
                            "ensemble_size": 2,
                            "ensemble_run_id": run_id,
                        }
                    )
                )
                (source / f"protein_loss_curve_{run_id}_{index}.png").write_text(
                    f"png-{index}"
                )
                (source / f"protein_train_{run_id}_{index}.log").write_text(
                    f"log-{index}"
                )
            config.model_dir = str(source)
            config.plot_dir = str(destination)
            config.model_prefix = model_prefix
            config.model_import_plot_subdir = "temp_models"

            model_path_prefix = set_path(types.SimpleNamespace(model_prefix=model_prefix))
            run_directory = destination / "temp_models" / "v2rpp_arr2_hmr" / model_prefix
            check_move_files(model_path_prefix)
            check_move_files(model_path_prefix)

            self.assertEqual(
                model_path_prefix,
                str(run_directory / model_prefix),
            )
            self.assertEqual(
                sorted(path.name for path in run_directory.iterdir()),
                ["checkpoints", "training_artifacts.zip"],
            )
            self.assertEqual(
                sorted(path.name for path in destination.iterdir()),
                ["temp_models"],
            )
            self.assertEqual(list(source.iterdir()), [])

    def test_model_run_is_discovered_one_level_below_model_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "models" / "collected_run"
            destination = root / "analysis"
            source.mkdir(parents=True)
            destination.mkdir()
            run_id = "20250102"
            model_prefix = f"protein_tae_{run_id}"
            (source / f"{model_prefix}_0.pth").write_text("weights")
            (source / f"{model_prefix}_0.json").write_text(
                json.dumps(
                    {
                        "model_index": 0,
                        "ensemble_size": 1,
                        "ensemble_run_id": run_id,
                    }
                )
            )
            (source / f"protein_loss_curve_{run_id}_0.png").write_text("png")
            (source / f"protein_train_{run_id}_0.log").write_text("log")
            config.model_dir = str(root / "models")
            config.plot_dir = str(destination)
            config.model_prefix = model_prefix
            config.model_import_plot_subdir = "temp_models"

            model_path_prefix = set_path(types.SimpleNamespace(model_prefix=model_prefix))
            check_move_files(model_path_prefix)

            run_directory = destination / "temp_models" / "v2rpp_arr2_hmr" / model_prefix
            self.assertTrue((run_directory / "checkpoints" / f"{model_prefix}_0.pth").is_file())
            self.assertEqual(list(source.iterdir()), [])

    def test_check_move_files_reports_missing_timestamp(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config.model_dir = str(Path(tmpdir) / "models")
            config.plot_dir = str(Path(tmpdir) / "analysis")
            Path(config.model_dir).mkdir()
            Path(config.plot_dir).mkdir()
            config.model_prefix = "protein_tae_20250101"

            with self.assertLogs(level="ERROR") as captured:
                with self.assertRaises(FileNotFoundError):
                    check_move_files(str(Path(config.plot_dir) / config.model_prefix))

            self.assertIn("No files matching pattern", captured.output[0])


if __name__ == "__main__":
    unittest.main()
