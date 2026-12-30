import argparse
import types
import unittest
from unittest.mock import MagicMock, call, patch

from scripts.residue_token import identify_modules


class TestIdentifyModulesEntrypoint(unittest.TestCase):
    @staticmethod
    def _args(reprocess):
        return types.SimpleNamespace(
            reprocess=reprocess,
            target="v2rpp_arr2dp_hmr",
        )

    def test_default_invocation_runs_initial_then_reprocessing_pass(self):
        args = self._args(reprocess=False)
        with (
            patch.object(identify_modules, "parse_common_args", return_value=args),
            patch.object(identify_modules, "set_path", return_value="model/path"),
            patch.object(identify_modules, "run_selected_pass") as run_pass,
        ):
            identify_modules.main()

        self.assertEqual(
            run_pass.call_args_list,
            [
                call(args, "model/path", reprocess=False),
                call(args, "model/path", reprocess=True),
            ],
        )

    def test_reprocess_invocation_runs_only_reprocessing_pass(self):
        args = self._args(reprocess=True)
        with (
            patch.object(identify_modules, "parse_common_args", return_value=args),
            patch.object(identify_modules, "set_path", return_value="model/path"),
            patch.object(identify_modules, "run_selected_pass") as run_pass,
        ):
            identify_modules.main()

        run_pass.assert_called_once_with(args, "model/path", reprocess=True)

    def test_failed_initial_pass_does_not_start_reprocessing(self):
        args = self._args(reprocess=False)
        run_pass = MagicMock(side_effect=RuntimeError("initial pass failed"))
        with (
            patch.object(identify_modules, "parse_common_args", return_value=args),
            patch.object(identify_modules, "set_path", return_value="model/path"),
            patch.object(identify_modules, "run_selected_pass", run_pass),
            self.assertRaisesRegex(RuntimeError, "initial pass failed"),
        ):
            identify_modules.main()

        run_pass.assert_called_once_with(args, "model/path", reprocess=False)

    def test_bootstrap_cli_defaults_and_overrides(self):
        parser = argparse.ArgumentParser()
        identify_modules.add_identify_modules_arguments(parser)

        defaults = parser.parse_args([])
        self.assertEqual(defaults.module_bootstrap_iterations, 1000)
        self.assertEqual(defaults.module_bootstrap_seed, 42)

        overridden = parser.parse_args(
            [
                "--module_bootstrap_iterations",
                "250",
                "--module_bootstrap_seed",
                "17",
            ]
        )
        self.assertEqual(overridden.module_bootstrap_iterations, 250)
        self.assertEqual(overridden.module_bootstrap_seed, 17)


if __name__ == "__main__":
    unittest.main()
