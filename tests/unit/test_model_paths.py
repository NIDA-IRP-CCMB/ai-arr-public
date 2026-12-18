"""Condition-aware run paths and their side-effect-free shell interface."""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ai_arr import config
from ai_arr.model_paths import canonical_run_directory, collection_for_target, resolve_run_directory
from scripts.model_artifacts import resolve_run_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLI = PROJECT_ROOT / "scripts" / "model_artifacts" / "resolve_run_path.py"
PREFIX = "protein_tae_20260101_000000"
COLLECTIONS = {
    "v2rpp_arr2dp_hmr": "v2rpp_arr2_hmr",
    "basal_arr2_hmr": "basal_arr2_hmr",
    "basal_arr3_hmr": "basal_arr3_hmr",
}


class TestModelPaths(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "analysis"

    def test_new_runs_use_the_established_collection_without_creating_it(self):
        for target, collection in COLLECTIONS.items():
            with self.subTest(target=target):
                self.assertEqual(collection_for_target(target), collection)
                path = resolve_run_directory(PREFIX, target, plot_root=self.root)
                self.assertEqual(path, self.root / "temp_models" / collection / PREFIX)
                self.assertFalse(self.root.exists())

    def test_existing_direct_flat_collection_and_historical_runs_keep_their_paths(self):
        for parent in (".", "temp_models", "temp_models/basal_arr2_hmr", "historical/collection"):
            with self.subTest(parent=parent), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                existing = root / parent / PREFIX
                existing.mkdir(parents=True)
                self.assertEqual(resolve_run_directory(PREFIX, plot_root=root), existing)
                self.assertEqual(
                    resolve_run_directory(PREFIX, "old_target", plot_root=root), existing,
                )

    def test_canonical_destination_is_independent_of_an_existing_flat_run(self):
        existing = self.root / "temp_models" / PREFIX
        existing.mkdir(parents=True)
        intended = self.root / "temp_models" / "basal_arr2_hmr" / PREFIX
        self.assertEqual(
            canonical_run_directory(PREFIX, "basal_arr2_hmr", plot_root=self.root), intended,
        )
        self.assertEqual(
            resolve_run_directory(PREFIX, "basal_arr2_hmr", plot_root=self.root), existing,
        )
        self.assertFalse(intended.exists())

    def test_unknown_or_missing_target_cannot_select_a_new_collection(self):
        for target in (None, "unknown"):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "known target.*new model-run"):
                    resolve_run_directory(PREFIX, target, plot_root=self.root)
                self.assertFalse(self.root.exists())

    def test_existing_only_missing_run_has_no_target_requirement_or_side_effects(self):
        self.assertIsNone(resolve_run_directory(PREFIX, plot_root=self.root, existing_only=True))
        self.assertFalse(self.root.exists())

    def test_distinct_existing_copies_are_ambiguous_even_with_a_direct_match(self):
        direct = self.root / PREFIX
        nested = self.root / "temp_models" / "basal_arr2_hmr" / PREFIX
        direct.mkdir(parents=True)
        nested.mkdir(parents=True)
        for existing_only in (False, True):
            with self.subTest(existing_only=existing_only):
                with self.assertRaisesRegex(ValueError, "ambiguous") as error:
                    resolve_run_directory(
                        PREFIX, "basal_arr2_hmr", plot_root=self.root,
                        existing_only=existing_only,
                    )
                self.assertIn(str(direct), str(error.exception))
                self.assertIn(str(nested), str(error.exception))

    def test_common_root_to_results_symlinks_preserve_existing_and_new_paths(self):
        self.root.mkdir()
        common = Path(self.temporary.name) / "work" / "ai-arr"
        common.mkdir(parents=True)
        storage = Path(self.temporary.name) / "box-results"
        common_results = common / "temp_models"
        common_results.symlink_to(storage, target_is_directory=True)
        existing = storage / "basal_arr2_hmr" / PREFIX
        existing.mkdir(parents=True)
        link = self.root / "temp_models"
        link.symlink_to(common_results, target_is_directory=True)
        self.assertEqual(
            resolve_run_directory(PREFIX, plot_root=self.root),
            link / "basal_arr2_hmr" / PREFIX,
        )
        new = resolve_run_directory("another_run", "basal_arr3_hmr", plot_root=self.root)
        self.assertEqual(new, link / "basal_arr3_hmr" / "another_run")
        self.assertFalse((storage / "basal_arr3_hmr").exists())
        self.assertEqual(link.readlink(), common_results)
        self.assertEqual(common_results.readlink(), storage)
        self.assertEqual(link.resolve(), storage.resolve())

    def test_symlink_aliases_of_one_run_do_not_create_false_ambiguity(self):
        existing = self.root / "first" / PREFIX
        existing.mkdir(parents=True)
        (self.root / "second").symlink_to(self.root / "first", target_is_directory=True)
        self.assertEqual(resolve_run_directory(PREFIX, plot_root=self.root), existing)

    def test_underscore_branches_stay_excluded(self):
        (self.root / "_archive" / PREFIX).mkdir(parents=True)
        (self.root / "temp_models" / "_old" / PREFIX).mkdir(parents=True)
        self.assertIsNone(resolve_run_directory(PREFIX, plot_root=self.root, existing_only=True))

    def test_configured_root_subdirectory_and_direct_output_mode_are_preserved(self):
        with (
            patch.object(config, "plot_dir", str(self.root)),
            patch.object(config, "model_import_plot_subdir", "imports"),
        ):
            self.assertEqual(
                resolve_run_directory(PREFIX, "basal_arr2_hmr"),
                self.root / "imports" / "basal_arr2_hmr" / PREFIX,
            )
            self.assertEqual(
                resolve_run_directory(PREFIX, import_subdir=None), self.root / PREFIX,
            )
        self.assertFalse(self.root.exists())

    def test_existing_lookup_honors_nested_and_absolute_configured_import_roots(self):
        for subdir in ("nested/imports", Path(self.temporary.name) / "external-imports"):
            with self.subTest(subdir=subdir):
                existing = self.root / subdir / "basal_arr2_hmr" / PREFIX
                existing.mkdir(parents=True)
                self.assertEqual(
                    resolve_run_directory(
                        PREFIX, plot_root=self.root, import_subdir=subdir, existing_only=True,
                    ), existing,
                )

    def test_prefix_cannot_escape_the_output_root(self):
        for prefix in ("", ".", "..", "../run", "/run", "one/run", "one\\run", None):
            with self.subTest(prefix=prefix):
                with self.assertRaisesRegex(ValueError, "without directory components"):
                    resolve_run_directory(prefix, "basal_arr2_hmr", plot_root=self.root)
        self.assertFalse(self.root.exists())

    def test_file_at_the_new_destination_is_reported(self):
        destination = self.root / "temp_models" / "basal_arr2_hmr" / PREFIX
        destination.parent.mkdir(parents=True)
        destination.write_text("occupied")
        with self.assertRaisesRegex(NotADirectoryError, "not a directory"):
            resolve_run_directory(PREFIX, "basal_arr2_hmr", plot_root=self.root)
        self.assertEqual(destination.read_text(), "occupied")


class TestResolveRunPathCLI(unittest.TestCase):
    def _run(self, root, *args):
        environment = dict(os.environ)
        return subprocess.run(
            [sys.executable, str(CLI), "--model-prefix", PREFIX, *args],
            cwd=root, env=environment, capture_output=True, text=True, check=False,
        )

    def test_cli_defaults_follow_the_current_checkout_working_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = self._run(tmpdir, "--target", "basal_arr3_hmr")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                result.stdout.strip(), f"analysis/temp_models/basal_arr3_hmr/{PREFIX}",
            )
            self.assertEqual(list(Path(tmpdir).iterdir()), [])

    def test_cli_existing_only_is_empty_on_a_missing_run_and_finds_a_collection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = self._run(tmpdir, "--existing-only")
            self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))
            existing = Path(tmpdir) / "analysis" / "temp_models" / "basal_arr2_hmr" / PREFIX
            existing.mkdir(parents=True)
            result = self._run(tmpdir, "--existing-only")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), f"analysis/temp_models/basal_arr2_hmr/{PREFIX}")

    def test_cli_unknown_or_missing_new_target_fails_without_creating_anything(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for args in ((), ("--target", "unknown")):
                with self.subTest(args=args):
                    result = self._run(tmpdir, *args)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("known target", result.stderr)
            self.assertEqual(list(Path(tmpdir).iterdir()), [])

    def test_cli_ambiguity_has_no_stdout_and_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for collection in ("basal_arr2_hmr", "basal_arr3_hmr"):
                (Path(tmpdir) / "analysis" / "temp_models" / collection / PREFIX).mkdir(parents=True)
            result = self._run(tmpdir, "--existing-only")
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertIn("ambiguous", result.stderr)

    def test_cli_honors_configured_roots_without_creating_directories(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "custom-results"
            output = io.StringIO()
            with patch.object(config, "plot_dir", str(root)), redirect_stdout(output):
                resolve_run_path.main(["--model-prefix", PREFIX, "--target", "basal_arr2_hmr"])
            self.assertEqual(output.getvalue().strip(), str(root / "temp_models" / "basal_arr2_hmr" / PREFIX))
            self.assertFalse(root.exists())


if __name__ == "__main__":
    unittest.main()
