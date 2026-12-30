from contextlib import chdir, redirect_stdout
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from ai_arr.core.model_artifacts import (
    ARCHIVE_SCHEMA_VERSION,
    CHECKPOINTS_DIRNAME,
    TRAINING_ARCHIVE_NAME,
    ModelArtifactError,
    discover_checkpoint_prefixes,
    find_loose_model_runs,
    organize_model_run,
    validate_organized_run,
    validate_training_archive,
)
from scripts.model_artifacts import organize_model_runs


class TestModelArtifacts(unittest.TestCase):
    model_prefix = "protein_tae_20260914_100236"
    run_id = "20260914_100236"

    def test_organizer_cli_discovers_analysis_runs_by_default_without_changing_them(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run_dir = root / "analysis" / self.model_prefix
            run_dir.mkdir(parents=True)
            for index in range(2):
                self._write_member(run_dir, index)
            before = {path.name: path.read_bytes() for path in run_dir.iterdir()}
            output = io.StringIO()

            with chdir(root), patch.object(sys, "argv", ["organize_model_runs.py"]), redirect_stdout(output):
                organize_model_runs.main()

            self.assertIn(f"READY analysis/{self.model_prefix}: 2 members", output.getvalue())
            self.assertEqual({path.name: path.read_bytes() for path in run_dir.iterdir()}, before)

    def _write_member(
        self,
        run_dir: Path,
        index: int,
        *,
        ensemble_size: int = 2,
        include_log: bool = True,
    ) -> None:
        (run_dir / f"{self.model_prefix}_{index}.pth").write_bytes(
            f"weights-{index}".encode()
        )
        config = {
            "model_index": index,
            "ensemble_size": ensemble_size,
            "ensemble_run_id": self.run_id,
        }
        (run_dir / f"{self.model_prefix}_{index}.json").write_text(
            json.dumps(config)
        )
        (run_dir / f"protein_loss_curve_{self.run_id}_{index}.png").write_bytes(
            f"png-{index}".encode()
        )
        if include_log:
            (run_dir / f"protein_train_{self.run_id}_{index}.log").write_text(
                f"log-{index}\n"
            )

    def test_organize_run_verifies_and_removes_loose_artifacts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            self._write_member(run_dir, 0)
            self._write_member(run_dir, 1)

            inventory = organize_model_run(run_dir, self.model_prefix)

            self.assertEqual(inventory.member_indices, (0, 1))
            self.assertEqual(validate_organized_run(run_dir, self.model_prefix), (0, 1))
            checkpoint_dir = run_dir / CHECKPOINTS_DIRNAME
            self.assertTrue((checkpoint_dir / f"{self.model_prefix}_0.pth").is_file())
            self.assertTrue((checkpoint_dir / f"{self.model_prefix}_1.json").is_file())
            self.assertFalse((run_dir / f"{self.model_prefix}_0.pth").exists())
            self.assertFalse(
                (run_dir / f"protein_train_{self.run_id}_0.log").exists()
            )

            archive_path = run_dir / TRAINING_ARCHIVE_NAME
            manifest = validate_training_archive(
                archive_path,
                expected_model_prefix=self.model_prefix,
            )
            self.assertEqual(manifest["member_indices"], [0, 1])
            with zipfile.ZipFile(archive_path) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {
                        "manifest.json",
                        f"logs/protein_train_{self.run_id}_0.log",
                        f"logs/protein_train_{self.run_id}_1.log",
                        f"loss_curves/protein_loss_curve_{self.run_id}_0.png",
                        f"loss_curves/protein_loss_curve_{self.run_id}_1.png",
                    },
            )

    def test_shared_serial_log_is_archived(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            self._write_member(run_dir, 0, include_log=False)
            self._write_member(run_dir, 1, include_log=False)
            shared_log = run_dir / f"protein_train_{self.run_id}.log"
            shared_log.write_text("serial training log\n")

            inventory = organize_model_run(run_dir, self.model_prefix)

            self.assertEqual(inventory.log_layout, "shared")
            self.assertFalse(shared_log.exists())
            archive_path = run_dir / TRAINING_ARCHIVE_NAME
            manifest = validate_training_archive(archive_path)
            self.assertEqual(manifest["log_layout"], "shared")
            with zipfile.ZipFile(archive_path) as archive:
                self.assertEqual(
                    [name for name in archive.namelist() if name.startswith("logs/")],
                    [f"logs/protein_train_{self.run_id}.log"],
                )

    def test_missing_loss_curve_is_allowed_and_recorded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            self._write_member(run_dir, 0)
            self._write_member(run_dir, 1)
            (run_dir / f"protein_loss_curve_{self.run_id}_1.png").unlink()

            inventory = organize_model_run(run_dir, self.model_prefix)

            self.assertEqual(
                [path.name for path in inventory.loss_curves],
                [f"protein_loss_curve_{self.run_id}_0.png"],
            )
            archive_path = run_dir / TRAINING_ARCHIVE_NAME
            manifest = validate_training_archive(archive_path)
            self.assertEqual(manifest["loss_curve_indices"], [0])
            with zipfile.ZipFile(archive_path) as archive:
                self.assertIn(
                    f"loss_curves/protein_loss_curve_{self.run_id}_0.png",
                    archive.namelist(),
                )
                self.assertNotIn(
                    f"loss_curves/protein_loss_curve_{self.run_id}_1.png",
                    archive.namelist(),
                )

    def test_mixed_serial_and_indexed_logs_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            self._write_member(run_dir, 0)
            self._write_member(run_dir, 1)
            (run_dir / f"protein_train_{self.run_id}.log").write_text("serial log\n")

            with self.assertRaisesRegex(ModelArtifactError, "mix serial and array"):
                organize_model_run(run_dir, self.model_prefix)

    def test_missing_training_artifact_fails_before_changes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            self._write_member(run_dir, 0)
            self._write_member(run_dir, 1, include_log=False)

            with self.assertRaisesRegex(ModelArtifactError, "training logs"):
                organize_model_run(run_dir, self.model_prefix)

            self.assertTrue((run_dir / f"{self.model_prefix}_0.pth").is_file())
            self.assertFalse((run_dir / CHECKPOINTS_DIRNAME).exists())
            self.assertFalse((run_dir / TRAINING_ARCHIVE_NAME).exists())

    def test_mismatched_checkpoint_pair_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            self._write_member(run_dir, 0)
            self._write_member(run_dir, 1)
            (run_dir / f"{self.model_prefix}_1.json").unlink()

            with self.assertRaisesRegex(ModelArtifactError, "not paired"):
                organize_model_run(run_dir, self.model_prefix)

    def test_discovery_requires_new_layout(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            self._write_member(run_dir, 0)
            self._write_member(run_dir, 1)
            base_prefix = run_dir / self.model_prefix

            with self.assertRaisesRegex(FileNotFoundError, "checkpoint directory"):
                discover_checkpoint_prefixes(base_prefix)

            organize_model_run(run_dir, self.model_prefix)
            prefixes = discover_checkpoint_prefixes(base_prefix)
            self.assertEqual(
                [Path(prefix).name for prefix in prefixes],
                [f"{self.model_prefix}_0", f"{self.model_prefix}_1"],
            )

    def test_corrupt_training_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            archive_path = Path(tmpdir) / TRAINING_ARCHIVE_NAME
            archive_path.write_bytes(b"not a zip archive")

            with self.assertRaisesRegex(ModelArtifactError, "Cannot read"):
                validate_training_archive(archive_path)

    def test_archive_without_loss_curve_metadata_remains_valid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            archive_path = Path(tmpdir) / TRAINING_ARCHIVE_NAME
            manifest = {
                "schema_version": ARCHIVE_SCHEMA_VERSION,
                "model_prefix": self.model_prefix,
                "run_id": self.run_id,
                "member_indices": [0],
                "log_layout": "indexed",
            }
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("manifest.json", json.dumps(manifest))
                archive.writestr(
                    f"logs/protein_train_{self.run_id}_0.log",
                    "training log\n",
                )
                archive.writestr(
                    f"loss_curves/protein_loss_curve_{self.run_id}_0.png",
                    b"png",
                )

            self.assertEqual(validate_training_archive(archive_path), manifest)

    def test_find_loose_runs_skips_nested_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            loose = root / "loose"
            loose.mkdir()
            self._write_member(loose, 0)
            self._write_member(loose, 1)
            organized = root / "organized"
            organized.mkdir()
            self._write_member(organized, 0)
            self._write_member(organized, 1)
            organize_model_run(organized, self.model_prefix)

            self.assertEqual(
                find_loose_model_runs(root),
                [(loose, self.model_prefix)],
            )


if __name__ == "__main__":
    unittest.main()
