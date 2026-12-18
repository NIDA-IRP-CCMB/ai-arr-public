import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from ai_arr.clustering.diagnostic_archive import (
    LEGACY_ARCHIVE_SUFFIX,
    MANIFEST_NAME,
    SCAN_STAGE,
    STABILITY_STAGE,
    archive_completed_clustering,
    archive_path,
    preserve_archives_for_rescan,
)

MODEL = "protein_tae_test"
STABILITY_OUTPUT_SUFFIXES = (
    "_umap_hdbscan_stability_runs.csv",
    "_umap_hdbscan_stability_summary.csv",
    "_umap_hdbscan_stability_labels.npz",
    "_umap_hdbscan_robust_best_params.csv",
    "_umap_hdbscan_robust_candidate.npz",
    "_umap_robust_cluster_assignments.csv",
)


def _write(path: Path, text="content\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _digests(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def _members(archive: Path) -> dict[str, str]:
    with tarfile.open(archive, "r:gz") as handle:
        return {
            member.name: hashlib.sha256(handle.extractfile(member).read()).hexdigest()
            for member in handle.getmembers()
            if member.isfile() and member.name != MANIFEST_NAME
        }


def _write_legacy_archive(prefix: Path, files: dict[str, str]) -> None:
    """Write a schema-1 diagnostics archive as the previous code did."""
    records = []
    payloads = {}
    for name, text in files.items():
        data = text.encode("utf-8")
        payloads[name] = data
        records.append({
            "path": name,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    manifest = json.dumps({"schema_version": 1, "files": records}).encode("utf-8")
    with tarfile.open(f"{prefix}{LEGACY_ARCHIVE_SUFFIX}", "w:gz") as archive:
        for name, data in {**payloads, MANIFEST_NAME: manifest}.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


class TestClusteringStageArchives(unittest.TestCase):
    @staticmethod
    def _completed_prefix(root: Path) -> Path:
        prefix = root / MODEL
        for suffix in (
            "_umap_hdbscan_full_params.csv",
            "_umap_hdbscan_best_params.csv",
            "_umap_cluster_assignments.csv",
            "_frame_embeddings.csv.gz",
        ):
            _write(Path(f"{prefix}{suffix}"), "value\n1\n")
        _write(Path(f"{prefix}_umap_hdbscan_full_params.json"), "{}\n")
        return prefix

    @staticmethod
    def _scan_files(root: Path) -> list[Path]:
        return [
            _write(root / "clustering_array" / "manifest.json"),
            _write(root / "clustering_array" / "shard_000" / "results.csv"),
            _write(root / "clustering_array" / "shard_000" / "timings.csv"),
            _write(root / "clustering_array_round_1" / "prior_round_results.csv"),
            _write(root / "clustering_recovery" / "timings.csv"),
            _write(root / f"{MODEL}_cluster_frame_embedding_scan_000.log"),
            _write(root / "legacy_grid" / f"{MODEL}_cluster_frame_embedding.log"),
            _write(root / f"{MODEL}_generate_frame_embedding.log"),
            _write(root / f"{MODEL}_clustering_archive.log"),
            _write(root / "slurm" / "scan_12_0.out"),
            _write(root / "slurm" / "finalize_13.err"),
            _write(root / "slurm" / "resources_12_0.tsv"),
            _write(root / "slurm" / "resources_13_finalize.tsv"),
        ]

    @staticmethod
    def _stability_files(root: Path) -> list[Path]:
        return [
            _write(root / "clustering_stability" / "manifest.json"),
            _write(root / "clustering_stability" / "shortlist.csv"),
            _write(root / "clustering_stability" / "shard_000" / "runs.csv"),
            _write(root / "clustering_stability" / "shard_000" / "labels.npz"),
            _write(root / "clustering_stability" / "shard_000" / "timings.csv"),
            _write(root / "clustering_stability" / "timings.csv.partial"),
            _write(root / f"{MODEL}_cluster_frame_embedding_stability-shard_000.log"),
            _write(root / "slurm" / "stability_shard_77_0.out"),
            _write(root / "slurm" / "stability_final_78.err"),
            _write(root / "slurm" / "resources_77_stability-shard_0.tsv"),
            _write(root / "slurm" / "resources_78_stability-finalize.tsv"),
            # Older shard samples carry only the array ID of the stability array.
            _write(root / "slurm" / "resources_77_1.tsv"),
        ]

    @staticmethod
    def _complete_stability(prefix: Path) -> list[Path]:
        return [_write(Path(f"{prefix}{suffix}")) for suffix in STABILITY_OUTPUT_SUFFIXES]

    def test_archives_each_completed_stage_and_keeps_final_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._completed_prefix(root)
            scan = self._scan_files(root)
            stability = self._stability_files(root)
            outputs = self._complete_stability(prefix)
            module_log = _write(root / "slurm" / "identify_modules_456.out")
            checkpoint = _write(root / "checkpoints" / "model.pt")
            before = _digests(root)

            results = archive_completed_clustering(prefix)

            self.assertEqual(
                {result.stage: result.archived_new_files for result in results},
                {SCAN_STAGE: len(scan), STABILITY_STAGE: len(stability)},
            )
            for stage, files in ((SCAN_STAGE, scan), (STABILITY_STAGE, stability)):
                members = _members(archive_path(prefix, stage))
                expected = {path.relative_to(root).as_posix() for path in files}
                self.assertEqual(set(members), expected)
                for name, digest in members.items():
                    self.assertEqual(digest, before[name], name)
            for path in scan + stability:
                self.assertFalse(path.exists(), path)
            for directory in (
                    "clustering_array",
                    "clustering_array_round_1",
                    "clustering_recovery",
                    "clustering_stability",
                    "legacy_grid",
            ):
                self.assertFalse((root / directory).exists(), directory)
            for path in outputs + [module_log, checkpoint]:
                self.assertTrue(path.is_file(), path)
            self.assertTrue(Path(f"{prefix}_frame_embeddings.csv.gz").is_file())

    def test_incomplete_stability_keeps_its_live_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._completed_prefix(root)
            scan = self._scan_files(root)
            stability = self._stability_files(root)

            results = archive_completed_clustering(prefix)

            self.assertEqual([result.stage for result in results], [SCAN_STAGE])
            self.assertFalse(archive_path(prefix, STABILITY_STAGE).exists())
            self.assertTrue(all(path.is_file() for path in stability))
            self.assertFalse(any(path.exists() for path in scan))
            self.assertNotIn(
                "slurm/resources_77_1.tsv",
                _members(archive_path(prefix, SCAN_STAGE)),
            )

    def test_skips_the_calling_jobs_live_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._completed_prefix(root)
            self._scan_files(root)
            self._stability_files(root)
            self._complete_stability(prefix)

            archive_completed_clustering(prefix, live_job_id="78")

            self.assertTrue((root / "slurm" / "stability_final_78.err").is_file())
            self.assertTrue((root / "slurm" / "resources_78_stability-finalize.tsv").is_file())
            self.assertFalse((root / "slurm" / "stability_shard_77_0.out").exists())

            archive_completed_clustering(prefix)
            self.assertFalse((root / "slurm").exists())
            self.assertIn(
                "slurm/stability_final_78.err",
                _members(archive_path(prefix, STABILITY_STAGE)),
            )

    def test_rerun_merges_new_files_into_existing_archives(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._completed_prefix(root)
            first = _write(root / f"{MODEL}_cluster_frame_embedding_prepare.log")
            archive_completed_clustering(prefix)
            second = _write(root / f"{MODEL}_cluster_frame_embedding_finalize.log")

            (result,) = archive_completed_clustering(prefix)

            self.assertEqual(result.file_count, 2)
            self.assertEqual(result.archived_new_files, 1)
            self.assertEqual(
                set(_members(result.archive_path)),
                {first.name, second.name},
            )

    def test_splits_a_legacy_diagnostics_archive_into_stage_archives(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._completed_prefix(root)
            self._complete_stability(prefix)
            legacy = {
                f"{MODEL}_cluster_frame_embedding_finalize.log": "broad log\n",
                "clustering_array/shard_000/timings.csv": "broad timing\n",
                "slurm/scan_12_0.out": "scan output\n",
                "slurm/resources_12_0.tsv": "scan resources\n",
                f"{MODEL}_cluster_frame_embedding_stability-shard_000.log": "shard log\n",
                "clustering_stability/shard_000/timings.csv": "shard timing\n",
                "slurm/stability_shard_77_0.out": "shard output\n",
                "slurm/resources_77_0.tsv": "shard resources\n",
            }
            _write_legacy_archive(prefix, legacy)
            _write(root / "clustering_stability" / "shard_000" / "runs.csv", "runs\n")

            archive_completed_clustering(prefix)

            self.assertFalse(Path(f"{prefix}{LEGACY_ARCHIVE_SUFFIX}").exists())
            scan = _members(archive_path(prefix, SCAN_STAGE))
            stability = _members(archive_path(prefix, STABILITY_STAGE))
            expected = {
                name: hashlib.sha256(text.encode("utf-8")).hexdigest()
                for name, text in legacy.items()
            }
            self.assertEqual(
                scan,
                {name: digest for name, digest in expected.items()
                 if "stability" not in name and "_77_" not in name},
            )
            self.assertEqual(
                {name: digest for name, digest in stability.items()
                 if name != "clustering_stability/shard_000/runs.csv"},
                {name: digest for name, digest in expected.items()
                 if "stability" in name or "_77_" in name},
            )
            self.assertIn("clustering_stability/shard_000/runs.csv", stability)

    def test_removes_working_directories_left_empty_before_archiving(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._completed_prefix(root)
            self._scan_files(root)
            # A recovered candidate pruned before archiving leaves its group directory.
            (root / "clustering_recovery" / "group_3_10").mkdir(parents=True)
            unrelated = root / "notes"
            unrelated.mkdir()

            archive_completed_clustering(prefix)

            self.assertFalse((root / "clustering_recovery").exists())
            self.assertFalse(any(root.glob("clustering_array*")))
            # Directories that are not clustering working directories stay.
            self.assertTrue(unrelated.is_dir())

    def test_completed_run_without_working_files_gets_manifest_only_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._completed_prefix(root)

            (result,) = archive_completed_clustering(prefix)

            self.assertEqual(result.file_count, 0)
            with tarfile.open(result.archive_path, "r:gz") as archive:
                self.assertEqual(archive.getnames(), [MANIFEST_NAME])

    def test_rejects_unfinished_scans(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._completed_prefix(root)
            grid_path = Path(f"{prefix}_umap_hdbscan_full_params.json")
            for metadata, message in (
                    ({"schema_version": 2, "status": "exhausted",
                      "selected_round": 2, "finalized_selected_round": 1},
                     "selected round"),
                    ({"schema_version": 2, "status": "prepared",
                      "selected_round": 1, "finalized_selected_round": 1},
                     "prepared or running"),
            ):
                with self.subTest(status=metadata["status"]):
                    grid_path.write_text(
                        json.dumps({"_boundary_expansion": metadata}),
                        encoding="utf-8",
                    )
                    working = _write(root / "clustering_array" / "manifest.json")
                    with self.assertRaisesRegex(ValueError, message):
                        archive_completed_clustering(prefix)
                    self.assertTrue(working.is_file())

    @staticmethod
    def _no_eligible_prefix(root: Path) -> Path:
        """A rescanned run whose new search selected nothing."""
        prefix = TestClusteringStageArchives._completed_prefix(root)
        Path(f"{prefix}_umap_hdbscan_full_params.json").write_text(
            json.dumps({"_boundary_expansion": {
                "schema_version": 2,
                "status": "no_eligible",
                "selected_round": None,
                "finalized_selected_round": None,
                "no_eligible_configuration": {"considered_rows": 2},
            }}),
            encoding="utf-8",
        )
        _write(root / f"{MODEL}_clustering_scan.pre-rescan-20261001T171733Z.tar.gz")
        return prefix

    def test_search_without_winner_preserves_superseded_selection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._no_eligible_prefix(root)
            stale = [
                Path(f"{prefix}_umap_hdbscan_best_params.csv"),
                Path(f"{prefix}_umap_cluster_assignments.csv"),
            ]
            stale_digests = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in stale
            }
            scan_files = self._scan_files(root)

            (result,) = archive_completed_clustering(prefix)

            preserved = root / f"{MODEL}_clustering_results.pre-rescan-20261001T171733Z.tar.gz"
            self.assertEqual(_members(preserved), stale_digests)
            self.assertFalse(any(path.exists() for path in stale))
            self.assertEqual(result.stage, SCAN_STAGE)
            self.assertEqual(result.archived_new_files, len(scan_files))
            self.assertFalse((root / "clustering_array").exists())
            self.assertTrue(Path(f"{prefix}_umap_hdbscan_full_params.csv").is_file())

            # Archiving again is a no-op for the preserved selection.
            archive_completed_clustering(prefix)
            self.assertEqual(_members(preserved), stale_digests)

    def test_search_without_winner_never_replaces_preserved_results(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._no_eligible_prefix(root)
            existing = _write(
                root / f"{MODEL}_clustering_results.pre-rescan-20261001T171733Z.tar.gz",
                "earlier\n",
            )
            working = _write(root / "clustering_array" / "manifest.json")

            with self.assertRaisesRegex(FileExistsError, "preserved clustering results"):
                archive_completed_clustering(prefix)

            self.assertEqual(existing.read_text(encoding="utf-8"), "earlier\n")
            self.assertTrue(Path(f"{prefix}_umap_cluster_assignments.csv").is_file())
            self.assertTrue(working.is_file())

    def test_search_without_winner_requires_its_scored_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._no_eligible_prefix(root)
            Path(f"{prefix}_umap_hdbscan_full_params.csv").unlink()

            with self.assertRaisesRegex(ValueError, "missing: .*_full_params.csv"):
                archive_completed_clustering(prefix)
            self.assertTrue(Path(f"{prefix}_umap_cluster_assignments.csv").is_file())

    def test_rescan_preserves_existing_archives(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._completed_prefix(root)
            self._scan_files(root)
            archive_completed_clustering(prefix)
            original = _members(archive_path(prefix, SCAN_STAGE))

            preserved = preserve_archives_for_rescan(prefix)

            self.assertEqual(len(preserved), 1)
            self.assertFalse(archive_path(prefix, SCAN_STAGE).exists())
            self.assertRegex(
                preserved[0].name,
                rf"^{MODEL}_clustering_scan\.pre-rescan-\d{{8}}T\d{{6}}Z\.tar\.gz$",
            )
            self.assertEqual(_members(preserved[0]), original)

    def test_extension_preserves_only_the_scan_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prefix = self._completed_prefix(root)
            self._scan_files(root)
            archive_completed_clustering(prefix)
            stability_archive = Path(f"{prefix}_clustering_stability.tar.gz")
            stability_archive.write_bytes(b"robust selection")

            preserved = preserve_archives_for_rescan(prefix, stages=(SCAN_STAGE,))

            self.assertEqual(len(preserved), 1)
            self.assertIn("_clustering_scan.pre-rescan-", preserved[0].name)
            self.assertEqual(stability_archive.read_bytes(), b"robust selection")


if __name__ == "__main__":
    unittest.main()
