import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ai_arr.core.residue_token_cache import (
    ResidueTokenCache,
    source_file_manifest,
)
from ai_arr.core.trajectory_dataset import ResidueTokenDataset


class TestResidueTokenCache(unittest.TestCase):
    @staticmethod
    def _configuration(subset=2):
        return {
            "load_v": True,
            "exclusion": 1,
            "num_residues_subset": subset,
            "subset_for_tokens": True,
            "normalization": "test",
        }

    @staticmethod
    def _arrays(offset=0.0):
        return {
            "normalized_contacts": (
                np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4) + offset
            ),
            "coordinates": (
                np.arange(3 * 4 * 3, dtype=np.float32).reshape(3, 4, 3) + offset
            ),
            "chains": np.array(["B", "B", "B", "V"]),
            "resids": np.array([1, 2, 3, 1]),
        }

    @staticmethod
    def _cache(cache_root, configuration):
        variant = {
            key: configuration[key]
            for key in ("load_v", "exclusion", "num_residues_subset", "subset_for_tokens")
        }
        return ResidueTokenCache(
            cache_root,
            target="v2rpp_arr2dp_hmr",
            source_group="sorted_wrapped",
            replica=37,
            variant_configuration=variant,
        )

    def test_round_trip_uses_target_source_configuration_and_replica_shard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dcd = root / "source.dcd"
            pdb = root / "source.pdb"
            dcd.write_bytes(b"trajectory")
            pdb.write_text("structure\n", encoding="utf-8")
            sources = source_file_manifest((dcd, pdb))
            configuration = self._configuration()
            cache = self._cache(root / "cache", configuration)

            fingerprint = cache.save(
                configuration=configuration,
                source_files=sources,
                **self._arrays(),
            )
            loaded = cache.load(configuration=configuration, source_files=sources)

            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.cache_fingerprint, fingerprint)
            self.assertIsInstance(loaded.normalized_contacts, np.memmap)
            np.testing.assert_array_equal(
                loaded.normalized_contacts,
                self._arrays()["normalized_contacts"],
            )
            np.testing.assert_array_equal(loaded.coordinates, self._arrays()["coordinates"])
            np.testing.assert_array_equal(loaded.chains, self._arrays()["chains"])
            np.testing.assert_array_equal(loaded.resids, self._arrays()["resids"])
            self.assertEqual(
                cache.dataset_dir,
                (
                    root
                    / "cache/v2rpp_arr2dp_hmr/sorted_wrapped/residue_tokens"
                ).resolve(),
            )
            self.assertEqual(cache.replica_dir.name, "rep37")

    def test_configuration_and_source_changes_invalidate_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source.dcd"
            source.write_bytes(b"before")
            sources = source_file_manifest((source,))
            configuration = self._configuration()
            cache = self._cache(root / "cache", configuration)
            cache.save(
                configuration=configuration,
                source_files=sources,
                **self._arrays(),
            )

            changed_configuration = {**configuration, "normalization": "changed"}
            self.assertIsNone(cache.load(
                configuration=changed_configuration,
                source_files=sources,
            ))

            source.write_bytes(b"after-with-different-size")
            self.assertIsNone(cache.load(
                configuration=configuration,
                source_files=source_file_manifest((source,)),
            ))

    def test_corrupt_array_is_a_cache_miss(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            configuration = self._configuration()
            cache = self._cache(root / "cache", configuration)
            cache.save(
                configuration=configuration,
                source_files=[],
                **self._arrays(),
            )
            pointer = json.loads(cache.current_path.read_text(encoding="utf-8"))
            data_path = (
                cache.generations_dir
                / pointer["generation"]
                / "normalized_contacts.npy"
            )
            data_path.write_bytes(b"corrupt")

            self.assertIsNone(cache.load(configuration=configuration, source_files=[]))

    def test_payload_shape_mismatch_is_rejected_before_write(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            configuration = self._configuration()
            cache = self._cache(Path(tmpdir) / "cache", configuration)
            arrays = self._arrays()
            arrays["normalized_contacts"] = np.zeros((3, 2, 5), dtype=np.float32)

            with self.assertRaisesRegex(ValueError, "incompatible shapes"):
                cache.save(
                    configuration=configuration,
                    source_files=[],
                    **arrays,
                )


class TestResidueTokenDatasetCacheIntegration(unittest.TestCase):
    @staticmethod
    def _coordinates(offset=0.0):
        return torch.tensor(
            [
                [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]],
                [[0, 0, 0], [1, 0, 0], [2.5, 0, 0], [3.5, 0, 0]],
                [[0, 0, 0], [1.5, 0, 0], [2.5, 0, 0], [4, 0, 0]],
            ],
            dtype=torch.float32,
        ) + offset

    @staticmethod
    def _loaded_coordinates(offset=0.0):
        return (
            np.array(["B", "B", "B", "V"]),
            np.array([1, 2, 3, 1]),
            TestResidueTokenDatasetCacheIntegration._coordinates(offset),
        )

    def test_second_dataset_reuses_cache_without_raw_processing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source_dir = root / "sorted_wrapped"
            source_dir.mkdir()
            dcd = source_dir / "v2rpp_arr2dp_hmr_rep7_wrapped.dcd"
            pdb = root / "v2rpp_arr2dp_proteinonly.pdb"
            dcd.write_bytes(b"trajectory")
            pdb.write_text("structure\n", encoding="utf-8")
            cache_dir = root / "cache"

            with patch(
                "ai_arr.core.trajectory_dataset.load_coordinates",
                return_value=self._loaded_coordinates(),
            ) as load:
                first = ResidueTokenDataset(
                    str(dcd),
                    str(pdb),
                    exclusion=1,
                    num_residues_subset=2,
                    subset_for_tokens=True,
                    load_v=True,
                    cache_dir=cache_dir,
                )
            self.assertEqual(load.call_count, 1)
            self.assertFalse(first.cache_hit)
            self.assertIsNotNone(first.cache_fingerprint)

            with patch(
                "ai_arr.core.trajectory_dataset.load_coordinates",
                side_effect=AssertionError("raw coordinates must not load on a cache hit"),
            ), patch(
                "ai_arr.core.trajectory_dataset.compute_ca_pairwise_distances",
                side_effect=AssertionError("distances must not recompute on a cache hit"),
            ):
                second = ResidueTokenDataset(
                    str(dcd),
                    str(pdb),
                    exclusion=1,
                    num_residues_subset=2,
                    subset_for_tokens=True,
                    load_v=True,
                    cache_dir=cache_dir,
                )

            self.assertTrue(second.cache_hit)
            self.assertEqual(second.cache_fingerprint, first.cache_fingerprint)
            torch.testing.assert_close(
                torch.stack([item[0] for item in second]),
                torch.stack([item[0] for item in first]),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(second.coordinates, first.coordinates, rtol=0, atol=0)
            self.assertEqual(second[0][1:], first[0][1:])

    def test_parent_rename_and_normalized_target_link_preserve_a_compatible_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "raw" / "v2rpp_arr2dp_hmr" / "analysis" / "sorted_wrapped"
            source.mkdir(parents=True)
            dcd = source / "v2rpp_arr2dp_hmr_rep7_wrapped.dcd"
            pdb = root / "proteinonly.pdb"
            dcd.write_bytes(b"trajectory")
            pdb.write_text("structure\n", encoding="utf-8")
            old = root / "work" / "analysis" / "ai-arr"
            options = dict(exclusion=1, num_residues_subset=2,
                           subset_for_tokens=True, load_v=True)
            with patch("ai_arr.core.trajectory_dataset.load_coordinates",
                       return_value=self._loaded_coordinates()):
                first = ResidueTokenDataset(str(dcd), str(pdb), cache_dir=old / "cache", **options)

            common = root / "work" / "ai-arr"
            old.rename(common)
            raw_link = common / "raw-data"
            raw_link.mkdir()
            (raw_link / "v2rpp_arr2dp_hmr").symlink_to(source.parent, target_is_directory=True)
            linked_dcd = raw_link / "v2rpp_arr2dp_hmr" / "sorted_wrapped" / dcd.name
            self.assertEqual(source_file_manifest((dcd, pdb)),
                             source_file_manifest((linked_dcd, pdb)))
            with (
                patch("ai_arr.core.trajectory_dataset.load_coordinates",
                      side_effect=AssertionError("raw coordinates must not reload")),
                patch("ai_arr.core.trajectory_dataset.compute_ca_pairwise_distances",
                      side_effect=AssertionError("distances must not recompute")),
            ):
                second = ResidueTokenDataset(str(linked_dcd), str(pdb),
                                            cache_dir=common / "cache", **options)
            self.assertTrue(second.cache_hit)
            self.assertEqual(second.cache_fingerprint, first.cache_fingerprint)
            torch.testing.assert_close(second.coordinates, first.coordinates, rtol=0, atol=0)
            torch.testing.assert_close(torch.stack([item[0] for item in second]),
                                       torch.stack([item[0] for item in first]), rtol=0, atol=0)

    def test_rebuild_forces_raw_processing_and_replaces_generation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source_dir = root / "sorted_wrapped"
            source_dir.mkdir()
            dcd = source_dir / "basal_arr2_hmr_rep3_wrapped.dcd"
            pdb = root / "basal_arr2_proteinonly.pdb"
            dcd.write_bytes(b"trajectory")
            pdb.write_text("structure\n", encoding="utf-8")
            cache_dir = root / "cache"

            with patch(
                "ai_arr.core.trajectory_dataset.load_coordinates",
                return_value=self._loaded_coordinates(),
            ):
                first = ResidueTokenDataset(str(dcd), str(pdb), cache_dir=cache_dir)
            with patch(
                "ai_arr.core.trajectory_dataset.load_coordinates",
                return_value=self._loaded_coordinates(offset=2.0),
            ) as load:
                rebuilt = ResidueTokenDataset(
                    str(dcd),
                    str(pdb),
                    cache_dir=cache_dir,
                    rebuild_cache=True,
                )

            self.assertEqual(load.call_count, 1)
            self.assertFalse(rebuilt.cache_hit)
            self.assertEqual(rebuilt.cache_fingerprint, first.cache_fingerprint)
            self.assertFalse(torch.equal(rebuilt.coordinates, first.coordinates))
            current_files = list(cache_dir.rglob("current.json"))
            self.assertEqual(len(current_files), 1)
            pointer = json.loads(current_files[0].read_text(encoding="utf-8"))
            generations = list((current_files[0].parent / "generations").iterdir())
            self.assertEqual([path.name for path in generations], [pointer["generation"]])


if __name__ == "__main__":
    unittest.main()
