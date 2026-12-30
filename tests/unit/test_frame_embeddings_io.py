import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ai_arr.utils.utils_tae import (
    extract_and_save_frame_embeddings,
    load_embeddings_from_csv,
    save_embeddings_to_csv,
)


class TestFrameEmbeddingsIO(unittest.TestCase):
    def setUp(self):
        self.embeddings = np.array(
            [
                [0.12345679, -0.25, 1.5],
                [2.75, 1.0 / 3.0, -4.125],
            ],
            dtype=np.float32,
        )
        self.trajs = [37, 42]
        self.frames = [1000, 2000]

    def test_csv_gz_round_trip_preserves_float32_values_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "embeddings.csv.gz"
            save_embeddings_to_csv(
                self.embeddings,
                self.trajs,
                self.frames,
                filename=path,
            )

            self.assertEqual(path.read_bytes()[:2], b"\x1f\x8b")
            with gzip.open(path, "rt") as stream:
                self.assertEqual(stream.readline().strip(), "0,1,2,traj,frame")

            loaded, metadata = load_embeddings_from_csv(path)

            np.testing.assert_array_equal(loaded.astype(np.float32), self.embeddings)
            self.assertEqual(
                metadata,
                [
                    {"traj": 37, "frame": 1000},
                    {"traj": 42, "frame": 2000},
                ],
            )

    def test_csv_gz_output_is_reproducible(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "embeddings.csv.gz"
            save_embeddings_to_csv(self.embeddings, self.trajs, self.frames, path)
            first_write = path.read_bytes()

            save_embeddings_to_csv(self.embeddings, self.trajs, self.frames, path)

            self.assertEqual(path.read_bytes(), first_write)

    @patch("ai_arr.utils.utils_tae.extract_frame_embeddings")
    def test_extract_writes_only_compressed_csv(self, extract_mock):
        extract_mock.return_value = (
            list(self.embeddings),
            self.trajs,
            self.frames,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = Path(tmpdir) / "model"
            returned, trajs, frames = extract_and_save_frame_embeddings(
                model=object(),
                dataset=object(),
                model_path_prefix=prefix,
            )

            self.assertTrue(Path(f"{prefix}_frame_embeddings.csv.gz").is_file())
            self.assertFalse(Path(f"{prefix}_frame_embeddings.csv").exists())
            self.assertFalse(Path(f"{prefix}_frame_embeddings.npy").exists())
            np.testing.assert_array_equal(returned, self.embeddings)
            self.assertEqual(trajs, self.trajs)
            self.assertEqual(frames, self.frames)


if __name__ == "__main__":
    unittest.main()
