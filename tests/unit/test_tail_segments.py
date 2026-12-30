import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_arr.residue_modules.segments import derive_segments, segment_label, tail_segments


class TestDeriveSegments(unittest.TestCase):
    def test_active_observed_expected_partition(self):
        # 10 modules: 357 | 358-362 | 363-364 | 365-368 | 369-372 | 373-387 | 388-399 | 400-408 | 409-414 | 415-418
        segments = derive_segments([357, 362, 364, 368, 372, 387, 399, 408, 414], 357, 418, hinge_end=362)
        self.assertEqual(segments, [(363, 372), (373, 387), (388, 399), (400, 408), (409, 418)])

    def test_basal_observed_expected_partition(self):
        # 8 modules: 357 | 358-359 | 360-379 | 380-381 | 382-387 | 388-395 | 396-405 | 406-418
        segments = derive_segments([357, 359, 379, 381, 387, 395, 405], 357, 418, hinge_end=359)
        self.assertEqual(segments, [(360, 379), (380, 395), (396, 405), (406, 418)])

    def test_dropped_boundary_joins_its_modules_before_merging(self):
        segments = derive_segments([357, 359, 379, 381, 387, 395, 405], 357, 418, hinge_end=359, dropped=(379,))
        self.assertEqual(segments, [(360, 381), (382, 395), (396, 405), (406, 418)])
        with self.assertRaisesRegex(ValueError, "dropped boundaries"):
            derive_segments([359, 381], 357, 418, hinge_end=359, dropped=(379,))

    def test_short_modules_never_merge_into_the_hinge(self):
        segments = derive_segments([362, 364, 380], 357, 418, hinge_end=362)
        self.assertEqual(segments[0], (363, 380))

    def test_hinge_end_must_be_a_boundary(self):
        with self.assertRaisesRegex(ValueError, "not a boundary"):
            derive_segments([357, 364], 357, 418, hinge_end=362)

    def test_boundaries_outside_the_tail_fail(self):
        with self.assertRaisesRegex(ValueError, "boundaries must lie"):
            derive_segments([418], 357, 418, hinge_end=418)

    def test_tail_segments_reads_the_selected_candidate(self):
        support = [{"after_residue": r, "support": 0.5, "in_consensus": r in (359, 381, 402)}
                   for r in range(357, 418)]
        document = {"modes": {"asymmetric": {"selected_n_modules": 4, "candidates": [
            {"n_modules": 4, "boundary_support": support}]}}}
        self.assertEqual(tail_segments(document, hinge=(357, 359)), [(360, 381), (382, 402), (403, 418)])
        with self.assertRaisesRegex(ValueError, "must start"):
            tail_segments(document, hinge=(358, 359))

    def test_tail_segments_of_a_shorter_tail(self):
        # Synthetic partition with short modules next to the hinge and between longer modules.
        support = [{"after_residue": r, "support": 0.5, "in_consensus": r in (351, 355, 369, 390, 393)}
                   for r in range(350, 409)]
        document = {"modes": {"asymmetric": {"selected_n_modules": 6, "candidates": [
            {"n_modules": 6, "boundary_support": support}]}}}
        self.assertEqual(tail_segments(document, hinge=(350, 351), tail=(350, 409)),
                         [(352, 369), (370, 390), (391, 409)])
        with self.assertRaisesRegex(ValueError, "must start at residue 350"):
            tail_segments(document, hinge=(357, 359), tail=(350, 409))

    def test_segment_labels(self):
        self.assertEqual([segment_label(k) for k in ("proximal", "middleI", "middleII", "distalI", "distalII")],
                         ["proximal", "middle-I", "middle-II", "distal-I", "distal-II"])


class TestWriteTailSegments(unittest.TestCase):
    def test_shorter_tail_profile_uses_its_own_residue_numbers(self):
        from scripts.residue_token import write_tail_segments

        # Synthetic modules with two equally spaced internal boundaries.
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            support = [{"after_residue": r, "support": 0.5, "in_consensus": r in (350, 370, 390)}
                       for r in range(350, 409)]
            summary = {"attention_cap": 0.06, "bootstrap_iterations": 1000, "bootstrap_seed": 42,
                       "member_count": 3, "modes": {"asymmetric": {"selected_n_modules": 4,
                           "candidates": [{"n_modules": 4, "boundary_support": support}]}}}
            (run / f"{run.name}_summary.json").write_text(json.dumps(summary))
            args = ["write_tail_segments.py", "--run-dir", folder, "--state", "basal_arr3",
                    "--names", "proximal", "middle", "distal", "--summary", "summary.json", "--members", "3"]
            with patch.object(sys, "argv", args):
                write_tail_segments.main()
            self.assertEqual(json.loads((run / f"{run.name}_cres_ranges.json").read_text()), {
                "all": "350 to 409", "proximal": "351 to 370", "middle": "371 to 390", "distal": "391 to 409"})

    def test_command_accepts_the_expected_ensemble_size(self):
        from scripts.residue_token import write_tail_segments

        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            summary = {"attention_cap": 0.06, "bootstrap_iterations": 1000, "bootstrap_seed": 42,
                       "member_count": 3, "modes": {"asymmetric": {"selected_n_modules": 2, "candidates": [
                           {"n_modules": 2, "boundary_support": [{"after_residue": 362, "in_consensus": True}]}]}}}
            (run / f"{run.name}_summary.json").write_text(json.dumps(summary))
            args = ["write_tail_segments.py", "--run-dir", folder, "--state", "active", "--names", "tail",
                    "--summary", "summary.json"]
            with patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "expected 66"):
                write_tail_segments.main()
            with patch.object(sys, "argv", args + ["--members", "3"]):
                write_tail_segments.main()
            self.assertEqual(json.loads((run / f"{run.name}_cres_ranges.json").read_text())["tail"], "363 to 418")

    def test_writes_ranges_and_refuses_to_replace_silently(self):
        from scripts.residue_token.write_tail_segments import write

        support = [{"after_residue": r, "support": 0.5, "in_consensus": r in (359, 381, 402)}
                   for r in range(357, 418)]
        document = {"attention_cap": 0.06, "bootstrap_iterations": 1000, "bootstrap_seed": 42, "member_count": 66,
                    "modes": {"asymmetric": {"selected_n_modules": 4,
                                             "candidates": [{"n_modules": 4, "boundary_support": support}]}}}
        with tempfile.TemporaryDirectory() as tmpdir:
            run = Path(tmpdir) / "protein_tae_20260101_000000"
            run.mkdir()
            (run / f"{run.name}_summary.json").write_text(json.dumps(document))
            output = write(run, ["proximal", "middle", "distal"], hinge=(357, 359), summary="summary.json")
            self.assertEqual(json.loads(output.read_text()), {
                "all": "357 to 418", "proximal": "360 to 381", "middle": "382 to 402", "distal": "403 to 418"})
            with self.assertRaisesRegex(ValueError, "3 segments"):
                write(run, ["a", "b"], hinge=(357, 359), summary="summary.json")
            output.write_text(json.dumps({"all": "357 to 418"}))
            with self.assertRaises(FileExistsError):
                write(run, ["proximal", "middle", "distal"], hinge=(357, 359), summary="summary.json")
            write(run, ["proximal", "middle", "distal"], hinge=(357, 359), summary="summary.json", replace=True)


if __name__ == "__main__":
    unittest.main()
