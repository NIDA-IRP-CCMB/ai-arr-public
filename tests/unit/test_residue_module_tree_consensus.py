import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ai_arr.residue_modules.analysis import bootstrap_residue_module_consensus
from ai_arr.residue_modules.workflow import save_ensemble_artifact
from scripts.residue_token.reprocess_module_bootstrap import reprocess, variant_suffix


def _block_stack(members=12, seed=3):
    """Members whose attention has nested blocks: 0-11 vs 12-23, each split in half."""
    generator = np.random.default_rng(seed)
    size = 24
    base = np.full((size, size), 0.01)
    for start, stop, weight in ((0, 12, 0.03), (12, 24, 0.03), (0, 6, 0.05), (6, 12, 0.05),
                                (12, 18, 0.05), (18, 24, 0.05)):
        base[start:stop, start:stop] += weight
    stack = base[None] + generator.uniform(0, 0.01, size=(members, size, size))
    return stack / stack.sum(axis=2, keepdims=True)


def _boundaries(labels):
    return {index for index in range(len(labels) - 1) if labels[index] != labels[index + 1]}


class TestTreeConsensus(unittest.TestCase):
    def test_tree_consensus_nests_boundaries_across_counts(self):
        result = bootstrap_residue_module_consensus(
            _block_stack(), module_counts=(2, 3, 4, 5), symmetrize=True, iterations=40, seed=1,
            consensus="tree")
        self.assertEqual(result.consensus, "tree")
        boundaries = [_boundaries(candidate.consensus_labels) for candidate in result.candidates]
        for coarse, fine in zip(boundaries, boundaries[1:]):
            self.assertLessEqual(coarse, fine)
        self.assertEqual(boundaries[0], {11})
        self.assertEqual(boundaries[2], {5, 11, 17})

    def test_both_methods_share_bootstrap_partitions_and_support(self):
        kwargs = dict(module_counts=(2, 4), symmetrize=False, iterations=30, seed=5)
        per_count = bootstrap_residue_module_consensus(_block_stack(), **kwargs)
        tree = bootstrap_residue_module_consensus(_block_stack(), consensus="tree", **kwargs)
        self.assertEqual(per_count.consensus, "per_count")
        for a, b in zip(per_count.candidates, tree.candidates):
            np.testing.assert_array_equal(a.boundary_support, b.boundary_support)
            self.assertEqual(a.silhouette_wins, b.silhouette_wins)

    def test_unknown_consensus_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "consensus must be"):
            bootstrap_residue_module_consensus(_block_stack(), module_counts=(2,), symmetrize=True,
                                               iterations=2, consensus="other")

    def test_reprocessing_script_writes_only_its_own_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run = Path(tmpdir) / "protein_tae_20260101_000000"
            run.mkdir()
            save_ensemble_artifact(run / f"{run.name}_ensemble_mean_raw_attn_data.npz", _block_stack(),
                                   residue_offset=357, symmetrize=False,
                                   member_names=[f"m{i}" for i in range(12)])
            output = reprocess(run, consensus="tree", iterations=20, seed=2, module_counts=(2, 3, 4))
            self.assertEqual(output.name, f"{run.name}_ensemble_module_bootstrap_fixed_boundaries.json")
            self.assertEqual(sorted(path.name for path in run.iterdir()),
                             sorted([output.name, f"{run.name}_ensemble_mean_raw_attn_data.npz"]))
            summary = json.loads(output.read_text())
            self.assertEqual((summary["consensus"], summary["local_correction"]), ("tree", "none"))
            self.assertEqual(summary["member_count"], 12)
            asymmetric = summary["modes"]["asymmetric"]
            self.assertEqual([c["n_modules"] for c in asymmetric["candidates"]], [2, 3, 4])
            first = [b["after_residue"] for b in asymmetric["candidates"][0]["boundary_support"]
                     if b["in_consensus"]]
            self.assertEqual(first, [368])  # residue_offset 357 + index 11


class TestLocalCorrection(unittest.TestCase):
    def test_exclude_zeroes_the_band_and_observed_expected_flattens_the_trend(self):
        from ai_arr.residue_modules.analysis import correct_local_attention
        n = 8
        separation = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        trend = 1.0 / (1.0 + separation)  # attention falling with sequence separation only
        excluded = correct_local_attention(trend, local_correction="exclude", exclude_width=1)
        self.assertTrue(np.all(excluded[separation <= 1] == 0))
        np.testing.assert_array_equal(excluded[separation > 1], trend[separation > 1])
        np.testing.assert_allclose(correct_local_attention(trend, local_correction="observed_expected", exponent=1.0),
                                   1.0)
        np.testing.assert_array_equal(correct_local_attention(trend, local_correction="observed_expected"),
                                      trend)  # the default exponent 0 leaves the matrix unchanged
        np.testing.assert_array_equal(correct_local_attention(trend), trend)
        with self.assertRaisesRegex(ValueError, "local_correction must be"):
            correct_local_attention(trend, local_correction="other")
        np.testing.assert_allclose(correct_local_attention(trend, local_correction="observed_expected", exponent=0.0),
                                   trend)
        np.testing.assert_allclose(correct_local_attention(trend, local_correction="observed_expected", exponent=0.5),
                                   np.sqrt(trend))  # trend / trend ** 0.5
        with self.assertRaisesRegex(ValueError, "exponent"):
            correct_local_attention(trend, local_correction="observed_expected", exponent=1.5)
        diagonal_only = correct_local_attention(np.eye(n), local_correction="observed_expected", exponent=1.0)
        np.testing.assert_array_equal(diagonal_only, np.eye(n))  # all-zero separations stay zero
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            correct_local_attention(-trend, local_correction="observed_expected")
        with self.assertRaisesRegex(ValueError, "exclude_width"):
            correct_local_attention(trend, local_correction="exclude", exclude_width=-1)

    def test_observed_expected_keeps_blocks_under_a_strong_sequence_trend(self):
        n = 24
        separation = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        attention = 0.02 + 0.4 * np.exp(-separation / 3.0)  # strong local band
        attention[0:8, 0:8] += 0.01  # weak modules 0-7 and 8-23
        attention[8:24, 8:24] += 0.01
        result = bootstrap_residue_module_consensus(
            np.repeat(attention[None], 4, axis=0), module_counts=(2,), symmetrize=False, iterations=4,
            local_correction="observed_expected", exponent=1.0)
        self.assertEqual(_boundaries(result.candidates[0].consensus_labels), {7})

    def test_variant_names(self):
        self.assertEqual(variant_suffix("tree", "none"), "_ensemble_module_bootstrap_fixed_boundaries.json")
        self.assertEqual(variant_suffix("per_count", "exclude", 2), "_ensemble_module_bootstrap_exclude2.json")
        self.assertEqual(variant_suffix("per_count", "observed_expected"),
                         "_ensemble_module_bootstrap_observed_expected.json")
        self.assertEqual(variant_suffix("per_count", "observed_expected", exponent=0.5),
                         "_ensemble_module_bootstrap_observed_expected_a0.50.json")
        with self.assertRaisesRegex(ValueError, "standard variant"):
            variant_suffix("per_count", "none")


if __name__ == "__main__":
    unittest.main()
