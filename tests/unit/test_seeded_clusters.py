import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from scipy.stats import norm

from ai_arr.conf_analysis import seeded_clusters as sc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDB = PROJECT_ROOT / "data" / "v2rpp_arr2dp_proteinonly.pdb"


class Scripted:
    """An RMSD provider whose centroid threshold and frames under it are scripted per call."""

    def __init__(self, frames, thresholds, under):
        self.frames, self.thresholds, self.under = frames, list(thresholds), list(under)
        self.pairwise_calls = 0

    def pairwise(self, members):
        # all off-diagonal values d: row mean d (n-1)/n, ML std d sqrt(n-1)/n
        n = len(members)
        target = self.thresholds[self.pairwise_calls]
        self.pairwise_calls += 1
        d = target * n / (n - 1 + np.sqrt(n - 1)) if n > 1 else 0.0
        return np.full((n, n), d) - np.diag(np.full(n, d))

    def to_frame(self, reference):
        values = np.full(self.frames, 99.0)
        values[sorted(self.under.pop(0))] = 0.0
        return values


class Positions:
    """RMSD of one-dimensional positions: |x_i - x_j|."""

    def __init__(self, x):
        self.x = np.asarray(x, dtype=float)

    def pairwise(self, members):
        x = self.x[members]
        return np.abs(x[:, None] - x[None, :])

    def to_frame(self, reference):
        return np.abs(self.x - self.x[reference])


class ExpansionTest(unittest.TestCase):
    def test_centroid_threshold_is_mean_plus_ml_std_of_the_first_minimal_row(self):
        matrix = Positions([0, 1, 2, 1.5]).pairwise([0, 1, 2, 3])  # rows 1 and 3 tie at 0.625
        row, threshold = sc.centroid_and_threshold(matrix)
        self.assertEqual(row, 1)
        mu, std = norm.fit(matrix[1])
        self.assertEqual(threshold, mu + std)
        with self.assertRaises(ValueError):
            sc.centroid_and_threshold(np.zeros((0, 0)))

    def test_merge_then_stop_without_new_frames(self):
        rmsd = Positions([0, 1, 2, 1.5] + [50] * 6)
        for variant in sc.VARIANTS:
            frames, log = sc.expand_seeds([0, 1, 2], rmsd, 5.0, variant, frames=10)
            self.assertEqual(frames, [0, 1, 2, 3])
            self.assertEqual([e["action"] for e in log], ["merge", "stop: no new frames"])
            self.assertEqual([e["centroid"] for e in log], [1, 1])

    def test_growth_above_forty_percent_halves_the_cap_until_no_new_frames(self):
        rmsd = Positions([0, 1, 2, 1.5, 0.5] + [50] * 5)
        for variant in sc.VARIANTS:
            frames, log = sc.expand_seeds([0, 1, 2], rmsd, 5.0, variant, frames=10)
            self.assertEqual(frames, [0, 1, 2])
            self.assertEqual([e["cap"] for e in log], [5.0, 2.5, 1.25, 0.625, 0.3125])
            self.assertEqual([e["action"] for e in log], ["halve the cap"] * 4 + ["stop: no new frames"])

    def test_uncapped_threshold_above_the_cap_in_the_first_round(self):
        rmsd = Positions([0, 1, 2, 1.5] + [50] * 6)  # uncapped threshold 1.14 above the cap of 1
        frames, log = sc.expand_seeds([0, 1, 2], rmsd, 1.0, "clean", frames=10)
        self.assertEqual(frames, [1, 3])  # the seeds 0 and 2 at RMSD 1 from the centroid are dropped
        self.assertEqual(log[-1]["action"], "stop: replaced by the frames under the cap")
        frames, log = sc.expand_seeds([0, 1, 2], rmsd, 1.0, "statistics", frames=10)
        self.assertEqual(frames, [0, 1, 2, 3])
        self.assertEqual([e["action"] for e in log], ["merge and stop: uncapped threshold above the cap"])

    def test_more_new_frames_than_the_last_merge_halves_the_cap_and_keeps_the_centroid(self):
        seeds = list(range(10))
        under = [seeds + [10, 11], list(range(12)) + [12, 13, 14], list(range(12)) + [12], list(range(13))]
        for variant in sc.VARIANTS:
            rmsd = Scripted(100, [1.0, 1.0, 1.0], [list(u) for u in under])
            frames, log = sc.expand_seeds(seeds, rmsd, 15.0, variant, frames=100)
            self.assertEqual(frames, list(range(13)))
            self.assertEqual([e["action"] for e in log], ["merge", "halve the cap", "merge", "stop: no new frames"])
            self.assertEqual([e["cap"] for e in log], [15.0, 15.0, 7.5, 7.5])
            self.assertEqual(rmsd.pairwise_calls, 3)  # the halving round reuses the set's centroid

    def test_invalid_seeds_and_variant(self):
        rmsd = Positions(range(10))
        for seeds in ([], [2, 1], [1, 1], [10]):
            with self.assertRaises(ValueError):
                sc.expand_seeds(seeds, rmsd, 5.0, "statistics", frames=10)
        with self.assertRaises(ValueError):
            sc.expand_seeds([1], rmsd, 5.0, "other", frames=10)


class SeedTest(unittest.TestCase):
    def test_seed_rule_uses_the_rounded_distance(self):
        self.assertEqual(sc.SEED_CUTOFF, 14.5)  # the contact cutoff of Figure S4
        distances = np.array([14.499, 14.4996, 14.5, 14.5004, 14.501, 30.0])
        self.assertEqual(sc.seed_frames(distances), [0])  # 14.4996 rounds to 14.500, not below 14.5

    def test_dist_format_round_trip(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        path = tmp / "a.dist"
        path.write_text(sc.format_dist(np.array([42.888, 14.6])))
        self.assertEqual(path.read_text(), "1, 42.888\n2, 14.600\n")
        np.testing.assert_array_equal(sc.read_dist(path), [42.888, 14.6])
        path.write_text("2, 1.000\n")
        with self.assertRaises(ValueError):
            sc.read_dist(path)

    def test_each_cluster_keeps_all_seeds_of_its_pair(self):
        pairs = {"374-307": [1, 2], "375-255": [2, 3], "392-244": [2, 3, 4, 5]}
        self.assertEqual(sc.cluster_seeds(pairs), {"cluster1": [1, 2], "cluster2": [2, 3], "cluster3": [2, 3, 4, 5]})
        earlier = {**sc.CLUSTERS, "cluster3": sc.SeededCluster("392-244", (383, 397), exclude_seeds_of=("cluster2",))}
        self.assertEqual(sc.cluster_seeds(pairs, earlier)["cluster3"], [4, 5])  # the mechanism, as before
        self.assertEqual([c.initial_cap for c in sc.CLUSTERS.values()], [15.0, 15.0, 14.0])

    def test_exported_frames_read_the_clean_index(self):
        with tempfile.TemporaryDirectory() as folder:
            sc.write_json(sc.replica_index_file(Path(folder), 47, "clean"),
                          {"cluster1": [1, 2], "cluster2": [3, 4], "cluster3": [2, 4, 5]})
            self.assertEqual(sc.exported_frames(Path(folder), 47)["cluster3"], [2, 4, 5])  # c3 keeps the c2 frames
            with self.assertRaisesRegex(FileNotFoundError, "replica48.index"):
                sc.exported_frames(Path(folder), 48)


class BlockStatisticsTest(unittest.TestCase):
    def test_blocks_offset_and_dropped_last_block(self):
        indices = {"0": [0, 498, 499, 7498, 7499, 7598], "1": [998, 999]}
        cumulative, shares = sc.block_statistics(indices, replicas=range(2))
        self.assertEqual(cumulative.shape, (2, 15))
        np.testing.assert_array_equal(cumulative[0, :3], [2, 3, 3])  # 0 and 498 in block 0, 499 in block 1
        self.assertEqual(cumulative[0, -1], 4)  # 7498 in block 14; 7499 and 7598 (block 15) dropped
        np.testing.assert_array_equal(cumulative[1, :3], [0, 1, 2])  # 998 in block 1, 999 in block 2
        np.testing.assert_allclose(shares[:, 1], [3 / 4, 1 / 4])
        np.testing.assert_allclose(shares.sum(axis=0), 1.0)
        _, shares = sc.block_statistics({"0": [], "1": []}, replicas=range(2))
        self.assertEqual(shares.sum(), 0.0)  # no frames in a block: shares of 0
        with self.assertRaises(ValueError):
            sc.block_statistics({"0": [1]}, replicas=range(2))

    def test_csv_layout(self):
        text = sc.format_block_csv(np.array([[1, 2], [0, 2]]), 3, replicas=range(2))
        self.assertEqual(text, "0, 1.000, 2.000\n1, 0.000, 2.000\n")
        self.assertEqual(sc.format_block_csv(np.array([[0.5, 1 / 3]]), 5, replicas=[7]), "7, 0.50000, 0.33333\n")


class StableResiduesTest(unittest.TestCase):
    def test_ranges_and_mean(self):
        rmsf = [1.0, 2.0, 0.5, 0.6, 0.7, 3.0, 3.0, 3.0, 1.3]
        count, mean, vmd, pymol = sc.stable_residues(rmsf, 1.4)
        self.assertEqual((count, vmd, pymol), (5, "1 to 1 3 to 5 9 to 9", "1:1+3:5+9:9"))
        self.assertAlmostEqual(mean, 4.1 / 5)
        text = sc.format_rmsf(rmsf, count, mean, vmd, pymol).splitlines()
        self.assertEqual(text[0], "1,     1.000")
        self.assertEqual(text[-3:], [pymol, vmd, "count:5, average:   0.82000"])
        with self.assertRaises(ValueError):
            sc.stable_residues([2.0, 3.0], 1.4)


def _rotation(seed):
    q = np.random.default_rng(seed).normal(size=4)
    a, b, c, d = q / np.linalg.norm(q)
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


class GeneratedTrajectoryTest(unittest.TestCase):
    """VMD steps on a trajectory generated from the structure: rigidly moved copies whose tail
    (357-418, or 383-418 for the c3 pair) is placed next to a seed partner residue in some frames."""

    PLACED = {0: (374, 307), 1: (374, 307), 2: (374, 307), 3: (375, 255), 4: (375, 255), 5: (375, 255),
              6: (392, 244), 7: (392, 244), 8: (392, 244)}
    FRAMES = 12

    @classmethod
    def setUpClass(cls):
        from vmd import atomsel, molecule, vmdnumpy

        cls.tmp = Path(tempfile.mkdtemp())
        molid = molecule.load("pdb", str(PDB))
        try:
            ref = vmdnumpy.timestep(molid, 0).astype(np.float64).copy()
            resid = np.array(atomsel("all", molid=molid).resid)
            chain = np.array(atomsel("all", molid=molid).chain)
            tail = (chain == "B") & (resid >= 300)
            ca = {r: int(atomsel(sc.ca_selection(r), molid=molid).index[0]) for r in (374, 375, 392, 307, 255, 244)}
            rng = np.random.default_rng(3)
            cls.reference = ref
            for frame in range(cls.FRAMES):
                coords = ref.copy()
                if frame in cls.PLACED:
                    a, b = cls.PLACED[frame]
                    shift = coords[ca[b]] - coords[ca[a]]
                    shift *= 1 - 8.0 / np.linalg.norm(shift)  # residue a 8 A from residue b
                    coords[tail & (resid >= (383 if a == 392 else 357))] += shift
                coords[tail] += rng.normal(scale=2.0, size=(int(tail.sum()), 3))  # unstable residues 300-418
                coords = coords @ _rotation(frame).T + rng.normal(scale=5.0, size=3)
                molecule.dupframe(molid, 0)
                vmdnumpy.timestep(molid, frame + 1)[:] = coords.astype(np.float32)
            cls.dcd = cls.tmp / "generated.dcd"
            molecule.write(molid, "dcd", str(cls.dcd), first=1, stride=1)
        finally:
            molecule.delete(molid)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def _load(self):
        from vmd import molecule

        molid = molecule.load("pdb", str(PDB))
        molecule.read(molid, "dcd", str(self.dcd), waitfor=-1)
        self.addCleanup(molecule.delete, molid)
        return molid

    def test_distances_seeds_alignment_and_segment_rmsd(self):
        from vmd import atomsel, vmdnumpy

        molid = self._load()
        for pair, frames in (("374-307", [0, 1, 2]), ("375-255", [3, 4, 5]), ("392-244", [6, 7, 8])):
            a, b = sc.SEED_PAIRS[pair]
            distances = sc.ca_distances(molid, (a, b))
            ia, ib = (int(atomsel(sc.ca_selection(r), molid=molid).index[0]) for r in (a, b))
            expected = [np.linalg.norm(vmdnumpy.timestep(molid, f)[ia] - vmdnumpy.timestep(molid, f)[ib])
                        for f in range(1, self.FRAMES + 1)]
            np.testing.assert_allclose(distances, expected, atol=1e-3)
            self.assertEqual(sc.seed_frames(distances), frames)

        record = sc.align_on_stable_body(molid)
        self.assertEqual(record.fitted_on, ["1 to 356", "1 to 299"])  # residues 300-418 move
        self.assertEqual(record.found[-1], "1 to 299")
        body = np.array(atomsel(sc.ca_selection(1, 299), molid=molid).index)
        for frame in range(1, self.FRAMES + 1):
            np.testing.assert_allclose(vmdnumpy.timestep(molid, frame)[body], self.reference[body], atol=1e-3)

        rmsd = sc.SegmentRmsd(molid, (366, 381))
        seg = np.array(atomsel(sc.ca_selection(366, 381), molid=molid).index)
        coords = np.stack([vmdnumpy.timestep(molid, f)[seg].astype(np.float64) for f in range(1, self.FRAMES + 1)])
        expected = np.sqrt(((coords[:, None] - coords[None, :]) ** 2).sum(axis=3).mean(axis=2))
        np.testing.assert_allclose(rmsd.pairwise(list(range(self.FRAMES))), expected, atol=1e-4)
        np.testing.assert_allclose(rmsd.pairwise([4, 1]), expected[np.ix_([4, 1], [4, 1])], atol=1e-4)
        np.testing.assert_allclose(rmsd.to_frame(5), expected[5], atol=1e-4)

    def test_aligned_rmsf_of_the_trajectory_frames(self):
        from vmd import atomsel, molecule, vmdnumpy

        from ai_arr.conf_analysis.tail_rmsf import aligned_rmsf

        residues, rmsf, record = aligned_rmsf(PDB, self.dcd, first_frame=2, expected_frames=self.FRAMES)
        self.assertEqual(record.fitted_on[-1], "1 to 299")
        molid = self._load()  # the expected values: the same alignment, RMSF over frames 3-12 by numpy
        sc.align_on_stable_body(molid)
        ca = np.array(atomsel("all and name CA and chain B", molid=molid).index)
        coords = np.stack([vmdnumpy.timestep(molid, f)[ca].astype(np.float64) for f in range(3, self.FRAMES + 1)])
        self.assertEqual(list(residues), list(atomsel("all and name CA and chain B", molid=molid).resid))
        expected = np.sqrt(((coords - coords.mean(axis=0)) ** 2).sum(axis=2).mean(axis=0))
        np.testing.assert_allclose(rmsf, expected, atol=1e-3)  # trajectory frames only, not the structure
        self.assertLess(rmsf[residues < 300].max(), 1e-3)  # the stable body does not move
        self.assertGreater(rmsf[residues >= 300].min(), 0.5)
        with self.assertRaises(ValueError):  # a trajectory of another length
            aligned_rmsf(PDB, self.dcd, first_frame=2, expected_frames=self.FRAMES + 1)

    def test_basal_tail_rmsf_uses_the_same_rmsf_and_segment_boundaries(self):
        from ai_arr.conf_analysis.tail_rmsf import aligned_rmsf, basal_tail_rmsf

        frames = Mock(structure=PDB, first_frame=2, frames=self.FRAMES)
        frames.trajectory.return_value = self.dcd
        with patch.dict("ai_arr.conf_analysis.tail_rmsf.STATES", {"basal": frames}):
            table, alignment = basal_tail_rmsf()
        frames.trajectory.assert_called_once_with(46)
        residues, rmsf, expected_alignment = aligned_rmsf(PDB, self.dcd, first_frame=2, expected_frames=self.FRAMES)
        selected = (residues >= 357) & (residues <= 418)
        np.testing.assert_array_equal(table.residue, residues[selected])
        np.testing.assert_array_equal(table.rmsf_A, rmsf[selected])
        self.assertEqual(alignment.final_body, expected_alignment.final_body)
        self.assertEqual(table.groupby("segment", sort=False).residue.agg(["min", "max"]).values.tolist(),
                         [[357, 383], [384, 396], [397, 418]])

    def test_process_replica_writes_every_output(self):
        from vmd import molecule

        out = self.tmp / "out"
        summary = sc.process_replica(3, out_dir=out, export=True, dcd=self.dcd, frames=self.FRAMES)
        seeds = json.loads(sc.seed_file(out, 3).read_text())
        self.assertEqual(seeds["cluster1"], [0, 1, 2])
        self.assertEqual(seeds["cluster3"], [6, 7, 8])
        self.assertEqual(sc.read_dist(sc.dist_file(out, "375-255", 3)).shape, (self.FRAMES,))
        rmsf_lines = sc.rmsf_file(out, 3).read_text().splitlines()
        self.assertEqual(len(rmsf_lines), 418 + 3)
        self.assertEqual(rmsf_lines[-2:-1], ["1 to 299"])
        self.assertTrue(rmsf_lines[-1].startswith("count:299, average:"))
        clean = json.loads(sc.replica_index_file(out, 3, "clean").read_text())
        statistics = json.loads(sc.replica_index_file(out, 3, "statistics").read_text())
        for name in sc.CLUSTERS:
            self.assertTrue(set(seeds[name]) <= set(statistics[name]))  # the statistics variant only adds
        self.assertEqual(set(json.loads(sc.expansion_log_file(out, 3, "clean").read_text())), set(sc.CLUSTERS))
        for name, frames in clean.items():
            molid = molecule.load("pdb", str(PDB))
            try:
                molecule.read(molid, "dcd", str(sc.cluster_dcd_file(out, 3, name)), waitfor=-1)
                self.assertEqual(molecule.numframes(molid) - 1, len(frames))
            finally:
                molecule.delete(molid)
            self.assertEqual(summary["exported"][name], len(frames))
        self.assertFalse([p for p in out.rglob(".*.part")])
        with self.assertRaises(ValueError):  # a trajectory of another length
            sc.process_replica(3, out_dir=out, dcd=self.dcd, frames=self.FRAMES + 1)

    def test_distributions_require_every_replica(self):
        out = self.tmp / "partial"
        sc.write_json(sc.seed_file(out, 0), {name: [1] for name in list(sc.SEED_PAIRS) + list(sc.CLUSTERS)})
        sc.write_json(sc.replica_index_file(out, 0, "statistics"), {name: [1, 2] for name in sc.CLUSTERS})
        sc.write_json(sc.replica_index_file(out, 0, "clean"), {name: [1] for name in sc.CLUSTERS})
        with self.assertRaises(FileNotFoundError):
            sc.write_distributions(out)
        written = sc.write_distributions(out, replicas=range(1))  # the clean variant by default
        self.assertEqual(len(written), 6 * 3 + 3 * 2)
        self.assertEqual((out / "cluster1p_15A_acc.csv").read_text(), "0" + ", 1.000" * 15 + "\n")
        sc.write_distributions(out, replicas=range(1), variant="statistics")
        self.assertEqual((out / "cluster1p_15A_acc.csv").read_text(), "0" + ", 2.000" * 15 + "\n")
        with self.assertRaises(ValueError):
            sc.write_distributions(out, replicas=range(1), variant="other")
        self.assertEqual(json.loads((out / "374-307_15A.index").read_text()), {"0": [1]})


if __name__ == "__main__":
    unittest.main()
