import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ai_arr.clustering.polar_core import (assign_groups, cluster_table, clustered_frames, distance_columns,
                                          end_representatives, format_cluster_table, frame_distances, group_cuts, grouped_rmsds,
                                          near_median, read_frame_distances, replica_distances, spearman,
                                          validate_frame_distances)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ACTIVE_PDB = PROJECT_ROOT / "data" / "v2rpp_arr2dp_proteinonly.pdb"
ACTIVE_DCD = PROJECT_ROOT / "tests" / "fixtures" / "v2rpp_arr2dp_hmr_rep43_3frames.dcd"  # three frames
BASAL_PDB = PROJECT_ROOT / "data" / "basal_arr2_proteinonly.pdb"


def _table():
    rows = []
    for group in ("1", "2", "3", "4"):
        for i in range(11):
            rows.append({"group": group, "frames": 10 + i, "middle": float(i), "distalI": float(i),
                         "intact_fraction": 0.0, "disrupted_fraction": 0.5,
                         "median_d26_A": 5.0, "median_d297_A": 5.0})
    table = pd.DataFrame(rows)
    table["group"] = pd.Categorical(table.group, categories=["1", "2", "3", "4"])
    return table


class PolarCoreTest(unittest.TestCase):
    def test_cuts_are_mean_and_one_standard_deviation(self):
        fractions = pd.Series([0.0, 0.25, 0.5, 0.75, 1.0])
        sd = float(np.std(fractions))
        self.assertEqual(group_cuts(fractions), (0.5 - sd, 0.5, 0.5 + sd))
        groups = assign_groups(fractions, group_cuts(fractions))
        self.assertEqual(list(groups.astype(str)), ["1", "2", "2", "3", "4"])

    def test_near_median_keeps_the_30th_to_70th_percentiles(self):
        part = _table()[lambda t: t.group == "1"]
        self.assertEqual(list(near_median(part, 0.20).middle), [3.0, 4.0, 5.0, 6.0, 7.0])

    def test_ends_follow_the_bridges_near_the_median(self):
        table = _table()
        table.loc[1, "intact_fraction"] = 0.9   # group 1, middle 1: outside the 30th-70th percentiles
        table.loc[4, "intact_fraction"] = 0.6   # group 1, middle 4: inside
        table.loc[33 + 6, ["disrupted_fraction", "median_d26_A", "median_d297_A"]] = [1.0, 9.0, 9.0]
        table.loc[33 + 5, ["disrupted_fraction", "median_d26_A", "median_d297_A"]] = [1.0, 12.0, 12.0]  # farther
        self.assertEqual(end_representatives(table), {"intact": 4, "disrupted": 38})

    def test_empty_window_is_an_error(self):
        table = _table()
        four = table.index[table.group == "4"]
        table = table.drop(index=four[2:])  # group 4 keeps two clusters, neither at both medians
        table.loc[four[0], ["middle", "distalI"]] = [1.0, 2.0]
        table.loc[four[1], ["middle", "distalI"]] = [2.0, 1.0]
        with self.assertRaises(ValueError):
            end_representatives(table, half_width=0.0)

    def test_spearman_of_a_monotonic_relation_is_one(self):
        table = pd.DataFrame({"disrupted_fraction": [0.1, 0.2, 0.3], "middle": [1.0, 2.0, 5.0]})
        self.assertAlmostEqual(spearman(table, "middle")[0], 1.0)

    def test_figures_group_and_rank_at_saved_fraction_precision(self):
        core = pd.DataFrame({"disrupted_fraction": [0.1001, 0.1004, 0.8, 0.95]}, index=[1, 2, 3, 4])
        rmsd = pd.DataFrame({"middle": [1.0, 2.0, 3.0, 4.0]}, index=[1, 2, 3, 4])
        groups, cuts = grouped_rmsds(core, rmsd, excluded=(4,))
        self.assertEqual(groups.disrupted_fraction.tolist(), [0.1, 0.1, 0.8])
        self.assertEqual(list(groups.index), [1, 2, 3])
        self.assertEqual(cuts, group_cuts(pd.Series([0.1, 0.1, 0.8])))
        self.assertLess(spearman(groups, "middle")[0], 1.0)
        with self.assertRaisesRegex(ValueError, "clusters differ"):
            grouped_rmsds(core, rmsd.iloc[:3])


def _direct_distances(pdb, dcd, frame, arginine, aspartate):
    """Shortest N-O distance of one DCD frame, read with atom selections of that frame."""
    from vmd import atomsel, molecule

    molid = molecule.load("pdb", str(pdb))
    molecule.read(molid, "dcd", str(dcd), waitfor=-1)
    try:
        def xyz(selection):
            atoms = atomsel(f"protein and chain B and {selection}", molid=molid, frame=frame + 1)
            return np.column_stack([atoms.x, atoms.y, atoms.z])

        n = xyz(f"resid {arginine} and resname ARG and name NE NH1 NH2")
        o = xyz(f"resid {aspartate} and resname ASP and name OD1 OD2")
        return float(np.linalg.norm(n[:, None] - o[None], axis=2).min())
    finally:
        molecule.delete(molid)


def _write_basal_trajectory(path, n_frames, shift):
    """A synthetic sorted trajectory of the basal structure in which R393 moves by ``shift`` A along
    x in every frame."""
    from vmd import atomsel, molecule, vmdnumpy

    molid = molecule.load("pdb", str(BASAL_PDB))
    try:
        arginine = np.array(atomsel("protein and chain B and resid 393", molid=molid).index)
        for frame in range(1, n_frames + 1):
            molecule.dupframe(molid, frame - 1)
            vmdnumpy.timestep(molid, frame)[arginine, 0] += shift
        path.parent.mkdir(parents=True, exist_ok=True)
        molecule.write(molid, "dcd", str(path), first=1, last=n_frames)
    finally:
        molecule.delete(molid)


def _clustered(rows):
    return pd.DataFrame(rows, columns=["traj", "frame", "rank"])


class FrameDistanceTest(unittest.TestCase):
    def test_columns_follow_each_target_numbering(self):
        self.assertEqual(distance_columns("basal_arr2_hmr"), ("d26", "d297"))
        self.assertEqual(distance_columns("basal_arr3_hmr"), ("d27", "d298"))
        with self.assertRaises(ValueError):
            distance_columns("v2rpp_arr2dp_hmr")

    def test_replica_distances_read_the_requested_frames(self):
        table = replica_distances(ACTIVE_PDB, ACTIVE_DCD, 43, np.array([1, 2]), 393, (26, 297))
        self.assertEqual(list(table.columns), ["traj", "frame", "d26", "d297"])
        self.assertEqual(table.traj.tolist(), [43, 43])
        self.assertEqual(table.frame.tolist(), [1, 2])
        for row in table.itertuples():
            for resid in (26, 297):
                self.assertAlmostEqual(getattr(row, f"d{resid}"),
                                       _direct_distances(ACTIVE_PDB, ACTIVE_DCD, row.frame, 393, resid), places=5)

    def test_frames_beyond_the_trajectory_are_an_error(self):
        with self.assertRaisesRegex(ValueError, "expected 4"):
            replica_distances(ACTIVE_PDB, ACTIVE_DCD, 43, np.array([0, 3]), 393, (26, 297))

    def test_clustered_frames_leave_out_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "assignments.csv"
            pd.DataFrame({"HDBSCAN": [4, -1, 7, 4], "HDBSCAN_rank": [1, -1, 0, 1], "traj": [37, 37, 38, 38],
                          "frame": [400, 401, 400, 402]}).to_csv(path, index=False)
            frames = clustered_frames(path)
        self.assertEqual(frames[["traj", "frame", "rank"]].values.tolist(), [[37, 400, 1], [38, 400, 0], [38, 402, 1]])

    def test_spawned_replicas_equal_the_direct_computation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for replica, shift in ((37, 0.5), (38, -0.5)):
                _write_basal_trajectory(folder / f"basal_arr2_hmr_rep{replica}_wrapped.dcd", 3, shift)
            clustered = _clustered([(38, 2, 0), (37, 0, 1), (37, 2, 0), (38, 1, 1)])
            paths = {"topology": BASAL_PDB, "trajectory_dir": folder}
            serial = frame_distances(clustered, "basal_arr2_hmr", workers=1, **paths)
            parallel = frame_distances(clustered, "basal_arr2_hmr", workers=2, **paths)
            pd.testing.assert_frame_equal(serial, parallel)
            self.assertEqual(serial[["traj", "frame"]].values.tolist(), [[37, 0], [37, 2], [38, 1], [38, 2]])
            for row in serial.itertuples():
                dcd = folder / f"basal_arr2_hmr_rep{row.traj}_wrapped.dcd"
                self.assertAlmostEqual(row.d26, _direct_distances(BASAL_PDB, dcd, row.frame, 393, 26), places=5)
            self.assertNotEqual(serial.d26.iloc[0], serial.d26.iloc[2])  # the replicas differ

    def test_the_file_round_trips_exactly(self):
        distances = pd.DataFrame({"traj": [37], "frame": [400], "d27": [float(np.float32(4.887353))],
                                  "d298": [float(np.float32(1.0) / np.float32(3.0))]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "distances.csv"
            distances.to_csv(path, index=False)
            pd.testing.assert_frame_equal(read_frame_distances(path, "basal_arr3_hmr"), distances)
            with self.assertRaisesRegex(ValueError, "columns"):
                read_frame_distances(path, "basal_arr2_hmr")
            with self.assertRaises(FileNotFoundError):
                read_frame_distances(Path(tmp) / "absent.csv", "basal_arr3_hmr")

    def test_every_clustered_frame_needs_exactly_one_row(self):
        clustered = _clustered([(37, 400, 0), (37, 401, 1)])
        distances = pd.DataFrame({"traj": [37, 37], "frame": [401, 400], "d26": [5.0, 3.0], "d297": [6.0, 2.0]})
        frames = validate_frame_distances(distances, clustered, "basal_arr2_hmr")
        self.assertEqual(frames.frame.tolist(), [400, 401])  # the clustered order
        self.assertEqual(frames.d26.tolist(), [3.0, 5.0])
        cases = {"missing": distances.iloc[:1],
                 "extra": pd.concat([distances, distances.assign(frame=[402, 403])]),
                 "repeated": pd.concat([distances.iloc[:1], distances.iloc[:1]]),
                 "other frame": distances.assign(frame=[401, 402]),
                 "no distance": distances.assign(d297=[6.0, np.nan])}
        for name, bad in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_frame_distances(bad, clustered, "basal_arr2_hmr")
        with self.assertRaises(ValueError):
            validate_frame_distances(distances.rename(columns={"d26": "d27"}), clustered, "basal_arr2_hmr")


class ClusterTableTest(unittest.TestCase):
    def _frames(self):
        # cluster 0: intact, R393-D27 only, disrupted, disrupted; cluster 1: one frame at the cutoff
        return pd.DataFrame({"traj": [37] * 5, "frame": range(5), "rank": [0, 0, 0, 0, 1],
                             "d27": [3.0, 3.5, 6.0, 8.0, 4.0], "d298": [2.0, 9.0, 5.0, 7.0, 1.0]})

    def _middle(self):
        return pd.DataFrame({"mean_tail_align_A": [1.234, 2.0], "mean_body_align_A": [3.0, 4.5]},
                            index=pd.Index([0, 1], name="cluster"))

    def test_fractions_and_medians_per_cluster(self):
        table = cluster_table(self._frames(), "basal_arr3_hmr", self._middle())
        self.assertEqual(list(table.columns),
                         ["cluster", "frames", "disrupted_fraction", "intact_fraction", "no_d27_fraction",
                          "no_d298_fraction", "median_d27_A", "median_d298_A", "middle_tail_rmsd_A",
                          "middle_body_rmsd_A"])
        first, second = table.iloc[0], table.iloc[1]
        self.assertEqual((first.frames, first.disrupted_fraction, first.intact_fraction), (4, 0.5, 0.25))
        self.assertEqual((first.no_d27_fraction, first.no_d298_fraction), (0.5, 0.75))
        self.assertEqual((first.median_d27_A, first.median_d298_A), (4.75, 6.0))
        self.assertEqual((second.no_d27_fraction, second.no_d298_fraction), (1.0, 0.0))  # 4.0 A is no bridge
        self.assertEqual((first.middle_tail_rmsd_A, second.middle_body_rmsd_A), (1.234, 4.5))

    def test_written_table_keeps_trailing_zeros(self):
        table = cluster_table(self._frames(), "basal_arr3_hmr", self._middle())
        out = format_cluster_table(table)
        self.assertEqual(out.iloc[0].tolist(), [0, 4, "0.500", "0.250", "0.500", "0.750", "4.75", "6.00", "1.23",
                                                "3.00"])

    def test_cluster_without_middle_rmsd_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "middle-segment"):
            cluster_table(self._frames(), "basal_arr3_hmr", self._middle().iloc[:1])

    def test_ends_read_the_target_columns(self):
        table = _table().rename(columns={"median_d26_A": "median_d27_A", "median_d297_A": "median_d298_A"})
        table.loc[33 + 6, ["disrupted_fraction", "median_d27_A", "median_d298_A"]] = [1.0, 9.0, 9.0]
        table.loc[33 + 5, ["disrupted_fraction", "median_d27_A", "median_d298_A"]] = [1.0, 12.0, 12.0]
        self.assertEqual(end_representatives(table, target="basal_arr3_hmr")["disrupted"], 38)
        with self.assertRaises(KeyError):
            end_representatives(table)  # the beta-arrestin 1 columns


if __name__ == "__main__":
    unittest.main()
