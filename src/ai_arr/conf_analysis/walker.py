"""Unsorted (walker) trajectories rebuilt from the sorted trajectories of a replica-exchange run.

A walker moves between the temperatures of the run; at time step t it is frame t of the sorted
trajectory of the temperature it holds. Column 1 of its unsorted history
(``data/<target>/unsorted_history/<target>_rep<walker>.history``, one line per frame) names that
sorted replica. Rebuilding a walker from the wrapped sorted trajectories (``sorted_wrapped``) gives
the same coordinates as wrapping its unsorted trajectory, because both are centered and aligned on
the same main-body backbone per frame (checked for basal walker 143 against the earlier
``unsorted_wrapped`` file, identical in frames 0-2256).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from ai_arr.conf_analysis.crevice_engagement import (
    DISTANCE_COLUMNS,
    MIDDLE_RESIDUES,
    PAIRS,
    TAIL_RESIDUES,
    contact_frequencies,
)
from ai_arr.config import target_v2rpp_arr2dp_hmr as TARGET


def walker_replicas(history_path: str | Path) -> np.ndarray:
    """Sorted replica held by the walker at every frame (column 1 of its unsorted history)."""
    rows = [line.split() for line in Path(history_path).read_text().splitlines() if line.strip()]
    if not rows or any(len(row) < 2 for row in rows):
        raise ValueError(f"{history_path}: not an unsorted history (two or more columns per line)")
    return np.array([int(row[1]) for row in rows])


def write_walker_dcd(*, pdb: str | Path, sorted_dcd: Callable[[int], str | Path], replicas: np.ndarray,
                     output: str | Path, frames=None) -> int:
    """Write the walker's frames ``frames`` (default: all, 0-based, in order) to ``output``.

    ``replicas[t]`` is the sorted replica of frame t and ``sorted_dcd(replica)`` its DCD, which must
    hold at least ``len(replicas)`` frames. The DCD is written to a temporary name and renamed when
    complete. Returns the number of frames written.
    """
    from vmd import molecule

    frames = np.arange(len(replicas)) if frames is None else np.asarray(frames, dtype=int)
    if len(frames) == 0 or frames.min() < 0 or frames.max() >= len(replicas):
        raise ValueError(f"frames must lie within the {len(replicas)} frames of the history")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f".{output.name}.part")
    molid = molecule.load("pdb", str(pdb))
    try:
        checked = {}
        for frame in frames:
            replica = int(replicas[frame])
            path = str(sorted_dcd(replica))
            if replica not in checked:
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"sorted DCD not found: {path}")
                checked[replica] = path
            before = molecule.numframes(molid)
            molecule.read(molid, "dcd", path, first=int(frame), last=int(frame), stride=1, waitfor=-1)
            if molecule.numframes(molid) != before + 1:
                raise ValueError(f"{path}: frame {frame} not read")
        molecule.write(molid, "dcd", str(partial), first=1, stride=1)
    finally:
        molecule.delete(molid)
    os.replace(partial, output)
    return len(frames)


STRIDE = 10
DOMINANT_WALKER_SHARE = 0.9
SAVED_DECIMAL_TOLERANCE_A = 0.000501


def validate_saved_distances(computed: pd.DataFrame, saved: pd.DataFrame, walker: int,
                             expected_frames: int) -> float:
    """Require every saved stride-10 frame, in order, and three-decimal agreement."""
    columns = list(DISTANCE_COLUMNS)
    expected = np.arange(0, expected_frames, STRIDE)
    for label, table in (('computed', computed), ('saved', saved)):
        if table.frame.duplicated().any() or not np.array_equal(table.frame.to_numpy(), expected):
            raise ValueError(f'walker {walker}: {label} stride-frame coverage/order differs from history')
        if not np.isfinite(table[columns].to_numpy()).all():
            raise ValueError(f'walker {walker}: {label} distances contain nonfinite values')
    error = float(np.max(np.abs(computed[columns].to_numpy() - saved[columns].to_numpy())))
    if error > SAVED_DECIMAL_TOLERANCE_A:
        raise ValueError(f'walker {walker}: distance mismatch against the reference CSV ({error} A)')
    return error


def summarize(frames: pd.DataFrame, cluster_rows: pd.DataFrame) -> pd.DataFrame:
    """Summarize the stride-10 population only; exact anchors are separate checks."""
    if (frames.middle_two_loop & ~frames.middle_any_loop).any():
        raise ValueError('two-loop contact must also satisfy one-loop contact')
    rows = []
    for source in cluster_rows.itertuples():
        chosen = frames[(frames.walker == source.walker) & frames.stride_sample &
                        (frames.frame >= source.first_frame)].sort_values('frame')
        if chosen.empty:
            raise ValueError(f'walker {source.walker} a{source.cluster}: no post-cluster stride frames')
        residue_counts = {r: 0 for r in range(MIDDLE_RESIDUES[0], MIDDLE_RESIDUES[1] + 1)}
        for value, hit in zip(chosen.middle_two_loop_residues, chosen.middle_two_loop):
            residues = set(map(int, str(value).split())) if pd.notna(value) else set()
            if bool(residues) != bool(hit) or not residues <= residue_counts.keys():
                raise ValueError('middle two-loop residue list disagrees with contact flag or segment')
            for residue in residues:
                residue_counts[residue] += 1
        best_residue = max(residue_counts, key=residue_counts.get)
        missing = chosen.loc[~chosen.middle_two_loop, 'frame']
        longest_gap = max((sum(1 for _ in group) for hit, group in
                           groupby(chosen.middle_two_loop) if not hit), default=0)
        quarters = np.array_split(chosen.middle_two_loop.to_numpy(), 4)
        temporal = {
            'longest_no_middle_two_loop_run_samples': longest_gap,
            'last_stride_middle_two_loop': bool(chosen.middle_two_loop.iloc[-1]),
            'last_no_middle_two_loop_frame': int(missing.max()) if len(missing) else -1,
            'trailing_middle_two_loop_samples': next(
                (sum(1 for _ in group) if hit else 0
                 for hit, group in groupby(reversed(chosen.middle_two_loop.tolist()))), 0),
        }
        for index, quarter in enumerate(quarters, start=1):
            temporal[f'quarter{index}_samples'] = len(quarter)
            temporal[f'quarter{index}_middle_two_loop_share'] = (
                float(quarter.mean()) if len(quarter) else np.nan)
        rows.append({'walker': int(source.walker), 'cluster': int(source.cluster),
                     'from_cluster_frame': int(source.first_frame),
                     'measured_frames': len(chosen),
                     'middle_two_loop_frames': int(chosen.middle_two_loop.sum()),
                     'middle_two_loop_share': float(chosen.middle_two_loop.mean()),
                     'best_middle_two_loop_residue': best_residue,
                     'best_middle_two_loop_residue_frames': residue_counts[best_residue],
                     'best_middle_two_loop_residue_share': residue_counts[best_residue] / len(chosen),
                     'same_residue_half_frames': residue_counts[best_residue] / len(chosen) >= 0.5,
                     **temporal,
                     'residue392_two_loop_share': float(chosen.residue392_two_loop.mean()),
                     'residue396_two_loop_share': float(chosen.residue396_two_loop.mean()),
                     'd_392_244_max_A': float(chosen.d_392_244.max()),
                     'd_392_244_share_below_17': float((chosen.d_392_244 < 17).mean()),
                     'no_middle_contact_frames': ' '.join(map(str, chosen.loc[~chosen.middle_two_loop, 'frame'])),
                     'middle_any_loop_frames': int(chosen.middle_any_loop.sum()),
                     'middle_any_loop_share': float(chosen.middle_any_loop.mean()),
                     'no_middle_any_loop_contact_frames': ' '.join(map(str, chosen.loc[~chosen.middle_any_loop, 'frame']))})
    return pd.DataFrame(rows)


def add_history_peaks(result: pd.DataFrame, history_dir: Path) -> pd.DataFrame:
    """Read all history rows, not contact-stride samples, for subsequent peak temperatures."""
    result = result.copy()
    peaks = []
    for row in result.itertuples():
        path = history_dir / f'{TARGET}_rep{row.walker}.history'
        values = [line.split() for line in path.read_text().splitlines() if line.strip()]
        if any(len(value) < 5 for value in values):
            raise ValueError(f'{path}: expected temperature and energy columns')
        temperatures = np.array([float(value[2]) for value in values])
        if not np.isfinite(temperatures).all() or not 0 <= row.from_cluster_frame < len(temperatures):
            raise ValueError(f'{path}: invalid temperatures or cluster start outside history')
        peaks.append(float(temperatures[row.from_cluster_frame:].max()))
    result['post_cluster_peak_temperature_K'] = peaks
    return result


def check_walker(walker: int, clusters: pd.DataFrame, saved: pd.DataFrame | None,
                 assignments: pd.DataFrame, temporary: Path, topology: Path,
                 history_dir: Path, trajectory_dir: Path, *, contact_limit: int | None = None):
    """Measure contacts, stride distances, and agreement with optional reference distances."""
    from vmd import atomsel, molecule

    history = history_dir / f'{TARGET}_rep{walker}.history'
    replicas = walker_replicas(history)
    rows = [line.split() for line in history.read_text().splitlines() if line.strip()]
    if any(len(row) < 5 for row in rows):
        raise ValueError(f'{history}: expected temperature and energy columns')
    temperatures = np.array([float(row[2]) for row in rows])
    steps = np.array([int(row[0]) for row in rows])
    # Histories are indexed by row, as in the owning walker loader. Their
    # recorded MD-step values can repeat/change cadence; they are not used
    # to infer the DCD frame index or to manufacture physical time.
    if not np.isfinite(temperatures).all() or (steps < 0).any():
        raise ValueError(f'{history}: nonfinite temperature or negative step')
    raw = trajectory_dir / f'{TARGET}_rep{walker}_unsorted_wrapped.dcd'
    if not raw.is_file():
        raise FileNotFoundError(raw)
    relevant = assignments[(assignments.unsorted_traj == walker) &
                           assignments.HDBSCAN_rank.isin(clusters.cluster)]
    if relevant.frame.duplicated().any():
        raise ValueError(f'walker {walker}: duplicated cluster assignment frame')
    if (relevant.frame < 0).any() or (relevant.frame >= len(replicas)).any():
        raise ValueError(f'walker {walker}: cluster assignment frame lies outside its history')
    if not np.array_equal(replicas[relevant.frame.to_numpy(dtype=int)], relevant.traj.to_numpy(dtype=int)):
        raise ValueError(f'walker {walker}: sorted-replica identities differ from unsorted history')
    for row in clusters.itertuples():
        group = relevant[relevant.HDBSCAN_rank == row.cluster]
        if len(group) != row.frames or group.frame.min() != row.first_frame or group.frame.max() != row.last_frame:
            raise ValueError(f'walker {walker} a{row.cluster}: cluster membership/count/extent mismatch')
    anchors = {len(replicas) - 1}
    for row in clusters.itertuples():
        anchors.update((int(row.first_frame), int(row.last_frame)))
    first = int(clusters.first_frame.min())
    contact_frames = {int(f) for f in range(0, len(replicas), STRIDE) if f >= first} | anchors
    if contact_limit is not None:
        contact_frames = set(sorted(contact_frames)[:contact_limit])
    pair_residues = sorted({r for pair in PAIRS for r in pair})
    middle = range(MIDDLE_RESIDUES[0], MIDDLE_RESIDUES[1] + 1)
    all_ca = sorted(set(pair_residues) | set(middle))
    molid = molecule.load('pdb', str(topology))
    distance_rows, contact_rows = [], []
    try:
        ca = atomsel(f'chain B and name CA and resid {" ".join(map(str, all_ca))}', molid=molid)
        if list(map(int, ca.resid)) != all_ca:
            raise ValueError('reference PDB has missing/duplicated/out-of-order required chain-B C-alpha atoms')
        ca_index = {int(residue): index for residue, index in zip(ca.resid, ca.index)}
        molecule.read(molid, 'dcd', str(raw), waitfor=-1)
        if molecule.numframes(molid) - 1 != len(replicas):
            raise ValueError(f'{raw}: loaded {molecule.numframes(molid)-1} frames; history has {len(replicas)}')
        single = temporary / f'walker{walker}-frame.dcd'
        for frame in sorted(set(range(0, len(replicas), STRIDE)) | anchors):
            state = frame + 1
            selected = atomsel('index ' + ' '.join(map(str, ca_index.values())), molid=molid, frame=state)
            coords = np.column_stack((selected.x, selected.y, selected.z))
            residue_coords = dict(zip(all_ca, coords))
            distances = {f'd_{a}_{b}': float(np.linalg.norm(residue_coords[a] - residue_coords[b])) for a, b in PAIRS}
            if frame % STRIDE == 0:
                distance_rows.append({'walker': walker, 'frame': frame, **distances})
            if frame not in contact_frames:
                continue
            written = molecule.write(molid, 'dcd', str(single), first=state, last=state, stride=1, waitfor=-1)
            if written != 1:
                raise ValueError(f'walker {walker} frame {frame}: wrote {written} frames')
            count, shares = contact_frequencies([single], topology, min_loops=2)
            if count != 1 or shares.shape != (TAIL_RESIDUES[1] - TAIL_RESIDUES[0] + 1,) or not np.isin(shares, [0, 1]).all():
                raise ValueError(f'walker {walker} frame {frame}: invalid single-frame contact result')
            any_count, any_shares = contact_frequencies([single], topology, min_loops=1)
            if (any_count != 1 or any_shares.shape != shares.shape or
                    not np.isin(any_shares, [0, 1]).all() or (shares > any_shares).any()):
                raise ValueError(f'walker {walker} frame {frame}: invalid one-loop contact result')
            middle_residues = [r for r in middle if shares[r - TAIL_RESIDUES[0]] == 1]
            middle_any_residues = [r for r in middle if any_shares[r - TAIL_RESIDUES[0]] == 1]
            contact_rows.append({'walker': walker, 'frame': frame, 'temperature_K': float(temperatures[frame]),
                                 'stride_sample': frame % STRIDE == 0, 'exact_anchor': frame in anchors,
                                 'middle_two_loop': bool(middle_residues),
                                 'middle_two_loop_residues': ' '.join(map(str, middle_residues)),
                                 'residue392_two_loop': 392 in middle_residues,
                                 'residue396_two_loop': 396 in middle_residues, **distances,
                                 'middle_any_loop': bool(middle_any_residues),
                                 'middle_any_loop_residues': ' '.join(map(str, middle_any_residues))})
        error = None if saved is None else validate_saved_distances(
            pd.DataFrame(distance_rows), saved, walker, len(replicas)
        )
    finally:
        molecule.delete(molid)
    return contact_rows, distance_rows, error


def walker_cluster_frames(assignments: pd.DataFrame, selection: pd.DataFrame) -> pd.DataFrame:
    """The dominant walker and its sorted member frame indices for each selected cluster."""
    if selection.cluster.duplicated().any() or not pd.api.types.is_bool_dtype(selection.selected):
        raise ValueError("cluster selection requires unique clusters and boolean selected flags")
    if assignments.duplicated(["traj", "frame"]).any():
        raise ValueError("duplicate sorted frame identifiers in assignments")
    if any(not pd.api.types.is_integer_dtype(assignments[col]) or (assignments[col] < 0).any()
           for col in ("traj", "frame", "unsorted_traj")):
        raise ValueError("assignments require nonnegative trajectory, frame and walker identifiers")
    rows = []
    for cluster in selection.loc[selection.selected, "cluster"]:
        members = assignments[assignments.HDBSCAN_rank == cluster]
        shares = members.unsorted_traj.value_counts(normalize=True)
        if shares.empty or shares.iloc[0] < DOMINANT_WALKER_SHARE:
            raise ValueError(f"cluster {cluster} has no walker with at least {DOMINANT_WALKER_SHARE:.0%} of its frames")
        walker = int(shares.index[0])
        frames = np.sort(members.loc[members.unsorted_traj == walker, "frame"].to_numpy())
        rows.append({"cluster": cluster, "walker": walker, "frames": frames})
    if not rows:
        raise ValueError("no selected clusters for walker contact analysis")
    return pd.DataFrame(rows)


def walker_windows(assignments: pd.DataFrame, selection: pd.DataFrame) -> pd.DataFrame:
    """Count and extent of each selected cluster's frames on its dominant walker."""
    members = walker_cluster_frames(assignments, selection)
    return members.assign(first_frame=members.frames.map(np.min), last_frame=members.frames.map(np.max),
                          frames=members.frames.map(len)).sort_values(["walker", "first_frame"])
