import os
from importlib import metadata
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import Dataset
from dataclasses import dataclass
from typing import List, Tuple, Any
from sklearn.preprocessing import StandardScaler
import logging
import gc

from ai_arr.config import total_residues_b
from ai_arr.config import dynamic_config, first_tail_residue
from ai_arr.core.residue_token_cache import (
    ResidueTokenCache,
    file_sha256,
    source_file_manifest,
)


def _installed_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def parse_filename(fname: str) -> Tuple[str, int]:
    """
    Parses a filename to extract the protein name and trajectory ID.

    The function expects filenames to follow a specific pattern, such as
    'v2rpp_arr2dp_hmr_rep143.dcd'. It splits the filename into parts, identifies
    the portion related to the protein name, and extracts the trajectory ID
    associated with replication.

    :param fname: The input filename to parse.
    :type fname: str
    :return: A tuple containing the protein name and trajectory ID.
    :rtype: Tuple[str, int]
    :raises ValueError: If the filename does not conform to the expected pattern.
    """
    basename = os.path.basename(fname).replace(".dcd", "")
    parts = basename.split("_")
    try:
        rep_index = [i for i, p in enumerate(parts) if p.startswith("rep")][0]
        protein_name = "_".join(parts[:rep_index])
        traj_id = int(parts[rep_index].replace("rep", ""))
    except (IndexError, ValueError):
        raise ValueError(f"Filename {fname} does not conform to expected pattern like v2rpp_arr2dp_hmr_rep143.dcd")
    return protein_name, traj_id


def ca_selection(load_v: bool) -> str:
    """The C-alpha atoms the datasets read: chain B, and chain V (the phosphopeptide) with ``load_v``."""
    return "chain B V and name CA" if load_v else "chain B and name CA"


def token_start_index(chains, num_tokens: int) -> int:
    """0-based index of the first tail token among the residues of ``ca_selection``: the tokens are
    the last ``num_tokens`` chain-B residues before chain V (the C tail runs to the chain-B end)."""
    chains = np.asarray(chains)
    start = len(chains) - int(np.count_nonzero(chains == "V")) - num_tokens
    if start < 0:
        raise ValueError(f"{num_tokens} tokens are more tail tokens than the {len(chains)} residues hold")
    return start


def structure_residues(pdb_path, load_v: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Chains and residue numbers of the ``ca_selection`` atoms of a structure file."""
    from vmd import atomsel, molecule

    mol_id = molecule.load("pdb", str(pdb_path))
    try:
        sel = atomsel(ca_selection(load_v), molid=mol_id)
        return np.array(sel.chain), np.array(sel.resid)
    finally:
        molecule.delete(mol_id)


def tail_token_layout(pdb_path, load_v: bool, num_tokens: int) -> Tuple[int, int]:
    """(input width, residue number of the first tail token) of a structure: the width is the number
    of ``ca_selection`` residues, the features of every token."""
    chains, resids = structure_residues(pdb_path, load_v)
    return len(chains), int(resids[token_start_index(chains, num_tokens)])


def validated_input_dim(target: str, pdb_path, load_v: bool, num_tokens: int) -> int:
    """The input width for training ``target``, after checking that its first tail token is the
    target's first C-tail residue (``config.first_tail_residue``), so that a wrong token count cannot
    silently tokenize main-body residues or drop tail residues."""
    if target not in first_tail_residue:
        raise ValueError(f"{target}: no first tail residue in config.first_tail_residue")
    width, first = tail_token_layout(pdb_path, load_v, num_tokens)
    if first != first_tail_residue[target]:
        raise ValueError(f"{target}: with {num_tokens} tokens the first tail token is residue {first}, "
                         f"not {first_tail_residue[target]}")
    return width


def load_coordinates(pdb_path: str, dcd_path: str, load_v: bool, device: str, exclusion: int = 0):
    """
    Loads atomic coordinate data from PDB and DCD files and organizes it as a tensor along with
    atom chain and resid information. This function leverages VMD's Python interface to load
    molecular structure and trajectory data and uses NumPy arrays for intermediate storage of
    coordinate data.

    :param pdb_path: Path to the PDB file containing molecular structure information.
    :param dcd_path: Path to the DCD file containing molecular trajectory data.
    :param load_v: Boolean flag to determine whether to use the "chain B V and name CA" selection filter.
    :param device: Device where the resulting coordinate tensor should be stored (e.g., 'cpu', 'cuda').
    :param exclusion: Frame exclusion start index for DCD files; frames before this index are excluded.
    :return: A tuple containing chains (numpy array of str), resids (numpy array of int), and
        the coordinates as a PyTorch tensor on the specified device.
    """
    try:
        from vmd import molecule, atomsel
    except ImportError:
        raise ImportError(
            "VMD Python module not found.")

    mol_id = molecule.load('pdb', pdb_path)
    # delete the coordinates from the pdb
    molecule.delframe(mol_id, first=0, last=-1)
    molecule.read(mol_id, 'dcd', dcd_path, first=exclusion, waitfor=-1)

    sel = atomsel(ca_selection(load_v), molid=mol_id)
    n_frames = molecule.numframes(mol_id)
    n_atoms = len(sel)

    coords = np.zeros((n_frames, n_atoms, 3), dtype=np.float32)
    for i in range(n_frames):
        sel.frame = i
        x = np.array(sel.x)
        y = np.array(sel.y)
        z = np.array(sel.z)
        coords[i] = np.stack([x, y, z], axis=-1)

    # Extract chain and resid info for each atom (same across frames)
    chains = np.array(sel.chain)
    resids = np.array(sel.resid)

    # Convert to tensor on CPU to avoid MPS memory pressure during dataset init
    result = torch.tensor(coords, dtype=torch.float32, device="cpu")
    molecule.delete(mol_id)
    del sel, x, y, z, coords
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()

    return chains, resids, result


def compute_ca_pairwise_distances(coords: torch.Tensor) -> torch.Tensor:
    """
    Computes the pairwise distances between Cα atoms for all given residues across frames.

    This method calculates the Euclidean distances between every pair of residues'
    Cα atom coordinates for all frames provided. The result is a tensor containing
    pairwise distances structured across frames and residues.

    :param coords: A 3D tensor containing atomic coordinates. The dimensions are
        (frames, residues, 3), where `frames` represents the number of simulation
        frames, `residues` is the number of residues, and `3` are the x, y, z
        coordinates.
    :return: A 3D tensor representing the pairwise distances between Cα atoms.
        Dimensions are (frames, residues, residues), indicating the distances for
        all frames and residue pairs.
    """
    # coords: (frames, residues, 3)
    # Broadcasted pairwise differences: For coords of shape (frames, residues, 3), inserting singleton axes gives
    # (frames, residues, 1, 3) and (frames, 1, residues, 3). Subtracting broadcasts to (frames, residues, residues, 3)
    # so diff[f, i, j] = coords[f, i] − coords[f, j].
    diff = coords[:, :, None, :] - coords[:, None, :, :]  # (frames, residues, residues, 3)
    # Euclidean distances: Taking the L2 norm over the last axis converts 3D differences to scalars, yielding dists
    # with shape (frames, residues, residues), where dists[f, i, j] is the distance between residues i and j in frame f.
    dists = torch.linalg.norm(diff, dim=-1)  # (frames, residues, residues)
    return dists


def report_large_consecutive_gaps(dists: torch.Tensor, threshold: float = 4.5) -> None:
    """
    Detect whether there is any gap resulted from the periodic boundary condition - any part protrudes out of the box.

    Note: don't just do it for C tail, if other parts are off, it would also affect the results.

    Prints (frame f, residue i, residue i+1, distance) whenever the Cα distance
    between consecutive residues exceeds `threshold` in any frame.

    Args:
        dists: Tensor of shape (frames, residues, residues) as returned by compute_ca_pairwise_distances.
        threshold: Distance threshold to flag.
    """
    if dists.dim() != 3 or dists.shape[1] != dists.shape[2]:
        raise ValueError("dists must have shape (frames, residues, residues)")

    F, R, _ = dists.shape
    # Consecutive pairs are (i, i+1) for i in [0, R-2]
    # each row lists consecutive-residue distances for a frame
    consec = dists[:, torch.arange(R - 1), torch.arange(1, R)]  # (F, R-1)

    # Find where distance > threshold
    mask = consec > threshold  # (F, R-1)
    if not mask.any():
        return

    f_idx, i_idx = torch.nonzero(mask, as_tuple=True)
    vals = consec[f_idx, i_idx]
    for f, i, v in zip(f_idx.tolist(), i_idx.tolist(), vals.tolist()):
        # i is the index of the last chain B residue 418-1, i.e., the gap is at the boundary between chain B and V
        if i == total_residues_b - 1:
            continue
        print(f, i, i + 1, float(v))


class ResidueTokenDataset(Dataset):
    """
    Represents a single protein MD trajectory.
    Note that a sorted REMD trajectory is thermodynamically consistent at that temperature,
    but it is not dynamically continuous — i.e., the time order doesn’t reflect physical motion.
    So the feature engineering on this type of trajectory can include
    i) the positions, distances, and angles;
    ii) ensemble statistics if using a window of some frames
    but should NOT have velocities, autocorrelations, or time derivatives
    """

    @dataclass
    class Trajectory:
        coordinates: torch.Tensor  # shape: (frames, residues, 3)
        protein_name: str
        trajectory_id: int

    def __init__(self, dcd_path: str, pdb_path: str, device: str = "cpu",
                 exclusion: int = 0,
                 num_residues_subset: int = None, subset_for_tokens: bool = False,
                 load_v: bool = False,
                 cache_dir: str | os.PathLike | None = None,
                 rebuild_cache: bool = False):
        self.dcd_path = dcd_path
        self.pdb_path = pdb_path
        self.device = device
        self.exclusion = exclusion
        self.subset_for_tokens = subset_for_tokens
        self.load_v = load_v
        self.requested_num_residues_subset = num_residues_subset
        self.num_residues_subset = num_residues_subset
        self.cache_dir = cache_dir
        self.rebuild_cache = rebuild_cache
        self.cache_fingerprint = None
        self.cache_hit = False

        protein_name, traj_id = parse_filename(dcd_path)
        source_manifest = source_file_manifest((self.pdb_path, self.dcd_path))
        cache = self._processed_cache(protein_name, traj_id)
        cached = None
        if cache is not None and not self.rebuild_cache:
            cached = cache.load(
                configuration=self._cache_configuration(),
                source_files=source_manifest,
            )

        if cached is not None:
            self.chains = np.asarray(cached.chains)
            self.resids = np.asarray(cached.resids)
            self.coordinates = torch.from_numpy(cached.coordinates)
            self._set_residue_counts()
            rawdata = torch.from_numpy(cached.normalized_contacts).to(self.device)
            self.cache_fingerprint = cached.cache_fingerprint
            self.cache_hit = True
        else:
            self.chains, self.resids, self.coordinates = load_coordinates(
                self.pdb_path, self.dcd_path, self.load_v, self.device, self.exclusion
            )
            self._set_residue_counts()

            self.contacts = compute_ca_pairwise_distances(self.coordinates)
            report_large_consecutive_gaps(self.contacts)
            rawdata = self._normalize_contacts(
                self.contacts,
                subset_for_tokens=self.subset_for_tokens,
            )

            if cache is not None:
                current_sources = source_file_manifest((self.pdb_path, self.dcd_path))
                if current_sources != source_manifest:
                    logging.warning(
                        "Residue cache not written for rep %d because source files "
                        "changed during preprocessing",
                        traj_id,
                    )
                else:
                    try:
                        self.cache_fingerprint = cache.save(
                            configuration=self._cache_configuration(),
                            source_files=current_sources,
                            normalized_contacts=rawdata.detach().cpu().numpy(),
                            coordinates=self.coordinates.detach().cpu().numpy(),
                            chains=self.chains,
                            resids=self.resids,
                        )
                    except (OSError, ValueError, TypeError) as exc:
                        logging.warning(
                            "Could not write residue cache for rep %d: %s",
                            traj_id,
                            exc,
                        )

            del self.contacts

        self.num_frames = self.coordinates.shape[0]

        self.data = []
        for frame_idx in range(0, self.num_frames):
            real_frame_idx = frame_idx + self.exclusion
            self.data.append((rawdata[frame_idx], traj_id, real_frame_idx))

        self.trajectory = self.Trajectory(
            coordinates=self.coordinates,
            protein_name=protein_name,
            trajectory_id=traj_id
        )

        # clean up after initialization
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()

    def _set_residue_counts(self) -> None:
        self.num_frames = self.coordinates.shape[0]
        self.full_num_residues = self.coordinates.shape[1]
        if self.num_residues_subset is not None:
            if self.num_residues_subset > self.full_num_residues:
                raise ValueError(
                    f"num_residues_subset ({self.num_residues_subset}) cannot be greater "
                    f"than full_num_residues ({self.full_num_residues})"
                )
        else:
            self.num_residues_subset = self.full_num_residues

    def _cache_variant_configuration(self) -> dict[str, Any]:
        return {
            "load_v": bool(self.load_v),
            "exclusion": int(self.exclusion),
            "num_residues_subset": (
                None
                if self.requested_num_residues_subset is None
                else int(self.requested_num_residues_subset)
            ),
            "subset_for_tokens": bool(self.subset_for_tokens),
        }

    def _cache_configuration(self) -> dict[str, Any]:
        source_paths = (
            Path(__file__),
            Path(__file__).with_name("residue_token_cache.py"),
        )
        return {
            **self._cache_variant_configuration(),
            "coordinate_selection": (
                "chain B V and name CA" if self.load_v else "chain B and name CA"
            ),
            "normalization": (
                "sklearn StandardScaler per trajectory over frames and residue tokens, "
                "independently for each contact feature"
            ),
            "cached_payload": {
                "normalized_contacts": "float32",
                "coordinates": "float32",
                "chains": "lossless NumPy unicode",
                "resids": "lossless NumPy integer",
            },
            "preprocessing_source_sha256": {
                path.name: file_sha256(path) for path in source_paths
            },
            "library_versions": {
                "numpy": np.__version__,
                "scikit_learn": _installed_version("scikit-learn"),
                "torch": torch.__version__,
                "vmd_python": _installed_version("vmd-python"),
            },
        }

    def _processed_cache(self, protein_name: str, traj_id: int) -> ResidueTokenCache | None:
        if self.cache_dir is None:
            return None
        source_group = Path(self.dcd_path).expanduser().parent.name or "trajectories"
        cache = ResidueTokenCache(
            self.cache_dir,
            target=protein_name,
            source_group=source_group,
            replica=traj_id,
            variant_configuration=self._cache_variant_configuration(),
        )
        logging.info("Residue cache selected for rep %d: %s", traj_id, cache.replica_dir)
        return cache

    def _normalize_contacts(self, contacts: torch.Tensor, subset_for_tokens: bool = False) -> torch.Tensor:
        """
        Normalizes the input pairwise distance features using StandardScaler.
        Can optionally normalize only the subset of residues specified by self.num_residues_subset.

        This function reshapes the (frames, num_residues, num_residues) contact tensor
        into a (num_frames * num_residues, num_residues) 2D array,
        so "num_frames * num_residues" rows and "num_residues" columns.
        Each row in this array represents the distance profile of a single residue
        within a single frame (i.e., its distances to all other num_residues).
        The StandardScaler then computes the mean and standard deviation for
        each of these `num_residues` (418) feature dimensions (columns in the reshaped array)
        *globally* across all residue tokens and all frames.

        This means that for a given 'feature dimension' (e.g., the distance to residue j),
        it is normalized using statistics derived from all `d(x, j)` values
        (where x is any source residue) across all frames.

        After normalization, the data is reshaped back to a 3D tensor.

        This approach treats the `input_dim` (418) features of each residue token
        as independent feature dimensions for normalization. While a more granular
        normalization of each unique `d(i,j)` pair across time is also possible,
        this global per-feature-dimension normalization is a common and valid method
        for preparing input features for neural networks like Transformers, promoting
        training stability.

        Args:
            contacts (torch.Tensor): A tensor of pairwise distances with shape
                                     (frames, num_residues, num_residues).
            subset_for_tokens (bool): If True, normalization statistics are
                                          calculated from the (all_residues x num_residues_subset) part,
                                          and only that part is normalized. The rest of the matrix
                                          remains as in original contacts.

        Returns:
            torch.Tensor: The normalized pairwise distances.
        """
        frames, full_num_residues, _ = contacts.shape
        assert frames == self.num_frames, "contacts must have same number of frames as coordinates"
        assert full_num_residues == self.full_num_residues, "contacts must have full residue list"

        if subset_for_tokens and self.num_residues_subset < full_num_residues:
            # Determine the column slice for the subset (last `num_residues_subset` columns)
            # The indices for slicing are from (full_num_residues - num_residues_subset) to full_num_residues.
            # For example, when full_number_residues is 418, the num_residues_subset is 62,
            # the first residue in the subset is 418-62+1=357, which corresponds to 356 in the 0-based index
            # when considering chain V, which has 29 residues listed after chain B,
            # start: 447-29-62+1 = 357; end: 447-29+1 = 419 (not included)
            start_col_idx = token_start_index(self.chains, self.num_residues_subset)
            end_col_idx = start_col_idx + self.num_residues_subset

            # Extract the part of contacts to be normalized (all rows, only subset columns)
            # Shape: (frames, num_residues_subset, full_num_residues)
            target_slice = contacts[:, start_col_idx: end_col_idx, :]
            assert target_slice.shape[1] == self.num_residues_subset
            assert target_slice.shape[2] == full_num_residues
            num_tokens = self.num_residues_subset
            num_features = full_num_residues

            return self._normalize_across_frames_tokens(target_slice, frames, num_features, num_tokens)
        else:
            num_tokens = full_num_residues
            num_features = full_num_residues

            return self._normalize_across_frames_tokens(contacts, frames, num_features, num_tokens)

    def _normalize_across_frames_tokens(self, contacts: torch.Tensor, frames: int, num_features: int,
                                        num_tokens: int) -> torch.Tensor:
        # 1. Permute and reshape for StandardScaler input  Rt, tokens; Rf, features;
        # contacts (F, Rt, Rf) -> permute(2,0,1) -> (Rf, F, Rt)
        # -> reshape(Rf, -1) -> (Rf, F*Rt)
        # -> .T.cpu().numpy() -> (F*Rt, Rf) for StandardScaler
        flat = contacts.permute(2, 0, 1).reshape(num_features, -1).T.cpu().numpy()

        # 2. Normalize the F*Rt part
        scaler = StandardScaler()
        normalized_np = scaler.fit_transform(flat)  # This is a numpy array (F*Rt, Rf)

        # 3. Convert NumPy array back to PyTorch tensor
        normalized_torch = torch.tensor(normalized_np, dtype=torch.float32, device=self.device)

        # 4. Reverse the transformations using PyTorch tensor operations
        # normalized_torch (F*Rt, Rf) -> .T -> (Rf, F*Rt)
        # -> reshape(Rf, F, Rt)
        # -> permute(1, 2, 0) -> (F, Rt, Rf)
        reconstructed_contacts = normalized_torch.T.reshape(num_features, frames,
                                                            num_tokens).permute(1, 2, 0)

        return reconstructed_contacts

    def __len__(self):
        return self.num_frames  # Total number of frames in this single trajectory dataset

    def __getitem__(self, idx):
        # The slicing should have been done in the normalize step, so we can just use the data tensor directly,
        # to get (num_residues_subset, full_num_residues)
        return self.data[idx]


class FrameTokenDataset(Dataset):
    """
    Dataset that treats frames as tokens for transformer training.
    Each sample consists of a window of consecutive frames with their features.
    """

    def __init__(self,
                 dcd_path: str,
                 pdb_path: str,
                 device: str = "cpu",
                 exclusion: int = 0,
                 num_residues_subset: int = None,
                 subset_for_tokens: bool = False,
                 frame_window: int = 1,
                 frame_stride: int = 1,
                 load_v: bool = False,
                 include_coords: bool = True,
                 include_contacts: bool = True,
                 hierarchical: bool = False):
        """
        Args:
            dcd_path: Path to DCD trajectory file
            pdb_path: Path to PDB structure file
            device: Torch device for tensors
            exclusion: Number of initial frames to exclude
            frame_window: Number of consecutive frames per sample
            frame_stride: Stride between frame windows
            load_v: Whether to load chain V in addition to chain B
            include_coords: Include raw coordinates in features
            include_contacts: Include pairwise distance matrices in features

        Coordinate-only output is not implemented. Current training callers consume a
        contact tensor, so include_contacts must remain True.
        """
        self.dcd_path = dcd_path
        self.pdb_path = pdb_path
        self.device = device
        self.exclusion = exclusion
        self.subset_for_tokens = subset_for_tokens
        self.frame_window = frame_window
        self.frame_stride = frame_stride
        self.load_v = load_v
        self.include_coords = include_coords
        self.include_contacts = include_contacts
        self.hierarchical = hierarchical

        if not self.include_contacts:
            raise ValueError("FrameTokenDataset currently requires include_contacts=True")

        if frame_window < 1 or frame_stride < 1:
            raise ValueError("frame_window and frame_stride must be >= 1")

        # Load trajectory data using shared functions
        protein_name, traj_id = parse_filename(dcd_path)
        self.chains, self.resids, self.coordinates = load_coordinates(
            self.pdb_path, self.dcd_path, self.load_v, self.device, self.exclusion
        )

        self.num_frames = self.coordinates.shape[0]
        self.full_num_residues = self.coordinates.shape[1]
        # If num_residues_subset is provided, it must be less than or equal to full_num_residues
        if num_residues_subset is not None:
            if num_residues_subset > self.full_num_residues:
                raise ValueError(
                    f"num_residues_subset ({num_residues_subset}) cannot be greater than full_num_residues ({self.full_num_residues})")
            self.num_residues_subset = num_residues_subset
        else:
            self.num_residues_subset = self.full_num_residues  # Default to using all residues

        # Compute contacts if needed
        if self.include_contacts:
            self.contacts = compute_ca_pairwise_distances(self.coordinates)
            report_large_consecutive_gaps(self.contacts)
            # Normalize contacts
            self.data = self._normalize_contacts(self.contacts, subset_for_tokens=self.subset_for_tokens)
        else:
            self.data = None

        # Compute frame window indices
        max_start = self.num_frames - self.frame_window
        if max_start < 0:
            raise ValueError(
                f"frame_window ({self.frame_window}) is larger than available frames ({self.num_frames})")
        self._frame_window_starts = list(range(0, max_start + 1, self.frame_stride))

        self.protein_name = protein_name
        self.trajectory_id = traj_id

        # clean up after initialization
        # todo: not sure if to keep contacts for other uses
        del self.contacts
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()

    def _normalize_contacts(self, contacts: torch.Tensor, subset_for_tokens: bool = False) -> torch.Tensor:
        """
        Normalize contact matrices for frame-token mode.
        Treats each frame's contact matrix as a flattened feature vector.
        """
        # contacts: (frames, residues, residues)
        frames, full_num_residues, _ = contacts.shape
        assert frames == self.num_frames, "contacts must have same number of frames as coordinates"
        assert full_num_residues == self.full_num_residues, "contacts must have full residue list"

        if subset_for_tokens and self.num_residues_subset < full_num_residues:
            # Determine the column slice for the subset (last `num_residues_subset` columns)
            # The indices for slicing are from (full_num_residues - num_residues_subset) to full_num_residues.
            # For example, when full_number_residues is 418, the num_residues_subset is 62,
            # the first residue in the subset is 418-62+1=357, which corresponds to 356 in the 0-based index
            # when considering chain V, which has 29 residues listed after chain B,
            # start: 447-29-62+1 = 357; end: 447-29+1 = 419 (not included)
            start_col_idx = token_start_index(self.chains, self.num_residues_subset)
            end_col_idx = start_col_idx + self.num_residues_subset

            # Extract the part of contacts to be normalized (all rows, only subset columns)
            # Shape: (frames, num_residues_subset, full_num_residues)
            target_slice = contacts[:, start_col_idx: end_col_idx, :]
            assert target_slice.shape[1] == self.num_residues_subset
            assert target_slice.shape[2] == full_num_residues
            num_tokens = self.num_residues_subset
            num_features = full_num_residues

            return self._normalize_across_frames(target_slice, frames, num_features, num_tokens)
        else:
            num_tokens = full_num_residues
            num_features = full_num_residues

            return self._normalize_across_frames(contacts, frames, num_features, num_tokens)

    def _normalize_across_frames(self, contacts: torch.Tensor, frames: int, num_features: int,
                                 num_tokens: int) -> torch.Tensor:
        # Flatten each frame's contact matrix: (frames, residues*residues)
        flat_contacts = contacts.reshape(frames, -1)

        # Normalize across frames (each feature = one (i,j) distance pair)
        scaler = StandardScaler()
        normalized_np = scaler.fit_transform(flat_contacts.cpu().numpy())

        # Reshape back to (frames, num_tokens, num_features)
        # this "reshape back" is not be necessary for training, which takes in (tokens (frames), features (residues * residues))
        # but keeping it in case we want to use this for other purposes in the future
        # todo: currently, it returns all residues * all residues, or C tail * all residues,
        #  but it may need to be extracted into just main body * main body, or C tail * C tail
        #  to study their dynamics separately
        normalized = torch.tensor(normalized_np, dtype=torch.float32, device=self.device)
        reconstructed_contacts = normalized.reshape(frames, num_tokens, num_features)
        return reconstructed_contacts

    def __len__(self):
        return len(self._frame_window_starts)

    def __getitem__(self, idx):
        """
        Returns features for a window of frames.

        Returns:
            A contact tensor shaped `(frame_window, num_tokens * num_features)`
            in flat mode or `(frame_window, num_tokens, num_features)` in
            hierarchical mode.
        """
        start = self._frame_window_starts[idx]
        end = start + self.frame_window

        result = None

        # if self.include_contacts:

        if not self.hierarchical:
            # the training code for TransformerAutoEncoder expects the first dimension to be the token dimension,
            # and the second dimension to be the feature dimension, so we need to flatten the contacts
            result = self.data[start:end].reshape(self.frame_window, -1)
        else:
            # the training code for HierarchicalTransformerAutoEncoder expects
            # the first dimension to be the frames (tokens for the second stage)
            # and the second dimension to be residues (tokens for the first stage)
            # and the third dimension the residues (features for the first stage)
            result = self.data[start:end]
            assert result.dim() == 3, "contacts must have shape (frames, residues, residues)"
            T, R, F = result.shape
            assert F == self.full_num_residues, "contacts must have full residue list"

        # if self.include_coords:
        #     result['coords'] = self.coordinates[start:end]

        return result


class MultiResidueTokenDataset(Dataset):
    """
    Dataset for loading multiple protein MD trajectories stored as .dcd/.pdb pairs.
    File naming convention: <protein_name>_rep<traj_id>.dcd
    """

    def __init__(self, pdb_path: str,
                 data_dir: str = dynamic_config.traj_dir,
                 rep_start: int = None, rep_end: int = None, rep_list: List[int] = None,
                 device: str = "cpu",
                 exclusion: int = 0,
                 num_residues_subset: int = None, subset_for_tokens: bool = False,
                 load_v: bool = False,
                 cache_dir: str | os.PathLike | None = None,
                 rebuild_cache: bool = False):
        self.data_dir = data_dir
        self.pdb_path = pdb_path
        self.device = device
        self.exclusion = exclusion
        self.num_residues_subset = num_residues_subset
        self.subset_for_tokens = subset_for_tokens
        self.load_v = load_v
        self.rep_start = rep_start
        self.rep_end = rep_end
        self.rep_list = rep_list
        self.cache_dir = cache_dir
        self.rebuild_cache = rebuild_cache

        self.datasets: List[ResidueTokenDataset] = []
        # cumulative_frame_counts helps map a global index to a specific dataset and its local frame index.
        self.cumulative_frame_counts = [0]

        self._load_all_trajectories()


    def _load_all_trajectories(self):
        """
        Load individual datasets and prepare for global indexing.

        Behavior:
          - If self.rep_start is not None: use the inclusive range [rep_start, rep_end].
          - Else if self.rep_list is provided: use that explicit set of replicas.
          - Else: reject construction so a missing selector cannot silently create an empty
            dataset or accidentally load every production trajectory.
        """

        # Collect all DCD filenames
        fnames = sorted([f for f in os.listdir(self.data_dir) if f.endswith(".dcd")])

        # Decide which replicas to load
        if self.rep_start is not None:
            # Use range [rep_start, rep_end] (rep_end defaults to rep_start if None)
            rep_end = self.rep_end if getattr(self, "rep_end", None) is not None else self.rep_start
            if int(rep_end) < int(self.rep_start):
                raise ValueError("rep_end must be greater than or equal to rep_start")
            allowed_reps = set(range(int(self.rep_start), int(rep_end) + 1))
            mode_desc = f"range [{self.rep_start}, {rep_end}]"
        else:
            # rep_start is None → prefer explicit list if given, else load all found
            rep_list = getattr(self, "rep_list", None)
            if rep_list:
                allowed_reps = {int(r) for r in rep_list}
                mode_desc = f"explicit list {sorted(allowed_reps)}"
            else:
                raise ValueError("Specify rep_start or a non-empty rep_list")

        logging.info(f"Replica selection mode: {mode_desc}")

        seen_reps = set()
        loaded_any = False

        for fname in fnames:
            # Try to extract replica number from filename, e.g., "...rep43_....dcd"
            try:
                rep_num = int(fname.split("rep")[1].split("_")[0])
            except (IndexError, ValueError):
                # Skip files that don't match expected pattern
                continue

            # Filter by allowed replicas (if constrained)
            if allowed_reps is not None and rep_num not in allowed_reps:
                continue

            full_path = os.path.join(self.data_dir, fname)

            dataset = ResidueTokenDataset(
                dcd_path=full_path,
                pdb_path=self.pdb_path,
                device=self.device,
                exclusion=self.exclusion,
                num_residues_subset=self.num_residues_subset,
                subset_for_tokens=self.subset_for_tokens,
                load_v=self.load_v,
                cache_dir=self.cache_dir,
                rebuild_cache=self.rebuild_cache,
            )

            logging.info(f"\nLoaded dataset {fname} (rep {rep_num}) with {len(dataset)} windows")
            self.datasets.append(dataset)
            # Add the number of frames from the current dataset to the cumulative count array.Example:
            # Start: [0]
            # First dataset has 100 frames: append 0 + 100 → [0, 100]
            # Second has 80 frames: append 100 + 80 → [0, 100, 180]
            # Third has 50 frames: append 180 + 50 → [0, 100, 180, 230]
            self.cumulative_frame_counts.append(self.cumulative_frame_counts[-1] + len(dataset))
            seen_reps.add(rep_num)
            loaded_any = True

        missing = sorted(allowed_reps - seen_reps)
        if missing:
            raise FileNotFoundError(
                f"Requested replicas not found in {self.data_dir}: {missing}"
            )

        if not loaded_any:
            logging.warning("No trajectories were loaded. Check replica selection and filenames.")

    def __len__(self):
        # Returns the total number of frames across all loaded trajectories
        return self.cumulative_frame_counts[-1]

    def __getitem__(self, idx):
        # Determine which dataset and which local frame within that dataset the global idx corresponds to
        dataset_idx = 0
        # Find the correct dataset by checking cumulative frame counts
        while self.cumulative_frame_counts[dataset_idx + 1] <= idx:
            dataset_idx += 1

        # Calculate the local frame index within that dataset
        local_frame_idx = idx - self.cumulative_frame_counts[dataset_idx]

        # Use the __getitem__ of the specific ProteinTrajectoryDataset to get the correctly sliced data.
        # This will return the (num_residues_subset, full_num_residues) tensor as defined in ProteinTrajectoryDataset.
        return self.datasets[dataset_idx][local_frame_idx]


class MultiFrameTokenDataset(Dataset):
    def __init__(self, pdb_path: str,
                 data_dir: str = dynamic_config.traj_dir,
                 rep_start: int = 43, rep_end: int = 49,
                 device: str = "cpu",
                 exclusion: int = 0,
                 num_residues_subset: int = None, subset_for_tokens: bool = False,
                 frame_window: int = 40,
                 frame_stride: int = 20,
                 load_v: bool = False,
                 include_coords: bool = True,
                 include_contacts: bool = True,
                 hierarchical: bool = False
                 ):
        self.data_dir = data_dir
        self.pdb_path = pdb_path
        self.device = device
        self.exclusion = exclusion
        self.frame_window = frame_window
        self.frame_stride = frame_stride
        self.num_residues_subset = num_residues_subset
        self.subset_for_tokens = subset_for_tokens
        self.load_v = load_v
        self.include_coords = include_coords
        self.include_contacts = include_contacts
        self.hierarchical = hierarchical
        self.rep_start = rep_start
        self.rep_end = rep_end

        self.datasets: List[FrameTokenDataset] = []
        # cumulative_frame_counts helps map a global index to a specific dataset and its local frame index.
        self.cumulative_frame_counts = [0]

        self._load_all_trajectories()

    def _load_all_trajectories(self):
        # This method loads individual datasets and prepares for global indexing
        # Get and sort all .dcd filenames first
        fnames = sorted([f for f in os.listdir(self.data_dir) if f.endswith(".dcd")])

        if self.rep_start is None or self.rep_end is None:
            raise ValueError("MultiFrameTokenDataset requires rep_start and rep_end")
        if self.rep_end < self.rep_start:
            raise ValueError("rep_end must be greater than or equal to rep_start")

        allowed_reps = set(range(int(self.rep_start), int(self.rep_end) + 1))
        seen_reps = set()
        for fname in fnames:
            # Extract replica number from filename
            try:
                rep_num = int(fname.split("rep")[1].split("_")[0])
            except (IndexError, ValueError):
                continue

            # Skip if replica number is outside specified range
            if rep_num < self.rep_start or rep_num > self.rep_end:
                continue

            full_path = os.path.join(self.data_dir, fname)

            dataset = FrameTokenDataset(
                dcd_path=full_path,
                pdb_path=self.pdb_path,
                device=self.device,
                exclusion=self.exclusion,
                num_residues_subset=self.num_residues_subset,
                subset_for_tokens=self.subset_for_tokens,
                frame_window=self.frame_window,
                frame_stride=self.frame_stride,
                load_v=self.load_v,
                include_coords=self.include_coords,
                include_contacts=self.include_contacts,
                hierarchical=self.hierarchical
            )
            logging.info(f"\nLoaded dataset {fname} with {len(dataset)} windows")
            self.datasets.append(dataset)
            seen_reps.add(rep_num)
            # Add the number of frames from the current dataset to the cumulative count array.Example:
            # Start: [0]
            # First dataset has 100 frames: append 0 + 100 → [0, 100]
            # Second has 80 frames: append 100 + 80 → [0, 100, 180]
            # Third has 50 frames: append 180 + 50 → [0, 100, 180, 230]
            self.cumulative_frame_counts.append(self.cumulative_frame_counts[-1] + len(dataset))

        missing = sorted(allowed_reps - seen_reps)
        if missing:
            raise FileNotFoundError(
                f"Requested replicas not found in {self.data_dir}: {missing}"
            )

    def __len__(self):
        # Returns the total number of frames across all loaded trajectories
        return self.cumulative_frame_counts[-1]

    def __getitem__(self, idx):
        # Determine which dataset and which local frame within that dataset the global idx corresponds to
        dataset_idx = 0
        # Find the correct dataset by checking cumulative frame counts
        while self.cumulative_frame_counts[dataset_idx + 1] <= idx:
            dataset_idx += 1

        # Calculate the local frame index within that dataset
        local_frame_idx = idx - self.cumulative_frame_counts[dataset_idx]

        # Use the __getitem__ of the specific ProteinTrajectoryDataset to get the correctly sliced data.
        # This will return the (num_residues_subset, full_num_residues) tensor as defined in ProteinTrajectoryDataset.
        return self.datasets[dataset_idx][local_frame_idx]
