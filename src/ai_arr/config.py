import os
import platform
from pathlib import Path


# The working folder holds scientific data; it is not the process working directory.
working_folder = Path(os.environ.get("AI_ARR_WORKING_FOLDER", Path.home() / "work" / "ai-arr")).expanduser()
if not working_folder.is_absolute():
    raise ValueError("AI_ARR_WORKING_FOLDER must name an absolute working folder")
_use_working_folder = (platform.system() != "Linux"
                       or "AI_ARR_WORKING_FOLDER" in os.environ
                       or working_folder.exists())


def _working_folder_directory(name, environment_variable, legacy_linux_default):
    """Use the working folder, retaining explicit overrides and unmigrated Linux paths.

    Missing output directories are left for their producers to create. A broken
    configured link is an error, never a reason to select another data tree.
    """
    override = os.environ.get(environment_variable)
    if override is not None:
        return override
    for directory in (working_folder, working_folder / name):
        if directory.is_symlink() and not directory.exists():
            raise FileNotFoundError(f"Broken storage link: {directory}; repair its target")
        if directory.exists() and not directory.is_dir():
            raise NotADirectoryError(f"Storage path must be a directory: {directory}")
    if not _use_working_folder:
        return str(legacy_linux_default)
    # Keep physical source identity stable when raw-data is a symlink.
    return str((working_folder / name).resolve())


raw_data_dir = _working_folder_directory("raw-data", "RAW_DATA_DIR", "../../arr")
# RAW_DATA_DIR retains its established platform layout. The working-folder
# interface exposes wrapped trajectories directly below each target on both OSes.
raw_data_layout = "normalized" if _use_working_folder and "RAW_DATA_DIR" not in os.environ else "legacy"
residue_cache_dir = _working_folder_directory(
    "cache", "AI_ARR_CACHE_DIR", Path.home() / "work" / "analysis" / "ai-arr" / "cache",
)
conventional_dir = _working_folder_directory(
    "conventional", "AI_ARR_CONVENTIONAL_DIR",
    Path.home() / "work" / "analysis" / "ai-arr" / "conventional",
)


def _target_data_subpath(target):
    path = Path(target)
    if raw_data_layout == "legacy" and platform.system() == "Linux":
        path /= "analysis"
    return path


def target_data_directory(target):
    """Return a target's wrapped-input directory without probing trajectory data."""
    return Path(raw_data_dir) / _target_data_subpath(target)


def sorted_history_directory(target):
    """Use the checkout's sorted histories when present, otherwise the supplied trajectory bundle."""
    local = Path("data") / target / "sorted_history"
    if os.path.lexists(local):
        return local
    return target_data_directory(target) / "sorted_history"


def target_history_directory(target):
    """Return raw job histories, retaining their physical Linux output directory."""
    if platform.system() != "Linux":
        return Path(raw_data_dir) / target / "history"
    if raw_data_layout == "legacy":
        return Path(raw_data_dir) / target / "output"
    entry = Path(raw_data_dir) / target
    if not entry.is_symlink():
        raise ValueError(
            f"Normalized Linux raw-data entry must be a symlink to its existing "
            f"input directory before resolving raw histories: {entry}"
        )
    try:
        physical = entry.resolve(strict=True)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Broken raw-data target link: {entry}; repair its target") from error
    if not physical.is_dir():
        raise NotADirectoryError(f"Raw-data target link must refer to a directory: {entry} -> {physical}")
    output = physical.parent / "output"
    if not output.is_dir():
        raise FileNotFoundError(f"Raw job history directory not found for {target}: {output}")
    return output

target_v2rpp_arr2dp_hmr = 'v2rpp_arr2dp_hmr'
target_basal_arr2_hmr = 'basal_arr2_hmr'
# beta-arrestin 2 (arr3), basal state; chain B 1-409
target_basal_arr3_hmr = 'basal_arr3_hmr'
default_target = target_v2rpp_arr2dp_hmr

use_sorted = False
# rep 42 (0-based) is 310.4 K; rep 41 is 309.9 K
rep = 42
traj_file = f'v2rpp_arr2dp_hmr_rep{rep}_wrapped.dcd'
unsorted_traj_file = f'v2rpp_arr2dp_hmr_rep{rep}_unsorted_wrapped.dcd'


# When a module is first imported, Python runs it once and stores it in sys.modules.
# All later imports just reference the same in-memory module object, not re-run it.
class DynamicConfig:
    def __init__(self):
        # self.raw_data_dir = "/path/to/raw_data"
        self.real_target = default_target

    @property
    def target(self):
        return str(_target_data_subpath(self.real_target))

    @property
    def pdb_path(self):
        return os.path.join("data", self.real_target.removesuffix("_hmr") + "_proteinonly.pdb")

    @property
    def traj_dir(self):
        return str(target_data_directory(self.real_target) / "sorted_wrapped")

    def dcd_path(self, current_rep=rep):
        return os.path.join(self.traj_dir, self.real_target + f"_rep{current_rep}_wrapped.dcd")

    @property
    def unsorted_traj_dir(self):
        return str(target_data_directory(self.real_target) / "unsorted_wrapped")

    @property
    def unsorted_dcd_path(self):
        return os.path.join(self.unsorted_traj_dir, self.real_target + f"_rep{rep}_unsorted_wrapped.dcd")

    @property
    def history_dir(self):
        return str(target_history_directory(self.real_target))

    @property
    def xsc_dir(self):
        return str(target_data_directory(self.real_target) / "xsc")


# Create a singleton instance
dynamic_config = DynamicConfig()
pdb_path = dynamic_config.pdb_path
unsorted_traj_dir = dynamic_config.unsorted_traj_dir

# exclude single- or double-residue segments
cres_ranges = {
    "all": "357 to 418",
    "proximal": "358 to 381",
    "middle": "382 to 399",
    "distal": "400 to 418",
    # "distalII": "406 to 418",
}

top_n = 100

# number of frames to be excluded from training
exclusion = 0

seed = 42
split_seed = 42
nan_threshold = 0.3

# Training
batch_size = 32
num_workers = 2
max_epochs = 50
learning_rate = 1e-4

# Model
# Input dimension:
# contact_map: 418 (for 418 residues of entire arrestin 2) + 29 (V2Rpp)
input_dim_b = 418
input_dim_bv = 447

# C tail of arr2
num_residues = 62
# chain B of arr2
total_residues_b = 418
# chains B and V of arr2
total_residues_bv = 447
# the index of the first C tail residue, 357-418, 62 residues
first_ctail_residue = 357
# First C-tail residue of each target: the residue the training checks its first tail token against
# (ai_arr.core.trajectory_dataset.validated_input_dim). Beta-arrestin 2 H350 follows the LMHPKP motif
# (344-349) that precedes beta-arrestin 1 K357 (351-356); its tail is 350-409, 60 residues.
first_tail_residue = {target_v2rpp_arr2dp_hmr: 357, target_basal_arr2_hmr: 357, target_basal_arr3_hmr: 350}
# Tail residues of each target, first and last (the first as in first_tail_residue).
tail_residues = {target_v2rpp_arr2dp_hmr: (357, 418), target_basal_arr2_hmr: (357, 418),
                 target_basal_arr3_hmr: (350, 409)}
# Main-body alignment ranges for RMSD calculations. Relative to beta-arrestin 1,
# beta-arrestin 2 numbering shifts by +1 through residue 333 and by -7 after
# the eight residues (334-341) absent from beta-arrestin 2.
main_body_residues = {target_v2rpp_arr2dp_hmr: (7, 356), target_basal_arr2_hmr: (7, 356),
                      target_basal_arr3_hmr: (8, 349)}
# R393 and the two polar-core aspartates of each basal target (beta-arrestin 1 D26 and D297 are
# beta-arrestin 2 D27 and D298 by the same alignment).
polar_core_residues = {target_basal_arr2_hmr: (393, (26, 297)), target_basal_arr3_hmr: (393, (27, 298))}
# the index of the first V2Rpp residue, 343-371, 29 residues
first_vtail_residue = 343

model_params = {
    # number of features
    "input_dim": input_dim_b,
    # number of tokens,
    # residue tokens: if it is 62 and < input_dim, it requires normalize_subset_only=True in
    # scripts/training/train_tae_residue_tokens.py
    "num_tokens": num_residues,
    "d_model": 128,
    "nhead": 4,
    "num_layers": 4,
    "dim_feedforward": 256,
    "dropout": 0.1,
    "readout": "pma",
    "r": 5,
    "latent_dim": 64,
}

train_params = {
    "train_shuffle": True,
    "batch_size": 32,
    "learning_rate": 1e-4,
    "num_models": 25,
    "max_epochs": 50,
}

# File Paths
protein_id = "arr2_v2rpp"
file_tag = 'segment'
data_dir = 'data'
model_dir = "models"
embedding_dir = "embeddings"
plot_dir = "analysis"
# Newly imported model runs use the same layout on macOS and Linux, regardless
# of whether the checkpoints were trained locally or transferred from elsewhere.
model_import_plot_subdir = "temp_models"
# The active simulation target retains its established collection name.
model_import_collections = {
    target_v2rpp_arr2dp_hmr: "v2rpp_arr2_hmr",
    target_basal_arr2_hmr: "basal_arr2_hmr",
    target_basal_arr3_hmr: "basal_arr3_hmr",
}
clustering_grid_template = os.path.join(
    "analysis",
    "template_umap_hdbscan_full_params.json",
)
# Grid template of each clustering selection policy (see
# ai_arr.clustering.metrics.SELECTION_POLICIES). The cluster-cap template is
# the grid of the searches made before the resolution floors were adopted.
clustering_grid_templates = {
    "floors": clustering_grid_template,
    "cluster-cap": os.path.join(
        "analysis",
        "template_umap_hdbscan_full_params_cluster_cap.json",
    ),
}
model_prefix = ""

# UMAP
umap_params = {
    "n_neighbors": 15,
    "min_dist": 0.2,
    "metric": "euclidean",
    "random_state": seed
}

# Maximum number of processes used by clustering scans and KMeans.
clustering_workers = 9
