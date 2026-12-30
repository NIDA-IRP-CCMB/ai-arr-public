# core/utils_io.py
import argparse
import logging
import os
import re
import shutil
from pathlib import Path

from torch.utils.data import DataLoader

from ai_arr import config as config
from ai_arr.model_paths import resolve_run_directory
from ai_arr.config import (
    use_sorted,
    train_params as TRAIN_DEFAULT, total_residues_bv, num_workers,
    clustering_workers,
)
from ai_arr.hier_config import (
    hier_model_params as HIER_MODEL_DEFAULT,
    hier_train_params as HIER_TRAIN_DEFAULT,
)
from ai_arr.core.model_artifacts import (
    CHECKPOINTS_DIRNAME,
    ModelArtifactError,
    discover_checkpoint_prefixes,
    organize_model_run,
    run_id_from_model_prefix,
    validate_organized_run,
)

from ai_arr.config import dynamic_config
from ai_arr.core.trajectory_dataset import MultiResidueTokenDataset, token_start_index
from ai_arr.utils.utils_tae import load_model_and_config


def parse_common_args(
    description,
    configure_parser=None,
    *,
    n_modules_default=6,
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--single_run", dest="single_run", action="store_true",
                        help="run single training run or do optuna Bayesian search")
    parser.add_argument("--use_sorted", dest="use_sorted", action="store_true", default=use_sorted,
                        help="use sorted TREMD trajs")
    parser.add_argument(
        '--trajs', nargs='+', type=int,
        help='one or more trajectory ids to be included in training (e.g., --trajs 40 49, optional)'
    )
    parser.add_argument(
        '--vtrajs', nargs='+', type=int,
        help='one or more trajectory ids to be included in validation (e.g., --vtrajs 38 39, optional)'
    )
    # Number of residues to include
    parser.add_argument(
        "--num_residues", type=int, default=62,
        help="The number of residues from the C end to be included as tokens (optional)"
    )
    parser.add_argument(
        "--target", type=str, default=dynamic_config.real_target,
        help="The simulation condition (optional)"
    )
    # Include V chain (V2Rpp)
    parser.add_argument("--load_v", dest="load_v", action="store_true",
                        help="include V chain (V2rrp) in the dataset")
    parser.add_argument("--no-load_v", dest="load_v", action="store_false",
                        help="not to include V chain (V2rrp) in the dataset")
    parser.set_defaults(load_v=True)
    # Model selection
    parser.add_argument(
        "--model_prefix", type=str, default=None,
        help="Model file prefix without .pth/.json"
    )
    parser.add_argument("--reprocess", dest="reprocess", action="store_true",
                        help="run only the reprocessing pass from saved ensemble attention (optional)")
    parser.add_argument(
        "--cap_attention",
        type=float,
        nargs="?",
        const=0.06,
        default=0.06,
        metavar="VALUE",
        help="upper cap applied to attention during reprocessing (default: %(default)s)",
    )
    # Excluded frames
    parser.add_argument(
        "--exclusion", type=int, default=0,
        help="The number of frames to be excluded from the beginning of the trajectory (optional)"
    )
    # Data windowing
    parser.add_argument(
        "--window_size", type=int, default=50,
        help="Window size for windowed dataset (optional)"
    )
    parser.add_argument(
        "--stride", type=int, default=25,
        help="Stride for windowed dataset (optional)"
    )

    # ----hyperparamterization-----
    # model parameters
    parser.add_argument(
        "--d_model", type=int, default=HIER_MODEL_DEFAULT["d_model"],
        help="input dimension (optional)"
    )
    parser.add_argument(
        "--num_layers_s", type=int, default=HIER_MODEL_DEFAULT["num_layers_space"],
        help="number of layers of space transformer (optional)"
    )
    parser.add_argument(
        "--num_layers_t", type=int, default=HIER_MODEL_DEFAULT["num_layers_time"],
        help="number of layers of time transformer (optional)"
    )
    parser.add_argument(
        "--dropout", type=float, default=HIER_MODEL_DEFAULT["dropout"],
        help="dropout (optional)"
    )
    parser.add_argument(
        "--readout", type=str, default=HIER_MODEL_DEFAULT["readout"],
        help="readout (optional)"
    )
    parser.add_argument(
        "--r", type=int, default=HIER_MODEL_DEFAULT["r"],
        help="r for pma (optional)"
    )
    parser.add_argument("--weight_tie_io", dest="weight_tie_io", action="store_true",
                        help="tie encoder/decoder weights (optional)")
    parser.add_argument("--train_shuffle", dest="train_shuffle", action="store_true",
                        help="shuffle the data in training (optional)")

    # training parameters
    parser.add_argument(
        "--lr", type=float, default=HIER_TRAIN_DEFAULT["lr"],
        help="learning rate (optional)"
    )
    parser.add_argument("--constant_lr", dest="constant_lr", action="store_true",
                        help="Use constant LR post-warmup by setting eta_min to input lr")
    parser.add_argument(
        "--batch_size", type=int, default=HIER_TRAIN_DEFAULT["batch_size"],
        help="batch size (optional)"
    )
    parser.add_argument(
        "--num_models", type=int, default=TRAIN_DEFAULT["num_models"],
        help="number of models for multiple model training (optional)"
    )
    parser.add_argument(
        "--weight_decay", type=float, default=HIER_TRAIN_DEFAULT["weight_decay"],
        help="weight decay (optional)"
    )
    parser.add_argument(
        "--max_epochs", type=int, default=HIER_TRAIN_DEFAULT["max_epochs"],
        help="max epochs (optional)"
    )

    # -----clustering-----
    parser.add_argument(
        "--n_modules",
        type=int,
        default=n_modules_default,
        help=(
            "Number of C-tail modules. The identify_modules workflow uses 7 in "
            "the initial pass and scans 5-12 during reprocessing when omitted."
        ),
    )
    parser.add_argument(
        "--symmetrize", dest="symmetrize", action="store_true",
        help=(
            "symmetrize hierarchical agglomerative clustering in the initial pass; "
            "reprocessing always generates both clustering modes (optional)"
        ),
    )
    parser.add_argument("--re_scan", dest="re_scan", action="store_true",
                        help="remove the old umap_hdbscan_full_params.csv, and rescan the clustering parameters (optional)")
    parser.add_argument(
        "--clustering_workers", "--clustering-workers",
        type=_positive_int,
        default=clustering_workers,
        help=(
            "maximum number of processes used by UMAP/HDBSCAN "
            "and KMeans clustering (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--clustering_timing_details", "--clustering-timing-details",
        action="store_true",
        help=(
            "write coarse clustering operation timings to a diagnostic CSV "
            "in addition to the normal log summaries"
        ),
    )

    if configure_parser is not None:
        configure_parser(parser)

    # return parser.parse_args()
    args, _unknown = parser.parse_known_args()
    return args


def _positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def add_residue_masking_arguments(parser):
    parser.add_argument(
        "--decoder_input_mode",
        choices=("input", "masked_input"),
        default="input",
        help="decoder query source (default: %(default)s)",
    )
    parser.add_argument(
        "--decoder_mask_prob",
        type=float,
        default=0.0,
        help="probability of hiding a decoder token or feature (default: %(default)s)",
    )
    parser.add_argument(
        "--decoder_mask_granularity",
        choices=("feature", "token"),
        default="feature",
        help="mask individual contact features or complete residue tokens (default: %(default)s)",
    )
    parser.add_argument(
        "--reconstruction_loss",
        choices=("full", "weighted", "masked_only"),
        default="full",
        help="mask-aware reconstruction objective (default: %(default)s)",
    )
    parser.add_argument(
        "--masked_loss_factor",
        type=float,
        default=1.0,
        help="extra masked-element weight for reconstruction_loss=weighted (default: %(default)s)",
    )
    parser.add_argument("--diagnostic_start_epoch", type=int, default=50)
    parser.add_argument("--diagnostic_interval", type=int, default=10)
    parser.add_argument("--diagnostic_batches", type=int, default=4)
    parser.add_argument("--diagnostic_mask_seed", type=int, default=config.seed)


def add_residue_cache_arguments(parser):
    parser.add_argument(
        "--residue_cache_dir", "--residue-cache-dir",
        default=config.residue_cache_dir,
        help="reusable processed residue-token cache root (default: %(default)s)",
    )
    parser.add_argument(
        "--no_residue_cache", "--no-residue-cache",
        action="store_true",
        help="bypass residue cache reads and writes for this run",
    )
    parser.add_argument(
        "--rebuild_residue_cache", "--rebuild-residue-cache",
        action="store_true",
        help="replace selected replica cache shards from source trajectories",
    )


def add_residue_training_arguments(parser):
    add_residue_masking_arguments(parser)
    add_residue_cache_arguments(parser)
    parser.add_argument(
        "--model_index", "--model-index",
        type=int,
        default=None,
        help="train only this zero-based member of the deterministic ensemble",
    )
    parser.add_argument(
        "--model_seed_base", "--model-seed-base",
        type=int,
        default=config.seed,
        help="base RNG seed; ensemble member i uses base+i (default: %(default)s)",
    )
    parser.add_argument(
        "--run_id", "--run-id",
        default=None,
        help="shared artifact run ID for independently launched ensemble members",
    )


def validate_residue_masking_arguments(args):
    if not 0.0 <= args.decoder_mask_prob <= 1.0:
        raise ValueError("decoder_mask_prob must be between 0 and 1")
    masking_enabled = args.decoder_input_mode == "masked_input" and args.decoder_mask_prob > 0.0
    if args.decoder_input_mode == "input" and args.decoder_mask_prob != 0.0:
        raise ValueError("decoder_input_mode=input requires decoder_mask_prob=0.0")
    if args.decoder_input_mode == "masked_input" and not masking_enabled:
        raise ValueError("decoder_input_mode=masked_input requires decoder_mask_prob > 0")
    if args.reconstruction_loss == "weighted":
        if not masking_enabled:
            raise ValueError("reconstruction_loss=weighted requires active decoder masking")
        if args.masked_loss_factor <= 1.0:
            raise ValueError("reconstruction_loss=weighted requires masked_loss_factor > 1")
    elif args.masked_loss_factor != 1.0:
        raise ValueError(
            f"masked_loss_factor must be 1 for reconstruction_loss={args.reconstruction_loss}"
        )
    if args.reconstruction_loss == "masked_only" and not masking_enabled:
        raise ValueError("reconstruction_loss=masked_only requires active decoder masking")
    for name in ("diagnostic_start_epoch", "diagnostic_interval", "diagnostic_batches"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")


def validate_residue_training_arguments(args):
    validate_residue_masking_arguments(args)
    if args.no_residue_cache and args.rebuild_residue_cache:
        raise ValueError("rebuild_residue_cache cannot be used with no_residue_cache")
    if args.num_models <= 0:
        raise ValueError("num_models must be positive")
    if args.model_index is not None and not 0 <= args.model_index < args.num_models:
        raise ValueError(
            f"model_index must be between 0 and {args.num_models - 1}, "
            f"got {args.model_index}"
        )
    if not 0 <= args.model_seed_base <= (2 ** 32 - args.num_models):
        raise ValueError(
            "model_seed_base must keep every ensemble seed within NumPy's "
            "unsigned 32-bit seed range"
        )
    has_train_range = args.trajs is not None
    has_validation_range = args.vtrajs is not None
    if has_train_range != has_validation_range:
        raise ValueError("trajs and vtrajs must be specified together")
    if has_train_range:
        if len(args.trajs) != 2 or len(args.vtrajs) != 2:
            raise ValueError("trajs and vtrajs must each contain a start and end replica")
        if args.model_index is not None:
            raise ValueError("model_index cannot be combined with explicit trajs and vtrajs")
    if args.run_id is not None and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id) is None:
        raise ValueError(
            "run_id must start with an ASCII letter or digit and contain only "
            "letters, digits, periods, underscores, or hyphens"
        )


def resolve_model_prefix(args, model_dir):
    """Return the resolved model prefix and its legacy tag.

    When args.model_prefix is None, select the file with the latest ctime in
    model_dir. Prefixes starting with R<digits>_ retain the digits as a string.
    Those starting with Rmulti return "multi". Other prefixes return "unknown".

    Raises:
        AssertionError: If no model files (.pth) are found in model_dir when needed.
        ValueError: If model_prefix is not specified and model_dir is empty.
    """
    if args.model_prefix is not None:
        resolved_model_prefix = args.model_prefix
    else:
        # Ensure model_dir is provided if model_prefix is not
        if not model_dir:
            raise ValueError("model_dir must be provided if args.model_prefix is not specified.")

        model_files = sorted(
            [f for f in os.listdir(model_dir) if f.endswith(".pth")],
            key=lambda f: os.path.getctime(os.path.join(model_dir, f))
        )
        assert model_files, "No model files found in the model directory."
        # Get the prefix from the latest file
        resolved_model_prefix = os.path.splitext(model_files[-1])[0]

    match = re.match(r"R(\d+)_", resolved_model_prefix)
    if match:
        tag = match.group(1)
    else:
        tag = "multi" if resolved_model_prefix.startswith("Rmulti") else "unknown"
    return resolved_model_prefix, tag


def ensure_output_dirs(*dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def load_model_dataset(args, model_path_prefix, model_index=None):
    no_residue_cache = getattr(args, "no_residue_cache", False)
    rebuild_residue_cache = getattr(args, "rebuild_residue_cache", False)
    if no_residue_cache and rebuild_residue_cache:
        raise ValueError("rebuild_residue_cache cannot be used with no_residue_cache")
    residue_cache_dir = None if no_residue_cache else getattr(
        args, "residue_cache_dir", config.residue_cache_dir
    )

    traj_ids = args.trajs
    if traj_ids is None or len(traj_ids) == 0 or len(traj_ids) > 2:
        raise ValueError("trajs must contain one replica ID or two inclusive range endpoints")
    rep_start = traj_ids[0]
    rep_end = traj_ids[0] if len(traj_ids) == 1 else traj_ids[1]
    if rep_start > rep_end:
        raise ValueError("trajs range start must be less than or equal to its end")

    available_prefixes = discover_model_prefixes(model_path_prefix)
    logging.info(
        "Discovered %d models under prefix '%s'",
        len(available_prefixes),
        config.model_prefix,
    )
    if model_index is not None:
        if isinstance(model_index, bool) or not isinstance(model_index, int):
            raise ValueError("model_index must be an integer")
        if model_index < 0 or model_index >= len(available_prefixes):
            raise ValueError(
                f"model_index must be between 0 and {len(available_prefixes) - 1}, "
                f"got {model_index}"
            )
        model_prefixes = [available_prefixes[model_index]]
        logging.info("Loading only explicitly selected model member %d", model_index)
    else:
        model_prefixes = available_prefixes
    for mp in model_prefixes:
        logging.info(f"  - {os.path.basename(mp)}")

    models = []
    for prefix in model_prefixes:
        models.append(load_model_and_config(prefix))
    model = models[0]
    dynamic_config.real_target = args.target
    load_v = model.input_dim == total_residues_bv

    config.exclusion = args.exclusion
    if config.num_residues < model.input_dim:
        subset_for_tokens = True
    else:
        subset_for_tokens = False

    # the "identify module" results appear not sensitive to batch_size,
    # but makes a difference in "generate frame embedding" results
    batch_size = 512
    logging.info(f"load v chain: {load_v}, excluding first {config.exclusion} frames, batch size: {batch_size}")

    datasets = MultiResidueTokenDataset(
        pdb_path=dynamic_config.pdb_path,
        data_dir=dynamic_config.traj_dir,
        exclusion=config.exclusion,
        rep_start=rep_start, rep_end=rep_end,
        num_residues_subset=model.num_tokens,
        subset_for_tokens=subset_for_tokens,
        load_v=load_v,
        cache_dir=residue_cache_dir,
        rebuild_cache=rebuild_residue_cache,
    )
    first = datasets.datasets[0]
    if len(first.chains) != model.input_dim:
        raise ValueError(f"the structure gives {len(first.chains)} residues per token, the model reads {model.input_dim}")
    dataloader = DataLoader(datasets, batch_size=batch_size,
                            # shuffle should be False for analysis
                            shuffle=False,
                            num_workers=num_workers)
    # residue number of the first tail token, from the structure (beta-arrestin 1: 357; beta-arrestin 2: 350)
    residue_offset = int(first.resids[token_start_index(first.chains, model.num_tokens)])
    return dataloader, models, model_prefixes, residue_offset


def discover_model_prefixes(base_prefix: str):
    """
    Discover the complete indexed ensemble below the run's checkpoints directory.

    Flat run-directory checkpoints are intentionally unsupported.
    """
    return discover_checkpoint_prefixes(base_prefix)


def check_move_files(model_path_prefix: str):
    run_dir = os.path.dirname(model_path_prefix)
    model_prefix = os.path.basename(model_path_prefix)
    checkpoint_dir = os.path.join(run_dir, CHECKPOINTS_DIRNAME)
    if os.path.isdir(checkpoint_dir):
        validate_organized_run(run_dir, model_prefix)
        return

    model_file = f"{model_path_prefix}_0.pth"
    if not os.path.exists(model_file):
        run_id = run_id_from_model_prefix(model_prefix)
        pattern = f"*{run_id}*"
        model_root = Path(config.model_dir)
        candidate_dirs = [model_root]
        if model_root.is_dir():
            candidate_dirs.extend(
                sorted(path for path in model_root.iterdir() if path.is_dir())
            )
        source_dirs = [
            directory
            for directory in candidate_dirs
            if (directory / f"{model_prefix}_0.pth").is_file()
        ]
        if len(source_dirs) > 1:
            raise ModelArtifactError(
                f"Model run '{model_prefix}' is ambiguous below {config.model_dir}: "
                f"{[str(path) for path in source_dirs]}"
            )
        matching_files = []
        if source_dirs:
            matching_files = sorted(
                str(path)
                for path in source_dirs[0].glob(pattern)
                if path.is_file()
            )
        if not matching_files:
            logging.error(
                "No files matching pattern '%s' found in %s or its immediate subdirectories",
                pattern,
                config.model_dir,
            )
            raise FileNotFoundError(f"Model files not found with pattern: {pattern}")
        for src_file in matching_files:
            dst_file = os.path.join(config.plot_dir, os.path.basename(src_file))
            if os.path.exists(dst_file):
                raise ModelArtifactError(f"Destination already exists: {dst_file}")
            shutil.move(src_file, dst_file)
            logging.info(f"Moved file from {src_file} to {dst_file}")

    inventory = organize_model_run(run_dir, model_prefix)
    logging.info(
        "Organized %d checkpoint pairs and archived their training diagnostics",
        len(inventory.member_indices),
    )


def set_path(args) -> str:
    config.model_prefix = args.model_prefix
    config.plot_dir = str(resolve_run_directory(
        config.model_prefix,
        getattr(args, "target", config.default_target),
        plot_root=config.plot_dir,
        import_subdir=config.model_import_plot_subdir,
    ))
    model_path_prefix = os.path.join(config.plot_dir, config.model_prefix)
    ensure_output_dirs(config.plot_dir)

    return model_path_prefix
