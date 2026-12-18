"""Workflow orchestration for residue-module attention analysis."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import uuid
import zipfile

import numpy as np

from ai_arr import config
from ai_arr.config import dynamic_config, first_vtail_residue, total_residues_b
from ai_arr.residue_modules.analysis import (
    accumulate_analysis_attention_from_dataset,
    bootstrap_residue_module_consensus,
    cap_attention_values,
    cluster_residue_modules,
    residue_clustering_metrics,
    slot_utilization_and_redundancy_metrics,
    validate_attention_matrix,
    validate_attention_stack,
)
from ai_arr.residue_modules.plotting import (
    plot_clustered_attention,
    plot_consensus_partition_comparison,
    plot_ensemble_attention_summary,
)
from ai_arr.utils.utils_io import check_move_files, load_model_dataset
from ai_arr.utils.utils_logging import setup_logging


INITIAL_MODULE_COUNT = 7
REPROCESS_MODULE_COUNTS = tuple(range(5, 13))
# Correct for the mean attention at each sequence separation before building residue profiles.
LOCAL_CORRECTION = "observed_expected"
# Strength of that correction (A_ij / E_d ** exponent); 1 is the full division.
NORMALIZATION_EXPONENT = 1.0
BOOTSTRAP_ITERATIONS = 1000
BOOTSTRAP_SEED = 42
BOOTSTRAP_SCHEMA_VERSION = 1
INITIAL_MEMBER_PLOTS_ARCHIVE = "initial_model_attention_plots.zip"
REPROCESSED_ATTENTION_SUMMARY_SUFFIX = "_ensemble_ctail_attention_reprocessed.png"


@dataclass(frozen=True)
class EnsembleArtifact:
    """Validated contents of an ensemble attention NPZ artifact."""

    attention_stack: np.ndarray | None
    average_attention: np.ndarray
    residue_offset: int
    member_names: tuple[str, ...]


def identify_residue_modules_from_attention(
    attention,
    *,
    n_modules=4,
    symmetrize=True,
    residue_offset=1,
    plot=True,
    filename_suffix="",
    reprocessed=False,
):
    """Cluster a precomputed attention matrix and optionally save its heatmap."""
    matrix = validate_attention_matrix(attention)
    labels = cluster_residue_modules(
        matrix,
        n_modules=n_modules,
        symmetrize=symmetrize,
        local_correction=LOCAL_CORRECTION,
        exponent=NORMALIZATION_EXPONENT,
    )
    if plot:
        plot_clustered_attention(
            matrix,
            labels,
            residue_offset=residue_offset,
            save_path=(
                os.path.join(config.plot_dir, config.model_prefix)
                + f"_ctail_attention{filename_suffix}.png"
            ),
            reprocessed=reprocessed,
            target_is_v2rpp=(
                dynamic_config.real_target == config.target_v2rpp_arr2dp_hmr
            ),
        )
    return labels


def log_slot_metrics(metrics, logger=logging):
    """Log PMA utilization and redundancy metrics."""
    logger.info(
        "PMA slot utilization from final latent mixer attention:\n"
        f"  N_eff = {metrics['N_eff']:.3f} "
        f"(fraction = {metrics['N_eff_frac']:.3f})\n"
        f"  dead_rate(<thr) = {metrics['dead_rate']:.3f}\n"
        f"  mean slot entropy H = {metrics['row_entropy']:.3f}\n"
        "Redundancy (cosine among slots):\n"
        f"  max_sim_mean = {metrics['max_sim_mean']:.3f} "
        f"(± {metrics['max_sim_std']:.3f})"
    )


def run_module_detection_from_dataset(
    model,
    dataloader,
    *,
    n_modules=4,
    max_batches=None,
    symmetrize=True,
    residue_offset=1,
    plot=True,
):
    """Accumulate one model's attention, report PMA metrics, and cluster residues."""
    average_attention, pma_attention = accumulate_analysis_attention_from_dataset(
        model,
        dataloader,
        max_batches=max_batches,
    )
    if pma_attention is not None:
        logging.info("Computing PMA slot utilization and redundancy metrics")
        residue_attention, slot_mixer_attention = pma_attention
        metrics = slot_utilization_and_redundancy_metrics(
            residue_attention.cpu().numpy(),
            slot_mixer_attention.cpu().numpy(),
            dead_threshold=0.01,
        )
        log_slot_metrics(metrics)

    average_numpy = average_attention.cpu().numpy()
    labels = identify_residue_modules_from_attention(
        average_numpy,
        n_modules=n_modules,
        symmetrize=symmetrize,
        residue_offset=residue_offset,
        plot=plot,
    )
    return labels, average_numpy


def _compress_ranges(numbers):
    if not numbers:
        return []
    ranges = []
    start = previous = numbers[0]
    for number in numbers[1:]:
        if number == previous + 1:
            previous = number
            continue
        ranges.append(str(start) if start == previous else f"{start}:{previous}")
        start = previous = number
    ranges.append(str(start) if start == previous else f"{start}:{previous}")
    return ranges


def pymol_residue_selections(labels, *, num_residues, residue_offset):
    """Return PyMOL color commands for clustered B and V chain residues."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != num_residues:
        raise ValueError("Label count must match num_residues")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Residue module labels must be integers")
    unique_labels = sorted(int(label) for label in np.unique(labels))
    if unique_labels != list(range(len(unique_labels))):
        raise ValueError("Residue module labels must be contiguous and start at zero")

    colors = [
        "red",
        "green",
        "orange",
        "blue",
        "cyan",
        "magenta",
        "yellow",
        "white",
        "brown",
        "palecyan",
        "palegreen",
        "pink",
        "black",
    ]
    if len(unique_labels) > len(colors):
        raise ValueError(
            f"At most {len(colors)} residue modules can be rendered as PyMOL colors"
        )

    grouped = {}
    chain_count = len(unique_labels)
    for index, raw_label in enumerate(labels):
        label = int(raw_label)
        residue_number = index + residue_offset
        if residue_number <= total_residues_b:
            key = ("B", label)
        else:
            residue_number = (
                residue_number - total_residues_b + first_vtail_residue - 1
            )
            key = ("V", label + chain_count)
        grouped.setdefault(key, []).append(residue_number)

    commands = []
    for (chain, grouped_label), residues in sorted(
        grouped.items(), key=lambda item: item[0][1]
    ):
        color_index = grouped_label if chain == "B" else grouped_label - chain_count
        ranges = "+".join(_compress_ranges(sorted(residues)))
        commands.append(
            f"color {colors[color_index]}, c. {chain} & i. {ranges} & n. CA"
        )
    return commands


def log_pymol_residue_selections(
    labels,
    *,
    num_residues,
    residue_offset,
    logger=logging,
):
    """Log PyMOL color commands for residue modules."""
    commands = pymol_residue_selections(
        labels,
        num_residues=num_residues,
        residue_offset=residue_offset,
    )
    for command in commands:
        logger.info(command)


@contextmanager
def override_model_prefix(new_prefix):
    """Temporarily select a model-specific artifact prefix."""
    old_prefix = config.model_prefix
    try:
        config.model_prefix = new_prefix
        yield
    finally:
        config.model_prefix = old_prefix


def archive_initial_member_plots(member_names):
    """Archive validated initial-pass member plots and remove the loose files."""
    directory = Path(config.plot_dir)
    names = tuple(f"{name}_ctail_attention.png" for name in member_names)
    if len(names) != len(set(names)):
        raise ValueError("Initial-pass member plot names must be unique")

    paths = tuple(directory / name for name in names)
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Cannot archive initial-pass member plots; missing files: {missing}"
        )

    archive_path = directory / INITIAL_MEMBER_PLOTS_ARCHIVE
    staged_path = directory / f".{INITIAL_MEMBER_PLOTS_ARCHIVE}.{uuid.uuid4().hex}.tmp"
    try:
        with zipfile.ZipFile(
            staged_path,
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as archive:
            for path in paths:
                archive.write(path, arcname=path.name)

        with zipfile.ZipFile(staged_path) as archive:
            if archive.testzip() is not None:
                raise OSError(f"CRC validation failed for {staged_path}")
            if archive.namelist() != list(names):
                raise OSError(
                    "Initial-pass plot archive does not contain the expected members"
                )
        os.replace(staged_path, archive_path)
    except Exception:
        staged_path.unlink(missing_ok=True)
        raise

    for path in paths:
        path.unlink()
    return archive_path


def ensemble_member_names(data, expected_count):
    """Load stored member names or generate names for legacy artifacts."""
    if "members" not in data.files:
        return tuple(f"member[{index}]" for index in range(expected_count))
    names = np.asarray(data["members"])
    if names.ndim != 1 or len(names) != expected_count:
        raise ValueError(
            "Saved ensemble member names do not match the attention stack: "
            f"expected {expected_count}, got shape {names.shape}"
        )
    return tuple(str(name) for name in names.tolist())


def _load_scalar(data, key, default):
    if key not in data.files:
        return default
    value = np.asarray(data[key])
    if value.shape != ():
        raise ValueError(f"Saved {key} must be a scalar; got shape {value.shape}")
    return value.item()


def load_ensemble_artifact(path) -> EnsembleArtifact:
    """Load and validate current or legacy ensemble attention data."""
    with np.load(path, allow_pickle=True) as data:
        if "attn_stack" in data.files:
            stack = np.array(data["attn_stack"], copy=True)
            validate_attention_stack(stack)
            names = ensemble_member_names(data, stack.shape[0])
            if "avg_attn" in data.files:
                average = validate_attention_matrix(
                    np.array(data["avg_attn"], copy=True),
                    name="avg_attn",
                )
                if average.shape != stack.shape[1:]:
                    raise ValueError(
                        "Saved avg_attn shape does not match attn_stack: "
                        f"{average.shape} vs {stack.shape[1:]}"
                    )
            else:
                average = stack.mean(axis=0)
        else:
            if "avg_attn" not in data.files:
                raise ValueError("Saved ensemble artifact has neither attn_stack nor avg_attn")
            stack = None
            average = validate_attention_matrix(
                np.array(data["avg_attn"], copy=True),
                name="avg_attn",
            )
            names = ()

        residue_offset = int(_load_scalar(data, "residue_offset", 1))
        saved_token_count = int(
            _load_scalar(data, "num_tokens", average.shape[0])
        )
        if saved_token_count != average.shape[0]:
            raise ValueError(
                "Saved num_tokens does not match the attention matrices: "
                f"{saved_token_count} vs {average.shape[0]}"
            )

    return EnsembleArtifact(
        attention_stack=stack,
        average_attention=average,
        residue_offset=residue_offset,
        member_names=names,
    )


def save_ensemble_artifact(
    path,
    attention_matrices,
    *,
    residue_offset,
    symmetrize,
    member_names,
):
    """Validate and save the complete ensemble stack and its raw mean."""
    raw_stack = validate_attention_stack(attention_matrices)
    average = (
        raw_stack[0]
        if raw_stack.shape[0] == 1
        else np.mean(raw_stack, axis=0)
    )
    stack = raw_stack.astype(np.float32)
    names = tuple(str(name) for name in member_names)
    if len(names) != stack.shape[0]:
        raise ValueError(
            "member_names count must match attention stack: "
            f"{len(names)} vs {stack.shape[0]}"
        )
    np.savez_compressed(
        path,
        attn_stack=stack,
        avg_attn=average.astype(np.float32),
        residue_offset=int(residue_offset),
        symmetrize=bool(symmetrize),
        num_tokens=int(stack.shape[1]),
        source="ensemble",
        members=np.asarray(names),
    )
    return stack, average


def _format_clustering_annotation(mode, metrics, bootstrap_candidate=None):
    silhouette = (
        "n/a" if metrics.silhouette is None else f"{metrics.silhouette:.3f}"
    )
    annotation = (
        f"{mode}\n"
        f"clusters: {metrics.cluster_count}\n"
        f"silhouette: {silhouette}\n"
        f"contiguous blocks: {metrics.contiguous_blocks}\n"
        f"excess blocks: {metrics.excess_blocks}"
    )
    if bootstrap_candidate is not None:
        annotation += f"\nstability: {bootstrap_candidate.stability:.3f}"
    return annotation


def _bootstrap_candidate_payload(candidate, *, residue_offset):
    boundaries = []
    for index, support in enumerate(candidate.boundary_support):
        boundaries.append(
            {
                "after_residue": int(residue_offset + index),
                "support": float(support),
                "in_consensus": bool(
                    candidate.consensus_labels[index]
                    != candidate.consensus_labels[index + 1]
                ),
            }
        )
    return {
        "n_modules": candidate.n_modules,
        "stability": candidate.stability,
        "silhouette_mean": candidate.silhouette_mean,
        "silhouette_std": candidate.silhouette_std,
        "silhouette_wins": candidate.silhouette_wins,
        "consensus_labels": candidate.consensus_labels.tolist(),
        "boundary_support": boundaries,
    }


def _write_bootstrap_summary(path, payload):
    """Atomically publish a human-readable bootstrap provenance artifact."""
    destination = Path(path)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_published_figure(path):
    figure = Path(path)
    if not figure.is_file() or figure.stat().st_size == 0:
        raise RuntimeError(
            f"Combined ensemble figure was not published: {figure}"
        )


def _retire_mode_specific_reprocess_plots(combined_path):
    _validate_published_figure(combined_path)
    prefix = Path(config.plot_dir) / (
        f"{config.model_prefix}_ensemble_ctail_attention"
    )
    for diagnostic in ("", "_cv", "_std"):
        for mode in ("asymmetric", "symmetrized"):
            obsolete = Path(
                f"{prefix}{diagnostic}_{mode}_reprocessed.png"
            )
            if obsolete.exists():
                obsolete.unlink()
                logging.info("Removed superseded reprocess figure %s", obsolete)
    old_combined = Path(config.plot_dir) / (
        f"{config.model_prefix}_ensemble_ctail_attention_"
        "diagnostics_reprocessed.png"
    )
    if old_combined.exists():
        old_combined.unlink()
        logging.info("Removed superseded reprocess figure %s", old_combined)


def _reprocess_ensemble(args):
    artifact_path = os.path.join(
        config.plot_dir,
        f"{config.model_prefix}_ensemble_mean_raw_attn_data.npz",
    )
    artifact = load_ensemble_artifact(artifact_path)
    cap = float(args.cap_attention)
    bootstrap_iterations = int(
        getattr(args, "module_bootstrap_iterations", BOOTSTRAP_ITERATIONS)
    )
    bootstrap_seed = int(getattr(args, "module_bootstrap_seed", BOOTSTRAP_SEED))

    if artifact.attention_stack is not None:
        capped_stack = cap_attention_values(artifact.attention_stack, cap)
        logging.info(
            "Capped attention at %.6g; resulting maximum=%.6g",
            cap,
            float(capped_stack.max()),
        )
        mean_attention = capped_stack.mean(axis=0)
        logging.info(
            "Loaded attn_stack with shape %s; all %d members contribute to "
            "the mean and bootstrap population",
            capped_stack.shape,
            capped_stack.shape[0],
        )
        member_names = artifact.member_names
    else:
        mean_attention = cap_attention_values(artifact.average_attention, cap)
        capped_stack = mean_attention[None, :, :]
        member_names = ()
        logging.info(f"Capping attention values > {cap} to {cap}")
        logging.info(
            "Loaded legacy avg_attn with shape %s; bootstrap resampling is "
            "degenerate because no member stack was saved",
            mean_attention.shape,
        )

    ensemble_prefix = f"{config.model_prefix}_ensemble"
    module_counts = (
        REPROCESS_MODULE_COUNTS
        if args.n_modules is None
        else (args.n_modules,)
    )
    summary = {
        "schema_version": BOOTSTRAP_SCHEMA_VERSION,
        "model_prefix": config.model_prefix,
        "attention_cap": cap,
        "local_correction": LOCAL_CORRECTION,
        "exponent": NORMALIZATION_EXPONENT,
        "member_count": int(capped_stack.shape[0]),
        "member_names": list(member_names) if member_names else None,
        "bootstrap_iterations": bootstrap_iterations,
        "bootstrap_seed": bootstrap_seed,
        "sampling": "member bootstrap with replacement",
        "outlier_filtering": False,
        "modes": {},
    }
    bootstrap_results = {}
    labels_by_mode = {}
    annotations_by_mode = {}
    with override_model_prefix(ensemble_prefix):
        for symmetrize, mode in ((True, "symmetrized"), (False, "asymmetric")):
            bootstrap_result = bootstrap_residue_module_consensus(
                capped_stack,
                module_counts=module_counts,
                symmetrize=symmetrize,
                iterations=bootstrap_iterations,
                seed=bootstrap_seed,
                local_correction=LOCAL_CORRECTION,
                exponent=NORMALIZATION_EXPONENT,
            )
            bootstrap_results[mode] = bootstrap_result
            for candidate in bootstrap_result.candidates:
                logging.info(
                    "%s bootstrap candidate: clusters=%d, stability=%.6f, "
                    "silhouette_mean=%s, silhouette_std=%s, silhouette_wins=%d/%d",
                    mode,
                    candidate.n_modules,
                    candidate.stability,
                    (
                        "n/a"
                        if candidate.silhouette_mean is None
                        else f"{candidate.silhouette_mean:.6f}"
                    ),
                    (
                        "n/a"
                        if candidate.silhouette_std is None
                        else f"{candidate.silhouette_std:.6f}"
                    ),
                    candidate.silhouette_wins,
                    bootstrap_result.iterations,
                )
            selected = bootstrap_result.selected
            labels = selected.consensus_labels
            metrics = residue_clustering_metrics(
                mean_attention,
                labels,
                symmetrize=symmetrize,
                local_correction=LOCAL_CORRECTION,
                exponent=NORMALIZATION_EXPONENT,
            )
            logging.info(
                "%s bootstrap selected %d modules with stability=%.6f",
                mode,
                selected.n_modules,
                selected.stability,
            )
            annotation = _format_clustering_annotation(mode, metrics, selected)
            labels_by_mode[mode] = labels
            annotations_by_mode[mode] = annotation

            silhouette = (
                "n/a"
                if metrics.silhouette is None
                else f"{metrics.silhouette:.6f}"
            )
            logging.info(
                "%s clustering metrics: silhouette=%s, "
                "contiguous_blocks=%d, excess_blocks=%d, clusters=%d",
                mode,
                silhouette,
                metrics.contiguous_blocks,
                metrics.excess_blocks,
                metrics.cluster_count,
            )
            logging.info(
                "Reprocessed %s ensemble from %s; n_modules=%d, labels.shape=%s",
                mode,
                artifact_path,
                selected.n_modules,
                labels.shape,
            )
            logging.info(
                "Residue module labels (%s, %s): %s",
                ensemble_prefix,
                mode,
                labels,
            )
            log_pymol_residue_selections(
                labels,
                num_residues=len(labels),
                residue_offset=artifact.residue_offset,
            )
            summary["modes"][mode] = {
                "selected_n_modules": selected.n_modules,
                "selected_stability": selected.stability,
                "consensus_metrics": {
                    "silhouette": metrics.silhouette,
                    "contiguous_blocks": metrics.contiguous_blocks,
                    "excess_blocks": metrics.excess_blocks,
                    "cluster_count": metrics.cluster_count,
                },
                "candidates": [
                    _bootstrap_candidate_payload(
                        candidate,
                        residue_offset=artifact.residue_offset,
                    )
                    for candidate in bootstrap_result.candidates
                ],
            }

    attention_figure_path = os.path.join(
        config.plot_dir,
        f"{config.model_prefix}{REPROCESSED_ATTENTION_SUMMARY_SUFFIX}",
    )
    standard_deviation = (
        capped_stack.std(axis=0, ddof=0)
        if capped_stack.shape[0] > 1
        else None
    )
    plot_ensemble_attention_summary(
        mean_attention,
        standard_deviation,
        labels_by_mode,
        annotations_by_mode,
        attention_title="Mean capped attention",
        mode_order=("asymmetric", "symmetrized"),
        residue_offset=artifact.residue_offset,
        target_is_v2rpp=(
            dynamic_config.real_target == config.target_v2rpp_arr2dp_hmr
        ),
        save_path=attention_figure_path,
    )
    _retire_mode_specific_reprocess_plots(attention_figure_path)
    logging.info(
        "Saved combined reprocessed attention summary to %s",
        attention_figure_path,
    )

    comparison_path = os.path.join(
        config.plot_dir,
        f"{config.model_prefix}_ensemble_module_consensus_partitions.png",
    )
    plot_consensus_partition_comparison(
        bootstrap_results,
        residue_offset=artifact.residue_offset,
        save_path=comparison_path,
    )
    logging.info(
        "Saved candidate consensus partition comparison to %s",
        comparison_path,
    )

    summary_path = os.path.join(
        config.plot_dir,
        f"{config.model_prefix}_ensemble_module_bootstrap.json",
    )
    _write_bootstrap_summary(summary_path, summary)
    logging.info(
        "Saved bootstrap module consensus and boundary support to %s",
        summary_path,
    )


def _run_initial_pass(args, model_path_prefix):
    n_modules = (
        INITIAL_MODULE_COUNT if args.n_modules is None else args.n_modules
    )
    if args.n_modules is None:
        logging.info(
            "n_modules not supplied; using initial-pass default %d",
            n_modules,
        )
    logging.info(
        f"symmetrize: {args.symmetrize}, number of clusters: {n_modules}"
    )
    dataloader, models, model_prefixes, residue_offset = load_model_dataset(
        args,
        model_path_prefix,
    )
    if not models:
        raise ValueError("No models were loaded for residue-module analysis")
    if len(models) != len(model_prefixes):
        raise ValueError(
            "Loaded model count does not match discovered model prefixes: "
            f"{len(models)} vs {len(model_prefixes)}"
        )
    token_count = models[0].num_tokens

    attention_matrices = []
    member_names = []
    for model, model_prefix in zip(models, model_prefixes):
        tag = os.path.basename(model_prefix)
        logging.info(f"Analyzing model: {tag}")
        if model.num_tokens != token_count:
            raise ValueError(
                f"Token count mismatch: {model.num_tokens} vs {token_count}"
            )
        with override_model_prefix(tag):
            labels, attention = run_module_detection_from_dataset(
                model,
                dataloader,
                n_modules=n_modules,
                symmetrize=args.symmetrize,
                residue_offset=residue_offset,
                plot=True,
            )
        attention_matrices.append(attention)
        member_names.append(tag)
        logging.info(f"Residue module labels ({tag}): {labels}")
        log_pymol_residue_selections(
            labels,
            num_residues=model.num_tokens,
            residue_offset=residue_offset,
        )

    artifact_path = os.path.join(
        config.plot_dir,
        f"{config.model_prefix}_ensemble_mean_raw_attn_data.npz",
    )
    stack, mean_attention = save_ensemble_artifact(
        artifact_path,
        attention_matrices,
        residue_offset=residue_offset,
        symmetrize=args.symmetrize,
        member_names=member_names,
    )
    logging.info(
        f"Saved ensemble attention stack and mean → {artifact_path}; "
        f"attn_stack.shape={stack.shape}, avg_attn.shape={mean_attention.shape}"
    )

    with override_model_prefix(f"{config.model_prefix}_ensemble"):
        labels = identify_residue_modules_from_attention(
            mean_attention,
            n_modules=n_modules,
            symmetrize=args.symmetrize,
            residue_offset=residue_offset,
            plot=False,
        )
        mode = "symmetrized" if args.symmetrize else "asymmetric"
        combined_path = os.path.join(
            config.plot_dir,
            f"{config.model_prefix}_ctail_attention.png",
        )
        plot_ensemble_attention_summary(
            mean_attention,
            stack.std(axis=0, ddof=0) if stack.shape[0] > 1 else None,
            {mode: labels},
            {mode: mode},
            attention_title="Mean attention",
            attention_vmax=0.027,
            mode_order=(mode,),
            residue_offset=residue_offset,
            target_is_v2rpp=(
                dynamic_config.real_target == config.target_v2rpp_arr2dp_hmr
            ),
            save_path=combined_path,
        )
        _validate_published_figure(combined_path)
        for diagnostic in ("_cv", "_std"):
            obsolete = Path(
                os.path.join(config.plot_dir, config.model_prefix)
                + f"_ctail_attention{diagnostic}.png"
            )
            if obsolete.exists():
                obsolete.unlink()
                logging.info("Removed superseded initial-pass figure %s", obsolete)

    logging.info(f"Residue module labels (ensemble mean): {labels}")
    log_pymol_residue_selections(
        labels,
        num_residues=token_count,
        residue_offset=residue_offset,
    )
    archive_path = archive_initial_member_plots(member_names)
    logging.info(
        "Archived %d initial-pass member plots in %s",
        len(member_names),
        archive_path,
    )


def run_selected_pass(args, model_path_prefix, *, reprocess):
    """Run either the initial attention extraction or saved-data reprocessing pass."""
    cap = float(args.cap_attention)
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("cap_attention must be a positive finite value")
    bootstrap_iterations = getattr(
        args, "module_bootstrap_iterations", BOOTSTRAP_ITERATIONS
    )
    bootstrap_seed = getattr(args, "module_bootstrap_seed", BOOTSTRAP_SEED)
    if (
        not isinstance(bootstrap_iterations, (int, np.integer))
        or isinstance(bootstrap_iterations, bool)
        or bootstrap_iterations <= 0
    ):
        raise ValueError("module_bootstrap_iterations must be a positive integer")
    if (
        not isinstance(bootstrap_seed, (int, np.integer))
        or isinstance(bootstrap_seed, bool)
        or bootstrap_seed < 0
    ):
        raise ValueError("module_bootstrap_seed must be a nonnegative integer")

    if reprocess:
        log_path = os.path.join(
            config.plot_dir,
            f"{config.model_prefix}_identify_modules_reprocessed.log",
        )
    else:
        check_move_files(model_path_prefix)
        log_path = os.path.join(
            config.plot_dir,
            f"{config.model_prefix}_identify_modules.log",
        )
    setup_logging(log_path)
    logging.info(f"Using model: {model_path_prefix}")
    if reprocess:
        logging.info("reprocess clustering modes: symmetrized and asymmetric")
    else:
        logging.info(f"symmetrize: {args.symmetrize}")

    if reprocess:
        try:
            _reprocess_ensemble(args)
        except Exception as exc:
            artifact_path = os.path.join(
                config.plot_dir,
                f"{config.model_prefix}_ensemble_mean_raw_attn_data.npz",
            )
            logging.exception(
                "Failed to reprocess ensemble from %s: %s",
                artifact_path,
                exc,
            )
            raise
    else:
        _run_initial_pass(args, model_path_prefix)
