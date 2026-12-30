"""Numerical operations for residue-module attention analysis."""

from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    adjusted_rand_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


@dataclass(frozen=True)
class BootstrapModuleCandidate:
    """Bootstrap consensus and diagnostics for one requested module count."""

    n_modules: int
    consensus_labels: np.ndarray
    boundary_support: np.ndarray
    stability: float
    silhouette_mean: float | None
    silhouette_std: float | None
    silhouette_wins: int


@dataclass(frozen=True)
class BootstrapModuleResult:
    """Deterministic all-member bootstrap result for one clustering mode."""

    iterations: int
    seed: int
    member_count: int
    selected: BootstrapModuleCandidate
    candidates: tuple[BootstrapModuleCandidate, ...]
    consensus: str = "per_count"


@dataclass(frozen=True)
class ResidueClusteringMetrics:
    """Internal quality metrics for one residue-module partition."""

    silhouette: float | None
    contiguous_blocks: int
    excess_blocks: int
    cluster_count: int


def validate_attention_matrix(attention, *, name="attention") -> np.ndarray:
    """Return a finite, square floating-point attention matrix."""
    matrix = np.asarray(attention, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a square 2D matrix; got shape {matrix.shape}")
    if matrix.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def validate_attention_stack(attention_stack, *, name="attn_stack") -> np.ndarray:
    """Return a finite ensemble stack with shape ``(members, N, N)``."""
    stack = np.asarray(attention_stack)
    if stack.ndim != 3 or stack.shape[1] != stack.shape[2]:
        raise ValueError(
            f"{name} must have shape (members, N, N); got shape {stack.shape}"
        )
    if stack.shape[0] == 0 or stack.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one nonempty matrix")
    if not np.issubdtype(stack.dtype, np.number):
        raise ValueError(f"{name} must contain numeric values")
    if not np.isfinite(stack).all():
        raise ValueError(f"{name} must contain only finite values")
    return stack


LOCAL_CORRECTIONS = ("none", "exclude", "observed_expected")


def correct_local_attention(attention, *, local_correction="none", exclude_width=1, exponent=0.0) -> np.ndarray:
    """Remove the sequence-local part of an attention matrix before profiling.

    Attention is higher between residues close in sequence regardless of
    module structure, so profiles of neighboring residues look alike through
    their shared near-diagonal band. ``"exclude"`` sets the entries with
    ``|i - j| <= exclude_width`` (the residue itself and its immediate
    neighbors) to zero, so they do not enter the profiles. ``"observed_expected"``
    divides every entry by the mean attention at its sequence separation
    ``|i - j|``, so each entry counts by how much it exceeds what is typical at
    that separation (near pairs, which are typically high, lose weight; far
    pairs that stand out gain it), as in the normalized contact matrix of Hi-C
    maps (Lieberman-Aiden et al., Science 2009). ``exponent`` sets the strength
    of that division, A_ij / E_d ** exponent: 0 (the default) leaves the matrix
    unchanged and 1 is the full normalization, the settled module protocol
    (``NORMALIZATION_EXPONENT`` in ``ai_arr.residue_modules.workflow``). ``"none"`` returns the matrix unchanged.
    """
    matrix = validate_attention_matrix(attention)
    if local_correction not in LOCAL_CORRECTIONS:
        raise ValueError(f"local_correction must be one of {LOCAL_CORRECTIONS}; got {local_correction!r}")
    if local_correction == "none":
        return matrix
    n = matrix.shape[0]
    separation = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    if local_correction == "exclude":
        if not isinstance(exclude_width, (int, np.integer)) or isinstance(exclude_width, bool) or exclude_width < 0:
            raise ValueError("exclude_width must be a nonnegative integer")
        if exclude_width >= n - 1:
            raise ValueError(f"exclude_width {exclude_width} leaves no entries for {n} residues")
        return np.where(separation <= exclude_width, 0.0, matrix)
    if np.any(matrix < 0):
        raise ValueError("observed/expected normalization needs nonnegative attention")
    expected = np.array([matrix[separation == k].mean() for k in range(n)])
    # A separation whose entries are all zero carries no attention; it stays zero.
    if not np.isfinite(exponent) or not 0.0 <= exponent <= 1.0:
        raise ValueError(f"exponent must lie in [0, 1]; got {exponent}")
    scale = np.where(expected > 0, expected, 1.0)
    return matrix / scale[separation] ** exponent


def residue_distance_matrix(attention, *, symmetrize=True, local_correction="none", exclude_width=1,
                            exponent=0.0) -> np.ndarray:
    """Build the precomputed distance matrix used for residue clustering."""
    matrix = correct_local_attention(attention, local_correction=local_correction, exclude_width=exclude_width,
                                     exponent=exponent)
    if symmetrize:
        profiles = 0.5 * (matrix + matrix.T)
        if np.any(np.linalg.norm(profiles, axis=1) == 0):
            raise ValueError("symmetrized attention profiles must have nonzero norm")
        distance = pairwise_distances(profiles, metric="cosine")
    else:
        profiles = np.concatenate([matrix, matrix.T], axis=1)
        profiles = profiles / (profiles.sum(axis=1, keepdims=True) + 1e-12)
        distance = pairwise_distances(profiles, metric="cosine")
    np.fill_diagonal(distance, 0.0)
    return distance


def cluster_residue_modules(attention, *, n_modules=4, symmetrize=True, local_correction="none",
                            exclude_width=1, exponent=0.0) -> np.ndarray:
    """Cluster residues from a square attention matrix."""
    matrix = validate_attention_matrix(attention)
    if not isinstance(n_modules, (int, np.integer)) or isinstance(n_modules, bool):
        raise ValueError("n_modules must be an integer")
    if not 1 <= int(n_modules) <= matrix.shape[0]:
        raise ValueError(
            f"n_modules must be between 1 and {matrix.shape[0]}; got {n_modules}"
        )
    distance = residue_distance_matrix(matrix, symmetrize=symmetrize, local_correction=local_correction,
                                       exclude_width=exclude_width, exponent=exponent)
    clustering = AgglomerativeClustering(
        n_clusters=int(n_modules),
        metric="precomputed",
        linkage="average",
    )
    return clustering.fit_predict(distance)


def _cluster_precomputed_distance(distance, *, n_modules) -> np.ndarray:
    matrix = validate_attention_matrix(distance, name="distance")
    if not 1 <= int(n_modules) <= matrix.shape[0]:
        raise ValueError(
            f"n_modules must be between 1 and {matrix.shape[0]}; got {n_modules}"
        )
    clustering = AgglomerativeClustering(
        n_clusters=int(n_modules),
        metric="precomputed",
        linkage="average",
    )
    return clustering.fit_predict(matrix)


def bootstrap_residue_module_consensus(
    attention_stack,
    *,
    module_counts,
    symmetrize,
    iterations=1000,
    seed=42,
    consensus="per_count",
    local_correction="none",
    exclude_width=1,
    exponent=0.0,
) -> BootstrapModuleResult:
    """Cluster bootstrap ensemble means and select the most stable consensus.

    ``consensus`` chooses how the bootstrap results are combined into one
    partition per module count:

    - ``"per_count"``: for each count, the co-assignment matrix of the
      bootstrap partitions at that count is clustered into that many groups
      (Monti-style consensus). Each count is built separately, so a boundary
      present at one count can move or vanish at another.
    - ``"tree"``: the cophenetic distances (the linkage height at which two
      residues first merge) of every bootstrap mean's average-linkage tree are
      averaged, one average-linkage consensus tree is built from them, and each
      count is a cut of that tree, so a finer count only adds boundaries.

    The bootstrap partitions, stability (mean ARI between the consensus and the
    bootstrap partitions at the same count), boundary support, and silhouette
    diagnostics are computed identically in both. ``local_correction`` and
    ``exclude_width`` (see ``correct_local_attention``) apply to every
    bootstrap mean before its profiles are built.
    """
    if consensus not in ("per_count", "tree"):
        raise ValueError(f"consensus must be 'per_count' or 'tree'; got {consensus!r}")
    if local_correction not in LOCAL_CORRECTIONS:
        raise ValueError(f"local_correction must be one of {LOCAL_CORRECTIONS}; got {local_correction!r}")
    stack = validate_attention_stack(attention_stack)
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool):
        raise ValueError("bootstrap iterations must be an integer")
    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
        raise ValueError("bootstrap seed must be an integer")
    if seed < 0:
        raise ValueError("bootstrap seed must be nonnegative")

    requested_counts = tuple(module_counts)
    if not requested_counts:
        raise ValueError("module_counts must not be empty")
    if any(
        not isinstance(count, (int, np.integer)) or isinstance(count, bool)
        for count in requested_counts
    ):
        raise ValueError("module_counts must contain only integers")
    counts = tuple(int(count) for count in requested_counts)
    if len(set(counts)) != len(counts):
        raise ValueError("module_counts must not contain duplicates")
    for count in counts:
        if not 1 <= count <= stack.shape[1]:
            raise ValueError(
                f"n_modules must be between 1 and {stack.shape[1]}; got {count}"
            )

    rng = np.random.default_rng(int(seed))
    partitions = {
        count: np.empty((int(iterations), stack.shape[1]), dtype=np.int32)
        for count in counts
    }
    silhouettes = {
        count: np.full(int(iterations), np.nan, dtype=float) for count in counts
    }
    silhouette_wins = {count: 0 for count in counts}
    cophenetic_sum = None

    for iteration in range(int(iterations)):
        member_indices = rng.integers(0, stack.shape[0], size=stack.shape[0])
        bootstrap_mean = stack[member_indices].mean(axis=0)
        if consensus == "tree":
            tree = linkage(
                squareform(residue_distance_matrix(bootstrap_mean, symmetrize=symmetrize,
                                                   local_correction=local_correction,
                                                   exclude_width=exclude_width, exponent=exponent), checks=False),
                method="average",
            )
            heights = cophenet(tree)
            cophenetic_sum = heights if cophenetic_sum is None else cophenetic_sum + heights
        iteration_scores = []
        for count in counts:
            labels = cluster_residue_modules(
                bootstrap_mean,
                n_modules=count,
                symmetrize=symmetrize,
                local_correction=local_correction,
                exclude_width=exclude_width,
                exponent=exponent,
            )
            partitions[count][iteration] = labels
            metrics = residue_clustering_metrics(
                bootstrap_mean,
                labels,
                symmetrize=symmetrize,
                local_correction=local_correction,
                exclude_width=exclude_width,
                exponent=exponent,
            )
            if metrics.silhouette is not None:
                silhouettes[count][iteration] = metrics.silhouette
                iteration_scores.append((metrics.silhouette, -count, count))
        if len(counts) > 1 and not iteration_scores:
            raise ValueError(
                "Bootstrap candidate module counts have no defined silhouettes"
            )
        if iteration_scores:
            silhouette_wins[max(iteration_scores)[2]] += 1

    consensus_tree = (
        linkage(cophenetic_sum / int(iterations), method="average")
        if consensus == "tree"
        else None
    )
    candidates = []
    for count in counts:
        labels_for_count = partitions[count]
        if consensus == "tree":
            consensus_labels = fcluster(consensus_tree, t=count, criterion="maxclust") - 1
            if len(np.unique(consensus_labels)) != count:
                raise ValueError(
                    f"the consensus tree cannot be cut into exactly {count} modules (tied heights)"
                )
        else:
            coassignment = np.zeros((stack.shape[1], stack.shape[1]), dtype=float)
            for labels in labels_for_count:
                coassignment += labels[:, None] == labels[None, :]
            coassignment /= int(iterations)
            consensus_distance = 1.0 - coassignment
            np.fill_diagonal(consensus_distance, 0.0)
            consensus_labels = _cluster_precomputed_distance(
                consensus_distance,
                n_modules=count,
            )
        boundary_support = np.mean(
            labels_for_count[:, :-1] != labels_for_count[:, 1:],
            axis=0,
        )
        stability = float(
            np.mean(
                [
                    adjusted_rand_score(consensus_labels, labels)
                    for labels in labels_for_count
                ]
            )
        )
        finite_silhouettes = silhouettes[count][np.isfinite(silhouettes[count])]
        candidates.append(
            BootstrapModuleCandidate(
                n_modules=count,
                consensus_labels=consensus_labels,
                boundary_support=boundary_support,
                stability=stability,
                silhouette_mean=(
                    float(finite_silhouettes.mean())
                    if finite_silhouettes.size
                    else None
                ),
                silhouette_std=(
                    float(finite_silhouettes.std(ddof=0))
                    if finite_silhouettes.size
                    else None
                ),
                silhouette_wins=silhouette_wins[count],
            )
        )

    selected = max(
        candidates,
        key=lambda candidate: (
            candidate.stability,
            float("-inf")
            if candidate.silhouette_mean is None
            else candidate.silhouette_mean,
            -candidate.n_modules,
        ),
    )
    return BootstrapModuleResult(
        iterations=int(iterations),
        seed=int(seed),
        member_count=int(stack.shape[0]),
        selected=selected,
        candidates=tuple(candidates),
        consensus=consensus,
    )


def residue_clustering_metrics(
    attention,
    labels,
    *,
    symmetrize=True,
    local_correction="none",
    exclude_width=1,
    exponent=0.0,
) -> ResidueClusteringMetrics:
    """Score separation and sequence fragmentation for clustered residues."""
    matrix = validate_attention_matrix(attention)
    label_array = np.asarray(labels)
    if label_array.ndim != 1 or len(label_array) != matrix.shape[0]:
        raise ValueError("labels must be one-dimensional and match attention rows")
    if not np.issubdtype(label_array.dtype, np.integer):
        raise ValueError("labels must contain integers")

    cluster_count = int(np.unique(label_array).size)
    contiguous_blocks = int(1 + np.count_nonzero(np.diff(label_array)))
    if 1 < cluster_count < len(label_array):
        distance = residue_distance_matrix(matrix, symmetrize=symmetrize, local_correction=local_correction,
                                           exclude_width=exclude_width, exponent=exponent)
        silhouette = float(
            silhouette_score(distance, label_array, metric="precomputed")
        )
    else:
        silhouette = None

    return ResidueClusteringMetrics(
        silhouette=silhouette,
        contiguous_blocks=contiguous_blocks,
        excess_blocks=contiguous_blocks - cluster_count,
        cluster_count=cluster_count,
    )


def slot_utilization_and_redundancy_metrics(
    residue_attention,
    slot_mixer_weights,
    dead_threshold=0.01,
) -> dict:
    """Compute utilization and redundancy diagnostics for PMA attention."""
    attention = np.asarray(residue_attention, dtype=float)
    mixer_weights = np.asarray(slot_mixer_weights, dtype=float)
    if attention.ndim != 2 or attention.shape[0] == 0 or attention.shape[1] == 0:
        raise ValueError("residue_attention must have nonempty shape (slots, tokens)")
    slot_count = attention.shape[0]
    if mixer_weights.shape != (slot_count,):
        raise ValueError(
            f"slot_mixer_weights must have shape ({slot_count},), "
            f"got {mixer_weights.shape}"
        )
    if not np.isfinite(attention).all() or not np.isfinite(mixer_weights).all():
        raise ValueError("PMA attention metrics require finite values")
    if not np.isfinite(dead_threshold) or not 0 <= dead_threshold <= 1:
        raise ValueError("dead_threshold must be finite and between 0 and 1")

    attention = np.clip(attention, 0.0, None)
    attention_rows = attention / (attention.sum(axis=1, keepdims=True) + 1e-12)

    probabilities = np.clip(mixer_weights, 0.0, None)
    probability_sum = float(probabilities.sum())
    if probability_sum <= 0:
        raise ValueError("slot_mixer_weights must contain positive total attention")
    probabilities = (probabilities / probability_sum).astype(float)

    effective_slots = 1.0 / np.sum(probabilities**2)
    dead_rate = float(np.mean(probabilities < dead_threshold))
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.sum(
            attention_rows * np.log(attention_rows + 1e-12),
            axis=1,
        )

    similarity = cosine_similarity(attention_rows + 1e-12)
    if slot_count == 1:
        max_similarity = np.zeros(1, dtype=float)
    else:
        off_diagonal = np.ones_like(similarity, dtype=bool)
        np.fill_diagonal(off_diagonal, False)
        max_similarity = np.max(
            np.where(off_diagonal, similarity, -np.inf),
            axis=1,
        )

    return {
        "p": probabilities,
        "N_eff": float(effective_slots),
        "N_eff_frac": float(effective_slots / slot_count),
        "dead_rate": dead_rate,
        "row_entropy": float(np.mean(entropy)),
        "max_sim_mean": float(np.mean(max_similarity)),
        "max_sim_std": float(np.std(max_similarity)),
        "sim_matrix": similarity,
    }


def _model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration as exc:
        raise ValueError("Cannot analyze a model without parameters") from exc


def _accumulate_analysis_attention(model, dataloader, max_batches, *, with_layers):
    if max_batches is not None and max_batches <= 0:
        raise ValueError("max_batches must be positive when provided")

    model.eval()
    attention_sum: torch.Tensor | None = None
    attention_count = 0
    layer_mean = None
    pma_sum: torch.Tensor | None = None
    slot_mixer_sum: torch.Tensor | None = None
    sample_count = 0
    include_pma = getattr(model, "readout", None) == "pma"
    device = _model_device(model)

    batches = dataloader if max_batches is None else islice(dataloader, max_batches)
    with torch.no_grad():
        for batch in tqdm(batches, desc="Accumulating attention"):
            inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
            inputs = inputs.to(device)

            if include_pma:
                _, attention, pma_batch = model.encode_for_analysis(
                    inputs,
                    return_pma_attention=True,
                )
            else:
                _, attention = model.encode_for_analysis(inputs)
                pma_batch = None

            if attention.ndim != 5:
                raise ValueError(
                    "Encoder attention must have shape (batch, layers, heads, tokens, tokens); "
                    f"got {tuple(attention.shape)}"
                )
            batch_size, layers, heads, rows, columns = attention.shape
            token_count = model.num_tokens
            if rows != columns or rows not in (token_count, token_count + 1):
                raise ValueError(
                    "Encoder attention token dimensions do not match the model: "
                    f"expected {token_count} or {token_count + 1}, got {(rows, columns)}"
                )
            if rows == token_count + 1:
                attention = attention[..., 1:, 1:]

            attention = attention / (
                attention.sum(dim=-1, keepdim=True) + 1e-12
            )
            batch_sum = attention.sum(dim=(0, 1, 2))
            if attention_sum is None:
                attention_sum = batch_sum
            else:
                attention_sum = attention_sum + batch_sum
            attention_count += batch_size * layers * heads

            if with_layers:
                # Float64 head means, merged by frame count for the shorter final batch.
                # MPS supports the encoder's float32 maps; use the CPU for their float64 reduction.
                layer_attention = attention.cpu() if attention.device.type == "mps" else attention
                _, batch_mean = torch.var_mean(layer_attention.double().mean(dim=2), dim=0, correction=0)
                del layer_attention
                if layer_mean is None:
                    layer_mean = batch_mean
                else:
                    layer_mean = layer_mean + (batch_mean - layer_mean) * (batch_size / (sample_count + batch_size))
            sample_count += batch_size

            if include_pma:
                slot_count = model.r
                slot_mixer_batch = model.last_slot_mixer_attn
                if pma_batch is None:
                    raise ValueError("PMA model did not return residue attention")
                if tuple(pma_batch.shape) != (batch_size, slot_count, token_count):
                    raise ValueError(
                        f"Expected PMA attention shape "
                        f"{(batch_size, slot_count, token_count)}, "
                        f"got {tuple(pma_batch.shape)}"
                    )
                if (
                    slot_mixer_batch is None
                    or tuple(slot_mixer_batch.shape) != (batch_size, slot_count)
                ):
                    actual_shape = (
                        None
                        if slot_mixer_batch is None
                        else tuple(slot_mixer_batch.shape)
                    )
                    raise ValueError(
                        "Model did not expose final slot-mixer attention with the "
                        f"expected shape {(batch_size, slot_count)}; got {actual_shape}"
                    )
                pma_batch = pma_batch / (
                    pma_batch.sum(dim=-1, keepdim=True) + 1e-12
                )
                slot_mixer_batch = slot_mixer_batch / (
                    slot_mixer_batch.sum(dim=-1, keepdim=True) + 1e-12
                )
                batch_pma_sum = pma_batch.sum(dim=0)
                if pma_sum is None:
                    pma_sum = batch_pma_sum
                else:
                    pma_sum = pma_sum + batch_pma_sum
                batch_mixer_sum = slot_mixer_batch.sum(dim=0)
                slot_mixer_sum = (
                    batch_mixer_sum
                    if slot_mixer_sum is None
                    else slot_mixer_sum + batch_mixer_sum
                )

    if attention_count == 0:
        raise ValueError("Cannot accumulate attention from an empty dataloader")
    if attention_sum is None:
        raise RuntimeError("Attention count is nonzero but no attention was accumulated")
    attention_mean = attention_sum / attention_count
    if not include_pma:
        return attention_mean, None, layer_mean
    if pma_sum is None or slot_mixer_sum is None or sample_count == 0:
        raise RuntimeError("PMA attention accumulation did not produce any samples")
    return attention_mean, (pma_sum / sample_count, slot_mixer_sum / sample_count), layer_mean


def accumulate_analysis_attention_from_dataset(model, dataloader, max_batches=None):
    """Average encoder attention and, for PMA, both PMA attention levels."""
    pooled, pma, _ = _accumulate_analysis_attention(model, dataloader, max_batches, with_layers=False)
    return pooled, pma


def accumulate_layer_attention_from_dataset(model, dataloader):
    """Return pooled attention and the float64 head- and frame-mean map of each encoder layer."""
    pooled, _, layers = _accumulate_analysis_attention(model, dataloader, None, with_layers=True)
    return pooled, layers


def accumulate_attention_from_dataset(model, dataloader, max_batches=None):
    """Average encoder self-attention over a dataset."""
    attention, _ = accumulate_analysis_attention_from_dataset(
        model,
        dataloader,
        max_batches=max_batches,
    )
    return attention


def accumulate_pma_attention_from_dataset(model, dataloader, max_batches=None):
    """Average PMA residue and final slot-mixer attention over a dataset."""
    if getattr(model, "readout", None) != "pma":
        raise ValueError("Model readout must be 'pma' to accumulate PMA attention")
    _, pma_attention = accumulate_analysis_attention_from_dataset(
        model,
        dataloader,
        max_batches=max_batches,
    )
    return pma_attention


def cap_attention_values(attention, cap) -> np.ndarray:
    """Return a capped copy of an attention matrix or stack."""
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("cap_attention must be a positive finite value")
    values = np.asarray(attention)
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("attention values must be finite and numeric")
    return np.minimum(values, float(cap))
