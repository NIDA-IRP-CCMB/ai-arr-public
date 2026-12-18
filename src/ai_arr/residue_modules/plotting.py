"""Plotting helpers for residue-module attention analysis."""

import logging

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from ai_arr.residue_modules.analysis import validate_attention_matrix


def _canonical_partition_labels(labels):
    """Relabel a partition by first appearance for deterministic plotting."""
    values = np.asarray(labels)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("consensus labels must be a nonempty 1D array")
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("consensus labels must be integers")

    mapping = {}
    canonical = np.empty(values.size, dtype=int)
    for index, raw_label in enumerate(values.tolist()):
        label = int(raw_label)
        if label not in mapping:
            mapping[label] = len(mapping)
        canonical[index] = mapping[label]
    return canonical


def plot_consensus_partition_comparison(
    results_by_mode,
    *,
    residue_offset,
    save_path,
):
    """Plot every candidate consensus for asymmetric and symmetrized modes."""
    modes = (
        ("asymmetric", "Asymmetric"),
        ("symmetrized", "Symmetrized"),
    )
    missing_modes = [mode for mode, _ in modes if mode not in results_by_mode]
    if missing_modes:
        raise ValueError(f"Missing bootstrap results for modes: {missing_modes}")

    prepared = {}
    token_count = None
    maximum_modules = 0
    for mode, _ in modes:
        result = results_by_mode[mode]
        candidates = tuple(sorted(result.candidates, key=lambda item: item.n_modules))
        if not candidates:
            raise ValueError(f"{mode} bootstrap result has no candidates")
        rows = []
        for candidate in candidates:
            labels = _canonical_partition_labels(candidate.consensus_labels)
            boundary_support = np.asarray(candidate.boundary_support, dtype=float)
            if boundary_support.shape != (labels.size - 1,):
                raise ValueError(
                    f"{mode} k={candidate.n_modules} boundary support must have "
                    f"shape ({labels.size - 1},); got {boundary_support.shape}"
            )
            if not np.isfinite(boundary_support).all() or np.any(
                (boundary_support < 0) | (boundary_support > 1)
            ):
                raise ValueError("Boundary support must contain values from 0 to 1")
            if token_count is None:
                token_count = labels.size
            elif labels.size != token_count:
                raise ValueError("Consensus candidates must have equal residue counts")
            observed_modules = int(np.unique(labels).size)
            if observed_modules != candidate.n_modules:
                raise ValueError(
                    f"{mode} k={candidate.n_modules} consensus contains "
                    f"{observed_modules} modules"
                )
            maximum_modules = max(maximum_modules, observed_modules)
            rows.append((candidate, labels, boundary_support))
        prepared[mode] = (result, rows)

    figure_height = 5.0 + 0.52 * sum(
        len(rows) for _, rows in prepared.values()
    )
    fig = plt.figure(figsize=(13, figure_height))
    grid = fig.add_gridspec(
        5,
        1,
        height_ratios=(1.2, 2.0, 0.35, 1.2, 2.0),
    )
    asymmetric_support_axis = fig.add_subplot(grid[0])
    asymmetric_partition_axis = fig.add_subplot(
        grid[1], sharex=asymmetric_support_axis
    )
    symmetrized_support_axis = fig.add_subplot(grid[3])
    symmetrized_partition_axis = fig.add_subplot(
        grid[4], sharex=symmetrized_support_axis
    )
    support_axes = (asymmetric_support_axis, symmetrized_support_axis)
    partition_axes = (asymmetric_partition_axis, symmetrized_partition_axis)
    color_map = mcolors.ListedColormap(
        plt.get_cmap("tab10")(np.arange(maximum_modules))
    )
    color_norm = mcolors.BoundaryNorm(
        np.arange(maximum_modules + 1) - 0.5,
        color_map.N,
    )
    candidate_counts = sorted(
        {
            candidate.n_modules
            for _, rows in prepared.values()
            for candidate, _, _ in rows
        }
    )
    candidate_colors = {
        count: plt.get_cmap("tab10")(index % 10)
        for index, count in enumerate(candidate_counts)
    }

    for support_axis, partition_axis, (mode, title) in zip(
        support_axes,
        partition_axes,
        modes,
    ):
        result, rows = prepared[mode]
        selected_count = result.selected.n_modules
        boundary_positions = np.arange(token_count - 1) + 0.5
        for candidate, _, boundary_support in rows:
            selected = candidate.n_modules == selected_count
            support_axis.plot(
                boundary_positions,
                boundary_support,
                color=candidate_colors[candidate.n_modules],
                linewidth=2.2 if selected else 1.1,
                alpha=1.0 if selected else 0.72,
                label=(
                    f"k={candidate.n_modules} selected"
                    if selected
                    else f"k={candidate.n_modules}"
                ),
                zorder=3 if selected else 2,
            )
        support_axis.set_title(
            f"{title} boundary support",
            fontsize=11,
            fontweight="bold",
        )
        support_axis.set_ylabel("Boundary\nsupport", fontsize=8)
        support_axis.set_ylim(-0.03, 1.03)
        support_axis.set_yticks((0.0, 0.5, 1.0))
        support_axis.tick_params(axis="y", labelsize=7)
        support_axis.grid(axis="y", color="0.88", linewidth=0.7)
        support_axis.legend(
            loc="upper left",
            bbox_to_anchor=(1.005, 1.02),
            frameon=False,
            fontsize=7,
        )

        matrix = np.stack([labels for _, labels, _ in rows])
        partition_axis.imshow(
            matrix,
            aspect="auto",
            interpolation="nearest",
            cmap=color_map,
            norm=color_norm,
        )
        partition_axis.set_title(
            f"{title} consensus partitions",
            fontsize=10,
            fontweight="bold",
        )
        partition_axis.set_ylabel("Candidate")
        partition_axis.set_yticks(np.arange(len(rows)))
        partition_axis.set_yticklabels(
            [
                (
                    f"k={candidate.n_modules}  SELECTED"
                    if candidate.n_modules == selected_count
                    else f"k={candidate.n_modules}"
                )
                for candidate, _, _ in rows
            ],
            fontsize=8,
        )
        for tick, (candidate, _, _) in zip(
            partition_axis.get_yticklabels(), rows
        ):
            if candidate.n_modules == selected_count:
                tick.set_fontweight("bold")

        for row_index, (candidate, labels, _) in enumerate(rows):
            boundary_indices = np.flatnonzero(labels[:-1] != labels[1:]) + 0.5
            partition_axis.vlines(
                boundary_indices,
                row_index - 0.46,
                row_index + 0.46,
                colors="white",
                linewidth=0.8,
            )
            silhouette = (
                "n/a"
                if candidate.silhouette_mean is None
                else f"{candidate.silhouette_mean:.3f}"
            )
            partition_axis.text(
                1.01,
                1.0 - (row_index + 0.5) / len(rows),
                f"stability {candidate.stability:.3f} | silhouette {silhouette}",
                transform=partition_axis.transAxes,
                ha="left",
                va="center",
                fontsize=7,
            )
        partition_axis.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        partition_axis.grid(
            which="minor", axis="y", color="white", linewidth=1.2
        )
        partition_axis.tick_params(which="minor", left=False)
        support_axis.tick_params(axis="x", labelbottom=False)
        partition_axis.tick_params(axis="x", labelbottom=False)

    if token_count is None:
        raise RuntimeError("Consensus plotting did not prepare any residue labels")
    regular_ticks = np.arange(0, token_count, 5)
    if regular_ticks.size and token_count - 1 - regular_ticks[-1] < 3:
        regular_ticks = regular_ticks[:-1]
    tick_positions = np.concatenate((regular_ticks, [token_count - 1]))
    partition_axes[-1].set_xticks(tick_positions)
    partition_axes[-1].set_xticklabels(
        [str(int(residue_offset + index)) for index in tick_positions],
        fontsize=8,
    )
    partition_axes[-1].tick_params(axis="x", labelbottom=True)
    partition_axes[-1].set_xlabel("Residue")
    fig.suptitle(
        "Bootstrap boundary support and consensus partitions",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "Colors identify modules within each row; colors are not matched across "
        "candidate counts or clustering modes.",
        ha="center",
        va="bottom",
        fontsize=7,
    )
    fig.subplots_adjust(left=0.14, right=0.76, bottom=0.08, top=0.94, hspace=0.28)
    try:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_attention_with_modules(
    attention,
    row_labels,
    *,
    residue_offset=357,
    vmax=0.05,
    save_path="attention.png",
    col_labels=None,
    row_indices=None,
    col_indices=None,
    annotation=None,
):
    """Save an attention heatmap with residue indices and module labels."""
    matrix = np.asarray(attention)
    if matrix.ndim != 2 or matrix.size == 0:
        raise ValueError(f"attention must be a nonempty 2D matrix; got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("attention must contain only finite values")
    row_count, column_count = matrix.shape
    if len(row_labels) != row_count:
        raise ValueError("row_labels length must match attention rows")
    if col_labels is None:
        col_labels = row_labels[:column_count]
    if len(col_labels) != column_count:
        raise ValueError("col_labels length must match attention columns")
    if row_indices is not None and len(row_indices) != row_count:
        raise ValueError("row_indices length must match attention rows")
    if col_indices is not None and len(col_indices) != column_count:
        raise ValueError("col_indices length must match attention columns")

    attention_min = float(np.min(matrix))
    attention_median = float(np.median(matrix))
    descending = np.sort(matrix, axis=None)[::-1]
    attention_max = float(descending[0])
    attention_second_max = float(descending[min(1, descending.size - 1)])
    attention_third_max = float(descending[min(2, descending.size - 1)])

    figure_size = (32, 28) if residue_offset == 1 else (8, 7)
    fig, ax = plt.subplots(figsize=figure_size)
    customized = plt.get_cmap("hot")
    color_map = mcolors.LinearSegmentedColormap.from_list(
        "trunc_customized",
        customized(np.linspace(0.0, 1.0, 256)),
    )

    vmin = attention_min + 0.0005
    # This historical 57-token range is intentionally a manual visualization
    # choice and does not affect the matrices or module assignments.
    if residue_offset > 357:
        vmax = 0.0230
        vmin = 0.0130
    image = ax.imshow(
        matrix,
        cmap=color_map,
        vmin=vmin,
        vmax=vmax,
        origin="upper",
        interpolation="nearest",
    )

    colorbar_axis = fig.add_axes((0.85, 0.3, 0.02, 0.4))
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.ax.tick_params(labelsize=7)
    for tick in colorbar.ax.get_yticklabels():
        tick.set_fontweight("bold")

    ax.set_xticks(np.arange(column_count))
    ax.set_yticks(np.arange(row_count))
    if col_indices is None:
        x_labels = [str(index + residue_offset) for index in range(column_count)]
    else:
        x_labels = [str(int(index) + residue_offset) for index in col_indices]
    if row_indices is None:
        y_labels = [str(index + residue_offset) for index in range(row_count)]
    else:
        y_labels = [str(int(index) + residue_offset) for index in row_indices]
    ax.set_xticklabels(x_labels, rotation=90, fontsize=7, fontweight="bold")
    ax.set_yticklabels(y_labels, rotation=0, fontsize=7, fontweight="bold")

    cluster_axis = ax.secondary_xaxis("bottom")
    cluster_axis.spines["bottom"].set_position(("outward", 24))
    cluster_axis.spines["bottom"].set_color("lightgray")
    cluster_axis.spines["bottom"].set_linewidth(0.8)
    for side in ("top", "left", "right"):
        cluster_axis.spines[side].set_visible(False)
    cluster_axis.set_xticks(np.arange(column_count))
    cluster_axis.set_xticklabels(
        [str(label) for label in col_labels],
        rotation=0,
        fontsize=8,
        fontweight="bold",
        fontstyle="italic",
    )
    cluster_axis.tick_params(axis="x", length=0, pad=3)
    ax.set_xlabel("clusters", fontweight="bold", labelpad=14)
    ax.set_ylabel("")
    ax.text(
        -0.012,
        -0.038,
        "residue\nindex",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7,
        fontweight="bold",
        fontstretch="condensed",
        linespacing=0.8,
        clip_on=False,
    )
    plt.tight_layout(rect=(0, 0.025, 0.9, 1))

    fig.text(
        0.6,
        0.00,
        (
            f"min={attention_min:.4f}, median={attention_median:.4f}, "
            f"max={attention_max:.4f}, max2={attention_second_max:.4f}, "
            f"max3={attention_third_max:.4f}|vmin={vmin:.4f}, vmax={vmax:.4f}"
        ),
        fontsize=6,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    if annotation:
        fig.text(
            0.98,
            0.98,
            str(annotation),
            fontsize=7,
            fontweight="bold",
            fontstretch="condensed",
            ha="right",
            va="top",
            linespacing=1.3,
        )

    try:
        fig.savefig(save_path, dpi=300)
    finally:
        plt.close(fig)


def reprocessed_attention_vmax(attention, *, target_is_v2rpp, residue_offset):
    """Return the historical percentile-based upper color limit."""
    matrix = validate_attention_matrix(attention)
    if target_is_v2rpp:
        top_fraction = 0.075 if residue_offset > 357 else 0.125
    else:
        top_fraction = 0.005
    flattened = matrix.ravel()
    selected_count = max(int(flattened.size * top_fraction), 1)
    return float(np.partition(flattened, -selected_count)[-selected_count])


def _plot_cluster_comparison_band(
    axis,
    labels_by_mode,
    *,
    mode_order,
    token_count,
    residue_offset,
):
    labels = {}
    for mode in mode_order:
        values = np.asarray(labels_by_mode[mode])
        if values.shape != (token_count,):
            raise ValueError(
                f"{mode} labels must have shape ({token_count},); got {values.shape}"
            )
        labels[mode] = values

    axis.set_xlim(-0.5, token_count - 0.5)
    axis.set_ylim(-0.4, len(mode_order) + 0.65)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)

    residue_y = len(mode_order) + 0.2
    mode_y = {
        mode: len(mode_order) - index - 0.95
        for index, mode in enumerate(mode_order)
    }
    for index in range(token_count):
        axis.text(
            index,
            residue_y,
            str(residue_offset + index),
            rotation=90,
            ha="center",
            va="center",
            fontsize=5.8,
            fontweight="bold",
        )
        for mode in mode_order:
            axis.text(
                index,
                mode_y[mode],
                str(labels[mode][index]),
                ha="center",
                va="center",
                fontsize=6.2,
                fontweight="bold",
                fontstyle="italic",
            )

    for upper_mode, lower_mode in zip(mode_order, mode_order[1:]):
        axis.axhline(
            (mode_y[upper_mode] + mode_y[lower_mode]) / 2,
            color="0.65",
            linewidth=0.9,
        )
    axis.text(
        -1.15,
        residue_y,
        "residue\nindex",
        ha="right",
        va="center",
        fontsize=7,
        fontweight="bold",
        linespacing=0.8,
        clip_on=False,
    )
    for mode in mode_order:
        axis.text(
            token_count + 0.25,
            mode_y[mode],
            mode,
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            clip_on=False,
        )


def plot_ensemble_attention_summary(
    mean_attention,
    standard_deviation,
    labels_by_mode,
    annotations_by_mode,
    *,
    attention_title,
    attention_vmax=None,
    mode_order,
    residue_offset,
    target_is_v2rpp,
    save_path,
):
    """Plot shared attention and dispersion with one or two module-label rows."""
    mean = validate_attention_matrix(mean_attention)
    mode_order = tuple(mode_order)
    if not mode_order or len(mode_order) > 2 or len(set(mode_order)) != len(
        mode_order
    ):
        raise ValueError("mode_order must contain one or two distinct modes")
    for mapping_name, mapping in (
        ("labels_by_mode", labels_by_mode),
        ("annotations_by_mode", annotations_by_mode),
    ):
        missing = [mode for mode in mode_order if mode not in mapping]
        if missing:
            raise ValueError(f"{mapping_name} is missing modes: {missing}")

    panels = [
        (
            str(attention_title),
            mean,
            (
                float(attention_vmax)
                if attention_vmax is not None
                else reprocessed_attention_vmax(
                    mean,
                    target_is_v2rpp=target_is_v2rpp,
                    residue_offset=residue_offset,
                )
            ),
        )
    ]
    if standard_deviation is not None:
        std = validate_attention_matrix(standard_deviation)
        if std.shape != mean.shape:
            raise ValueError(
                "standard_deviation shape must match mean_attention: "
                f"{std.shape} vs {mean.shape}"
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            coefficient = np.where(mean > 0, std / mean, np.nan)
        finite_coefficient = coefficient[np.isfinite(coefficient)]
        if finite_coefficient.size == 0:
            raise ValueError("coefficient of variation has no finite values")
        displayed_coefficient = np.where(
            np.isfinite(coefficient), coefficient, 0.0
        )
        coefficient_vmax = float(np.percentile(finite_coefficient, 99))
        if coefficient_vmax <= 0:
            coefficient_vmax = max(float(finite_coefficient.max()), 1e-6)
        standard_deviation_vmax = float(np.percentile(std, 99))
        if standard_deviation_vmax <= 0:
            standard_deviation_vmax = max(float(std.max()), 1e-6)
        panels.extend(
            (
                (
                    "Coefficient of variation",
                    displayed_coefficient,
                    coefficient_vmax,
                ),
                (
                    "Across-model standard deviation",
                    std,
                    standard_deviation_vmax,
                ),
            )
        )

    token_count = mean.shape[1]
    figure_height = 6.0 * len(panels)
    fig = plt.figure(figsize=(9, figure_height))
    outer_grid = fig.add_gridspec(len(panels), 1, hspace=0.08)
    heatmap_axes = []
    label_axes = []
    for panel_index in range(len(panels)):
        panel_grid = outer_grid[panel_index].subgridspec(
            2,
            1,
            height_ratios=(1.0, 0.13 if len(mode_order) == 1 else 0.18),
            hspace=0.015,
        )
        heatmap_axes.append(fig.add_subplot(panel_grid[0]))
        label_axes.append(fig.add_subplot(panel_grid[1]))
    color_map = mcolors.LinearSegmentedColormap.from_list(
        "trunc_customized",
        plt.get_cmap("hot")(np.linspace(0.0, 1.0, 256)),
    )
    for panel_index, (axis, label_axis, (title, matrix, vmax)) in enumerate(
        zip(heatmap_axes, label_axes, panels)
    ):
        vmin = float(np.min(matrix)) + 0.0005
        if residue_offset > 357:
            vmin, vmax = 0.0130, 0.0230
        elif vmin >= vmax:
            vmin = float(np.min(matrix))
            if vmin >= vmax:
                vmax = vmin + 1e-6
        image = axis.imshow(
            matrix,
            cmap=color_map,
            vmin=vmin,
            vmax=vmax,
            origin="upper",
            interpolation="nearest",
        )
        axis.set_title(title, fontsize=11, fontweight="bold", pad=8)
        axis.set_xticks([])
        axis.set_yticks(np.arange(mean.shape[0]))
        axis.set_yticklabels(
            [str(residue_offset + index) for index in range(mean.shape[0])],
            fontsize=6.5,
            fontweight="bold",
        )
        axis.set_ylabel("")
        _plot_cluster_comparison_band(
            label_axis,
            labels_by_mode,
            mode_order=mode_order,
            token_count=token_count,
            residue_offset=residue_offset,
        )

        colorbar_bounds = (
            (1.045, 0.08, 0.027, 0.34)
            if panel_index == 0
            else (1.045, 0.24, 0.027, 0.5)
        )
        colorbar_axis = axis.inset_axes(colorbar_bounds)
        colorbar = fig.colorbar(image, cax=colorbar_axis)
        colorbar.ax.tick_params(labelsize=7)

    attention_axis = heatmap_axes[0]
    annotation_y = (0.98,) if len(mode_order) == 1 else (0.98, 0.69)
    for mode, y_position in zip(mode_order, annotation_y):
        attention_axis.text(
            1.045,
            y_position,
            str(annotations_by_mode[mode]),
            transform=attention_axis.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            fontweight="bold",
            linespacing=1.25,
            clip_on=False,
        )
    fig.subplots_adjust(
        left=0.09,
        right=0.78,
        bottom=0.035,
        top=0.975,
    )
    fig.canvas.draw()
    for heatmap_axis, label_axis in zip(heatmap_axes, label_axes):
        heatmap_position = heatmap_axis.get_position()
        label_position = label_axis.get_position()
        label_axis.set_position(
            (
                heatmap_position.x0,
                label_position.y0,
                heatmap_position.width,
                label_position.height,
            )
        )
    try:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_clustered_attention(
    attention,
    labels,
    *,
    residue_offset,
    save_path,
    reprocessed,
    target_is_v2rpp,
    annotation=None,
):
    """Save the primary clustered-attention heatmap."""
    matrix = validate_attention_matrix(attention)
    vmax = 0.027
    if reprocessed:
        vmax = reprocessed_attention_vmax(
            matrix,
            target_is_v2rpp=target_is_v2rpp,
            residue_offset=residue_offset,
        )
    plot_attention_with_modules(
        matrix,
        labels,
        residue_offset=residue_offset,
        vmax=vmax,
        save_path=save_path,
        annotation=annotation,
    )


def plot_attention_dispersion(
    standard_deviation,
    labels,
    *,
    residue_offset,
    save_path,
    tag="",
    stack=None,
    member_names=None,
    mean_attention=None,
    cv_save_path=None,
    annotation=None,
    logger=logging,
):
    """Save standard-deviation and optional coefficient-of-variation heatmaps."""
    if standard_deviation is None:
        logger.warning(
            f"[std heatmap] std_np is None ({tag}); skipping {save_path}"
        )
        return
    std = np.asarray(standard_deviation)
    if std.size == 0 or not np.isfinite(std).any():
        logger.warning(
            f"[std heatmap] empty/non-finite std ({tag}); skipping {save_path}"
        )
        return

    try:
        flat_index = int(np.nanargmax(std))
        row_raw, column_raw = np.unravel_index(flat_index, std.shape)
        row, column = int(row_raw), int(column_raw)
        residue_row = int(row) + int(residue_offset)
        residue_column = int(column) + int(residue_offset)
        logger.info(
            f"[std heatmap] most-deviated pixel ({tag}): "
            f"(i,j)=({row},{column}) residues=({residue_row},{residue_column}) "
            f"std={float(std[row, column]):.6g}"
        )
        if stack is not None:
            stack_array = np.asarray(stack)
            if stack_array.ndim == 3 and stack_array.shape[1:] == std.shape:
                values = stack_array[:, row, column]
                if member_names is not None and len(member_names) == len(values):
                    names = [str(name) for name in member_names]
                else:
                    names = [str(index) for index in range(len(values))]
                per_member = ", ".join(
                    f"{name}={float(value):.6g}"
                    for name, value in zip(names, values)
                )
                logger.info(
                    f"[std heatmap] per-matrix values at ({row},{column}) "
                    f"[mean={float(values.mean()):.6g}, "
                    f"std={float(values.std(ddof=0)):.6g}]: {per_member}"
                )
            else:
                logger.warning(
                    f"[std heatmap] stack shape {stack_array.shape} incompatible "
                    f"with std shape {std.shape}; skipping per-matrix value log"
                )
    except Exception as exc:
        logger.exception(
            f"[std heatmap] failed to log most-deviated pixel ({tag}): {exc}"
        )

    std_vmax = float(np.percentile(std, 99))
    if std_vmax <= 0:
        maximum = float(np.max(std))
        std_vmax = maximum if maximum > 0 else 1e-6
    plot_attention_with_modules(
        std,
        labels,
        residue_offset=residue_offset,
        vmax=std_vmax,
        save_path=save_path,
        annotation=annotation,
    )
    logger.info(
        f"[std heatmap] saved → {save_path} (vmax={std_vmax:.6g}, tag={tag})"
    )

    if mean_attention is None or cv_save_path is None:
        return
    try:
        mean = np.asarray(mean_attention, dtype=float)
        if mean.shape != std.shape:
            logger.warning(
                f"[cv heatmap] mean shape {mean.shape} != std shape {std.shape}; "
                f"skipping {cv_save_path}"
            )
            return
        with np.errstate(divide="ignore", invalid="ignore"):
            coefficient = np.where(mean > 0, std / mean, np.nan)
        finite = coefficient[np.isfinite(coefficient)]
        if finite.size == 0:
            logger.warning(
                f"[cv heatmap] no finite CV values ({tag}); skipping {cv_save_path}"
            )
            return
        cv_vmax = float(np.percentile(finite, 99))
        if cv_vmax <= 0:
            maximum = float(finite.max())
            cv_vmax = maximum if maximum > 0 else 1e-6
        plot_attention_with_modules(
            np.where(np.isfinite(coefficient), coefficient, 0.0),
            labels,
            residue_offset=residue_offset,
            vmax=cv_vmax,
            save_path=cv_save_path,
            annotation=annotation,
        )
        logger.info(
            f"[cv heatmap] saved → {cv_save_path} "
            f"(vmax={cv_vmax:.6g}, median={float(np.median(finite)):.6g}, "
            f"tag={tag})"
        )
    except Exception as exc:
        logger.exception(f"[cv heatmap] failed ({tag}): {exc}")
        raise
