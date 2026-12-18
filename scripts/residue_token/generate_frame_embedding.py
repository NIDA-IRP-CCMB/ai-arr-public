import os
import logging

import ai_arr.config as config
from ai_arr.utils.utils_io import (
    add_residue_cache_arguments,
    check_move_files,
    discover_model_prefixes,
    load_model_dataset,
    parse_common_args,
    set_path,
)
from ai_arr.core.trajectory_dataset import token_start_index
from ai_arr.utils.utils_tae import extract_and_save_frame_embeddings
from ai_arr.utils.utils_logging import setup_logging

import torch
import torch.nn.functional as F
import numpy as np


def add_frame_embedding_arguments(parser):
    add_residue_cache_arguments(parser)
    parser.add_argument(
        "--overwrite_frame_embeddings",
        action="store_true",
        help="regenerate the frame-embedding artifact when it already exists",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--embedding_model_index", "--embedding-model-index",
        type=int,
        default=None,
        help=(
            "zero-based ensemble member used to generate frame embeddings; required "
            "when the run contains multiple checkpoints"
        ),
    )
    selection.add_argument(
        "--select_embedding_model_by_reconstruction",
        "--select-embedding-model-by-reconstruction",
        action="store_true",
        help=(
            "opt in to the historical 20-batch selection of the member with the "
            "lowest tail-to-tail reconstruction loss"
        ),
    )


def evaluate_reconstruction_balance(
        model,
        dataloader,
        model_prefix,
        use_huber: bool = False,
        huber_delta: float = 0.1,
        max_batches: int | None = None,
        weight_fn=None,  # optional: fn(X, X_hat, batch_meta) -> weight tensor same shape as X
        verbose: bool = True,
):
    """
    Post-hoc evaluation of a trained TAE's reconstruction error balance.

    Computes:
      - total loss
      - per-row loss (tail tokens)
      - per-column loss (all residues)
      - block losses: tail->body vs tail->tail

    Args
    ----
    use_huber : bool
      If True, use Huber loss on elementwise errors; else MSE.
    huber_delta : float
      Huber delta.
    max_batches : int | None
      If set, limit the number of batches processed (for quick diagnostics).
    weight_fn : callable | None
      Optional hook to produce an elementwise weight tensor W of same shape as X.
      Signature: weight_fn(X, X_hat, batch_meta) -> W
    verbose : bool

    Returns
    -------
    metrics : dict
        {
          'model_name': str,
          'residue_offset': int,
          'N_tail': int,
          'N_total': int,
          'L_total': float,
          'L_tail': float,        # mean loss over tail->tail block
          'L_body': float,        # mean loss over tail->body block
          'tail_over_body_ratio': float,
          'row_loss': np.ndarray, # [N_tail]
          'col_loss': np.ndarray, # [N_total]
          'tail_cols': np.ndarray # indices into columns that are tail residues
          'body_cols': np.ndarray # indices into columns that are body residues
        }
    """

    device = next(model.parameters()).device
    model.eval()

    # Column partition from your dataset metadata
    # - tokens are tail residues (rows)
    # - columns span the features; features are distances to all system residues (N_total)
    chains = np.array(dataloader.dataset.datasets[0].chains)
    N_total = model.input_dim

    # Use model.num_tokens to identify the tail residues dynamically.
    # The tokens are the model.num_tokens residues just before the 'V' chain in the system.

    # 0-based index of the first token residue within the SYSTEM's column list
    # e.g., if system=447, v=29, num_tokens=62, tokens are 356..417
    start_idx = token_start_index(chains, model.num_tokens)
    end_idx = start_idx + model.num_tokens

    # But we only care about columns present in the model's INPUT (N_total)
    # If N_total=418 (B only), the indices > 417 are excluded.
    # If N_total=447 (B+V), all indices are included.
    tail_cols = np.arange(start_idx, end_idx)
    tail_cols = tail_cols[tail_cols < N_total]

    body_cols = np.setdiff1d(np.arange(N_total), tail_cols)

    # Accumulators
    row_loss_sum = None  # torch, shape [N_tail]
    col_loss_sum = None  # torch, shape [N_total]
    total_loss_sum = 0.0
    n_batches = 0

    # For block losses (tail->tail vs tail->body) we track sums and counts explicitly
    tail_block_sum = 0.0
    tail_block_den = 0
    body_block_sum = 0.0
    body_block_den = 0

    loss_name = "Huber" if use_huber else "MSE"
    if verbose:
        logging.info(
            f"Evaluating reconstruction with {loss_name} loss | huber_delta={huber_delta if use_huber else 'n/a'}")
        logging.info(f"Discovered model: {os.path.basename(model_prefix)}")
        logging.info(f"Tail columns: {len(tail_cols)}, Body columns: {len(body_cols)}")

    for b_idx, batch in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break

        # Expecting batch to contain only X; if your dataset returns (X, meta), adapt here.
        # We'll support (X) or (X, meta) gracefully:
        if isinstance(batch, (list, tuple)) and len(batch) >= 1:
            X = batch[0]
            batch_meta = batch[1] if len(batch) > 1 else None
        else:
            X = batch
            batch_meta = None

        X = X.to(device)  # [B, N_tail, N_total]
        with torch.no_grad():
            X_hat = model(X)  # same shape

        # Elementwise squared residuals
        resid = X_hat - X

        if use_huber:
            # Smooth L1 is PyTorch's Huber
            # reduction='none' to keep per-element contributions
            elem_loss = F.smooth_l1_loss(X_hat, X, beta=huber_delta, reduction='none')
        else:
            elem_loss = resid * resid  # elementwise MSE

        # Optional elementwise weighting
        if weight_fn is not None:
            with torch.no_grad():
                W = weight_fn(X, X_hat, batch_meta)  # expect shape [B, N_tail, N_total]
                if not torch.is_tensor(W):
                    raise ValueError("weight_fn must return a torch.Tensor of same shape as X")
                if W.shape != X.shape:
                    raise ValueError(f"weight_fn returned shape {W.shape}, expected {X.shape}")
            elem_loss = elem_loss * W.to(elem_loss.device)

        # Per-row and per-column means for this batch
        # row_loss_batch: [N_tail]; col_loss_batch: [N_total]
        row_loss_batch = elem_loss.mean(dim=(0, 2))
        col_loss_batch = elem_loss.mean(dim=(0, 1))

        # Initialize accumulators on first batch
        if row_loss_sum is None:
            row_loss_sum = torch.zeros_like(row_loss_batch)
        if col_loss_sum is None:
            col_loss_sum = torch.zeros_like(col_loss_batch)

        row_loss_sum += row_loss_batch
        col_loss_sum += col_loss_batch

        # Total mean loss for logging
        total_loss_sum += elem_loss.mean().item()
        n_batches += 1

        # Block losses
        # tail->tail block: columns in tail_cols
        # tail->body block: columns in body_cols
        # We'll average per-element across batch to avoid shape pitfalls
        tail_block = elem_loss[:, :, tail_cols]  # [B, N_tail, |tail_cols|]
        body_block = elem_loss[:, :, body_cols]  # [B, N_tail, |body_cols|]

        tail_block_sum += tail_block.sum().item()
        tail_block_den += int(np.prod(tail_block.shape))
        body_block_sum += body_block.sum().item()
        body_block_den += int(np.prod(body_block.shape))

    if n_batches == 0:
        raise RuntimeError("No batches were processed. Check dataloader or max_batches setting.")

    # Final averages
    row_loss = (row_loss_sum / n_batches).detach().cpu().numpy()  # [N_tail]
    col_loss = (col_loss_sum / n_batches).detach().cpu().numpy()  # [N_total]
    L_total = total_loss_sum / n_batches
    L_tail = tail_block_sum / max(tail_block_den, 1)
    L_body = body_block_sum / max(body_block_den, 1)
    ratio = (L_tail / L_body) if L_body > 0 else float('inf')

    if verbose:
        logging.info(
            f"[Eval] L_total={L_total:.4e} | L_tail={L_tail:.4e} | L_body={L_body:.4e} | tail/body={ratio:.2f}x")

    # Shapes from the last batch we saw (through sums)
    N_tail = row_loss.shape[0]
    N_total = col_loss.shape[0]

    return {
        "model_name": os.path.basename(model_prefix),
        "N_tail": N_tail,
        "N_total": N_total,
        "L_total": float(L_total),
        "L_tail": float(L_tail),
        "L_body": float(L_body),
        "tail_over_body_ratio": float(ratio),
        "row_loss": row_loss,  # per tail residue (tokens)
        "col_loss": col_loss,  # per all residues (columns)
        "tail_cols": tail_cols,
        "body_cols": body_cols,
    }


def print_recon_summary(metrics, topk_rows: int = 8, topk_cols: int = 8):
    """
    Pretty-print a short summary from evaluate_reconstruction_balance metrics.
    """

    rl = metrics["row_loss"]
    cl = metrics["col_loss"]
    worst_rows = np.argsort(-rl)[:topk_rows]
    worst_cols = np.argsort(-cl)[:topk_cols]

    # Format losses to 4 decimal places
    row_info = [(int(i), f"{rl[i]:.4f}") for i in worst_rows]
    col_info = [(int(i), f"{cl[i]:.4f}") for i in worst_cols]

    logging.info(f"Worst tail residues (rows): {row_info}")
    logging.info(f"Worst columns (all residues): {col_info}")


def select_embedding_model_by_reconstruction(dataloader, models, model_prefixes):
    if not models or len(models) != len(model_prefixes):
        raise ValueError("Loaded models and checkpoint prefixes must be nonempty and aligned")

    metrics_by_model = []
    for model, model_prefix in zip(models, model_prefixes):
        metrics = evaluate_reconstruction_balance(
            model,
            dataloader,
            model_prefix,
            use_huber=False,
            huber_delta=0.1,
            max_batches=20,
        )
        print_recon_summary(metrics)
        metrics_by_model.append(metrics)

    selected_index = min(
        enumerate(metrics_by_model), key=lambda item: item[1]["L_tail"]
    )[0]
    ratios = [metrics["tail_over_body_ratio"] for metrics in metrics_by_model]
    ratio_index = int(np.argmin(ratios))
    logging.info(
        "Historical reconstruction selection chose member %d with L_tail=%.4e",
        selected_index,
        metrics_by_model[selected_index]["L_tail"],
    )
    logging.info(
        "Minimum tail/body ratio is %.2f for member %d; ensemble mean is %.2f",
        ratios[ratio_index],
        ratio_index,
        float(np.mean(ratios)),
    )
    return models[selected_index], selected_index


def resolve_embedding_model_index(args, model_prefixes):
    if not model_prefixes:
        raise ValueError("No checkpoint prefixes were discovered")
    if args.select_embedding_model_by_reconstruction:
        return None
    if args.embedding_model_index is None:
        if len(model_prefixes) != 1:
            raise ValueError(
                f"Discovered {len(model_prefixes)} checkpoints. Pass "
                "--embedding_model_index to choose the checkpoint used for frame "
                "embeddings, or opt in to "
                "--select_embedding_model_by_reconstruction."
            )
        return 0
    if (
        args.embedding_model_index < 0
        or args.embedding_model_index >= len(model_prefixes)
    ):
        raise ValueError(
            f"embedding_model_index must be between 0 and {len(model_prefixes) - 1}, "
            f"got {args.embedding_model_index}"
        )
    return args.embedding_model_index


def main():
    job_name = "generate_frame_embedding"
    args = parse_common_args(job_name, configure_parser=add_frame_embedding_arguments)
    model_path_prefix = set_path(args)

    embedding_path = f"{model_path_prefix}_frame_embeddings.csv.gz"
    embedding_exists = (
        os.path.isfile(embedding_path)
        and os.path.getsize(embedding_path) > 0
    )
    reuse_existing = embedding_exists and not args.overwrite_frame_embeddings
    log_path = os.path.join(config.plot_dir, f"{config.model_prefix}_{job_name}.log")
    if reuse_existing and os.path.isfile(log_path):
        log_path = os.path.join(
            config.plot_dir,
            f"{config.model_prefix}_{job_name}_skipped.log",
        )
    setup_logging(log_path)

    if reuse_existing:
        logging.info(
            "Frame embeddings already exist at %s; skipping generation. "
            "Pass --overwrite_frame_embeddings to regenerate them.",
            embedding_path,
        )
        return
    if embedding_exists:
        logging.info("Overwriting existing frame embeddings at %s", embedding_path)

    check_move_files(model_path_prefix)

    available_prefixes = discover_model_prefixes(model_path_prefix)
    requested_index = resolve_embedding_model_index(args, available_prefixes)
    dataloader, models, model_prefixes, _residue_offset = load_model_dataset(
        args, model_path_prefix, model_index=requested_index
    )
    if requested_index is None:
        selected_model, selected_index = select_embedding_model_by_reconstruction(
            dataloader, models, model_prefixes
        )
    else:
        selected_model = models[0]
        selected_index = requested_index
        logging.info(
            "Using explicitly selected embedding model %d: %s",
            selected_index,
            os.path.basename(model_prefixes[0]),
        )
    embedding_device = next(selected_model.parameters()).device
    logging.info(
        "Saving frame embeddings from ensemble member %d on %s "
        "(PyTorch CPU threads: %d)",
        selected_index,
        embedding_device,
        torch.get_num_threads(),
    )
    extract_and_save_frame_embeddings(selected_model, dataloader, model_path_prefix)


if __name__ == "__main__":
    main()
