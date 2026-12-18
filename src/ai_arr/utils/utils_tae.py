import gc
import json
import logging
import math
import random
import time
from datetime import datetime
from numbers import Integral

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import ai_arr.config as config
from ai_arr.config import train_params
from ai_arr.core.transformer_autoencoder_protein import (
    TransformerAutoEncoder,
    ensure_decoder_mask_coverage,
)

# Set seeds
random.seed(config.seed)
np.random.seed(config.seed)
torch.manual_seed(config.seed)


def get_dataloader(dataset, batch_size=8, shuffle=False, num_workers=4):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )


def train_autoencoder_only(
        model, dataloader,
        num_epochs=20, lr=1e-4,
        device=(
                "cuda" if torch.cuda.is_available() else
                "mps" if torch.backends.mps.is_available() else
                "cpu"
        )
):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_losses = []

    logging.info(f"device: {device}")
    logging.info(f"dropout layers training mode: {model.training}")
    start_time = datetime.now()
    logging.info(f"starting timestamp: {start_time}")
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for batch in dataloader:
            if isinstance(batch, (list, tuple)) and len(batch) >= 1:
                x = batch[0]  # use only the data tensor
            elif isinstance(batch, torch.Tensor):
                x = batch
            else:
                logging.error(f"Unexpected batch format: {type(batch)}")
                raise ValueError(f"Unexpected batch format: {type(batch)}")

            x = x.to(device)

            optimizer.zero_grad()
            x_recon = model(x)
            # model_output = model(x)
            # # Handle the case where model returns a tuple
            # x_recon = model_output[0] if isinstance(model_output, tuple) else model_output
            loss = criterion(x_recon, x)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        train_losses.append(avg_loss)
        logging.info(f"Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.6f}")

    end_time = datetime.now()
    duration = end_time - start_time
    logging.info(f"Execution time: {duration.total_seconds():.3f} seconds")

    return train_losses


def _build_rect_separation_weight(
        T: int,
        R: int,
        token_start: int | None,
        device: str | torch.device,
        dtype: torch.dtype,
        ramp: dict[int, float] | None = None,
        # e.g., {0:0.5, 1:0.7, 2:0.9} → down-weight first few *tokens* (rows)
        row_head_decay: dict[int, float] | None = None,
        plateau_start: int = 5,
        col_tail_scale: float = 1.0,  # e.g., 2.0 to emphasize tail→tail
        # optional: keep overall mean weight ~1 to avoid implicit LR shift
        normalize_mean: bool = True,
) -> torch.Tensor | None:
    """
    Build a rectangular (T x R) weight matrix W where W[i,j] = w(|I[i] - J[j]|),
    using global residue indices:
      I[i] = token_start + i (if token_start is None, assume tokens are the last T residues: R - T + i)
      J[j] = j (features are distances to all residues in order)
    """
    if ramp is None:
        ramp = {0: 0.0, 1: 0.00, 2: 0.10, 3: 0.30, 4: 0.50}

    if token_start is None:
        token_start = config.total_residues_b - T  # assume tail tokens are the last T residues of chain B

    I = torch.arange(token_start, token_start + T, device=device)  # (T,)
    J = torch.arange(R, device=device)  # (R,)
    D = (I[:, None] - J[None, :]).abs()  # (T, R)

    W = torch.zeros((T, R), device=device, dtype=dtype)
    for d, w in ramp.items():
        W[D == d] = w
    W[D >= plateau_start] = 1.0

    # --- down-weight the first few C-tail tokens (rows) ---
    if row_head_decay is None:
        row_head_decay = {0: 0.1, 1: 0.3, 2: 0.5, 3: 0.7, 4: 0.9}

    if row_head_decay:
        row_scale = torch.ones(T, device=device, dtype=dtype)
        for rel_row, scale in row_head_decay.items():
            if 0 <= rel_row < T:
                row_scale[rel_row] = scale
        W = W * row_scale[:, None]

    # --- column tail boost (emphasize tail→tail terms) ---
    if col_tail_scale != 1.0:
        tail_start = token_start
        tail_end = token_start + T
        col_scale = torch.ones(R, device=device, dtype=dtype)
        # safe slice clamp
        s = max(0, int(tail_start))
        e = min(R, int(tail_end) - 3)  # don't care about the last 3 residues 416-418
        if e > s:
            col_scale[s:e] *= float(col_tail_scale)
            W = W * col_scale[None, :]

    if normalize_mean:
        W = W / (W.mean() + 1e-12)

    return W


def _weighted_mse_rect(recon: torch.Tensor, target: torch.Tensor, W_rect: torch.Tensor) -> torch.Tensor:
    """
    Weighted MSE for rectangular inputs:
      recon, target: (B, T, R)
      W_rect: (T, R)
    Returns scalar loss.
    """
    Wb = W_rect.to(device=recon.device, dtype=recon.dtype)  # (T, R)
    diff2 = (recon - target) ** 2  # (B, T, R)
    wsum = Wb.sum().clamp_min(1e-12)
    loss_per_batch = (diff2 * Wb).flatten(start_dim=1).sum(dim=1) / wsum
    return loss_per_batch.mean()


def make_rect_separation_weighted_mse_only(token_start: int | None = None,
                                           ramp: dict | None = None,
                                           plateau_start: int = 5):
    """
    Returns a criterion(recon, x) that builds a (T x R) separation-weight matrix lazily
    on the first call using the observed x.shape (B, T, R), then reuses it.
    """
    state = {"W_rect": None}

    def _criterion(recon: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if state["W_rect"] is None:
            _, T, R = x.shape
            state["W_rect"] = _build_rect_separation_weight(
                T=T, R=R, token_start=token_start,
                device=x.device, dtype=torch.float32,
                ramp=ramp, plateau_start=plateau_start
            )
        return _weighted_mse_rect(recon, x, state["W_rect"])

    # expose the weight for metrics if needed
    _criterion.get_weight = lambda: state["W_rect"]
    return _criterion


def make_rect_separation_weighted_mse(
        token_start: int | None = None,
        ramp: dict | None = None,
        plateau_start: int = 5,
        *,
        use_tail_huber: bool = False,  # True works with a large col_tail_scale in _build_rect_separation_weight
        huber_beta: float = 0.1,
):
    """
    Returns a criterion(recon, x) that builds a (T x R) separation-weight matrix lazily
    on the first call using the observed x.shape (B, T, R), then reuses it.

    If use_tail_huber=True: use Huber (Smooth L1) on the tail→tail block (columns corresponding to tail),
    and MSE elsewhere. Weights from _build_rect_separation_weight are applied elementwise.

    Huber (Smooth L1) loss behaves quadratically for small errors and linearly for large errors. Unlike MSE, which
    increases loss quadratically with error magnitude and can be dominated by outliers, the Huber formulation limits
    the influence of large deviations while still providing precise gradients for small ones. This makes it more robust
    in regions with high noise or variability.
    """
    state = {"W_rect": None, "tail_mask": None}  # tail_mask: (1, T, R), bool

    def _criterion(recon: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if state["W_rect"] is None:
            _, T, R = x.shape
            # build weights (may include column tail boost etc.)
            state["W_rect"] = _build_rect_separation_weight(
                T=T, R=R, token_start=token_start,
                device=x.device, dtype=torch.float32,
                ramp=ramp, plateau_start=plateau_start,
            )
            # build tail column mask based on token_start/T
            if token_start is None:
                tail_start = R - T
            else:
                tail_start = int(token_start)
            tail_end = min(R, tail_start + T - 3)  # don't care about the last 3 residues 416-418
            col_mask = torch.zeros(R, dtype=torch.bool, device=x.device)
            if tail_end > tail_start:
                col_mask[tail_start:tail_end] = True
            state["tail_mask"] = col_mask.view(1, 1, R).expand(1, T, R)  # (1, T, R)

        W = state["W_rect"].to(device=x.device, dtype=x.dtype)  # (T, R)
        Wb = W.view(1, *W.shape)  # (1, T, R)
        diff = recon - x  # (B, T, R)

        if use_tail_huber:
            # robust on tail→tail, MSE elsewhere
            elem_huber = torch.nn.functional.smooth_l1_loss(recon, x, beta=huber_beta, reduction='none')
            elem_mse = diff * diff
            elem_loss = torch.where(state["tail_mask"], elem_huber, elem_mse)
        else:
            elem_loss = diff * diff

        # weighted mean over all elements
        wsum = W.sum().clamp_min(1e-12)
        loss_per_batch = (elem_loss * Wb).flatten(start_dim=1).sum(dim=1) / wsum
        return loss_per_batch.mean()

    # expose the weight for metrics if needed (unchanged)
    _criterion.get_weight = lambda: state["W_rect"]
    return _criterion


VALID_RECONSTRUCTION_LOSSES = {"full", "weighted", "masked_only"}


def masking_is_enabled(model) -> bool:
    return (
        getattr(model, "decoder_input_mode", "input") == "masked_input"
        and getattr(model, "decoder_mask_prob", 0.0) > 0.0
    )


def validate_masked_training_config(model, reconstruction_loss: str, masked_loss_factor: float) -> bool:
    if reconstruction_loss not in VALID_RECONSTRUCTION_LOSSES:
        raise ValueError(
            f"reconstruction_loss must be one of {sorted(VALID_RECONSTRUCTION_LOSSES)}, "
            f"got {reconstruction_loss!r}"
        )
    masked_loss_factor = float(masked_loss_factor)
    if not math.isfinite(masked_loss_factor):
        raise ValueError("masked_loss_factor must be finite")

    masking_enabled = masking_is_enabled(model)
    if getattr(model, "decoder_input_mode", "input") == "input" and getattr(
            model, "decoder_mask_prob", 0.0
    ) != 0.0:
        raise ValueError("decoder_input_mode='input' requires decoder_mask_prob=0.0")
    if getattr(model, "decoder_input_mode", "input") == "masked_input" and not masking_enabled:
        raise ValueError("decoder_input_mode='masked_input' requires decoder_mask_prob > 0")

    if reconstruction_loss == "weighted":
        if not masking_enabled:
            raise ValueError("weighted reconstruction loss requires active decoder masking")
        if masked_loss_factor <= 1.0:
            raise ValueError("weighted reconstruction loss requires masked_loss_factor > 1")
    else:
        if masked_loss_factor != 1.0:
            raise ValueError(
                f"masked_loss_factor must be 1 for reconstruction_loss={reconstruction_loss!r}"
            )
        if reconstruction_loss == "masked_only" and not masking_enabled:
            raise ValueError("masked_only reconstruction loss requires active decoder masking")
    return masking_enabled


def expand_decoder_mask(decoder_mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if decoder_mask is None:
        raise ValueError("decoder_mask is required")
    if decoder_mask.ndim == 2:
        decoder_mask = decoder_mask.unsqueeze(-1)
    if decoder_mask.ndim != 3:
        raise ValueError(
            "decoder_mask must have shape (batch, tokens, 1) or "
            f"(batch, tokens, features), got {tuple(decoder_mask.shape)}"
        )
    if tuple(decoder_mask.shape[:2]) != tuple(reference.shape[:2]):
        raise ValueError(
            f"decoder_mask batch/token shape must be {tuple(reference.shape[:2])}, "
            f"got {tuple(decoder_mask.shape[:2])}"
        )
    if decoder_mask.shape[2] not in {1, reference.shape[2]}:
        raise ValueError(
            f"decoder_mask feature dimension must be 1 or {reference.shape[2]}, "
            f"got {decoder_mask.shape[2]}"
        )
    return decoder_mask.to(device=reference.device, dtype=torch.bool).expand_as(reference)


def mask_aware_weighted_mse(
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        spatial_weight: torch.Tensor,
        decoder_mask: torch.Tensor,
        reconstruction_loss: str,
        masked_loss_factor: float = 1.0,
) -> torch.Tensor:
    if reconstruction.shape != target.shape:
        raise ValueError(
            "reconstruction and target must have identical shapes, got "
            f"{tuple(reconstruction.shape)} and {tuple(target.shape)}"
        )
    if reconstruction_loss not in VALID_RECONSTRUCTION_LOSSES:
        raise ValueError(
            f"reconstruction_loss must be one of {sorted(VALID_RECONSTRUCTION_LOSSES)}, "
            f"got {reconstruction_loss!r}"
        )
    masked_loss_factor = float(masked_loss_factor)
    if not math.isfinite(masked_loss_factor):
        raise ValueError("masked_loss_factor must be finite")

    mask = expand_decoder_mask(decoder_mask, target)
    if reconstruction_loss == "weighted":
        if masked_loss_factor <= 1.0:
            raise ValueError("weighted reconstruction loss requires masked_loss_factor > 1")
        region_weight = torch.ones_like(target)
        region_weight.masked_fill_(mask, masked_loss_factor)
    elif reconstruction_loss == "masked_only":
        if masked_loss_factor != 1.0:
            raise ValueError("masked_loss_factor must be 1 for masked_only reconstruction loss")
        region_weight = mask.to(dtype=target.dtype)
    else:
        if masked_loss_factor != 1.0:
            raise ValueError("masked_loss_factor must be 1 for full reconstruction loss")
        region_weight = torch.ones_like(target)

    spatial_weight = spatial_weight.to(device=target.device, dtype=target.dtype)
    if tuple(spatial_weight.shape) != tuple(target.shape[1:]):
        raise ValueError(
            f"spatial_weight must have shape {tuple(target.shape[1:])}, "
            f"got {tuple(spatial_weight.shape)}"
        )
    combined_weight = region_weight * spatial_weight.unsqueeze(0)
    denominators = combined_weight.flatten(start_dim=1).sum(dim=1)
    if torch.any(denominators <= 0):
        raise ValueError("decoder_mask contains no weighted hidden elements")
    squared_error = (reconstruction - target).square()
    per_sample = (
        (squared_error * combined_weight).flatten(start_dim=1).sum(dim=1)
        / denominators
    )
    return per_sample.mean()


def reconstruction_metric_components(
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        decoder_mask: torch.Tensor,
) -> dict[str, float | int]:
    mask = expand_decoder_mask(decoder_mask, target)
    squared_error = (reconstruction - target).square()
    visible = ~mask
    return {
        "total_squared_error": float(squared_error.sum().item()),
        "total_count": squared_error.numel(),
        "masked_squared_error": float(squared_error.masked_select(mask).sum().item()),
        "masked_count": int(mask.sum().item()),
        "visible_squared_error": float(squared_error.masked_select(visible).sum().item()),
        "visible_count": int(visible.sum().item()),
    }


def finalize_reconstruction_metrics(components: dict[str, float | int]) -> dict[str, float | int | None]:
    total_count = int(components["total_count"])
    masked_count = int(components["masked_count"])
    visible_count = int(components["visible_count"])
    return {
        "total_mse": float(components["total_squared_error"]) / total_count,
        "masked_mse": (
            float(components["masked_squared_error"]) / masked_count
            if masked_count > 0 else None
        ),
        "visible_mse": (
            float(components["visible_squared_error"]) / visible_count
            if visible_count > 0 else None
        ),
        "mask_fraction": masked_count / total_count,
        "total_count": total_count,
        "masked_count": masked_count,
        "visible_count": visible_count,
    }


def weighted_masked_error_components(
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        decoder_mask: torch.Tensor,
        spatial_weight: torch.Tensor,
) -> tuple[float, float]:
    mask = expand_decoder_mask(decoder_mask, target)
    weight = spatial_weight.to(device=target.device, dtype=target.dtype).unsqueeze(0)
    masked_weight = weight * mask.to(dtype=target.dtype)
    return (
        float(((reconstruction - target).square() * masked_weight).sum().item()),
        float(masked_weight.sum().item()),
    )


def diagnostic_batch_indices(total_batches: int, requested_batches: int) -> set[int]:
    if total_batches <= 0 or requested_batches <= 0:
        return set()
    count = min(total_batches, requested_batches)
    if count == 1:
        return {0}
    return {
        round(index * (total_batches - 1) / (count - 1))
        for index in range(count)
    }


def sample_validation_decoder_mask(
        reference: torch.Tensor,
        granularity: str,
        probability: float,
        generator: torch.Generator,
) -> torch.Tensor:
    if granularity not in {"feature", "token"}:
        raise ValueError(f"granularity must be 'feature' or 'token', got {granularity!r}")
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be between 0 and 1, got {probability}")
    shape = (
        tuple(reference.shape)
        if granularity == "feature"
        else (reference.shape[0], reference.shape[1], 1)
    )
    mask = (
        torch.rand(shape, generator=generator, device="cpu") < probability
    ).to(device=reference.device)
    return ensure_decoder_mask_coverage(mask)


def should_run_mask_diagnostics(
        epoch_number: int,
        num_epochs: int,
        start_epoch: int,
        interval: int,
        early_stop_counter: int = 0,
        patience: int | None = None,
) -> bool:
    if epoch_number < start_epoch:
        return False
    scheduled = epoch_number % interval == 0 or epoch_number == num_epochs
    potentially_final = patience is not None and early_stop_counter >= patience - 1
    return scheduled or potentially_final


def batch_pearson_corr(x_hat: torch.Tensor,
                       x: torch.Tensor,
                       W: torch.Tensor | None = None) -> torch.Tensor:
    """
    Mean (weighted) Pearson correlation between flattened (B, N, N) matrices.
    If W is provided (N, N), compute correlation with those pairwise weights.
    Returns a scalar tensor.
    """
    B = x.shape[0]
    a = x_hat.view(B, -1)
    b = x.view(B, -1)

    if W is not None:
        w = W.to(device=a.device, dtype=a.dtype).view(-1)  # (N*N,)
        wsum = w.sum().clamp_min(1e-12)
        w_row = w.unsqueeze(0)  # (1, N*N)

        mu_a = (a * w_row).sum(dim=1) / wsum  # (B,)
        mu_b = (b * w_row).sum(dim=1) / wsum
        a_c = a - mu_a.unsqueeze(1)
        b_c = b - mu_b.unsqueeze(1)

        cov = ((a_c * b_c) * w_row).sum(dim=1) / wsum  # (B,)
        var_a = ((a_c ** 2) * w_row).sum(dim=1) / wsum
        var_b = ((b_c ** 2) * w_row).sum(dim=1) / wsum
    else:
        mu_a = a.mean(dim=1, keepdim=True)
        mu_b = b.mean(dim=1, keepdim=True)
        a_c = a - mu_a
        b_c = b - mu_b
        cov = (a_c * b_c).sum(dim=1)
        var_a = (a_c ** 2).sum(dim=1)
        var_b = (b_c ** 2).sum(dim=1)

    denom = (var_a.clamp_min(1e-12).sqrt() * var_b.clamp_min(1e-12).sqrt()).clamp_min(1e-12)
    corr = cov / denom  # (B,)
    return corr.mean()


def train_autoencoder(
        model,
        train_loader, val_loader=None,
        num_epochs=20, lr=1e-4,
        patience=15,
        model_prefix="protein_tae",
        reconstruction_loss="full",
        masked_loss_factor=1.0,
        diagnostic_start_epoch=50,
        diagnostic_interval=10,
        diagnostic_batches=4,
        diagnostic_mask_seed=None,
        checkpoint_metadata=None,
        device=(
                "cuda" if torch.cuda.is_available() else
                "mps" if torch.backends.mps.is_available() else
                "cpu"
        ),
        *,
        stop_after_epochs=None,
):
    """Train with the planned schedule, optionally capping completed epochs."""
    epoch_limit = num_epochs
    if stop_after_epochs is not None:
        if (
                isinstance(stop_after_epochs, bool)
                or not isinstance(stop_after_epochs, Integral)
                or not 1 <= stop_after_epochs <= num_epochs
        ):
            raise ValueError(
                "stop_after_epochs must be a positive integer no greater than num_epochs"
            )
        epoch_limit = int(stop_after_epochs)

    from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    milestone1 = 150
    scheduler1 = CosineAnnealingLR(optimizer, T_max=milestone1, eta_min=lr * 0.6)
    milestone2 = 180
    scheduler2 = CosineAnnealingLR(optimizer, T_max=milestone2 - milestone1, eta_min=lr * 0.5)
    scheduler2.base_lrs = [lr * 0.6]
    milestone3 = num_epochs
    scheduler3 = CosineAnnealingLR(optimizer, T_max=milestone3 - milestone2, eta_min=lr * 0.4)
    scheduler3.base_lrs = [lr * 0.5]

    scheduler = SequentialLR(
        optimizer,
        schedulers=[scheduler1, scheduler2, scheduler3],
        milestones=[milestone1, milestone2],
    )
    masking_enabled = validate_masked_training_config(
        model,
        reconstruction_loss,
        masked_loss_factor,
    )
    if masking_enabled:
        if diagnostic_start_epoch <= 0:
            raise ValueError("diagnostic_start_epoch must be positive")
        if diagnostic_interval <= 0:
            raise ValueError("diagnostic_interval must be positive")
        if diagnostic_batches <= 0:
            raise ValueError("diagnostic_batches must be positive")
    if diagnostic_mask_seed is None:
        diagnostic_mask_seed = config.seed
    checkpoint_metadata = dict(checkpoint_metadata or {})
    reserved_metadata = {
        "reconstruction_loss",
        "masked_loss_factor",
        "diagnostic_start_epoch",
        "diagnostic_interval",
        "diagnostic_batches",
        "diagnostic_mask_seed",
    }
    conflicts = sorted(reserved_metadata.intersection(checkpoint_metadata))
    if conflicts:
        raise ValueError(
            "checkpoint_metadata cannot replace training fields: "
            + ", ".join(conflicts)
        )

    fancy_weight = True
    if fancy_weight:
        criterion = make_rect_separation_weighted_mse(token_start=None, ramp=None, plateau_start=5)
    else:
        criterion = nn.MSELoss()
    masked_spatial_weight = None

    def get_masked_spatial_weight(x):
        nonlocal masked_spatial_weight
        if masked_spatial_weight is None:
            _, token_count, feature_count = x.shape
            masked_spatial_weight = _build_rect_separation_weight(
                T=token_count,
                R=feature_count,
                token_start=None,
                device=x.device,
                dtype=torch.float32,
                ramp=None,
                plateau_start=5,
            )
        return masked_spatial_weight

    train_losses = []
    val_losses = []

    logging.info(f"device: {device}")
    logging.info(f"PyTorch version: {torch.__version__}")
    logging.info(f"dropout layers training mode: {model.training}")
    logging.info(
        "decoder input: mode=%s, mask_prob=%g, mask_granularity=%s, "
        "reconstruction_loss=%s, masked_loss_factor=%g",
        getattr(model, "decoder_input_mode", "input"),
        getattr(model, "decoder_mask_prob", 0.0),
        getattr(model, "decoder_mask_granularity", "feature"),
        reconstruction_loss,
        masked_loss_factor,
    )
    if masking_enabled:
        logging.info(
            "masked diagnostics: start_epoch=%d, interval=%d, batches=%d, mask_seed=%d",
            diagnostic_start_epoch,
            diagnostic_interval,
            diagnostic_batches,
            diagnostic_mask_seed,
        )
    start_time = datetime.now()
    logging.info(f"starting timestamp: {start_time}")

    def get_batch_tensor(batch):
        if isinstance(batch, (list, tuple)) and len(batch) >= 1:
            return batch[0]
        if isinstance(batch, torch.Tensor):
            return batch
        logging.error(f"Unexpected batch format: {type(batch)}")
        raise ValueError(f"Unexpected batch format: {type(batch)}")

    # Keep this branch equivalent to the pre-masking training and validation path.
    def run_unmasked_epoch(loader, train: bool, verbose: bool = False):
        model.train(train)
        epoch_loss = 0.0
        correlations = []
        n = 0
        for batch in loader:
            x = get_batch_tensor(batch).to(device, non_blocking=True)

            if train:
                optimizer.zero_grad()
            x_recon = model(x)
            loss = criterion(x_recon, x)
            if train:
                loss.backward()
                if verbose:
                    total_norm = 0.0
                    for p in model.parameters():
                        if p.grad is not None:
                            param_norm = p.grad.data.norm(2)
                            total_norm += param_norm.item() ** 2
                    total_norm = total_norm ** 0.5
                    logging.info(f"grad_norm={total_norm:.4f}")

                if epoch > 25:
                    # Gradient clipping to prevent spikes, max_norm should be tuned against the dataset
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.2)
                optimizer.step()

            epoch_loss += loss.item() * x.size(0)
            n += x.size(0)
            if fancy_weight:
                corr = batch_pearson_corr(x_recon, x, criterion.get_weight())
            else:
                corr = torch.corrcoef(torch.cat([x.flatten(), x_recon.flatten()]).reshape(2, -1))[0, 1]
            correlations.append(corr.item())
        avg_loss = epoch_loss / max(1, n)
        avg_corr = sum(correlations) / max(1, len(correlations))
        return avg_loss, avg_corr

    def make_validation_mask(x, generator):
        return sample_validation_decoder_mask(
            x,
            model.decoder_mask_granularity,
            model.decoder_mask_prob,
            generator,
        )

    def run_masked_epoch(
            loader,
            train: bool,
            verbose: bool = False,
            diagnostic_indices: set[int] | None = None,
    ):
        model.train(train)
        epoch_loss = 0.0
        correlations = []
        n = 0
        metric_components = {
            "total_squared_error": 0.0,
            "total_count": 0,
            "masked_squared_error": 0.0,
            "masked_count": 0,
            "visible_squared_error": 0.0,
            "visible_count": 0,
        }
        ablation_components = {
            condition: {
                "masked_squared_error": 0.0,
                "masked_weight": 0.0,
                "full_squared_error": 0.0,
                "full_count": 0,
            }
            for condition in ("normal", "zero", "shuffle")
        }
        diagnostic_seconds = 0.0
        validation_generator = None
        if not train:
            validation_generator = torch.Generator(device="cpu")
            validation_generator.manual_seed(int(diagnostic_mask_seed))

        for batch_index, batch in enumerate(loader):
            x = get_batch_tensor(batch).to(device, non_blocking=True)

            if train:
                optimizer.zero_grad()
                if reconstruction_loss == "full":
                    x_recon = model(x)
                    actual_decoder_mask = None
                else:
                    x_recon, actual_decoder_mask = model(x, return_decoder_mask=True)
            else:
                requested_mask = make_validation_mask(x, validation_generator)
                x_recon, actual_decoder_mask = model(
                    x,
                    decoder_mask=requested_mask,
                    return_decoder_mask=True,
                )

            if reconstruction_loss == "full":
                loss = criterion(x_recon, x)
            else:
                loss = mask_aware_weighted_mse(
                    x_recon,
                    x,
                    get_masked_spatial_weight(x),
                    actual_decoder_mask,
                    reconstruction_loss,
                    masked_loss_factor,
                )

            if train:
                loss.backward()
                if verbose:
                    total_norm = 0.0
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            param_norm = parameter.grad.data.norm(2)
                            total_norm += param_norm.item() ** 2
                    logging.info(f"grad_norm={total_norm ** 0.5:.4f}")

                if epoch > 25:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.2)
                optimizer.step()

            epoch_loss += loss.item() * x.size(0)
            n += x.size(0)
            spatial_weight = (
                criterion.get_weight()
                if reconstruction_loss == "full"
                else get_masked_spatial_weight(x)
            )
            corr = batch_pearson_corr(x_recon, x, spatial_weight)
            correlations.append(corr.item())

            if not train:
                components = reconstruction_metric_components(x_recon, x, actual_decoder_mask)
                for key, value in components.items():
                    metric_components[key] += value

                if (
                        diagnostic_indices is not None
                        and batch_index in diagnostic_indices
                        and x.size(0) >= 2
                ):
                    diagnostic_start = time.perf_counter()
                    normal_error, normal_weight = weighted_masked_error_components(
                        x_recon,
                        x,
                        actual_decoder_mask,
                        spatial_weight,
                    )
                    zero_recon = model(
                        x,
                        decoder_mask=actual_decoder_mask,
                        latent_ablation="zero",
                    )
                    shuffle_recon = model(
                        x,
                        decoder_mask=actual_decoder_mask,
                        latent_ablation="shuffle",
                    )
                    zero_error, zero_weight = weighted_masked_error_components(
                        zero_recon,
                        x,
                        actual_decoder_mask,
                        spatial_weight,
                    )
                    shuffle_error, shuffle_weight = weighted_masked_error_components(
                        shuffle_recon,
                        x,
                        actual_decoder_mask,
                        spatial_weight,
                    )
                    normal_metrics = components
                    zero_metrics = reconstruction_metric_components(
                        zero_recon,
                        x,
                        actual_decoder_mask,
                    )
                    shuffle_metrics = reconstruction_metric_components(
                        shuffle_recon,
                        x,
                        actual_decoder_mask,
                    )
                    diagnostic_seconds += time.perf_counter() - diagnostic_start
                    for condition, error, weight, reconstruction_metrics in (
                            ("normal", normal_error, normal_weight, normal_metrics),
                            ("zero", zero_error, zero_weight, zero_metrics),
                            ("shuffle", shuffle_error, shuffle_weight, shuffle_metrics),
                    ):
                        condition_components = ablation_components[condition]
                        condition_components["masked_squared_error"] += error
                        condition_components["masked_weight"] += weight
                        condition_components["full_squared_error"] += float(
                            reconstruction_metrics["total_squared_error"]
                        )
                        condition_components["full_count"] += int(
                            reconstruction_metrics["total_count"]
                        )

        avg_loss = epoch_loss / max(1, n)
        avg_corr = sum(correlations) / max(1, len(correlations))
        metrics = None if train else finalize_reconstruction_metrics(metric_components)
        diagnostics = None
        normal_weight = ablation_components["normal"]["masked_weight"]
        if normal_weight > 0:
            masked_ablation_mse = {
                condition: components["masked_squared_error"] / components["masked_weight"]
                for condition, components in ablation_components.items()
            }
            full_ablation_mse = {
                condition: components["full_squared_error"] / components["full_count"]
                for condition, components in ablation_components.items()
            }
            normal_masked_mse = masked_ablation_mse["normal"]
            normal_full_mse = full_ablation_mse["normal"]
            diagnostics = {
                "normal_masked_mse": normal_masked_mse,
                "zero_latent_masked_mse": masked_ablation_mse["zero"],
                "shuffled_latent_masked_mse": masked_ablation_mse["shuffle"],
                "zero_to_normal_ratio": (
                    masked_ablation_mse["zero"] / normal_masked_mse
                    if normal_masked_mse > 0 else float("inf")
                ),
                "shuffle_to_normal_ratio": (
                    masked_ablation_mse["shuffle"] / normal_masked_mse
                    if normal_masked_mse > 0 else float("inf")
                ),
                "normal_full_mse": normal_full_mse,
                "zero_latent_full_mse": full_ablation_mse["zero"],
                "shuffled_latent_full_mse": full_ablation_mse["shuffle"],
                "zero_full_to_normal_full_ratio": (
                    full_ablation_mse["zero"] / normal_full_mse
                    if normal_full_mse > 0 else float("inf")
                ),
                "shuffle_full_to_normal_full_ratio": (
                    full_ablation_mse["shuffle"] / normal_full_mse
                    if normal_full_mse > 0 else float("inf")
                ),
            }
        return avg_loss, avg_corr, metrics, diagnostics, diagnostic_seconds

    # Initialize early stopping variables
    early_stop_counter = 0
    best_val_loss = float('inf')
    best_epoch = 0
    for epoch in range(epoch_limit):
        # Training loop
        train_start = time.perf_counter()
        if masking_enabled:
            train_loss, train_corr, _, _, _ = run_masked_epoch(train_loader, train=True)
        else:
            train_loss, train_corr = run_unmasked_epoch(train_loader, train=True)
        train_seconds = time.perf_counter() - train_start
        train_losses.append(train_loss)

        # Validation loop
        val_loss, val_corr = None, None
        val_metrics = None
        diagnostic_stats = None
        diagnostic_seconds = 0.0
        validation_seconds = 0.0
        if val_loader is not None:
            collect_diagnostics = masking_enabled and should_run_mask_diagnostics(
                epoch_number=epoch + 1,
                num_epochs=num_epochs,
                start_epoch=diagnostic_start_epoch,
                interval=diagnostic_interval,
                early_stop_counter=early_stop_counter,
                patience=patience,
            )
            selected_batches = None
            if collect_diagnostics:
                selected_batches = diagnostic_batch_indices(len(val_loader), diagnostic_batches)
            validation_start = time.perf_counter()
            with torch.no_grad():
                if masking_enabled:
                    val_loss, val_corr, val_metrics, diagnostic_stats, diagnostic_seconds = run_masked_epoch(
                        val_loader,
                        train=False,
                        diagnostic_indices=selected_batches,
                    )
                else:
                    val_loss, val_corr = run_unmasked_epoch(val_loader, train=False)
            validation_seconds = max(
                0.0,
                time.perf_counter() - validation_start - diagnostic_seconds,
            )
            val_losses.append(val_loss)

        # Log both train and val metrics
        current_lr = optimizer.param_groups[0]['lr']
        log_msg = (
            f"Epoch {epoch + 1}/{num_epochs}, LR: {current_lr:.6f}, "
            f"Train Loss: {train_loss:.6f}, Train Corr: {train_corr:.4f}"
        )
        if val_loss is not None:
            log_msg += f", Val Loss: {val_loss:.6f}, Val Corr: {val_corr:.4f}"
        logging.info(log_msg)
        if val_metrics is not None:
            masked_mse = (
                f"{val_metrics['masked_mse']:.6f}"
                if val_metrics["masked_mse"] is not None else "unavailable"
            )
            visible_mse = (
                f"{val_metrics['visible_mse']:.6f}"
                if val_metrics["visible_mse"] is not None else "unavailable"
            )
            logging.info(
                "Masked validation epoch %d/%d: total_mse=%.6f, masked_mse=%s, "
                "visible_mse=%s, mask_fraction=%.6f, masked_elements=%d, visible_elements=%d",
                epoch + 1,
                num_epochs,
                val_metrics["total_mse"],
                masked_mse,
                visible_mse,
                val_metrics["mask_fraction"],
                val_metrics["masked_count"],
                val_metrics["visible_count"],
            )
        if diagnostic_stats is not None:
            logging.info(
                "Latent ablation epoch %d/%d: normal_masked_mse=%.6f, "
                "zero_latent_masked_mse=%.6f, shuffled_latent_masked_mse=%.6f, "
                "zero/normal=%.4f, shuffle/normal=%.4f, "
                "normal_full_mse=%.6f, zero_latent_full_mse=%.6f, "
                "shuffled_latent_full_mse=%.6f, zero_full/normal_full=%.4f, "
                "shuffle_full/normal_full=%.4f",
                epoch + 1,
                num_epochs,
                diagnostic_stats["normal_masked_mse"],
                diagnostic_stats["zero_latent_masked_mse"],
                diagnostic_stats["shuffled_latent_masked_mse"],
                diagnostic_stats["zero_to_normal_ratio"],
                diagnostic_stats["shuffle_to_normal_ratio"],
                diagnostic_stats["normal_full_mse"],
                diagnostic_stats["zero_latent_full_mse"],
                diagnostic_stats["shuffled_latent_full_mse"],
                diagnostic_stats["zero_full_to_normal_full_ratio"],
                diagnostic_stats["shuffle_full_to_normal_full_ratio"],
            )
        logging.info(
            "Epoch timing %d/%d: training=%.3fs, validation=%.3fs, diagnostics=%.3fs",
            epoch + 1,
            num_epochs,
            train_seconds,
            validation_seconds,
            diagnostic_seconds,
        )

        scheduler.step()

        # Early stopping based on validation loss
        if val_loader is not None and val_loss is not None:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                early_stop_counter = 0
                if epoch > 45:
                    save_model_and_config(
                        model,
                        filepath_prefix=model_prefix,
                        training_metadata={
                            "reconstruction_loss": reconstruction_loss,
                            "masked_loss_factor": masked_loss_factor,
                            "diagnostic_start_epoch": diagnostic_start_epoch,
                            "diagnostic_interval": diagnostic_interval,
                            "diagnostic_batches": diagnostic_batches,
                            "diagnostic_mask_seed": diagnostic_mask_seed,
                            **checkpoint_metadata,
                        },
                    )
                    logging.info(f"Saved checkpoint: epoch {best_epoch} (val {best_val_loss:.6f})")
            else:
                early_stop_counter += 1
                if early_stop_counter >= patience:
                    logging.info(f"Early stopping at epoch {epoch + 1} (no val loss improvement for {patience} epochs)")
                    break

    end_time = datetime.now()
    duration = end_time - start_time
    logging.info(
        f"Best val loss {best_val_loss:.6f} at epoch {best_epoch}; Execution time: {duration.total_seconds():.3f} seconds")

    # Return both train and val losses
    return train_losses, val_losses


def save_model_and_config(
        model,
        filepath_prefix="transformer_autoencoder",
        training_metadata=None,
):
    weight_path = f"{filepath_prefix}.pth"
    torch.save(model.state_dict(), weight_path)

    # Check whether model uses old encoder or new encoder_layers
    if hasattr(model, "encoder"):
        nhead = model.encoder.layers[0].self_attn.num_heads
        num_layers = len(model.encoder.layers)
        dim_feedforward = model.encoder.layers[0].linear1.out_features
        dropout = model.encoder.layers[0].dropout.p
    elif hasattr(model, "encoder_layers"):
        nhead = model.encoder_layers[0].self_attn.num_heads
        num_layers = len(model.encoder_layers)
        dim_feedforward = model.encoder_layers[0].linear1.out_features
        dropout = model.encoder_layers[0].dropout.p
    else:
        raise ValueError("Model has neither encoder nor encoder_layers!")

    config_dict = {
        "input_dim": model.input_dim,
        "num_tokens": model.num_tokens,
        "d_model": model.d_model,
        "use_latent_layer": model.use_latent_layer,
        "latent_dim": model.latent_dim,
        "nhead": nhead,
        "num_layers": num_layers,
        "dim_feedforward": dim_feedforward,
        "dropout": dropout,
        "readout": model.readout,
        "r": model.r,
        "decoder_input_mode": getattr(model, "decoder_input_mode", "input"),
        "decoder_mask_prob": getattr(model, "decoder_mask_prob", 0.0),
        "decoder_mask_granularity": getattr(model, "decoder_mask_granularity", "feature"),
        "seed": config.seed,
        "batch_size": train_params["batch_size"],
        "num_epochs": train_params["max_epochs"],
        "learning_rate": train_params["learning_rate"]
    }
    if training_metadata is not None:
        config_dict.update(training_metadata)

    config_path = f"{filepath_prefix}.json"
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=2)

    print(f"Saved model to {weight_path}")
    print(f"Saved config to {config_path}")


def residue_model_kwargs(config_dict):
    """Reconstruct the saved residue architecture for loading or fresh training."""
    model_kwargs = {key: config_dict[key] for key in (
        "input_dim", "num_tokens", "d_model", "nhead", "num_layers",
        "dim_feedforward", "dropout", "readout", "r", "use_latent_layer", "latent_dim",
    )}
    model_kwargs.update({
        "decoder_input_mode": config_dict.get("decoder_input_mode", "input"),
        "decoder_mask_prob": config_dict.get("decoder_mask_prob", 0.0),
        "decoder_mask_granularity": config_dict.get("decoder_mask_granularity", "feature"),
    })
    return model_kwargs


def load_model_and_config(filepath_prefix="transformer_autoencoder", device=None, strict=True):
    """
    Loads a trained model and its saved configuration.

    Args:
        filepath_prefix (str): Path prefix for the model weights and config JSON.
        device (str or None): Target device ('cpu', 'cuda', 'mps'). If None, selects automatically.
        strict (bool): Require checkpoint keys to match the current architecture. Set to False only
            when intentionally loading a legacy checkpoint with known key differences.

    Returns:
        model (TransformerAutoencoder): Loaded and ready model.
    """
    # loading to different devices may result in subtly different downstream results
    if device is None:
        device = (
            'cuda' if torch.cuda.is_available() else
            'mps' if torch.backends.mps.is_available() else
            'cpu'
        )

    with open(f"{filepath_prefix}.json", 'r') as f:
        config_dict = json.load(f)

    model = TransformerAutoEncoder(**residue_model_kwargs(config_dict))
    state_dict = torch.load(f"{filepath_prefix}.pth", map_location=device)
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if missing or unexpected:
        logging.warning(f"Ignored keys - missing: {missing}, unexpected: {unexpected}")
    # model.load_state_dict(torch.load(f"{filepath_prefix}.pth", map_location=device))
    model.to(device)
    model.eval()

    print(f"Loaded model and config from {filepath_prefix} to {device}")
    return model


def extract_frame_embeddings(model, loader, batch_size=64):
    """Return frame embeddings, trajectory IDs and frame indices in loader order.

    Each embedding is the model's latent vector for one frame. The loader
    controls batching. The batch_size argument is retained for compatibility.
    """
    device = next(model.parameters()).device
    model.eval()

    embeddings = []
    trajs = []
    frames = []

    with torch.no_grad():
        for batch in loader:
            # see trajectory_dataset.ResidueTokenDataset.data
            # Expecting tuples from ResidueTokenDataset: (x, traj_id, frame_idx)
            if isinstance(batch, (list, tuple)) and len(batch) == 3:
                x_batch, traj_id_batch, frame_idx_batch = batch
            else:
                raise ValueError(f"Unexpected batch format: : {type(batch)}")

            x_batch = x_batch.to(device)

            # Forward pass: get latent directly from the model
            # (returns: recon, latent) when return_latent=True
            _, latent = model(x_batch, return_latent=True)

            # Collect as numpy
            pooled_batch = latent.detach().cpu().numpy()

            embeddings.extend(pooled_batch)
            trajs.extend(traj_id_batch.tolist())
            frames.extend(frame_idx_batch.tolist())

    return embeddings, trajs, frames


def save_embeddings_to_csv(embeddings, trajs, frames,
                           filename="embeddings.csv.gz"):
    """
    Save embeddings and metadata to a gzip-compressed CSV.

    The fixed gzip timestamp makes repeated writes of identical data byte-for-byte
    reproducible, which avoids unnecessary object churn in version control.
    """
    df = pd.DataFrame(embeddings)
    df["traj"] = trajs
    df["frame"] = frames

    df.to_csv(
        filename,
        index=False,
        compression={"method": "gzip", "compresslevel": 9, "mtime": 0},
    )
    print(f"Embeddings saved to {filename}")


def load_embeddings_from_csv(filename):
    """
    Load embeddings and associated metadata from a CSV or CSV.gz file.
    """
    df = pd.read_csv(filename, compression="infer")

    # Determine how many columns are embedding dimensions.
    # !!!the following should be exactly match how the file was saved!!! Or the number of columns of enbeddings will be wrong.
    non_embedding_cols = {"traj", "frame"}
    embedding_cols = [col for col in df.columns if col not in non_embedding_cols]

    embeddings = df[embedding_cols].values
    trajs = df["traj"].tolist()
    frames = df["frame"].tolist()

    # Reconstruct metadata list of dicts
    metadata = []
    for traj, frame in zip(trajs, frames):
        meta = {
            "traj": traj,
            "frame": frame,
        }
        metadata.append(meta)

    return embeddings, metadata


def compute_window_indices_for_segments(starts, lengths, window_size, stride):
    """
    Computes window indices for variable-length segments by selecting the first window
    whose windowed frame range fully contains the segment.
    """
    window_indices = []
    for start, length in zip(starts, lengths):
        if start is None:
            window_indices.append(None)
            continue
        end = start + length - 1
        # Try each window's starting frame in order
        w_idx = 0
        while True:
            w_start = w_idx * stride
            w_end = w_start + window_size - 1
            if end <= w_end:
                if start >= w_start:
                    window_indices.append(w_idx)
                    break
            if w_start > end:
                window_indices.append(None)
                break
            w_idx += 1
    return window_indices


def extract_and_save_frame_embeddings(model, dataset, model_path_prefix):
    embeddings, trajs, frames = extract_frame_embeddings(model, dataset)
    embedding_array = np.array(embeddings)
    base_name = f"{model_path_prefix}_frame_embeddings"
    save_embeddings_to_csv(
        embeddings, trajs, frames,
        filename=f"{base_name}.csv.gz"
    )
    return embedding_array, trajs, frames


def mse_loss(recon, target):
    """
    Calculate the Mean Squared Error (MSE) loss. Same as PyTorch's nn.MSELoss.

    This function computes the mean squared error between the reconstructed data and
    the target data, as a loss function.

    :param recon: Predicted values. This is the reconstructed data from a model.
    :type recon: Tensor
    :param target: Ground truth values. This represents the original target data to
        compute the loss against.
    :type target: Tensor
    :return: The mean squared error value as a single scalar.
    :rtype: Tensor
    """
    return ((recon - target) ** 2).mean()


def run_epoch(loader, model, optimizer, scaler, criterion, grad_clip, device, train: bool):
    """
    Executes a training or evaluation epoch over the data loader using the specified model, loss function, and optimization strategy.
    This function handles both forward and backward passes (if training is enabled), computes loss, correlations,
    and latent variable statistics.

    :param loader: Data loader used to fetch mini-batches of data.
    :type loader: torch.utils.data.DataLoader
    :param model: The model to train or evaluate.
    :type model: torch.nn.Module
    :param optimizer: Optimizer used for training the model. Ignored if `train` is False.
    :type optimizer: torch.optim.Optimizer
    :param scaler: Gradient scaler for mixed precision training.
    :type scaler: torch.cuda.amp.GradScaler
    :param criterion: Loss function used to compute reconstruction loss between model output and input.
    :type criterion: callable
    :param grad_clip: Maximum allowed value for gradient clipping to prevent gradient explosion.
    :type grad_clip: float
    :param device: Device on which computations will be performed (e.g., "cuda", "mps", or "cpu").
    :type device: str
    :param train: Indicates whether to run in training or evaluation mode.
    :type train: bool

    :return: A tuple containing the average loss, average correlation coefficient, and average variance of latent variables.
    :rtype: tuple[float, float, float]
    """
    model.train(train)
    total_loss, n = 0.0, 0
    correlations, latent_vars = [], []
    # if device == "mps":
    #     mem_before = torch.mps.current_allocated_memory() / (1024 ** 2)  # MB
    #     logging.info(f"Memory before epoch {epoch} (MB): {mem_before:.2f}")
    for batch_idx, x in enumerate(loader):
        x = x.to(device, non_blocking=True)
        if train:
            # to clear old grads
            optimizer.zero_grad(set_to_none=True)
        # PyTorch's Automatic Mixed Precision (AMP), i.e., mixed precision via autocast
        # no support for mps yet up to pytorch 2.8
        if device == "cuda":
            with torch.amp.autocast(device_type='cuda', enabled=True):
                recon, latent = model(x, return_latent=True)
                loss = criterion(recon, x)
        else:
            recon, latent = model(x, return_latent=True)
            loss = criterion(recon, x)
        if train:
            # triggers backpropagation-PyTorch's autograd system computes gradients for all trainable parameters in the
            # model (e.g., weights in projections, attention layers, etc.) based on the loss. It "flows" the error backward
            # through the network graph, populating .grad attributes on parameters.
            # uses scaled version with AMP: scaler.scale(loss).backward() for fp16 stability,
            # plus clipping (torch.nn.utils.clip_grad_norm_) to prevent explosions.

            # multiplies the loss tensor by a dynamic scaling factor, producing a scaled-up loss. Then .backward() computes
            # gradients as usual, but based on this scaled loss—so the resulting gradients are also scaled up proportionally.
            scaler.scale(loss).backward()
            # divides all gradients (now in model params' .grad attrs) by the same scaling factor used earlier,
            # restoring them to their true (unscaled) magnitudes. It also checks for inf/NaN in the grads post-unscaling.
            scaler.unscale_(optimizer)
            # Computes the total L2 norm (magnitude) of all gradients across the model's parameters,
            # then scales them down proportionally if the norm exceeds grad_clip
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            # a convenience wrapper around optimizer.step() for AMP.
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
        corr = torch.corrcoef(torch.cat([x.flatten(), recon.flatten()]).reshape(2, -1))[0, 1]
        correlations.append(corr.item())
        latent_var = torch.var(latent, dim=0).mean().item()
        latent_vars.append(latent_var)
        if device == "mps":
            # Both releases are required to keep hierarchical training within
            # unified-memory limits on macOS; do not relax them based only on throughput.
            del x, recon, latent, loss
            torch.mps.empty_cache()
            gc.collect()
            # mem_batch = torch.mps.current_allocated_memory() / (1024 ** 2)  # MB
            # logging.info(f"Memory after batch {batch_idx + 1} (MB): {mem_batch:.2f}")
    avg_loss = total_loss / max(1, n)
    avg_corr = sum(correlations) / max(1, len(correlations))
    avg_latent_var = sum(latent_vars) / max(1, len(latent_vars))
    return avg_loss, avg_corr, avg_latent_var
