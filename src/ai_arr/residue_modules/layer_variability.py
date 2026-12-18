"""Layer-resolved encoder attention and its variability across ensemble members."""

import numpy as np

from ai_arr.residue_modules.analysis import (
    accumulate_layer_attention_from_dataset, cap_attention_values, validate_attention_stack,
)


def layer_statistics(pooled, layers, *, cap):
    """Return the ensemble mean, sample SD and CV for pooled attention and each layer.

    The first axis of each output indexes the pooled map, then encoder layers
    in order. Capping applies to each member before computing statistics.
    """
    pooled = validate_attention_stack(pooled)
    layers = np.asarray(layers)
    if (layers.ndim != 4 or layers.shape[0] != len(pooled)
            or layers.shape[1] == 0 or layers.shape[2:] != pooled.shape[1:]):
        raise ValueError(f"Layer maps must have shape (members, layers, residues, residues); got {layers.shape}")
    matrices = np.concatenate((pooled[:, None], layers), axis=1)
    capped = cap_attention_values(matrices.astype(np.float64, copy=False), cap)
    mean = capped.mean(axis=0)
    sd = capped.std(axis=0, ddof=1) if len(capped) > 1 else np.full_like(mean, np.nan)
    cv = np.divide(sd, mean, out=np.full_like(sd, np.nan), where=mean > 0)
    return mean, sd, cv


def replay_layer_maps(named_models, loader, artifact):
    """Recover each layer while verifying that the pooled maps match their named checkpoint."""
    if artifact.attention_stack is None:
        raise ValueError("Layer replay requires a saved attention stack for the individual members")
    all_layers = []
    for (name, model), expected_name, saved in zip(
        named_models, artifact.member_names, artifact.attention_stack, strict=True
    ):
        if name != expected_name:
            raise ValueError(f"Checkpoint {name} does not match saved attention member {expected_name}")
        pooled, layers = accumulate_layer_attention_from_dataset(model, loader)
        if not np.array_equal(pooled.cpu().numpy(), saved):
            raise ValueError(f"{name}: pooled attention differs from the archived map")
        all_layers.append(layers.cpu().numpy())
    return np.stack(all_layers)
