"""Shared initialization and data-loader preparation for residue-TAE training."""

import logging
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from ai_arr.core.trajectory_dataset import MultiResidueTokenDataset


def seed_training_process(model_seed: int) -> None:
    random.seed(model_seed)
    np.random.seed(model_seed)
    torch.manual_seed(model_seed)
    torch.cuda.manual_seed_all(model_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_residue_training_loaders(
    train_settings, validation_settings, *, batch_size, shuffle, num_workers,
    data_seed=None,
):
    """Use the same dataset construction and independent loader RNGs everywhere.

    Dataset settings retain the production range/list selection and cache
    interface. A cache hit or rebuild must not select a different loader seed.
    The caller reseeds model initialization after dataset preparation.
    """
    train_ds = MultiResidueTokenDataset(**train_settings)
    val_ds = MultiResidueTokenDataset(**validation_settings)
    logging.info("Training dataset size: %d", len(train_ds))
    logging.info("Validation dataset size: %d", len(val_ds))
    train_generator = None
    validation_generator = None
    if data_seed is not None:
        train_generator = torch.Generator().manual_seed(data_seed)
        validation_generator = torch.Generator().manual_seed(data_seed)
    return (
        DataLoader(
            train_ds, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, generator=train_generator,
        ),
        DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, generator=validation_generator,
        ),
    )
