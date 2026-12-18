import torch

hier_model_params = {
    "input_dim": 418,
    "num_residues": 62,
    "T": 40,
    "d_model": 128,
    "nhead_space": 128 // 32,  # A common heuristic is nhead = d_model // 32 to d_model // 64
    "nhead_time": 128 // 32,
    "num_layers_space": 2,
    "num_layers_time": 3,
    "dim_feedforward": 4 * 128,
    # if reducing dropout improves performance, it is a sign that model capacity was not fully used.
    # In self-reconstructive tasks, dropout mainly hurts. Dropout can often be reduced or turned off entirely without
    # overfitting (validation loss cannot be dropped) — and usually improves embedding smoothness
    "dropout": 0.1,
    "readout": "pma",
    "r": 5,  # num PMA slots if readout=="pma"; for pma only, can be odd or even numbers, no restraints
    "latent_dim": 128,
    "weight_tie_io": True,
}

hier_train_params = {
    # If you increase batch size, you can usually raise LR using the linear scaling rule (Goyal et al.):
    # lr ≈ lr_base × (batch / batch_base), e.g., AdamW 1e-3 at batch 32 → use ~2e-3 at batch 64.
    # Think of batch_base as the reference batch size at which you originally tuned your lr_base
    # With more data, often keep the same LR and just train longer (more steps/epochs). That’s usually safer than cranking LR.
    "lr": 6e-4,
    "constant_lr": False,
    # for smooth training and better GPU efficiency, pick a power of two or a multiple of 8/16 (e.g., 8, 16, 32).
    "batch_size": 64 if torch.cuda.is_available() else 8 if torch.backends.mps.is_available() else 8,
    # the impact of 3 is very limited on biowulf, 46s/3 vs 48s/2
    "num_workers": 2 if torch.cuda.is_available() else 0 if torch.backends.mps.is_available() else 0,
    "weight_decay": 1e-3,  # should do grid search with lr, what matters is the product of lr * weight_decay
    "max_epochs": 100,
    "warmup_epochs": 5,
    "patience": 10,  # Stop if no val improvement for this many epochs
    "grad_clip": 1.0,
    "device": "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
}
