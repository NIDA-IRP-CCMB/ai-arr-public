"""Training diagnostics for the autoencoder models."""

import matplotlib.pyplot as plt


def plot_loss_curve(train_losses, save_path=None):
    """Plot the training loss for one ensemble member."""
    figure, axis = plt.subplots()
    try:
        axis.plot(train_losses, marker="o")
        axis.set(title="Training Loss Over Epochs", xlabel="Epoch", ylabel="MSE Loss")
        axis.grid(True)
        figure.tight_layout()
        if save_path:
            figure.savefig(save_path)
            print(f"Saved loss curve to {save_path}")
        plt.show()
    finally:
        plt.close(figure)
