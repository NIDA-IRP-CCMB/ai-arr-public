import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt

from ai_arr.utils.training_plots import plot_loss_curve


class TestTrainingPlots(unittest.TestCase):
    def test_serial_members_get_separate_figures(self):
        observed_curves = []

        def record_displayed_curves():
            observed_curves.append([line.get_ydata().tolist() for line in plt.gca().lines])

        prior_figures = plt.get_fignums()
        with tempfile.TemporaryDirectory() as directory, patch.object(plt, "show", record_displayed_curves):
            for member, losses in enumerate(([0.7, 0.4], [0.4, 0.1])):
                output = Path(directory) / f"member_{member}.png"
                plot_loss_curve(losses, output)
                self.assertGreater(output.stat().st_size, 0)

        self.assertEqual(observed_curves, [[[0.7, 0.4]], [[0.4, 0.1]]])
        self.assertEqual(plt.get_fignums(), prior_figures)
