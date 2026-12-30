import logging
import os
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from ai_arr.residue_modules import plotting
from ai_arr.residue_modules.analysis import (
    BootstrapModuleCandidate,
    BootstrapModuleResult,
)


class TestAttentionPlotting(unittest.TestCase):
    @staticmethod
    def _bootstrap_result():
        candidates = (
            BootstrapModuleCandidate(
                n_modules=2,
                consensus_labels=np.array([5, 5, 2, 2]),
                boundary_support=np.array([0.0, 0.8, 0.0]),
                stability=0.9,
                silhouette_mean=0.6,
                silhouette_std=0.02,
                silhouette_wins=8,
            ),
            BootstrapModuleCandidate(
                n_modules=3,
                consensus_labels=np.array([7, 7, 4, 9]),
                boundary_support=np.array([0.0, 0.7, 0.6]),
                stability=0.8,
                silhouette_mean=0.65,
                silhouette_std=0.03,
                silhouette_wins=2,
            ),
        )
        return BootstrapModuleResult(
            iterations=10,
            seed=42,
            member_count=3,
            selected=candidates[0],
            candidates=candidates,
        )

    def test_consensus_comparison_writes_two_mode_figure_and_closes_it(self):
        figures_before = set(plt.get_fignums())
        result = self._bootstrap_result()
        with tempfile.TemporaryDirectory() as tmpdir, patch.object(
            plotting.plt, "close"
        ) as close_figure:
            path = os.path.join(tmpdir, "consensus.png")
            plotting.plot_consensus_partition_comparison(
                {"asymmetric": result, "symmetrized": result},
                residue_offset=357,
                save_path=path,
            )
            self.assertTrue(os.path.getsize(path) > 0)
        figure = close_figure.call_args.args[0]
        self.assertEqual(len(figure.axes), 4)
        for support_axis in (figure.axes[0], figure.axes[2]):
            self.assertEqual(len(support_axis.lines), 2)
            np.testing.assert_allclose(
                support_axis.lines[0].get_ydata(),
                result.candidates[0].boundary_support,
            )
        plt.close(figure)
        self.assertEqual(set(plt.get_fignums()), figures_before)

    def test_consensus_comparison_requires_both_modes(self):
        with self.assertRaisesRegex(ValueError, "symmetrized"):
            plotting.plot_consensus_partition_comparison(
                {"asymmetric": self._bootstrap_result()},
                residue_offset=357,
                save_path="unused.png",
            )

    def test_consensus_comparison_rejects_misaligned_boundary_support(self):
        result = self._bootstrap_result()
        bad_candidate = replace(
            result.candidates[0],
            boundary_support=np.array([0.5]),
        )
        bad_result = replace(
            result,
            selected=bad_candidate,
            candidates=(bad_candidate, result.candidates[1]),
        )
        with self.assertRaisesRegex(ValueError, "boundary support must have shape"):
            plotting.plot_consensus_partition_comparison(
                {"asymmetric": bad_result, "symmetrized": result},
                residue_offset=357,
                save_path="unused.png",
            )

    def test_attention_plot_writes_file_and_closes_figure(self):
        figures_before = set(plt.get_fignums())
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "attention.png")
            plotting.plot_attention_with_modules(
                np.eye(3),
                np.array([0, 1, 1]),
                save_path=path,
            )
            self.assertTrue(os.path.getsize(path) > 0)
        self.assertEqual(set(plt.get_fignums()), figures_before)

    def test_cluster_labels_are_below_residue_ids_with_divider(self):
        with tempfile.TemporaryDirectory() as tmpdir, patch.object(plt, "close"):
            plotting.plot_attention_with_modules(
                np.eye(3),
                np.array([2, 1, 1]),
                save_path=os.path.join(tmpdir, "attention.png"),
                annotation=(
                    "symmetrized\n"
                    "silhouette: 0.750\n"
                    "contiguous blocks: 2\n"
                    "excess blocks: 0"
                ),
            )
            figure = plt.figure(plt.get_fignums()[-1])

        try:
            heatmap_axis = figure.axes[0]
            self.assertEqual(len(heatmap_axis.child_axes), 1)
            cluster_axis = heatmap_axis.child_axes[0]
            self.assertEqual(
                [label.get_text() for label in cluster_axis.get_xticklabels()],
                ["2", "1", "1"],
            )
            self.assertTrue(
                all(
                    label.get_fontweight() == "bold"
                    for label in cluster_axis.get_xticklabels()
                )
            )
            self.assertTrue(
                all(
                    label.get_fontstyle() == "italic"
                    for label in cluster_axis.get_xticklabels()
                )
            )
            self.assertEqual(
                cluster_axis.spines["bottom"].get_position(),
                ("outward", 24),
            )
            self.assertEqual(
                cluster_axis.spines["bottom"].get_edgecolor(),
                mcolors.to_rgba("lightgray"),
            )
            self.assertEqual(cluster_axis.get_xlabel(), "")
            self.assertEqual(heatmap_axis.get_xlabel(), "clusters")
            self.assertEqual(heatmap_axis.get_ylabel(), "")
            residue_key = next(
                text for text in heatmap_axis.texts if text.get_text() == "residue\nindex"
            )
            self.assertEqual(residue_key.get_position(), (-0.012, -0.038))
            self.assertEqual(residue_key.get_rotation(), 0.0)
            annotation = next(
                text
                for text in figure.texts
                if text.get_text().startswith("symmetrized")
            )
            self.assertEqual(annotation.get_position(), (0.98, 0.98))
            self.assertEqual(annotation.get_horizontalalignment(), "right")
            self.assertEqual(annotation.get_verticalalignment(), "top")
        finally:
            plt.close(figure)

    def test_attention_plot_validates_labels_and_indices(self):
        with self.assertRaisesRegex(ValueError, "row_labels"):
            plotting.plot_attention_with_modules(np.eye(3), [0, 1])
        with self.assertRaisesRegex(ValueError, "col_indices"):
            plotting.plot_attention_with_modules(
                np.eye(3),
                [0, 1, 2],
                col_indices=[0, 1],
            )

    def test_reprocessed_diagnostics_combines_three_shared_heatmaps(self):
        figures_before = set(plt.get_fignums())
        labels = {
            "asymmetric": np.array([0, 0, 1, 1]),
            "symmetrized": np.array([2, 2, 1, 1]),
        }
        annotations = {
            "asymmetric": "asymmetric\nclusters: 2\nstability: 0.800",
            "symmetrized": "symmetrized\nclusters: 2\nstability: 0.750",
        }
        mean = np.full((4, 4), 0.02)
        standard_deviation = np.full((4, 4), 0.004)
        with tempfile.TemporaryDirectory() as tmpdir, patch.object(
            plotting.plt, "close"
        ) as close_figure:
            path = os.path.join(tmpdir, "combined.png")
            plotting.plot_ensemble_attention_summary(
                mean,
                standard_deviation,
                labels,
                annotations,
                attention_title="Mean capped attention",
                mode_order=("asymmetric", "symmetrized"),
                residue_offset=357,
                target_is_v2rpp=True,
                save_path=path,
            )
            self.assertGreater(os.path.getsize(path), 0)

        figure = close_figure.call_args.args[0]
        titled_axes = [axis for axis in figure.axes if axis.get_title()]
        self.assertEqual(
            [axis.get_title() for axis in titled_axes],
            [
                "Mean capped attention",
                "Coefficient of variation",
                "Across-model standard deviation",
            ],
        )
        label_axes = [figure.axes[index] for index in (1, 3, 5)]
        for upper_label_axis, lower_heatmap_axis in zip(
            label_axes[:-1], titled_axes[1:]
        ):
            panel_gap = (
                upper_label_axis.get_position().y0
                - lower_heatmap_axis.get_position().y1
            )
            self.assertGreater(panel_gap, 0)
            self.assertLess(panel_gap, 0.04)
        for heatmap_axis, axis in zip(titled_axes, label_axes):
            self.assertAlmostEqual(
                axis.get_position().x0,
                heatmap_axis.get_position().x0,
            )
            self.assertAlmostEqual(
                axis.get_position().width,
                heatmap_axis.get_position().width,
            )
            self.assertEqual(
                [
                    text.get_text()
                    for text in axis.texts
                    if np.isclose(text.get_position()[1], 1.05)
                ][:4],
                ["0", "0", "1", "1"],
            )
            self.assertEqual(
                [
                    text.get_text()
                    for text in axis.texts
                    if np.isclose(text.get_position()[1], 0.05)
                ][:4],
                ["2", "2", "1", "1"],
            )
            self.assertEqual(
                [
                    text.get_text()
                    for text in axis.texts
                    if text.get_text() in {"asymmetric", "symmetrized"}
                ],
                ["asymmetric", "symmetrized"],
            )
            self.assertEqual(axis.lines[0].get_color(), "0.65")
            np.testing.assert_allclose(axis.lines[0].get_ydata(), [0.55, 0.55])
        self.assertEqual(
            [
                text.get_text()
                for text in titled_axes[0].texts
                if "clusters:" in text.get_text()
            ],
            [annotations["asymmetric"], annotations["symmetrized"]],
        )
        for axis in titled_axes[1:]:
            self.assertFalse(
                any("clusters:" in text.get_text() for text in axis.texts)
            )
        plt.close(figure)
        self.assertEqual(set(plt.get_fignums()), figures_before)

    def test_initial_summary_uses_one_method_row_without_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir, patch.object(
            plotting.plt, "close"
        ) as close_figure:
            plotting.plot_ensemble_attention_summary(
                np.full((4, 4), 0.02),
                np.full((4, 4), 0.004),
                {"asymmetric": np.array([0, 0, 1, 1])},
                {"asymmetric": "asymmetric"},
                attention_title="Mean attention",
                attention_vmax=0.027,
                mode_order=("asymmetric",),
                residue_offset=357,
                target_is_v2rpp=True,
                save_path=os.path.join(tmpdir, "initial.png"),
            )

        figure = close_figure.call_args.args[0]
        titled_axes = [axis for axis in figure.axes if axis.get_title()]
        label_axes = [figure.axes[index] for index in (1, 3, 5)]
        self.assertEqual(len(titled_axes), 3)
        self.assertEqual(titled_axes[0].get_title(), "Mean attention")
        self.assertEqual(titled_axes[0].images[0].norm.vmax, 0.027)
        for axis in label_axes:
            self.assertEqual(
                [
                    text.get_text()
                    for text in axis.texts
                    if text.get_text() == "asymmetric"
                ],
                ["asymmetric"],
            )
            self.assertEqual(len(axis.lines), 0)
        annotations = [
            text.get_text()
            for text in titled_axes[0].texts
            if text.get_position() == (1.045, 0.98)
        ]
        self.assertEqual(annotations, ["asymmetric"])
        self.assertFalse(any("clusters:" in text for text in annotations))
        plt.close(figure)

    def test_reprocessed_vmax_uses_target_and_residue_heuristics(self):
        values = np.arange(1, 401, dtype=float).reshape(20, 20)
        self.assertEqual(
            plotting.reprocessed_attention_vmax(
                values,
                target_is_v2rpp=False,
                residue_offset=1,
            ),
            399.0,
        )
        self.assertEqual(
            plotting.reprocessed_attention_vmax(
                values,
                target_is_v2rpp=True,
                residue_offset=358,
            ),
            371.0,
        )

    def test_dispersion_uses_member_names_and_writes_std_and_cv(self):
        logger = logging.getLogger("test-residue-module-plotting")
        stack = np.stack([np.zeros((2, 2)), np.ones((2, 2))])
        with (
            patch.object(plotting, "plot_attention_with_modules") as plot_attention,
            patch.object(logger, "info") as log_info,
        ):
            plotting.plot_attention_dispersion(
                stack.std(axis=0),
                np.array([0, 1]),
                residue_offset=1,
                save_path="std.png",
                stack=stack,
                member_names=["model_0", "model_1"],
                mean_attention=stack.mean(axis=0),
                cv_save_path="cv.png",
                logger=logger,
            )

        self.assertEqual(plot_attention.call_count, 2)
        self.assertEqual(plot_attention.call_args_list[0].kwargs["save_path"], "std.png")
        self.assertEqual(plot_attention.call_args_list[1].kwargs["save_path"], "cv.png")
        messages = [call.args[0] for call in log_info.call_args_list]
        self.assertTrue(any("model_0=" in message for message in messages))

    def test_cv_plot_failure_is_logged_and_propagated(self):
        logger = logging.getLogger("test-residue-module-cv-failure")
        with (
            patch.object(
                plotting,
                "plot_attention_with_modules",
                side_effect=[None, RuntimeError("cv plot failed")],
            ),
            patch.object(logger, "exception") as log_exception,
            self.assertRaisesRegex(RuntimeError, "cv plot failed"),
        ):
            plotting.plot_attention_dispersion(
                np.ones((3, 3)),
                np.array([0, 1, 1]),
                residue_offset=1,
                save_path="std.png",
                mean_attention=np.ones((3, 3)),
                cv_save_path="cv.png",
                logger=logger,
            )
        self.assertIn("[cv heatmap] failed", log_exception.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
