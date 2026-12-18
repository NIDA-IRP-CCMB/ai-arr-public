import json
import tempfile
import unittest
from pathlib import Path

import contextlib
import io

import numpy as np
import pandas as pd

from ai_arr.residue_modules.ensemble_modules import (
    ANALYZED_SUMMARY,
    PROTOCOLS,
    boundary_support,
    collect,
    exponent_scan,
    fixed_count_agreement,
    markdown_table,
    mean_agreement,
    nearest_offsets,
    partition_agreement,
    protocol_document,
    protocol_summary_path,
    summary_columns,
    write_collection_tables,
)

SETTLED = "observed/expected, 5-12"


class _Run:
    def __init__(self, root, prefix):
        self.prefix, self.folder = prefix, Path(root) / prefix
        self.folder.mkdir()

    def path(self, suffix):
        return self.folder / f"{self.prefix}_{suffix}"


def _document(labels, counts, correction=None):
    def entry(n):
        return {"n_modules": n, "stability": 0.8, "consensus_labels": labels,
                "boundary_support": [{"after_residue": 357 + i, "support": 0.5,
                                      "in_consensus": labels[i] != labels[i + 1]} for i in range(len(labels) - 1)]}
    mode = {"selected_n_modules": counts[0], "selected_stability": 0.8,
            "consensus_metrics": {"silhouette": 0.5}, "candidates": [entry(n) for n in counts]}
    document = {"attention_cap": 0.06, "bootstrap_iterations": 1000, "bootstrap_seed": 42, "member_count": 66,
                "modes": {"asymmetric": mode, "symmetrized": mode}}
    if correction:
        document["local_correction"] = correction
    return document


def _write(run, labels_old, labels_new):
    for protocol, (summary, correction, counts) in PROTOCOLS.items():
        labels = labels_old if correction == "none" else labels_new
        run.path(summary).write_text(json.dumps(_document(labels, counts, None if correction == "none" else correction)))


class TestEnsembleModules(unittest.TestCase):
    def test_agreement_and_offsets(self):
        table = partition_agreement({"a": np.array([0, 0, 1, 1]), "b": np.array([1, 1, 0, 0]),
                                     "c": np.array([0, 1, 1, 1])})
        self.assertEqual(table.loc["a", "b"], 1.0)
        self.assertLess(table.loc["a", "c"], 1.0)
        self.assertAlmostEqual(mean_agreement(table)["a"], (1.0 + table.loc["a", "c"]) / 2)
        self.assertEqual(nearest_offsets([362, 372, 408], (370, 409)), {"offset_from_370": 2, "offset_from_409": -1})

    def test_collect_reads_both_protocols_and_checks_them(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runs = {"x": _Run(tmpdir, "p1"), "y": _Run(tmpdir, "p2")}
            _write(runs["x"], [0, 0, 1, 1], [0, 0, 1, 1])
            _write(runs["y"], [0, 1, 1, 1], [0, 0, 1, 1])
            modules, convergence = collect(runs, references=(358,), dbcv={"x": 0.7}, analyzed="x")
            self.assertEqual(len(modules), 2 * 2 * 2)
            new = convergence[convergence.protocol == "observed/expected, 5-12"].set_index("run_label")
            self.assertEqual(new.loc["y", "ari_to_analyzed"], 1.0)
            self.assertTrue(np.isnan(new.loc["y", "dbcv"]))
            summary = PROTOCOLS["observed/expected, 5-12"][0]
            runs["y"].path(summary).write_text(json.dumps(_document([0, 0, 1, 1], tuple(range(5, 10)),
                                                                    "observed_expected")))
            with self.assertRaisesRegex(ValueError, "candidate counts"):
                protocol_document(runs["y"], "observed/expected, 5-12")


    def test_exponent_scan_reads_each_exponent_and_checks_it(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run = _Run(tmpdir, "p1")
            for exponent in (0.0, 1.0):
                document = _document([0, 0, 1, 1], tuple(range(5, 13)), "observed_expected")
                document["exponent"] = exponent
                name = ("ensemble_module_bootstrap_observed_expected.json" if exponent == 1.0
                        else "ensemble_module_bootstrap_observed_expected_a0.00.json")
                run.path(name).write_text(json.dumps(document))
            scan = exponent_scan(run, exponents=(0.0, 1.0))
            self.assertEqual(list(scan.exponent), [0.0, 1.0])
            self.assertEqual(scan.boundaries_after.iloc[0], "358 (0.50)")
            wrong = _document([0, 0, 1, 1], tuple(range(5, 13)), "observed_expected")
            wrong["exponent"] = 0.5
            run.path("ensemble_module_bootstrap_observed_expected_a0.00.json").write_text(json.dumps(wrong))
            with self.assertRaisesRegex(ValueError, "with exponent 0.0"):
                exponent_scan(run, exponents=(0.0,))

    def _settled_at_analysis(self, run, labels):
        """A run analyzed after October 5, 2026: only the summary written at analysis, settled protocol."""
        document = _document(labels, tuple(range(5, 13)), "observed_expected")
        document["exponent"] = 1.0
        run.path(ANALYZED_SUMMARY).write_text(json.dumps(document))

    def test_attention_guide_compares_fresh_and_reprocessed_runs(self):
        guide = Path(__file__).resolve().parents[2] / "docs/attention-analysis.md"
        section = guide.read_text().split("## Compare partitions across ensembles", 1)[1]
        code = section.split("```python\n", 1)[1].split("\n```", 1)[0]
        example = compile(code, f"{guide} (comparison example)", "exec")
        with tempfile.TemporaryDirectory() as tmpdir, contextlib.chdir(tmpdir):
            collection = Path("analysis/temp_models/v2rpp_arr2_hmr")
            collection.mkdir(parents=True)
            fresh = _Run(collection, "protein_tae_20260921_150336")
            archived = _Run(collection, "protein_tae_20260921_150339")
            self._settled_at_analysis(fresh, [0, 0, 1, 1])
            _write(archived, labels_old=[0, 1, 1, 1], labels_new=[1, 1, 0, 0])

            # Run the published example verbatim. Only the normalized partitions agree.
            tables = []
            exec(example, {"print": tables.append})
            self.assertEqual(tables[0].loc[0.1, 0.2], 1.0)

            fresh.path(ANALYZED_SUMMARY).write_text(json.dumps(_document([0, 0, 1, 1], range(5, 10))))
            with self.assertRaisesRegex(ValueError, "local_correction"):
                exec(example, {"print": tables.append})

    def test_a_run_analyzed_with_the_settled_protocol_is_read_from_its_analysis_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run = _Run(tmpdir, "p1")
            with self.assertRaisesRegex(FileNotFoundError, "no module results"):
                protocol_summary_path(run, SETTLED)
            self._settled_at_analysis(run, [0, 0, 1, 1])
            self.assertEqual(protocol_summary_path(run, SETTLED), run.path(ANALYZED_SUMMARY))
            self.assertEqual(protocol_document(run, SETTLED)["local_correction"], "observed_expected")
            # The same file is not the earlier protocol.
            with self.assertRaisesRegex(ValueError, "expected 'none'"):
                protocol_document(run, "no correction, 5-9")
            # A reprocessed settled summary takes precedence over the analysis summary.
            reprocessed = _document([0, 1, 1, 1], tuple(range(5, 13)), "observed_expected")
            run.path(PROTOCOLS[SETTLED][0]).write_text(json.dumps(reprocessed))
            self.assertEqual(protocol_summary_path(run, SETTLED), run.path(PROTOCOLS[SETTLED][0]))

    def test_an_earlier_protocol_analysis_summary_is_not_read_as_the_settled_protocol(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run = _Run(tmpdir, "p1")
            run.path(ANALYZED_SUMMARY).write_text(json.dumps(_document([0, 0, 1, 1], tuple(range(5, 10)))))
            with self.assertRaisesRegex(ValueError, "local_correction None"):
                protocol_document(run, SETTLED)

    def test_one_protocol_without_an_analyzed_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runs = {"x": _Run(tmpdir, "p1"), "y": _Run(tmpdir, "p2"), "z": _Run(tmpdir, "p3")}
            for run, labels in zip(runs.values(), ([0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1])):
                self._settled_at_analysis(run, labels)
            modules, convergence = collect(runs, dbcv={"x": 0.7}, protocols=(SETTLED,))
            self.assertEqual(set(modules.protocol), {SETTLED})
            self.assertEqual(len(modules), 3 * 2)
            self.assertTrue(convergence.ari_to_analyzed.isna().all())
            table = markdown_table(modules, convergence)
            self.assertEqual(table.count(SETTLED), 1)
            self.assertNotIn("nan", table)
            self.assertIn("| x | 0.700 | 5 / 0.800 | 358 | ", table)
            agreement = fixed_count_agreement(runs, {}, protocols=(SETTLED,))
            self.assertEqual(list(agreement.n_modules), list(range(5, 13)))
            self.assertEqual(list(agreement.columns), ["protocol", "n_modules", "mean_pairwise_ari_all"])

    def test_summary_columns_and_boundary_support(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run = _Run(tmpdir, "p1")
            self._settled_at_analysis(run, [0, 0, 1, 1])
            row = summary_columns(run, SETTLED)
            self.assertEqual(row["asymmetric_modules"], 5)
            self.assertEqual(row["asymmetric_boundaries_after"], "358")
            self.assertEqual(row["symmetrized_k6_boundaries_after"], "358")
            table = boundary_support({"x": run}, SETTLED)
            self.assertEqual(list(table["mode"]), ["asymmetric", "symmetrized"])
            self.assertEqual(table.boundaries_after.iloc[0], "358 (0.50)")
            self.assertEqual(table.stability_by_count.iloc[0], " ".join(["0.800"] * 8))
            with self.assertRaisesRegex(ValueError, "expected 'none'"):
                summary_columns(run, "no correction, 5-9")

    def test_write_collection_tables_writes_the_tables_of_the_requested_protocols(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runs = {"x": _Run(tmpdir, "p1"), "y": _Run(tmpdir, "p2")}
            for run in runs.values():
                self._settled_at_analysis(run, [0, 0, 1, 1])
            output = Path(tmpdir) / "data"
            output.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                write_collection_tables(runs, output, unclustered=("x", "y"), protocols=(SETTLED,), support=True)
            self.assertEqual(sorted(path.name for path in output.iterdir()),
                             ["attention_module_agreement_by_count.csv", "attention_module_boundary_support.csv",
                              "attention_module_convergence.csv", "attention_modules.csv"])
            convergence = pd.read_csv(output / "attention_module_convergence.csv")
            self.assertTrue(convergence.dbcv.isna().all())
            self.assertIn("1.000", (output / "attention_module_convergence.csv").read_text())


if __name__ == "__main__":
    unittest.main()
