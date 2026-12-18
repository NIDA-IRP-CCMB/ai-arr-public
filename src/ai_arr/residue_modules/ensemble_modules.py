"""Module results of a collection of ensembles under the two module protocols.

Each ensemble run folder holds the summary written by ``identify_modules.py``
when the run was analyzed (``ANALYZED_SUMMARY``) and, for runs analyzed before
October 5, 2026, the summary reprocessed from the saved attention with the
settled protocol:

- ``no correction, 5-9``: ``<prefix>_ensemble_module_bootstrap.json`` of runs
  analyzed before October 5, 2026 (no ``local_correction`` field; candidate
  counts 5-9);
- ``observed/expected, 5-12``: ``<prefix>_ensemble_module_bootstrap_observed_expected.json``
  (``scripts/residue_token/reprocess_module_bootstrap.py --local-correction
  observed_expected --exponent 1`` with the default candidate counts), the settled protocol. Runs
  analyzed on or after October 5, 2026 have no such file: ``identify_modules.py``
  wrote the settled protocol into ``<prefix>_ensemble_module_bootstrap.json``
  (``local_correction`` is ``observed_expected``), which is read instead
  (``protocol_summary_path``). Such runs have no ``no correction, 5-9`` summary.

Both use attention cap 0.06, 1,000 member bootstraps, and seed 42.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from ai_arr.clustering.run_results import floor_selection
from ai_arr.residue_modules.bootstrap_summary import MODES, candidate, consensus_boundaries, read_bootstrap_summary

PROTOCOLS = {
    "no correction, 5-9": ("ensemble_module_bootstrap.json", "none", tuple(range(5, 10))),
    "observed/expected, 5-12": ("ensemble_module_bootstrap_observed_expected.json", "observed_expected",
                                tuple(range(5, 13))),
}

# The summary identify_modules.py writes when a run is analyzed, under the protocol current then.
ANALYZED_SUMMARY = "ensemble_module_bootstrap.json"


def protocol_summary_path(run, protocol: str) -> Path:
    """The run's summary file for ``protocol``: the protocol's own file, or, for a run analyzed on or
    after October 5, 2026 that has none, the summary written when it was analyzed (its
    ``local_correction`` is then checked by ``protocol_document``)."""
    summary = PROTOCOLS[protocol][0]
    path = run.path(summary)
    if path.is_file() or summary == ANALYZED_SUMMARY:
        return path
    analyzed = run.path(ANALYZED_SUMMARY)
    if not analyzed.is_file():
        raise FileNotFoundError(f"{run.prefix}: no module results for {protocol!r} "
                                f"(neither {path.name} nor {analyzed.name})")
    return analyzed


def protocol_document(run, protocol: str, *, members: int = 66) -> dict:
    """The run's summary for ``protocol``, checked against the protocol's correction and counts."""
    _, correction, counts = PROTOCOLS[protocol]
    path = protocol_summary_path(run, protocol)
    summary = path.name
    document = read_bootstrap_summary(path, expected_members=members)
    if document.get("local_correction", "none") != correction:
        raise ValueError(f"{summary}: local_correction {document.get('local_correction')!r}, "
                         f"expected {correction!r} for {protocol!r}")
    if correction == "observed_expected" and document.get("exponent", 1.0) != 1.0:
        raise ValueError(f"{summary}: exponent {document['exponent']}, expected 1")
    for mode, result in document["modes"].items():
        found = tuple(sorted(entry["n_modules"] for entry in result["candidates"]))
        if found != counts:
            raise ValueError(f"{summary} {mode}: candidate counts {found}, expected {counts}")
    return document


def summary_columns(run, protocol: str, *, fixed_count: int = 6, members: int = 66) -> dict:
    """Per-mode columns of one run for the model-quality summaries: the selected count, its
    stability, its consensus boundaries, and the consensus boundaries at ``fixed_count`` modules."""
    document = protocol_document(run, protocol, members=members)
    row = {}
    for mode in MODES:
        result = document["modes"][mode]
        row[f"{mode}_modules"] = result["selected_n_modules"]
        row[f"{mode}_stability"] = result["selected_stability"]
        row[f"{mode}_boundaries_after"] = " ".join(map(str, consensus_boundaries(candidate(result))))
        row[f"{mode}_k{fixed_count}_boundaries_after"] = " ".join(
            map(str, consensus_boundaries(candidate(result, fixed_count))))
    return row


def selected_partition(document: dict, mode: str = "asymmetric") -> dict:
    """Selected count, stability, consensus labels, and boundaries of one mode."""
    result = document["modes"][mode]
    entry = candidate(result)
    return {"n_modules": result["selected_n_modules"], "stability": result["selected_stability"],
            "silhouette": result["consensus_metrics"]["silhouette"],
            "labels": np.asarray(entry["consensus_labels"]), "boundaries": consensus_boundaries(entry)}


def partition_agreement(labels: dict) -> pd.DataFrame:
    """Pairwise adjusted Rand index between the named partitions (square table, 1 on the diagonal)."""
    names = list(labels)
    table = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for a, b in combinations(names, 2):
        if len(labels[a]) != len(labels[b]):
            raise ValueError(f"partitions {a} and {b} cover different residues")
        table.loc[a, b] = table.loc[b, a] = adjusted_rand_score(labels[a], labels[b])
    return table


def mean_agreement(table: pd.DataFrame) -> pd.Series:
    """Each partition's mean ARI with all the others."""
    values = table.to_numpy(copy=True)
    np.fill_diagonal(values, np.nan)
    return pd.Series(np.nanmean(values, axis=1), index=table.index)


def nearest_offsets(boundaries, references) -> dict:
    """Signed offset of the nearest consensus boundary to each reference boundary."""
    return {f"offset_from_{reference}": min(boundaries, key=lambda b: (abs(b - reference), b)) - reference
            for reference in references}


def collect(runs: dict, *, references=(), dbcv: dict | None = None, analyzed: str | None = None,
            protocols=tuple(PROTOCOLS), members: int = 66) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Module table (run x protocol x mode) and convergence table (run x protocol, asymmetric).

    ``runs`` maps a display label to a run; ``references`` are reference
    boundaries for the offset columns; ``dbcv`` maps a label to the DBCV of its
    single-seed clustering selection (missing: no selection); ``analyzed`` is
    the label of the analyzed model, whose partition each run is compared with
    (``None``: no analyzed model, and the ARI column is empty); ``protocols``
    are the ``PROTOCOLS`` read, in order.
    """
    rows, convergence = [], []
    for protocol in protocols:
        partitions = {}
        for label, run in runs.items():
            document = protocol_document(run, protocol, members=members)
            for mode in document["modes"]:
                selected = selected_partition(document, mode)
                rows.append({"run_label": label, "run": run.prefix, "protocol": protocol, "mode": mode,
                             "n_modules": selected["n_modules"], "stability": selected["stability"],
                             "consensus_silhouette": selected["silhouette"],
                             "boundaries_after": " ".join(map(str, selected["boundaries"])),
                             **nearest_offsets(selected["boundaries"], references)})
                if mode == "asymmetric":
                    partitions[label] = selected
        agreement = partition_agreement({label: p["labels"] for label, p in partitions.items()})
        mean = mean_agreement(agreement)
        for label, selected in partitions.items():
            convergence.append({
                "run_label": label, "run": runs[label].prefix, "protocol": protocol,
                "dbcv": (dbcv or {}).get(label, np.nan), "n_modules": selected["n_modules"],
                "stability": selected["stability"], "mean_ari_to_other_ensembles": mean[label],
                "ari_to_analyzed": agreement.loc[label, analyzed] if analyzed else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(convergence)


def markdown_table(modules: pd.DataFrame, convergence: pd.DataFrame) -> str:
    """One row per run, the protocols of ``convergence`` side by side (asymmetric partitions), for the reports."""
    asymmetric = modules[modules["mode"] == "asymmetric"]
    protocols = list(dict.fromkeys(convergence["protocol"]))
    header = ["Run", "Single-seed DBCV"]
    for protocol in protocols:
        header += [f"{protocol}: modules / stability", "Boundaries after", "Mean ARI to other ensembles",
                   "ARI to analyzed"]
    lines = ["| " + " | ".join(header) + " |", "|---|---:|" + "---|---|---:|---:|" * len(protocols)]
    for label in convergence["run_label"].unique():
        rows = convergence[convergence["run_label"] == label].set_index("protocol")
        dbcv = rows["dbcv"].iloc[0]
        cells = [label, "" if pd.isna(dbcv) else f"{dbcv:.3f}"]
        for protocol in protocols:
            row = rows.loc[protocol]
            boundaries = asymmetric[(asymmetric["run_label"] == label)
                                    & (asymmetric["protocol"] == protocol)]["boundaries_after"].iloc[0]
            cells += [f"{int(row.n_modules)} / {row.stability:.3f}", boundaries,
                      f"{row.mean_ari_to_other_ensembles:.3f}",
                      "" if pd.isna(row.ari_to_analyzed) else f"{row.ari_to_analyzed:.3f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fixed_count_agreement(runs: dict, groups: dict, *, protocols=tuple(PROTOCOLS),
                          members: int = 66) -> pd.DataFrame:
    """Mean pairwise ARI of the asymmetric consensus partitions at each module count shared by the
    ``protocols`` read, within each named group of run labels (``groups``: name -> labels; ``"all"``
    is added)."""
    groups = {"all": list(runs), **groups}
    rows = []
    for protocol in protocols:
        documents = {label: protocol_document(run, protocol, members=members) for label, run in runs.items()}
        for count in sorted(set.intersection(*(set(PROTOCOLS[p][2]) for p in protocols))):
            table = partition_agreement({label: np.asarray(candidate(d["modes"]["asymmetric"], count)
                                                           ["consensus_labels"]) for label, d in documents.items()})
            row = {"protocol": protocol, "n_modules": count}
            for name, labels in groups.items():
                values = table.loc[labels, labels].to_numpy()
                row[f"mean_pairwise_ari_{name}"] = values[np.triu_indices(len(labels), 1)].mean()
            rows.append(row)
    return pd.DataFrame(rows)


SCAN_EXPONENTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _selected_with_support(result: dict) -> dict:
    """Selected count and stability of one mode, the stability of every candidate count, and the
    consensus boundaries with their bootstrap support, as text."""
    entry = candidate(result)
    support = {b["after_residue"]: b["support"] for b in entry["boundary_support"]}
    return {"n_modules": result["selected_n_modules"], "stability": result["selected_stability"],
            "stability_by_count": " ".join(f"{c['stability']:.3f}" for c in
                                           sorted(result["candidates"], key=lambda c: c["n_modules"])),
            "boundaries_after": " ".join(f"{b} ({support[b]:.2f})" for b in consensus_boundaries(entry))}


def exponent_scan(run, *, exponents=SCAN_EXPONENTS, members: int = 66) -> pd.DataFrame:
    """Selected asymmetric partition of ``run`` for each normalization exponent (5-12 candidate modules).

    Exponent 1 is the settled summary (``protocol_summary_path``); the others are
    ``..._observed_expected_a<exponent>.json`` from ``reprocess_module_bootstrap.py --exponent``.
    """
    rows = []
    for exponent in exponents:
        path = (protocol_summary_path(run, "observed/expected, 5-12") if exponent == 1.0
                else run.path(f"ensemble_module_bootstrap_observed_expected_a{exponent:.2f}.json"))
        document = read_bootstrap_summary(path, expected_members=members)
        if document.get("local_correction") != "observed_expected" or document.get("exponent", 1.0) != exponent:
            raise ValueError(f"{path.name}: not the observed/expected correction with exponent {exponent}")
        rows.append({"exponent": exponent, **_selected_with_support(document["modes"]["asymmetric"])})
    return pd.DataFrame(rows)


def boundary_support(runs: dict, protocol: str, *, members: int = 66) -> pd.DataFrame:
    """Selected partition of each run and attention mode under ``protocol``, with the stability of
    every candidate count and the bootstrap support of each consensus boundary (one row per run
    and mode)."""
    rows = []
    for label, run in runs.items():
        document = protocol_document(run, protocol, members=members)
        for mode in MODES:
            rows.append({"run_label": label, "run": run.prefix, "protocol": protocol, "mode": mode,
                         **_selected_with_support(document["modes"][mode])})
    return pd.DataFrame(rows)


def write_collection_tables(runs: dict, output: Path, *, references=(), analyzed: str | None = None,
                            unclustered=(), protocols=tuple(PROTOCOLS), scan_run=None,
                            support: bool = False, members: int = 66) -> None:
    """Write a collection's module tables to ``output`` and print the tables of its report.

    ``runs`` maps a display label to a run; the labels in ``unclustered`` (for example a deposited
    ensemble) have no clustering selection to read. Writes ``attention_modules.csv`` and
    ``attention_module_convergence.csv`` (``collect``), ``attention_module_agreement_by_count.csv``
    (``fixed_count_agreement`` for all runs and, when each holds at least two runs but not all, for
    those with and without a single-seed selection), for ``scan_run``,
    ``attention_module_exponent_scan.csv`` (``exponent_scan``), and, when ``support`` is set,
    ``attention_module_boundary_support.csv`` (``boundary_support`` under each of ``protocols``).
    Human-facing tables: three fixed decimals, as in the reports.
    """
    dbcv = {}
    for label, run in runs.items():
        selection = None if label in unclustered else floor_selection(run)
        if selection is not None:
            dbcv[label] = float(selection["dbcv"])
    modules, convergence = collect(runs, references=references, dbcv=dbcv, analyzed=analyzed,
                                   protocols=protocols, members=members)
    modules.to_csv(output / "attention_modules.csv", index=False, float_format="%.3f")
    convergence.to_csv(output / "attention_module_convergence.csv", index=False, float_format="%.3f")
    print(markdown_table(modules, convergence))
    groups = {"with_selection": [label for label in runs if label in dbcv],
              "without_selection": [label for label in runs if label not in dbcv]}
    groups = {name: labels for name, labels in groups.items() if 2 <= len(labels) < len(runs)}
    agreement = fixed_count_agreement(runs, groups, protocols=protocols, members=members)
    agreement.to_csv(output / "attention_module_agreement_by_count.csv", index=False, float_format="%.3f")
    print()
    print(agreement.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if scan_run is not None:
        scan = exponent_scan(scan_run, members=members)
        scan.to_csv(output / "attention_module_exponent_scan.csv", index=False, float_format="%.3f")
        print()
        print(scan.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if support:
        table = pd.concat([boundary_support(runs, protocol, members=members) for protocol in protocols],
                          ignore_index=True)
        table.to_csv(output / "attention_module_boundary_support.csv", index=False, float_format="%.3f")
        print()
        print(table.drop(columns=["run", "protocol"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
