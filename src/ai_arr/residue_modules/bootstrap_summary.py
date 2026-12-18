"""Read the ensemble module bootstrap summary written by identify_modules.

``<prefix>_ensemble_module_bootstrap.json`` (``ai_arr.residue_modules.workflow``)
holds, for each attention mode, the selected module count, its bootstrap
stability, consensus metrics, and every candidate count with the support of
each residue boundary.
"""

from __future__ import annotations

import json
from pathlib import Path

MODES = ("asymmetric", "symmetrized")
# Parameters shared by the ensemble module runs.
PROTOCOL = {"attention_cap": 0.06, "bootstrap_iterations": 1000, "bootstrap_seed": 42}


def read_bootstrap_summary(path: Path, *, expected_members: int,
                           protocol: dict | None = None) -> dict:
    """Load a bootstrap summary, checking its member count and protocol settings."""
    if not path.is_file():
        raise FileNotFoundError(f"no module results at {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    for key, value in (PROTOCOL if protocol is None else protocol).items():
        if document[key] != value:
            raise ValueError(f"{path.name}: {key} is {document[key]}, expected {value}")
    if document["member_count"] != expected_members:
        raise ValueError(f"{path.name}: {document['member_count']} members, "
                         f"expected {expected_members}")
    return document


def candidate(mode_result: dict, n_modules: int | None = None) -> dict:
    """The candidate with ``n_modules`` modules (default: the selected count)."""
    count = mode_result["selected_n_modules"] if n_modules is None else n_modules
    matches = [entry for entry in mode_result["candidates"] if entry["n_modules"] == count]
    if len(matches) != 1:
        raise ValueError(f"{count} modules: expected one candidate, found {len(matches)}")
    return matches[0]


def consensus_boundaries(entry: dict) -> list[int]:
    """Residues after which the candidate's consensus modules end."""
    return [boundary["after_residue"] for boundary in entry["boundary_support"]
            if boundary["in_consensus"]]
