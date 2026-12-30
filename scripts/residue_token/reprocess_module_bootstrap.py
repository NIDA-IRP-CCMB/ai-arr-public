"""Reprocess saved ensemble attention with a variant of the module bootstrap.

Run from the repository root (CPU only, a few minutes per run):
``python scripts/residue_token/reprocess_module_bootstrap.py --run-dir <folder> [--consensus tree]
[--local-correction exclude --exclude-width 1 | --local-correction observed_expected --exponent 1]``.

Reads ``<prefix>_ensemble_mean_raw_attn_data.npz`` (the member attention stack
saved by ``identify_modules.py``) from the run folder, applies the attention
cap, and runs the member bootstrap of ``identify_modules`` with the requested
variant (see ``bootstrap_residue_module_consensus``):

- ``--consensus tree``: every count is a cut of one consensus tree built from
  the averaged cophenetic distances of the bootstrap trees, so a finer count
  only adds boundaries;
- ``--local-correction``: removes the sequence-local part of the attention
  before the profiles are built (``exclude``: drop entries with
  ``|i - j| <= --exclude-width``; ``observed_expected``: divide each entry by
  the mean attention at its sequence separation, raised to ``--exponent``
  (default 0; the settled protocol uses 1, whose files end in
  ``observed_expected``, and other exponents in ``observed_expected_a<exponent>``); see
  ``correct_local_attention``).

The resampling, module counts, stability, and selection rule are those of the
current reprocessing pass. Writes ``<prefix>_ensemble_module_bootstrap_<variant>.json``
beside the existing summary, in the same format (``fixed_boundaries`` for the
tree consensus, then ``exclude<width>`` or ``observed_expected``); existing
outputs are not changed. No model or trajectory is loaded.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_arr.residue_modules.analysis import (
    LOCAL_CORRECTIONS,
    bootstrap_residue_module_consensus,
    cap_attention_values,
    residue_clustering_metrics,
)
from ai_arr.residue_modules.workflow import (
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_SCHEMA_VERSION,
    BOOTSTRAP_SEED,
    REPROCESS_MODULE_COUNTS,
    _bootstrap_candidate_payload,
    _write_bootstrap_summary,
    load_ensemble_artifact,
)

ATTENTION_CAP = 0.06
STEM = "_ensemble_module_bootstrap"


def variant_suffix(consensus: str, local_correction: str, exclude_width: int = 1, exponent: float = 1.0) -> str:
    """File suffix of a variant summary; the standard variant has its own writer and is refused."""
    parts = []
    if consensus == "tree":
        parts.append("fixed_boundaries")
    elif consensus != "per_count":
        raise ValueError(f"unknown consensus {consensus!r}")
    if local_correction == "exclude":
        parts.append(f"exclude{exclude_width}")
    elif local_correction == "observed_expected":
        parts.append("observed_expected" if exponent == 1.0 else f"observed_expected_a{exponent:.2f}")
    elif local_correction != "none":
        raise ValueError(f"unknown local correction {local_correction!r}")
    if not parts:
        raise ValueError("the standard variant (per_count, no local correction) is written by identify_modules.py")
    return f"{STEM}_{'_'.join(parts)}.json"


def reprocess(run_dir: Path, *, consensus: str = "per_count", local_correction: str = "none", exclude_width: int = 1,
              exponent: float = 0.0,
              cap: float = ATTENTION_CAP, iterations: int = BOOTSTRAP_ITERATIONS, seed: int = BOOTSTRAP_SEED,
              module_counts=REPROCESS_MODULE_COUNTS) -> Path:
    suffix = variant_suffix(consensus, local_correction, exclude_width, exponent)
    prefix = run_dir.name
    artifact = load_ensemble_artifact(run_dir / f"{prefix}_ensemble_mean_raw_attn_data.npz")
    if artifact.attention_stack is None:
        raise ValueError(f"{prefix}: no member attention stack is saved; the bootstrap needs one")
    stack = cap_attention_values(artifact.attention_stack, cap)
    mean_attention = stack.mean(axis=0)
    summary = {
        "schema_version": BOOTSTRAP_SCHEMA_VERSION,
        "model_prefix": prefix,
        "consensus": consensus,
        "local_correction": local_correction,
        "exclude_width": int(exclude_width) if local_correction == "exclude" else None,
        "exponent": float(exponent) if local_correction == "observed_expected" else None,
        "attention_cap": cap,
        "member_count": int(stack.shape[0]),
        "member_names": list(artifact.member_names) if artifact.member_names else None,
        "bootstrap_iterations": int(iterations),
        "bootstrap_seed": int(seed),
        "sampling": "member bootstrap with replacement",
        "outlier_filtering": False,
        "modes": {},
    }
    for symmetrize, mode in ((True, "symmetrized"), (False, "asymmetric")):
        result = bootstrap_residue_module_consensus(
            stack, module_counts=module_counts, symmetrize=symmetrize,
            iterations=iterations, seed=seed, consensus=consensus, local_correction=local_correction,
            exclude_width=exclude_width, exponent=exponent)
        metrics = residue_clustering_metrics(mean_attention, result.selected.consensus_labels,
                                             symmetrize=symmetrize, local_correction=local_correction,
                                             exclude_width=exclude_width, exponent=exponent)
        summary["modes"][mode] = {
            "selected_n_modules": result.selected.n_modules,
            "selected_stability": result.selected.stability,
            "consensus_metrics": {
                "silhouette": metrics.silhouette,
                "contiguous_blocks": metrics.contiguous_blocks,
                "excess_blocks": metrics.excess_blocks,
                "cluster_count": metrics.cluster_count,
            },
            "candidates": [_bootstrap_candidate_payload(candidate, residue_offset=artifact.residue_offset)
                           for candidate in result.candidates],
        }
    output = run_dir / f"{prefix}{suffix}"
    _write_bootstrap_summary(output, summary)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="run folder holding <prefix>_ensemble_mean_raw_attn_data.npz")
    parser.add_argument("--consensus", choices=("per_count", "tree"), default="per_count",
                        help="per_count: the standard consensus; tree: fixed boundaries across counts")
    parser.add_argument("--local-correction", choices=LOCAL_CORRECTIONS, default="none")
    parser.add_argument("--exclude-width", type=int, default=1,
                        help="with --local-correction exclude: drop entries with |i - j| <= this width")
    parser.add_argument("--exponent", type=float, default=0.0,
                        help="with --local-correction observed_expected: divide by the mean at each separation "
                             "raised to this power (0, the default: no correction; 1: full, the settled protocol)")
    parser.add_argument("--cap-attention", type=float, default=ATTENTION_CAP)
    parser.add_argument("--module-counts", type=int, nargs="+", default=list(REPROCESS_MODULE_COUNTS),
                        help="candidate module counts (default: those of the reprocessing pass)")
    parser.add_argument("--iterations", type=int, default=BOOTSTRAP_ITERATIONS)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    output = reprocess(args.run_dir, consensus=args.consensus, local_correction=args.local_correction,
                       exclude_width=args.exclude_width, exponent=args.exponent, cap=args.cap_attention, iterations=args.iterations,
                       seed=args.seed, module_counts=tuple(args.module_counts))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
