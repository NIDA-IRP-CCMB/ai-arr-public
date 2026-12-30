"""Fit one PCA projection with the saved final TAE UMAP/HDBSCAN settings.

This uses the existing UMAP fitter and uncapped standalone
HDBSCAN scoring.
Inputs are the prepared <system>_{rows,pc,var}.npy files. Every PC count is
checked against the manuscript frame cohort.

From the repository root in the project environment::

    python -m ai_arr.ctail_clustering.matched_fits active 30 WORK OUTPUT --tae-run TAE_RUN

WORK and OUTPUT are external prepared-input and fit-output directories. One
call writes selected_p<N>.npz and p<N>.json; existing files are never replaced.
Both complete files are staged before publication, and an interrupted second
publication removes only this call's first newly published file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ai_arr.clustering.resolution_scan import score_configuration
from ai_arr.clustering.run_results import floor_selection
from ai_arr.clustering.search import _fit_umap, extract_best_parameters
from ai_arr.ctail_clustering.pca_inputs import APPROVED_PCS
from ai_arr.ctail_clustering.raw_inputs import expected_rows, require_local, system_input
from ai_arr.core.residue_token_cache import file_sha256

FINAL_SEED = 42


def by_size(lab):
    """-1 noise -> 0; clusters 1..k by decreasing size (ties by first frame)."""
    out = np.zeros(len(lab), np.int16)
    ids = [c for c in np.unique(lab) if c >= 0]
    order = sorted(ids, key=lambda c: (-np.sum(lab == c), np.flatnonzero(lab == c)[0]))
    for r, c in enumerate(order, 1):
        out[lab == c] = r
    return out

def _publish(out, report, arrays, document):
    """Publish complete files exclusively, rolling back our first link on failure."""
    with TemporaryDirectory(prefix=f".fit-{out.stem}-", dir=out.parent) as directory:
        staged_out, staged_report = Path(directory) / out.name, Path(directory) / report.name
        with staged_out.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
        staged_report.write_text(document, encoding="utf-8")
        os.link(staged_out, out)
        try:
            os.link(staged_report, report)
        except BaseException:
            # out was created exclusively above. Preserve a concurrently created
            # report and never leave our NPZ looking like a completed fit pair.
            out.unlink()
            raise


def fit_one(state, pc, work, output, tae_run, *, cohort_reference=None):
    """Execute exactly one approved fit and return its saved JSON record."""
    if not isinstance(pc, (int, np.integer)) or isinstance(pc, bool) or pc not in APPROVED_PCS:
        raise ValueError(f"PC count must be one of {APPROVED_PCS}")
    spec = system_input(state, tae_run)
    system = spec.target
    work, output = Path(work), Path(output).absolute()
    rows = np.load(require_local(work / f"{system}_rows.npy"), allow_pickle=False)
    scores = np.load(require_local(work / f"{system}_pc.npy"), allow_pickle=False)
    var = np.load(require_local(work / f"{system}_var.npy"), allow_pickle=False)
    if not np.array_equal(rows, expected_rows(spec)):
        raise ValueError(f"{system}: the ordered PCA inputs differ from the manuscript cohort")
    if cohort_reference is not None:
        with np.load(require_local(cohort_reference), allow_pickle=False) as retained:
            if not np.array_equal(rows, retained["rows"]):
                raise ValueError(f"{system}: the ordered PCA inputs differ from the retained manuscript cohort")
    if (scores.ndim != 2 or scores.shape[0] != len(rows) or scores.shape[1] < pc
            or not np.isfinite(scores).all()):
        raise ValueError(f"{system}: invalid PCA scores for the complete frame cohort")
    if var.ndim != 1 or len(var) < pc or not np.isfinite(var).all() or (var < 0).any():
        raise ValueError(f"{system}: malformed explained-variance fractions")
    manifest = work / f"{system}_pca.json"
    if manifest.exists():
        declaration = json.loads(require_local(manifest).read_text())
        pca = declaration.get('pca', {})
        total = pca.get('total_input_variance')
        if (declaration.get('schema_version') != 1
                or declaration.get('variance_contract') != 'truncated-total-input-variance'
                or pca.get('complete_spectrum') is not False or pca.get('n_components') != 30
                or pca.get('frames') != len(rows) or scores.shape[1] != 30 or len(var) != 30
                or scores.dtype != np.float64 or pca.get('calculation_dtype') != 'float64'
                or not isinstance(total, (int, float)) or not np.isfinite(total) or total <= 0
                or var.sum() > 1 + 1e-10
                or not np.allclose(np.var(scores, axis=0, ddof=1) / total, var, rtol=1e-10, atol=1e-12)):
            raise ValueError(f"{system}: invalid explicit truncated PCA variance contract")
    elif not np.isclose(var.sum(), 1.):
        raise ValueError(f"{system}: malformed explained-variance fractions; complete historical spectrum required")
    best = floor_selection(spec.run)
    if best is None or int(best["n_clusters"]) != spec.tae_clusters:
        raise ValueError(f"{system}: the saved setting does not correspond to the TAE partition used in this comparison")
    hdbscan_params, umap_params = extract_best_parameters(best)
    dim, neighbors, min_dist, umap_metric = (
        umap_params[key] for key in ("n_components", "n_neighbors", "min_dist", "metric")
    )
    mcs, ms, metric = (hdbscan_params[key] for key in ("min_cluster_size", "min_samples", "metric"))
    expected_dim, expected_neighbors = (4, 20) if state == "basal" else (5, 15)
    if (dim, neighbors, min_dist, umap_metric, mcs, ms, metric) != (
        expected_dim, expected_neighbors, 0., "euclidean", 30, 25, "euclidean"
    ):
        raise ValueError(f"{system}: unexpected parameter changes in the saved TAE configuration")
    output.mkdir(parents=True, exist_ok=True)
    out, report = output / f"selected_p{pc}.npz", output / f"p{pc}.json"
    if out.exists() or report.exists():
        raise FileExistsError(f"{system}: refusing to overwrite {out} or {report}")
    print(json.dumps(dict(state=state, pc=pc, frames=len(rows), seed=FINAL_SEED,
                          umap=umap_params, hdbscan=hdbscan_params)), flush=True)
    started = perf_counter()
    embedding = _fit_umap(scores[:, :pc], dim, neighbors, min_dist, umap_metric, FINAL_SEED)
    umap_seconds = perf_counter() - started
    if embedding.shape != (len(rows), dim) or not np.isfinite(embedding).all():
        raise ValueError(f"{system}: UMAP output does not cover the ordered cohort")
    print(f"UMAP completed in {umap_seconds:.2f} s; fitting and scoring standalone HDBSCAN", flush=True)
    metrics, raw_labels = score_configuration(embedding, mcs, ms, metric, return_labels=True)
    if (raw_labels.shape != (len(rows),) or not np.issubdtype(raw_labels.dtype, np.integer)
            or (raw_labels < -1).any()):
        raise ValueError(f"{system}: HDBSCAN output does not cover the ordered cohort")
    label = by_size(raw_labels)
    if int(label.max()) != metrics["n_clusters"] or int((label == 0).sum()) != metrics["n_noise"]:
        raise ValueError(f"{system}: size-ranked labels disagree with reported counts")
    metrics = {key: (None if isinstance(value, float) and not math.isfinite(value) else value)
               for key, value in metrics.items()}
    record = dict(state=state, pc=pc, frames=len(rows), seed=FINAL_SEED,
                  tae_run=spec.run.prefix, umap=umap_params, hdbscan=hdbscan_params,
                  variance_explained=float(var[:pc].sum()), umap_seconds=umap_seconds,
                  fit_and_scoring_seconds=perf_counter() - started, **metrics)
    if manifest.exists():
        record.update(pca_manifest_sha256=file_sha256(manifest),
                      variance_contract=declaration['variance_contract'], representation='distance',
                      calculation_dtype=pca['calculation_dtype'], backend=pca.get('backend'))
    arrays = dict(rows=rows, label=label, embedding=embedding,
                  params=np.asarray([str(value) for value in (pc, dim, neighbors, umap_metric, mcs, ms, metric)]),
                  noise=float(metrics["noise_ratio"]),
                  silhouette=float(metrics["silhouette"]) if metrics["silhouette"] is not None else np.nan,
                  m_silhouette=float(metrics["m_silhouette"]) if metrics["m_silhouette"] is not None else np.nan,
                  dbcv=float(metrics["dbcv"]) if metrics["dbcv"] is not None else np.nan,
                  variance_explained=record["variance_explained"])
    if manifest.exists():
        arrays['raw_label'] = raw_labels
    document = json.dumps(record, indent=2, allow_nan=False) + "\n"
    _publish(out, report, arrays, document)
    print(document, flush=True)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", choices=("basal", "active"))
    parser.add_argument("pc", type=int, choices=APPROVED_PCS)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tae-run", required=True, type=Path)
    args = parser.parse_args(argv)
    return fit_one(args.state, args.pc, args.work, args.output, args.tae_run)


if __name__ == "__main__":
    main()
