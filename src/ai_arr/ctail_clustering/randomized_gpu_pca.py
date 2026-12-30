"""Float64 CUDA randomized PCA with exact raw-score projection.

The range finder uses 20 oversamples and seven power iterations, stabilizing
both multiplications in each iteration with reduced QR. Its 50-value sketch
spectrum is approximate and is never described as the complete input spectrum.
"""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from .pca_runtime import GIB, _cuda_driver_version, _process_gpu_memory, estimate_gpu_host_memory, prepare_pca_input


OVERSAMPLES = 20
POWER_ITERATIONS = 7


def _range_finder(matrix, omega):
    """Run the same reduced-QR arithmetic on the supplied tensor's device."""
    q = omega
    for _ in range(POWER_ITERATIONS):
        q = torch.linalg.qr(matrix @ q, mode="reduced").Q
        q = torch.linalg.qr(matrix.T @ q, mode="reduced").Q
    return torch.linalg.qr(matrix @ q, mode="reduced").Q


def validate_randomized_projection(matrix, scores, components, variance, sketch_singular, total):
    """Check actual projected scores without treating sketch singular values as exact."""
    frames, features = matrix.shape
    retained = components.shape[0]
    if (scores.shape != (frames, retained) or components.shape != (retained, features)
            or variance.shape != (retained,) or sketch_singular.shape != (retained + OVERSAMPLES,)
            or any(value.dtype != np.float64 or not np.isfinite(value).all()
                   for value in (scores, components, variance, sketch_singular))
            or (variance < 0).any() or (sketch_singular < 0).any()
            or (np.diff(sketch_singular) > 0).any() or not np.isfinite(total) or total <= 0):
        raise ValueError("Invalid float64 randomized PCA scores, components, or truncated spectrum")
    indices = np.unique(np.linspace(0, frames - 1, min(32, frames), dtype=np.int64))
    projected = matrix[indices] @ components.T
    orthogonality = components @ components.T
    if (not np.allclose(projected, scores[indices], rtol=1e-8, atol=1e-7)
            or not np.allclose(orthogonality, np.eye(retained), rtol=1e-10, atol=1e-10)
            or not np.allclose(np.var(scores, axis=0, ddof=1), variance, rtol=1e-10, atol=1e-12)
            or variance.sum() > total * (1 + 1e-10)
            or (sketch_singular**2).sum() / (frames - 1) > total * (1 + 1e-10)):
        raise ValueError("Randomized PCA projection, orthogonality, raw-score variance, or denominator check failed")
    return dict(status="passed", sampled_frame_indices=indices.tolist(), projection_rtol=1e-8,
                projection_atol=1e-7, projection_max_abs_error=float(np.max(np.abs(projected - scores[indices]))),
                orthogonality_max_abs_error=float(np.max(np.abs(orthogonality - np.eye(retained)))))


def fit_randomized_gpu_pca(matrix, n_components=30, seed=42):
    """Fit once on CUDA and return raw A@V.T scores, arrays, and provenance."""
    if not torch.cuda.is_available():
        raise RuntimeError("Randomized GPU PCA requires CUDA; CPU fallback is disabled")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Randomized GPU PCA requires exactly one visible allocated GPU")
    if (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))
            or not 0 <= seed < 2**63):
        raise ValueError("seed must be an integer in [0, 2**63)")
    seed = int(seed)
    before = perf_counter()
    already_initialized = torch.cuda.is_initialized()
    torch.cuda.set_device(0)
    torch.cuda.init()
    torch.backends.cuda.preferred_linalg_library("cusolver")
    torch.cuda.synchronize(0)
    timings = dict(context_init_seconds=perf_counter() - before)
    properties = torch.cuda.get_device_properties(0)
    if "a100" not in properties.name.lower() or properties.total_memory < 70 * GIB:
        raise RuntimeError("Randomized GPU PCA requires an A100 with at least 70 GiB")
    before = perf_counter()
    frames, features, mean, total_variance = prepare_pca_input(matrix, n_components)
    n_components = int(n_components)
    sketch_rank = n_components + OVERSAMPLES
    if sketch_rank > min(frames, features):
        raise ValueError("Randomized GPU PCA requires room for all 20 oversamples")
    timings["host_preparation_seconds"] = perf_counter() - before
    free, total_device = torch.cuda.mem_get_info(0)
    # Include a full extra input-sized reserve, small range/QR/SVD buffers,
    # and library headroom. The algorithm itself transfers A only once.
    device_required = 2 * matrix.nbytes + 16 * (frames + features) * sketch_rank * 8 + 2 * GIB
    if device_required > free:
        raise MemoryError(f"Randomized GPU PCA budgets {device_required / GIB:.2f} GiB, "
                          f"but only {free / GIB:.2f} GiB is free; no input tensor allocated")
    workspace = dict(required_bytes=device_required, free_bytes=int(free),
                     estimate="two input matrices + 16 range/QR buffer pairs + 2 GiB",
                     **estimate_gpu_host_memory(matrix.nbytes, 0))
    device = dict(index=0, name=properties.name, total_bytes=int(total_device), free_before_fit_bytes=int(free),
                  capability=list(torch.cuda.get_device_capability(0)), torch_version=str(torch.__version__),
                  torch_cuda_version=torch.version.cuda, cuda_driver_version=_cuda_driver_version(),
                  context_previously_initialized=already_initialized, linalg_library="cusolver")
    print("Randomized CUDA PCA preflight: " + json.dumps(dict(device=device, workspace=workspace)), flush=True)
    torch.cuda.reset_peak_memory_stats(0)
    torch.cuda.synchronize(0)
    before = perf_counter()
    a = torch.from_numpy(matrix).to(device="cuda:0")
    if not a.is_cuda or a.dtype != torch.float64:
        raise RuntimeError("Randomized PCA input is not float64 CUDA data")
    torch.cuda.synchronize(0)
    timings["h2d_seconds"] = perf_counter() - before
    samples = [_process_gpu_memory("after_h2d")]
    before = perf_counter()
    generator = torch.Generator(device="cuda:0").manual_seed(seed)
    omega = torch.randn((features, sketch_rank), dtype=torch.float64, device="cuda:0", generator=generator)
    q = _range_finder(a, omega)
    b = q.T @ a
    del q, omega
    torch.cuda.synchronize(0)
    timings["range_finder_seconds"] = perf_counter() - before
    before = perf_counter()
    # B.T is tall, so the explicit exact gesvd driver has only 50 columns.
    vectors, sketch_singular, small_right = torch.linalg.svd(b.T, full_matrices=False, driver="gesvd")
    if any(not value.is_cuda or value.dtype != torch.float64 for value in (vectors, sketch_singular, small_right)):
        raise RuntimeError("Small SVD returned non-CUDA or non-float64 values")
    components_gpu = vectors[:, :n_components].T.clone(memory_format=torch.contiguous_format)
    del vectors, small_right, b
    torch.cuda.synchronize(0)
    timings["small_svd_seconds"] = perf_counter() - before
    before = perf_counter()
    # Use the actual A projection, rather than approximate range-space U*S.
    scores_gpu = a @ components_gpu.T
    variance_gpu = torch.var(scores_gpu, dim=0, correction=1)
    del a
    torch.cuda.synchronize(0)
    timings["projection_seconds"] = perf_counter() - before
    samples.append(_process_gpu_memory("after_projection"))
    print(f"Randomized GPU PCA projection complete for ({frames}, {features})", flush=True)
    before = perf_counter()
    scores = scores_gpu.cpu().numpy()
    components = components_gpu.cpu().numpy()
    variance = variance_gpu.cpu().numpy()
    sketch_values = sketch_singular.cpu().numpy()
    torch.cuda.synchronize(0)
    timings["d2h_seconds"] = perf_counter() - before
    allocated, reserved = int(torch.cuda.max_memory_allocated(0)), int(torch.cuda.max_memory_reserved(0))
    del scores_gpu, components_gpu, variance_gpu, sketch_singular
    torch.cuda.empty_cache()
    before = perf_counter()
    validation = validate_randomized_projection(matrix, scores, components, variance, sketch_values, total_variance)
    timings["validation_seconds"] = perf_counter() - before
    captured = float(variance.sum(dtype=np.float64))
    arrays = dict(components=components, mean=mean, explained_variance=variance,
                  explained_variance_ratio=variance / total_variance,
                  approximate_singular_values=sketch_values[:n_components].copy(),
                  sketch_singular_values=sketch_values,
                  sketch_explained_variance=sketch_values**2 / (frames - 1))
    record = dict(method="torch CUDA randomized range finder", backend="cuda", calculation_dtype="float64",
                  variance_accumulation_dtype="float64", randomized=True, n_components=n_components,
                  seed=seed, n_oversamples=OVERSAMPLES, iterated_power=POWER_ITERATIONS,
                  power_iteration_normalizer="QR", sketch_rank=sketch_rank, complete_spectrum=False,
                  spectrum_kind="truncated approximate spectrum of Q.T @ centered input",
                  random_generator="torch.Generator(device='cuda:0'); PyTorch CUDA RNG, not NumPy RandomState",
                  small_svd=dict(method="torch.linalg.svd", driver="gesvd", full_matrices=False,
                                 input_shape=[features, sketch_rank]), frames=frames, features=features,
                  total_input_variance=total_variance, captured_variance=captured,
                  variance_explained=captured / total_variance,
                  variance_denominator="sum of sample variances (ddof=1) of all centered input columns",
                  variance_numerator="sum of sample variances of actual centered-input @ components.T scores",
                  approximate_captured_variance=float((sketch_values[:n_components]**2).sum() / (frames - 1)),
                  additional_feature_scaling="none", post_pca_normalization="none", score_definition="centered_input @ components.T",
                  device=device, workspace=workspace, timings=timings, production_validation=validation,
                  peak_gpu_allocated_bytes=allocated, peak_gpu_reserved_bytes=reserved,
                  gpu_process_memory_samples=samples,
                  peak_sampled_gpu_process_bytes=max((sample["used_bytes"] for sample in samples if sample.get("available")), default=None))
    print("Randomized GPU PCA complete; validated float64 CPU scores ready: " + json.dumps(timings), flush=True)
    return scores, arrays, record


def validate_randomized_gpu_pca_backend():
    """Check three generated CUDA cases against CPU exact PCA before production."""
    rng = np.random.default_rng(20261205)
    cases = []
    for name, rank in (("decaying_full_rank", 72), ("rank_deficient", 12), ("near_degenerate", 72)):
        left = rng.normal(size=(120, rank))
        left -= left.mean(axis=0)
        left, _ = np.linalg.qr(left)
        right, _ = np.linalg.qr(rng.normal(size=(72, rank)))
        spectrum = np.geomspace(30., .01, rank)
        if name == "near_degenerate":
            spectrum[10:14] = spectrum[12] + np.asarray([3., 2., 1., 0.]) * 1e-7
        original = np.array((left * spectrum) @ right.T + np.linspace(-2., 3., 72), order="F")
        centered = original - original.mean(axis=0)
        ref_u, ref_s, ref_v = np.linalg.svd(centered, full_matrices=False)
        scores, arrays, record = fit_randomized_gpu_pca(original.copy(order="F"))
        kept = min(rank, 30)
        components = arrays["components"][:kept]
        projector_error = float(np.linalg.norm(components.T @ components - ref_v[:kept].T @ ref_v[:kept]) / np.sqrt(kept))
        reconstruction = scores[:, :kept] @ components
        reference = (ref_u[:, :kept] * ref_s[:kept]) @ ref_v[:kept]
        reconstruction_error = float(np.linalg.norm(reconstruction - reference) / np.linalg.norm(reference))
        exact_fraction = float((ref_s[:30]**2).sum() / (ref_s**2).sum())
        if (projector_error > 2e-5 or reconstruction_error > 2e-5
                or not np.isclose(record["variance_explained"], exact_fraction, rtol=1e-5, atol=1e-10)):
            raise ValueError(f"Randomized CUDA PCA generated-reference check failed for {name}")
        if rank < 30 and not np.allclose(reconstruction, centered, rtol=1e-8, atol=1e-9):
            raise ValueError("Randomized CUDA PCA rank-deficient reconstruction failed")
        cases.append(dict(name=name, compared_nonnull_components=kept,
                          projector_relative_error=projector_error, reconstruction_relative_error=reconstruction_error,
                          variance_fraction_error=abs(record["variance_explained"] - exact_fraction)))
    return dict(status="passed", cases=cases, device=record["device"],
                tolerance=dict(projector_relative=2e-5, reconstruction_relative=2e-5, variance_fraction_rtol=1e-5),
                limitation="Generated-spectrum checks do not establish production convergence to exact PCA")
