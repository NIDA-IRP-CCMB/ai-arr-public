"""Float64 PCA input preparation and CUDA memory accounting."""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


GIB = 1024**3


def prepare_pca_input(matrix, n_components=30):
    """Validate and center the owned host matrix identically for CPU and CUDA."""
    if (not isinstance(matrix, np.ndarray) or matrix.ndim != 2
            or matrix.dtype != np.float64):
        raise ValueError("Full-SVD PCA requires a two-dimensional float64 NumPy matrix")
    if not matrix.flags.owndata or not matrix.flags.writeable or not matrix.flags.f_contiguous:
        raise ValueError("Full-SVD PCA requires an owned writable Fortran-contiguous matrix")
    frames, features = matrix.shape
    if frames < 2 or features < 1:
        raise ValueError("Full-SVD PCA requires at least two frames and one feature")
    if (isinstance(n_components, (bool, np.bool_))
            or not isinstance(n_components, (int, np.integer))
            or not 1 <= n_components <= min(frames, features)):
        raise ValueError("n_components must be an integer between one and min(frames, features)")
    chunk_rows = max(1, (64 * 1024**2) // (features * matrix.dtype.itemsize))
    for start in range(0, frames, chunk_rows):
        if not np.isfinite(matrix[start:start + chunk_rows]).all():
            raise ValueError("Full-SVD PCA input contains NaN or infinite values")
    mean = matrix.mean(axis=0, dtype=np.float64)
    matrix -= mean
    sums = [float(np.einsum("ij,ij->", matrix[start:start + chunk_rows],
                            matrix[start:start + chunk_rows]))
            for start in range(0, frames, chunk_rows)]
    total_input_variance = math.fsum(sums) / (frames - 1)
    if not math.isfinite(total_input_variance) or total_input_variance <= 0:
        raise ValueError("Full-SVD PCA input must have finite positive total variance")
    return frames, features, mean, total_input_variance


def _process_gpu_memory(phase):
    """Sample this process's total GPU memory when nvidia-smi supplies it."""
    try:
        result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                 '--format=csv,noheader,nounits'], capture_output=True,
                                text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return dict(phase=phase, available=False, reason=str(exc))
    if result.returncode:
        return dict(phase=phase, available=False, reason=result.stderr.strip())
    values = []
    for line in result.stdout.splitlines():
        fields = [value.strip() for value in line.split(',')]
        if len(fields) == 2 and fields[0] == str(os.getpid()) and fields[1].isdigit():
            values.append(int(fields[1]) * 1024**2)
    return dict(phase=phase, available=bool(values), used_bytes=sum(values) if values else None,
                measurement='nvidia-smi process snapshot; not a continuous peak')


def _installed_library(stem, soname):
    candidates = [Path(sys.prefix) / "lib" / soname, Path(sys.prefix) / "lib" / stem]
    return next((path for path in candidates if path.is_file()), candidates[0])


def estimate_gpu_host_memory(matrix_bytes, host_workspace_bytes):
    """Guard the allocated host matrix, mapped float32 pages, work and libraries."""
    if matrix_bytes < 0 or host_workspace_bytes < 0:
        raise ValueError("Host matrix and workspace byte counts must be nonnegative")
    required = int(matrix_bytes) + (int(matrix_bytes) + 1) // 2 + int(host_workspace_bytes) + 4 * GIB
    value = os.environ.get("SLURM_MEM_PER_NODE")
    if value is not None and (not value.isdecimal() or int(value) < 1):
        raise ValueError(f"Invalid SLURM_MEM_PER_NODE={value!r}; expected positive MiB")
    limit = int(value) * 1024**2 if value is not None else None
    if limit is not None and required > limit:
        raise MemoryError(f"CUDA Xgesvd host budget needs {required / GIB:.2f} GiB including mapped cache "
                          f"and margin; allocation allows {limit / GIB:.2f} GiB. "
                          "Host workspace was not allocated; request sufficient host memory.")
    return dict(host_required_bytes=required, host_allocation_limit_bytes=limit,
                host_budget="1.5 * host matrix + queried host workspace + 4 GiB")


def _cuda_driver_version():
    try:
        library = ctypes.CDLL(str(_installed_library("libcudart.so", "libcudart.so.12")))
        getter = library.cudaDriverGetVersion
        getter.argtypes, getter.restype = [ctypes.POINTER(ctypes.c_int)], ctypes.c_int
        version = ctypes.c_int()
        return version.value if getter(ctypes.byref(version)) == 0 else None
    except (OSError, AttributeError):
        return None
