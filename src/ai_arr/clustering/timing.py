"""Low-overhead timing collection for the embedding-clustering workflow."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import platform
import sys
from collections import defaultdict
from importlib import metadata
from pathlib import Path
from statistics import median


TIMING_COLUMNS = (
    "operation",
    "task",
    "duration_seconds",
    "worker_pid",
    "status",
    "details",
)

RUNTIME_DISTRIBUTIONS = {
    "numpy": "numpy",
    "scikit_learn": "scikit-learn",
    "umap": "umap-learn",
    "pynndescent": "pynndescent",
    "hdbscan": "hdbscan",
    "numba": "numba",
    "torch": "torch",
}


def _cpu_model():
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(
                    encoding="utf-8", errors="replace").splitlines():
                key, separator, value = line.partition(":")
                if separator and key.strip().lower() in {"model name", "hardware"}:
                    if value.strip():
                        return value.strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "unknown"


def get_runtime_environment():
    """Return compact runtime provenance for comparing clustering runs."""
    packages = {}
    for name, distribution in RUNTIME_DISTRIBUTIONS.items():
        try:
            packages[name] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "packages": packages,
    }


def timing_record(operation, duration_seconds, task="", status="ok", **details):
    """Build one small, serializable timing record for parent-side collection."""
    return {
        "operation": str(operation),
        "task": str(task),
        "duration_seconds": float(duration_seconds),
        "worker_pid": os.getpid(),
        "status": str(status),
        "details": details,
    }


def _percentile_95(values):
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def log_timing_summary(title, records):
    """Log compact operation aggregates without emitting per-operation detail."""
    durations = defaultdict(list)
    for record in records:
        durations[record["operation"]].append(record["duration_seconds"])
    _log_duration_summary(title, durations)


def _log_duration_summary(title, durations):
    if not durations:
        return

    logging.info("%s timing summary:", title)
    for operation in sorted(durations):
        values = durations[operation]
        logging.info(
            "  %s: count=%d total=%.2fs median=%.2fs p95=%.2fs max=%.2fs",
            operation,
            len(values),
            sum(values),
            median(values),
            _percentile_95(values),
            max(values),
        )


def get_peak_rss_mib():
    """Return process peak resident memory in MiB where resource is available."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (ImportError, OSError):
        return None
    if platform.system() == "Darwin":
        return peak / (1024 * 1024)
    return peak / 1024


class TimingAccumulator:
    """Retain only numeric durations needed for aggregate timing summaries."""

    def __init__(self):
        self.durations = defaultdict(list)
        self.record_count = 0

    def add(self, record):
        self.durations[record["operation"]].append(record["duration_seconds"])
        self.record_count += 1

    def add_many(self, records):
        for record in records:
            self.add(record)

    def log_summary(self, title):
        _log_duration_summary(title, self.durations)


class ClusteringTimingCollector:
    """Aggregate timings and optionally stream operation details to a CSV."""

    def __init__(self, detail_path=None, worker_count=None):
        self.summary = TimingAccumulator()
        self.detail_path = Path(detail_path) if detail_path else None
        self.partial_path = (
            Path(f"{self.detail_path}.partial") if self.detail_path else None
        )
        self.worker_count = worker_count
        self._detail_header_written = False
        if self.partial_path is not None:
            self.partial_path.parent.mkdir(parents=True, exist_ok=True)
            self.partial_path.unlink(missing_ok=True)

    def add(self, record):
        self.add_many([record])

    def add_many(self, records):
        records = list(records)
        if not records:
            return
        self.summary.add_many(records)
        if self.partial_path is None:
            return

        with self.partial_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=TIMING_COLUMNS)
            if not self._detail_header_written:
                writer.writeheader()
                self._detail_header_written = True
            for record in records:
                writer.writerow({
                    "operation": record["operation"],
                    "task": record["task"],
                    "duration_seconds": f"{record['duration_seconds']:.9f}",
                    "worker_pid": record["worker_pid"],
                    "status": record["status"],
                    "details": json.dumps(
                        record.get("details", {}),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                })

    def log_summary(self, title="Clustering"):
        self.summary.log_summary(title)

    def finalize(self):
        peak_rss_mib = get_peak_rss_mib()
        logging.info(
            "Clustering timing environment: platform=%s workers=%s peak_rss=%s",
            platform.platform(),
            self.worker_count if self.worker_count is not None else "unknown",
            f"{peak_rss_mib:.1f} MiB" if peak_rss_mib is not None else "unavailable",
        )
        self.log_summary()
        if self.detail_path is not None and self.partial_path.exists():
            os.replace(self.partial_path, self.detail_path)
            logging.info("Detailed clustering timings saved to %s", self.detail_path)
