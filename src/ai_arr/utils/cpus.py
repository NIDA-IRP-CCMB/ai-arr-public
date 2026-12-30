"""CPUs available to this process, for sizing worker pools."""

from __future__ import annotations

import os


def available_cpus() -> int:
    """CPUs this process may run on: the scheduler affinity where the platform reports it (a Slurm
    allocation on Biowulf grants fewer CPUs than the node has), otherwise ``os.cpu_count()``."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
