"""Device selection shared by command-line and IDE tensor tests."""

import os
import sys

import torch


DEVICE_ENVIRONMENT_VARIABLE = "AIARR_TEST_DEVICE"
_reported_devices: set[tuple[str, str]] = set()


def select_test_device(requested: str = "auto") -> torch.device:
    """Resolve the requested backend without hiding an unavailable accelerator."""
    if requested not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError(
            f"{DEVICE_ENVIRONMENT_VARIABLE} must be auto, cpu, cuda, or mps; "
            f"got {requested!r}"
        )
    if requested == "auto":
        requested = (
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else
            "cpu"
        )
    elif requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested test device cuda requires an available CUDA GPU")
    elif requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Requested test device mps requires an available MPS device")
    return torch.device(requested)


def get_test_device() -> torch.device:
    """Read the test override and report the resolved backend once per process."""
    requested = os.environ.get(DEVICE_ENVIRONMENT_VARIABLE, "auto")
    device = select_test_device(requested)
    report_key = (requested, str(device))
    if report_key not in _reported_devices:
        description = (
            f"; {torch.cuda.get_device_name(device)}" if device.type == "cuda" else ""
        )
        print(
            f"PyTorch test device: {device} (requested: {requested}){description}",
            file=sys.stderr,
            flush=True,
        )
        _reported_devices.add(report_key)
    return device
