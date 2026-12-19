"""Inputs shared by checks of the two sorted trajectory sets."""

from pathlib import Path
import struct
import sys

from ai_arr.config import sorted_history_directory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SORTED_REPLICAS = range(35, 48)
EXPECTED_FRAMES = {"basal_arr2_hmr": 4021, "v2rpp_arr2dp_hmr": 7586}


def sorted_history(target, replica):
    return sorted_history_directory(target) / f"{target}_rep{replica}.sort.history"


def should_read_dcd_header(replica):
    # Opening a cloud-backed DCD on macOS can download the full file.
    return sys.platform != "darwin" or replica == 43


def dcd_frames(path):
    """Read NSET from a standard CHARMM/NAMD coordinate DCD header."""
    with open(path, "rb") as handle:
        header = handle.read(12)
    if len(header) != 12 or header[4:8] != b"CORD":
        raise ValueError(f"{path} is not a DCD file")
    for endian in ("<", ">"):
        if struct.unpack(f"{endian}i", header[:4])[0] == 84:
            return struct.unpack(f"{endian}i", header[8:])[0]
    raise ValueError(f"{path}: invalid DCD record marker")
