"""Write a run's tail segments for the cluster RMSD analysis.

Run from the repository root:
``python scripts/residue_token/write_tail_segments.py --run-dir <folder> --state active --names proximal middleI ...``.

Derives the segments of the state's tail (``ai_arr.config.tail_residues`` of its
``STATE_TARGETS`` target) after its hinge (``HINGES``), without its dropped
boundaries (``DROPPED_BOUNDARIES``), from the selected
asymmetric partition of the run's module summary (``--summary``, default ``MODULE_SUMMARY``
in ``ai_arr.residue_modules.segments``) and writes
``<prefix>_cres_ranges.json`` (``all`` plus the named segments) for downstream
RMSD analysis. An existing file with different content is replaced only with ``--replace``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_arr.residue_modules.bootstrap_summary import read_bootstrap_summary
from ai_arr.config import tail_residues
from ai_arr.residue_modules.segments import (
    DROPPED_BOUNDARIES, HINGES, MODULE_SUMMARY, STATE_TARGETS, TAIL, cres_ranges, tail_segments,
)


def write(run_dir: Path, names, *, hinge, dropped=(), summary: str = MODULE_SUMMARY, members: int = 66,
          replace: bool = False, tail=TAIL) -> Path:
    if members < 1:
        raise ValueError("The expected ensemble size must be positive")
    prefix = run_dir.name
    document = read_bootstrap_summary(run_dir / f"{prefix}_{summary}", expected_members=members)
    segments = tail_segments(document, hinge=hinge, dropped=dropped, tail=tail)
    if len(names) != len(segments):
        raise ValueError(f"{prefix}: {len(segments)} segments {segments} but {len(names)} names {list(names)}")
    content = cres_ranges({"all": tuple(tail), **dict(zip(names, segments))})
    output = run_dir / f"{prefix}_cres_ranges.json"
    if output.exists() and json.loads(output.read_text()) != content and not replace:
        raise FileExistsError(f"{output} holds other segments; pass --replace after archiving the RMSD outputs")
    output.write_text(json.dumps(content, indent=2) + "\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--state", choices=sorted(HINGES), required=True, help="selects the hinge")
    parser.add_argument("--names", nargs="+", required=True, help="segment names in sequence order")
    parser.add_argument("--summary", default=MODULE_SUMMARY, help="module summary file name after the prefix")
    parser.add_argument("--members", type=int, default=66, help="expected ensemble size (default: %(default)s)")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    print(f"Wrote {write(args.run_dir, args.names, hinge=HINGES[args.state],
                             dropped=DROPPED_BOUNDARIES[args.state], summary=args.summary, members=args.members,
                             replace=args.replace, tail=tail_residues[STATE_TARGETS[args.state]])}")


if __name__ == "__main__":
    main()
