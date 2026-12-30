"""Tail segments derived from a residue-module partition.

The segments of the figures and of the cluster RMSD analysis follow from the
selected consensus partition:

1. **Hinge.** The hinge is set for each state (``HINGES``); its last residue
   must be a boundary of the partition.
2. **Decided boundaries.** Boundaries listed as dropped for a state
   (``DROPPED_BOUNDARIES``) are removed, joining the modules on either side.
3. **Minimum length.** After the hinge, a module shorter than ``min_length``
   residues is merged into the shorter of its neighbors (never into the
   hinge), starting with the shortest module (ties: the earlier module, and the
   earlier neighbor), until every segment has at least ``min_length`` residues.
"""

from __future__ import annotations

from ai_arr.config import target_basal_arr2_hmr, target_basal_arr3_hmr, target_v2rpp_arr2dp_hmr

MIN_SEGMENT_LENGTH = 9
MODULE_SUMMARY = "ensemble_module_bootstrap_observed_expected.json"
# Hinge ranges are inclusive. Each partition must contain its state's hinge end.
HINGES = {"basal": (357, 359), "active": (357, 362), "basal_arr3": (350, 350)}
# In basal beta-arrestin 1 the two-residue module 380-381 has boundary support
# 0.28 after residue 379 and 0.71 after 381. Retain the latter before merging.
DROPPED_BOUNDARIES = {"basal": (379,), "active": (), "basal_arr3": ()}
SEGMENT_NAMES = {
    "basal": ("proximal", "middle", "distalI", "distalII"),
    "active": ("proximalI", "proximalII", "middle", "distalI", "distalII"),
    "basal_arr3": ("proximal", "middle", "distal"),
}
STATE_TARGETS = {
    "basal": target_basal_arr2_hmr,
    "active": target_v2rpp_arr2dp_hmr,
    "basal_arr3": target_basal_arr3_hmr,
}


def derive_segments(boundaries, first: int, last: int, *, hinge_end: int, dropped=(),
                    min_length: int = MIN_SEGMENT_LENGTH):
    """Return the segments after the hinge ``first``-``hinge_end`` as inclusive residue ranges.

    ``boundaries`` are the residues after which a module ends (as in the
    bootstrap summaries' ``after_residue``).
    """
    edges = sorted(set(int(b) for b in boundaries))
    if any(not first <= b < last for b in edges):
        raise ValueError(f"boundaries must lie in [{first}, {last - 1}]; got {edges}")
    if hinge_end not in edges:
        raise ValueError(f"the hinge end {hinge_end} is not a boundary of the partition {edges}")
    missing = sorted(set(dropped) - set(edges))
    if missing:
        raise ValueError(f"dropped boundaries {missing} are not boundaries of the partition {edges}")
    edges = [b for b in edges if b > hinge_end and b not in set(dropped)]
    modules = [[start + 1, end] for start, end in zip([hinge_end] + edges, edges + [last])]
    while len(modules) > 1:
        lengths = [end - start + 1 for start, end in modules]
        short = [index for index, length in enumerate(lengths) if length < min_length]
        if not short:
            break
        index = min(short, key=lambda i: (lengths[i], i))
        neighbors = [j for j in (index - 1, index + 1) if 0 <= j < len(modules)]
        other = min(neighbors, key=lambda j: (lengths[j], j))
        left, right = sorted((index, other))
        modules[left] = [modules[left][0], modules[right][1]]
        del modules[right]
    return [tuple(module) for module in modules]

TAIL = (357, 418)


def tail_segments(document: dict, *, hinge, dropped=(), min_length: int = MIN_SEGMENT_LENGTH,
                  mode: str = "asymmetric", tail=TAIL):
    """Segments after ``hinge`` of the selected partition of a bootstrap summary document; ``tail``
    is the first and last tail residue (``ai_arr.config.tail_residues``; beta-arrestin 1 by default)."""
    from ai_arr.residue_modules.bootstrap_summary import candidate, consensus_boundaries

    if hinge[0] != tail[0]:
        raise ValueError(f"the hinge must start at residue {tail[0]}; got {hinge}")
    return derive_segments(consensus_boundaries(candidate(document["modes"][mode])), *tail, hinge_end=hinge[1],
                           dropped=dropped, min_length=min_length)


def analyzed_segments(run, names, *, hinge, summary: str, dropped=(), min_length: int = MIN_SEGMENT_LENGTH,
                      expected_members: int = 66, tail=TAIL):
    """Named segments of an analyzed run, from its module summary ``<prefix>_<summary>``.

    Returns ``{"all": TAIL, name: (first, last), ...}``; fails when the number of
    names differs from the number of derived segments.
    """
    from ai_arr.residue_modules.bootstrap_summary import read_bootstrap_summary

    document = read_bootstrap_summary(run.path(summary), expected_members=expected_members)
    segments = tail_segments(document, hinge=hinge, dropped=dropped, min_length=min_length, tail=tail)
    if len(names) != len(segments):
        raise ValueError(f"{run.prefix}: {len(segments)} segments {segments} but {len(names)} names {list(names)}")
    return {"all": tuple(tail), **dict(zip(names, segments))}


# Figure colors by segment name (fill, text color), the same in both states.
HINGE_COLOR = "#d9d9d4"
SEGMENT_COLORS = {"proximal": ("#a8d08d", "#1f1f1e"), "proximalI": ("#a8d08d", "#1f1f1e"),
                  "proximalII": ("#6dbb5a", "#1f1f1e"), "middle": ("#1b9a4b", "white"),
                  "middleI": ("#1b9a4b", "white"), "middleII": ("#13633a", "white"),
                  "distal": ("#13633a", "white"), "distalI": ("#2f8f9d", "white"),
                  "distalII": ("#6ccce0", "#1f1f1e")}


def segment_label(key: str) -> str:
    """Display name of a segment key: ``distalII`` -> ``distal-II``."""
    for suffix in ("II", "I"):
        if key.endswith(suffix) and key[: -len(suffix)].islower():
            return f"{key[: -len(suffix)]}-{suffix}"
    return key


def segment_spans(hinge, segments: dict):
    """``[(label, first, last, fill, text color)]`` for the hinge and the named segments."""
    named = [(name, *span) for name, span in segments.items() if name != "all"]
    unknown = [name for name, *_ in named if name not in SEGMENT_COLORS]
    if unknown:
        raise ValueError(f"no figure color for segments {unknown}")
    spans = [("", *hinge, HINGE_COLOR, "#1f1f1e")] if hinge else []
    return spans + [(segment_label(name), first, last, *SEGMENT_COLORS[name]) for name, first, last in named]


def cres_ranges(segments: dict) -> dict:
    """Format inclusive segment ranges for ``<prefix>_cres_ranges.json``."""
    return {name: f"{first} to {last}" for name, (first, last) in segments.items()}
