"""The phases of a structure to mesh when some of them are voids: the one rule of the runs,
of the commands and of the interface; and what a mesh keeps of the phases that it lacks."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def phases_to_mesh(present: Iterable[int], voids: Iterable[int]) -> str | list[int]:
    """What to ask the meshers for (their argument ``phases``) so that a structure of the
    phases ``present`` is meshed without its ``voids``: ``"all"`` when none of its phases is
    a void; of the phases 0 and 1, ``"solid"`` (phase 1: the void is phase 0) or
    ``"matrix"`` (phase 0: the pores are phase 1); of any others, the list of those that are
    not voids. A ValueError when all are."""
    present = sorted({int(k) for k in present})
    voids = {int(k) for k in voids}
    solid = [k for k in present if k not in voids]
    if not solid:
        raise ValueError(f"every phase is a void (phases {present}): nothing to mesh")
    if solid == present:
        return "all"
    if present == [0, 1]:
        return "solid" if solid == [1] else "matrix"
    return solid


def with_left_out(part, whole):
    """The mesh ``part`` of some of the phases of the mesh ``whole``, the fractions of the
    others in its metadata (``left_out``): it could not tell two of them apart."""
    others = {*np.unique(whole.phase).tolist()}.difference(np.unique(part.phase).tolist())
    if others:
        fractions = whole.phase_fractions()
        part.metadata["left_out"] = {
            **whole.metadata.get("left_out", {}),
            **{k: fractions[k] for k in sorted(others)},
        }
    return part
