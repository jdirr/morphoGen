"""Models judged on data that they were not fitted to: held-out groups.

A model fitted to tests and scored on the same tests measures how well it can be made to
fit, not how well it predicts. :func:`cross_validate` fits a model on all the groups of a
set of tests but one and scores it on the group left out, in turn for each group. The
groups say what the score is about: each test its own group (leave one out) measures the
scatter between specimens of the conditions that were fitted; a group per batch, per rate
or per range of loading measures a shift of the conditions, which the scatter of the
specimens does not show. :func:`stable_range` reads how far a fitted uniaxial response
keeps rising, beyond which the law is no longer a material: a fit is used only within
the range of its tests and of its stability.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence

import numpy as np


def cross_validate(
    items: Sequence,
    fit: Callable[[list], object],
    score: Callable[[object, list], float],
    *,
    groups: Sequence[Hashable] | Callable[[object], Hashable] | None = None,
) -> dict:
    """The score of each group of ``items`` predicted by the model fitted on the others:
    ``{group: score(fit(others), group's items)}``, the groups in the order of their
    first item. ``groups``: a key per item, or a function of an item (by default each item
    is its own group, by its index: leave one out). ``fit`` takes a list of items and
    returns a model; ``score`` takes the model and a list of items."""
    items = list(items)
    if groups is None:
        keys = list(range(len(items)))
    elif callable(groups):
        keys = [groups(item) for item in items]
    else:
        keys = list(groups)
    if len(keys) != len(items):
        raise ValueError("cross_validate: one group per item")
    order = list(dict.fromkeys(keys))
    if len(order) < 2:
        raise ValueError("cross_validate: at least two groups")
    scores = {}
    for group in order:
        kept = [item for item, key in zip(items, keys, strict=True) if key != group]
        left = [item for item, key in zip(items, keys, strict=True) if key == group]
        scores[group] = float(score(fit(kept), left))
    return scores


def stable_range(stretch, stress) -> float:
    """The largest stretch up to which a uniaxial response keeps rising: the end of
    ``stretch`` if ``stress`` rises all along it, else the stretch of its first maximum.
    Beyond it the force on a homogeneous bar falls as the bar is stretched (Considère's
    condition of necking): a law fitted to tests has lost there the stability of a
    material in tension (Drucker's postulate in nominal measures), whatever its error on
    the tests."""
    lam = np.asarray(stretch, dtype=float)
    s = np.asarray(stress, dtype=float)
    if lam.shape != s.shape or lam.ndim != 1 or len(lam) < 2:
        raise ValueError("stable_range: two curves of the same length, two points at least")
    if np.any(np.diff(lam) <= 0):
        raise ValueError("stable_range: increasing stretches")
    falling = np.flatnonzero(np.diff(s) <= 0.0)
    return float(lam[falling[0]]) if falling.size else float(lam[-1])


__all__ = ["cross_validate", "stable_range"]
