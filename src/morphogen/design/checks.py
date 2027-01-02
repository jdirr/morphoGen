"""Checks of a surrogate: what it learned, on designs it was not shown, against what needs no
network.

A small error does not say that a surrogate learned anything. Three readings mislead:

* **The same design on both sides.** When a design is run several times, or stands in the dataset
  with its images by a symmetry or at several densities, a split by rows leaves some of its runs in
  the training: the error of the others measures the memory of the network. The designs are held
  out whole (:func:`~morphogen.design.adjoint.split_designs`).
* **One error for all the descriptors.** Their mean hides the one that is not predicted. Each has
  its own here, in its own unit.
* **No point of comparison.** A descriptor that hardly varies, or varies with the density alone, is
  predicted well by anything. The error is given next to those of the mean of the training, of an
  affine fit of the inputs and of the nearest training design; the ``skill`` is the share of the
  mean square error of the best of the three that the surrogate removes, 0 when it is no better.

Where designs are run several times, the scatter of their runs about their mean is the least error
any function of the design can reach (``scatter``).

:func:`check_surrogate` checks a trained surrogate on designs held out;
:func:`cross_check` trains one for each part of a dataset, without that part, so that every design
is predicted once by a surrogate that did not see it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from morphogen.design.adjoint import (
    DesignSpace,
    Surrogate,
    design_groups,
    train_surrogate,
)

__all__ = ["SurrogateCheck", "check_surrogate", "cross_check"]


@dataclass(frozen=True)
class SurrogateCheck:
    """The errors of a surrogate on designs held out of its training, one value for each descriptor
    in its own unit: the root mean square error ``rmse``, the mean absolute error ``mae``, the
    ``worst``, the share ``r2`` of the variance explained (NaN for a constant), the errors (root
    mean square) of the ``baselines`` ``mean``, ``affine`` and ``nearest``, and the ``scatter`` of
    the runs of one design (NaN without repeated designs). ``designs``: how many groups were held
    out, of ``rows`` runs; ``seen``: how many of these groups the training held too (0: a fair
    check). ``predicted``: the descriptors predicted for them."""

    names: tuple[str, ...]
    rmse: np.ndarray
    mae: np.ndarray
    worst: np.ndarray
    r2: np.ndarray
    baselines: dict[str, np.ndarray]
    scatter: np.ndarray
    designs: int
    rows: int
    seen: int
    predicted: np.ndarray = field(repr=False)

    @property
    def skill(self) -> np.ndarray:
        """The share of the mean square error of the best baseline that the surrogate removes: 1 for
        an exact one, 0 for one no better than that baseline, negative for one that is worse."""
        best = np.min(list(self.baselines.values()), axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(best > 0, 1.0 - (self.rmse / best) ** 2, np.nan)

    def table(self) -> list[dict]:
        """One row for each descriptor: its name, its errors, those of the baselines and its
        skill."""
        skill = self.skill
        return [
            {
                "descriptor": name,
                "rmse": float(self.rmse[k]),
                "mae": float(self.mae[k]),
                "worst": float(self.worst[k]),
                "r2": float(self.r2[k]),
                **{f"rmse_{key}": float(v[k]) for key, v in self.baselines.items()},
                "scatter": float(self.scatter[k]),
                "skill": float(skill[k]),
            }
            for k, name in enumerate(self.names)
        ]


def _rows(space: DesignSpace, pair) -> tuple[np.ndarray, np.ndarray]:
    x, y = space.check(pair[0]), np.asarray(pair[1], dtype=float)
    y = y[:, None] if y.ndim == 1 else y
    if len(x) != len(y) or not len(x) or not np.all(np.isfinite(y)):
        raise ValueError("designs, descriptors: one finite row per design, one design at least")
    return x, y


def _nearest(a: np.ndarray, b: np.ndarray, block: int = 1024) -> np.ndarray:
    """The row of ``a`` nearest to each row of ``b``."""
    size = np.sum(a**2, axis=1)
    return np.concatenate([
        np.argmin(size - 2.0 * (b[i : i + block] @ a.T), axis=1) for i in range(0, len(b), block)
    ])  # fmt: skip


def _baselines(space, x, y, held) -> dict[str, np.ndarray]:
    """What the designs ``x`` of descriptors ``y`` say of those held out, without a network."""
    a, b = space.encode(x).astype(float), space.encode(held).astype(float)
    low, span = a.min(axis=0), np.ptp(a, axis=0)
    a, b = ((u - low) / np.where(span > 0, span, 1.0) for u in (a, b))
    fit = np.linalg.lstsq(np.column_stack([np.ones(len(a)), a]), y, rcond=None)[0]
    return {
        "mean": np.broadcast_to(y.mean(axis=0), (len(b), y.shape[1])),
        "affine": np.column_stack([np.ones(len(b)), b]) @ fit,
        "nearest": y[_nearest(a, b)],
    }


def _scatter(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The standard deviation of the runs of one design about their mean (unbiased, pooled)."""
    design = design_groups(x)
    runs = np.bincount(design)
    free = len(y) - len(runs)
    if free == 0:
        return np.full(y.shape[1], np.nan)
    means = np.stack([np.bincount(design, v) for v in y.T], axis=1) / runs[:, None]
    return np.sqrt(np.sum((y - means[design]) ** 2, axis=0) / free)


def _check(names, x, y, predicted, baselines, groups, seen) -> SurrogateCheck:
    gap, count = np.abs(predicted - y), y.shape[1]
    names = tuple(map(str, range(count) if names is None else names))
    if len(names) != count:
        raise ValueError(f"names: one for each of the {count} descriptors")
    spread = np.var(y, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(spread > 0, 1.0 - np.mean(gap**2, axis=0) / spread, np.nan)
    return SurrogateCheck(
        names, np.sqrt(np.mean(gap**2, axis=0)), gap.mean(axis=0), gap.max(axis=0), r2,
        {k: np.sqrt(np.mean((v - y) ** 2, axis=0)) for k, v in baselines.items()},
        _scatter(y, x), len(np.unique(groups)), len(y), seen, predicted,
    )  # fmt: skip


def check_surrogate(surrogate: Surrogate, training, held, *, groups=None,
                    names=None) -> SurrogateCheck:  # fmt: skip
    """The check of a surrogate trained on the designs and descriptors ``training`` (a pair) on
    those ``held`` out. ``groups``: a function that gives the same label to the designs that must
    not stand on both sides (:func:`~morphogen.design.adjoint.design_groups`; by default, the
    equal designs); those that do are counted (``seen``). ``names``: of the descriptors."""
    x, y = _rows(surrogate.space, training)
    xh, yh = _rows(surrogate.space, held)
    if groups is not None and not callable(groups):
        raise ValueError("groups: a function of the designs, here")
    group = design_groups(np.vstack([x, xh]), groups)
    seen = np.intersect1d(group[: len(x)], group[len(x) :])
    return _check(names, xh, yh, surrogate.predict(xh), _baselines(surrogate.space, x, y, xh),
                  group[len(x) :], len(seen))  # fmt: skip


def cross_check(space: DesignSpace, designs, descriptors, *, groups=None, folds: int = 5,
                names=None, seed: int = 0, **options) -> SurrogateCheck:  # fmt: skip
    """The check of the surrogates of a dataset by parts: its designs, whole ``groups`` together
    (:func:`~morphogen.design.adjoint.design_groups`), are dealt into ``folds`` parts of about the
    same number of groups, and each part is predicted by a surrogate trained on the others
    (:func:`~morphogen.design.adjoint.train_surrogate` with ``options``, its early stopping on whole
    groups too). The errors are those of all the designs."""
    x, y = _rows(space, (designs, descriptors))
    group = design_groups(x, groups)
    count = int(group.max()) + 1
    if not 2 <= int(folds) <= count:
        raise ValueError(f"folds: between 2 and the {count} groups of designs")
    part = (np.random.default_rng(seed).permutation(count) % int(folds))[group]
    predicted, baselines = np.empty_like(y), {}
    for k in range(int(folds)):
        held = part == k
        sur = train_surrogate(space, x[~held], y[~held], groups=group[~held], seed=seed, **options)
        predicted[held] = sur.predict(x[held])
        for key, v in _baselines(space, x[~held], y[~held], x[held]).items():
            baselines.setdefault(key, np.empty_like(y))[held] = v
    return _check(names, x, y, predicted, baselines, group, 0)
