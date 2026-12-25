"""The fracture of a periodic cell of the plane in every direction: its rose, and how much its
strength and its work depend on the direction (Berkovich & Buehler 2026).

:func:`fracture_rose` runs the cell of :mod:`morphogen.fracture.pfczm` under the uniaxial
strain along each of ``directions`` (twelve, every 15 degrees from 0 to 165 by default), on
the same realizations of the disorder of its solid in every direction (paired: a direction
differs from another by the loading alone): the modulus of the sound cell (one value per
direction), the work and the peak stress of each realization. The work and the peak stress
per unit area of solid (specific) are those of the cell divided by its solid fraction.

**Direction dependence** (:func:`direction_dependence`). For the positive values ``Y[k, i]``
of the directions ``k`` and the realizations ``i``, ``X = ln Y``: the variance of the means of
the directions ``m_k`` about their mean, ``V = mean_k (m_k - mean m)^2``, holds the noise of
the realizations, ``N = mean_{k, i} R_{ki}^2 / (n (n - 1))`` with ``R`` the residuals ``X - m``
centred over the directions (realization by realization: what the pairing removes); ``D^2 =
V - N`` and ``D = sqrt(max(D^2, 0))``: the standard deviation of the log means over the
directions, corrected for the noise of a finite number of realizations — 0.1 is a spread of
about 10 % about the mean. Its 95 % interval comes from a bootstrap of the realizations,
centred on the estimate and widened by ``t_{0.975, n - 1} / z_{0.975}``. A deterministic
quantity (the modulus) has ``D`` the plain standard deviation of its logs. The ``swing`` is the
largest mean over the smallest, the ``worst`` direction that of the smallest mean.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from morphogen._utils import as_integer, check_positive
from morphogen.fracture.disorder import Disorder
from morphogen.fracture.pfczm import CohesiveSolid, FractureCell
from morphogen.seeding import SeedLike, make_rng

#: The directions of a rose (degrees): every 15 degrees from 0 to 165.
ROSE = tuple(float(a) for a in range(0, 180, 15))
QUANTITIES = ("modulus", "peak", "work")


def _d2(x: np.ndarray):
    """``(D^2, V, N)`` of the logs ``x`` ``(..., k, n)`` (equal weights of the directions)."""
    n = x.shape[-1]
    m = x.mean(-1)
    mc = m - m.mean(-1, keepdims=True)
    v = (mc**2).mean(-1)
    if n < 2:
        return v, v, np.zeros_like(v)
    r = x - m[..., None]
    rc = r - r.mean(-2, keepdims=True)
    noise = (rc**2).mean((-2, -1)) / (n - 1)
    return v - noise, v, noise


def direction_dependence(values, *, resamples: int = 2000, seed: SeedLike = 20261012) -> dict:
    """The dependence on the direction of the positive ``values`` ``(directions,
    realizations)`` (see the module): ``D``, ``D2``, its 95 % interval ``D_ci95`` (with two
    realizations or more), the ``noise_floor`` ``sqrt(N)``, the ``swing``, the ``worst``
    direction (an index) and the ``means`` of the directions."""
    y = np.asarray(values, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or y.shape[0] < 2:
        raise ValueError(
            "direction_dependence: values (directions, realizations), 2 directions at least"
        )
    if np.any(~(y > 0)):
        raise ValueError("direction_dependence: positive values")
    x = np.log(y)
    n = y.shape[1]
    d2, v, noise = (float(a) for a in _d2(x))
    means = y.mean(axis=1)
    out = {
        "D": math.sqrt(max(d2, 0.0)),
        "D2": d2,
        "noise_floor": math.sqrt(max(noise, 0.0)),
        "swing": float(means.max() / means.min()),
        "worst": int(np.argmin(means)),
        "means": means.tolist(),
    }
    if n >= 2 and resamples > 0:
        from scipy import stats

        rng, _ = make_rng(seed)
        idx = rng.integers(0, n, size=(int(resamples), n))
        boot = _d2(np.moveaxis(x[:, idx], 0, 1))[0] - v
        fac = float(stats.t.ppf(0.975, n - 1) / stats.norm.ppf(0.975))
        lo, hi = np.percentile(fac * boot, [2.5, 97.5])
        out["D2_ci95"] = [d2 + lo, d2 + hi]
        out["D_ci95"] = [math.sqrt(max(d2 + lo, 0.0)), math.sqrt(max(d2 + hi, 0.0))]
    return out


@dataclass
class FractureRose:
    """The fracture of a cell in several directions (:func:`fracture_rose`): the
    ``directions`` (degrees), the ``modulus`` of each, the ``peak`` stress and the ``work`` of
    each direction and realization ``(directions, realizations)``, per unit area of the cell,
    the ``solid_fraction``, the mean ``curves`` of the stress along the loading of each
    direction over the ``strain``, and the ``damage`` fields at the end of the first
    realization of each direction."""

    directions: np.ndarray
    modulus: np.ndarray
    peak: np.ndarray
    work: np.ndarray
    solid_fraction: float
    strain: np.ndarray
    curves: np.ndarray
    damage: list = field(default_factory=list)

    def values(self, quantity: str, specific: bool = True) -> np.ndarray:
        """The values of ``quantity`` (``modulus``, ``peak``, ``work``), per unit area of solid
        with ``specific`` (``(directions, realizations)``; the modulus ``(directions, 1)``)."""
        if quantity not in QUANTITIES:
            raise ValueError(f"quantity: one of {QUANTITIES}")
        y = getattr(self, quantity)
        y = y[:, None] if y.ndim == 1 else y
        return y / self.solid_fraction if specific else y

    def dependence(self, quantity: str, **kwargs) -> dict:
        """:func:`direction_dependence` of a quantity."""
        return direction_dependence(self.values(quantity), **kwargs)

    def summary(self) -> dict:
        """For each quantity (specific): the mean over all, the mean of the worst direction,
        the CVaR 0.5 over all the runs, ``D`` (with its interval) and the swing."""
        from morphogen.optimization.fracture import cvar

        out = {"solid_fraction": self.solid_fraction, "directions": self.directions.tolist()}
        for q in QUANTITIES:
            y = self.values(q)
            dep = direction_dependence(y)
            out[q] = {
                "mean": float(y.mean()),
                "worst_direction": float(self.directions[dep["worst"]]),
                "worst_mean": float(min(dep["means"])),
                "cvar50": cvar(y, 0.5),
                "D": dep["D"],
                "D_ci95": dep.get("D_ci95"),
                "swing": dep["swing"],
                "means": dep["means"],
            }
        return out


def _run_direction(cell, density, angle, strength, toughness, path):
    res = cell.run(density, angle, strength=strength, toughness=toughness, **path)
    return res.peak, res.work, res.modulus, res.stress, res.damage_field


def check_rose(
    directions=ROSE, realizations: int = 8, strain: float = 0.02, steps: int = 40, sweeps: int = 3,
    seed: SeedLike = None,
) -> np.ndarray:  # fmt: skip
    """The angles of a rose, its numbers looked at (ValueError): those of :func:`fracture_rose`,
    before anything is computed."""
    angles = np.array([float(a) for a in directions])
    if angles.size < 2 or not np.all(np.isfinite(angles)):
        raise ValueError("directions: two angles at least, in degrees")
    for name, count in (("realizations", realizations), ("steps", steps), ("sweeps", sweeps)):
        if as_integer(count, name) < 1:
            raise ValueError(f"{name}: at least 1")
    check_positive(strain, "strain")
    make_rng(seed)
    return angles


def fracture_rose(
    density,
    *,
    width: float = 1.0,
    solid=None,
    disorder=None,
    directions=ROSE,
    realizations: int = 8,
    strain: float = 0.02,
    steps: int = 40,
    sweeps: int = 3,
    seed: SeedLike = None,
    jobs: int = 1,
    progress=None,
) -> FractureRose:
    """The fracture of the cell of densities ``density`` (``(nx, ny)``; a binary design or
    the densities of an optimization) along ``directions`` (degrees), on ``realizations`` of
    the ``disorder`` (a :class:`~morphogen.fracture.disorder.Disorder` or a mapping; the
    default one when None, ``False`` for none: a single realization) shared by the directions;
    each path ramps the uniaxial strain to ``strain`` in ``steps`` steps of ``sweeps`` sweeps.
    ``jobs`` processes run the paths; ``progress(fraction, text)`` follows them."""
    rho = np.asarray(density, dtype=float)
    if rho.ndim != 2:
        raise ValueError("density: an array (nx, ny) of the pixels")
    if not rho.max() > 0.0:
        raise ValueError("density: the cell has no solid")
    cell = FractureCell(rho.shape, width, CohesiveSolid.from_config(solid))
    dis = Disorder() if disorder is None else Disorder.from_config(disorder)
    angles = check_rose(directions, 1 if dis is None else realizations, strain, steps, sweeps, seed)
    count = 1 if dis is None else int(realizations)
    if dis is None:
        strengths = toughnesses = np.ones((1, *rho.shape))
    else:
        strengths, toughnesses = dis.sample(rho.shape, cell.h, count, seed)
    path = dict(strain=strain, steps=steps, sweeps=sweeps)
    tasks = [(k, i) for k in range(angles.size) for i in range(count)]
    results = {}
    if jobs > 1:
        from morphogen.parallel import process_pool, threads_per_job

        with process_pool(int(jobs), threads_per_job(int(jobs))) as pool:
            futures = {
                pool.submit(
                    _run_direction, cell, rho, angles[k], strengths[i], toughnesses[i], path
                ): (k, i)
                for k, i in tasks
            }
            from concurrent.futures import as_completed

            for done, fut in enumerate(as_completed(futures)):
                results[futures[fut]] = fut.result()
                if progress is not None:
                    progress((done + 1) / len(tasks), f"{done + 1} / {len(tasks)} paths")
    else:
        for done, (k, i) in enumerate(tasks):
            results[k, i] = _run_direction(cell, rho, angles[k], strengths[i], toughnesses[i], path)
            if progress is not None:
                progress((done + 1) / len(tasks), f"{done + 1} / {len(tasks)} paths")
    peak = np.array([[results[k, i][0] for i in range(count)] for k in range(angles.size)])
    work = np.array([[results[k, i][1] for i in range(count)] for k in range(angles.size)])
    modulus = np.array([results[k, 0][2] for k in range(angles.size)])
    curves = np.array(
        [np.mean([results[k, i][3] for i in range(count)], axis=0) for k in range(angles.size)]
    )
    damage = [results[k, 0][4] for k in range(angles.size)]
    strain_axis = np.linspace(0.0, strain, steps + 1)
    return FractureRose(angles, modulus, peak, work, float(rho.mean()), strain_axis, curves, damage)
