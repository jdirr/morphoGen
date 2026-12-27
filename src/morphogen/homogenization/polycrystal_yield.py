"""The yield stress of textured polycrystals in any direction, with slip resistances that
depend on the size of the grains along each slip direction.

**The resistance of a slip system.** Dislocations pile up over the distance that they run
in a grain, along the slip direction. In grains longer one way than another, printed columns
for instance, that distance changes from a system to the next, and with it the resistance of
Hall and Petch::

    τ_s = τ_0 + k / √λ_s,

``λ_s`` the mean chord of the grain along the slip direction
(:class:`~morphogen.homogenization.crystal.HallPetch`, :func:`slip_resistances`).

**The polycrystal.** :func:`taylor_yield` gives the upper bound of Taylor (1938) in the form
of Bishop & Hill (1951): every grain takes the strain of the polycrystal, by the slips that
cost least work::

    Σ_g w_g min { Σ_s τ_gs |γ_gs| : Σ_s γ_gs m_gs = D },

``m_gs`` the symmetric Schmid tensors. For a tension along ``n`` the strain rate ``D``, of unit
elongation along ``n``, keeps its lateral components free, those that make the work least:
the stress is then uniaxial on average. The minimum over the slips of every grain and over
``D`` is one linear program. :func:`taylor_factors` gives the factor of each grain in the
tension of an isotropic polycrystal, whose sections shrink alike in all directions: how hard
each grain is to pull along a direction, over the shear resistance. :func:`sachs_yield` gives
the mean of the stresses at which the grains alone would yield under a uniaxial stress, ``Σ_g
w_g min_s τ_gs / |n · m_gs n|`` (Sachs 1929). A polycrystal lies between the two, closer to
Taylor's.

**The solvers of the loading paths** take the same resistances: the ``hall_petch`` of a
:class:`~morphogen.homogenization.CrystalPlasticity`, from the orientation of each grain.
"""

from __future__ import annotations

import math

import numpy as np

from morphogen.homogenization.crystal import HallPetch, slip_systems
from morphogen.orientations import euler_to_matrix


def _rotations(orientations) -> np.ndarray:
    """The matrices ``g`` (crystal = g sample) of Bunge angles (degrees) or of matrices."""
    values = np.asarray(orientations, dtype=float)
    if values.shape[-2:] == (3, 3) and values.ndim == 3:
        return values
    return np.asarray(euler_to_matrix(values.reshape(-1, 3)))


def slip_resistances(
    orientations, tau0: float, hall_petch: HallPetch | None = None, *, family: str = "octahedral"
) -> np.ndarray:
    """The resistances of the slip systems of each grain (grains x systems): ``tau0`` and what
    :class:`~morphogen.homogenization.crystal.HallPetch` adds to it; ``orientations`` the Bunge
    angles (degrees) of the grains or their matrices ``g``."""
    if not tau0 >= 0:
        raise ValueError("slip_resistances: tau0 of zero or more")
    g = _rotations(orientations)
    directions = slip_systems(family)[1]
    out = np.full((len(g), len(directions)), float(tau0))
    return out if hall_petch is None else out + hall_petch.added(g, directions)


def _weights(weights, count: int) -> np.ndarray:
    values = np.ones(count) if weights is None else np.asarray(weights, dtype=float)
    if values.shape != (count,) or np.any(values < 0) or not values.sum() > 0:
        raise ValueError("weights: one of zero or more per grain")
    return values / values.sum()


def _schmid(g: np.ndarray, family: str) -> np.ndarray:
    """The symmetric Schmid tensors of the systems of each grain in the axes of the sample."""
    normals, directions = slip_systems(family)
    n, l = normals @ g, directions @ g
    m = np.einsum("gsi,gsj->gsij", l, n)
    return 0.5 * (m + m.swapaxes(2, 3))


#: An orthonormal basis of the symmetric traceless tensors
_BASIS = np.array([
    np.diag([-1.0, -1.0, 2.0]) / math.sqrt(6.0),
    np.diag([1.0, -1.0, 0.0]) / math.sqrt(2.0),
    [[0, 0, 0], [0, 0, 1], [0, 1, 0]] / np.sqrt(2.0),
    [[0, 0, 1], [0, 0, 0], [1, 0, 0]] / np.sqrt(2.0),
    [[0, 1, 0], [1, 0, 0], [0, 0, 0]] / np.sqrt(2.0),
])  # fmt: skip


def taylor_yield(
    orientations, resistances, direction, *, weights=None, family: str = "octahedral"
) -> float:
    """The yield stress in tension along ``direction`` by Taylor's bound (see the module):
    ``resistances`` those of the systems of each grain (:func:`slip_resistances`; one number,
    or one per system, for all), ``weights`` the volumes of the grains."""
    from scipy import sparse
    from scipy.optimize import linprog

    g = _rotations(orientations)
    share = _weights(weights, len(g))
    systems = np.einsum("gsij,bij->gbs", _schmid(g, family), _BASIS)
    grains, _, count = systems.shape
    tau = np.broadcast_to(np.asarray(resistances, dtype=float), (grains, count))
    if np.any(~(tau > 0)):
        raise ValueError("taylor_yield: positive resistances")
    n = _unit(direction)
    # the unknowns: the slips of each grain, forwards then backwards, and the five
    # components of the strain rate, one row per grain and component
    cost = np.concatenate([(share[:, None] * np.hstack([tau, tau])).ravel(), np.zeros(5)])
    blocks = np.concatenate([systems, -systems], axis=2)
    slips = sparse.bsr_matrix((blocks, np.arange(grains), np.arange(grains + 1)))
    strain = sparse.csr_matrix(np.tile(-np.eye(5), (grains, 1)))
    along = np.einsum("i,bij,j->b", n, _BASIS, n)
    pull = sparse.csr_matrix(np.concatenate([np.zeros(slips.shape[1]), along]))
    rows = sparse.vstack([sparse.hstack([slips, strain]), pull], format="csr")
    right = np.concatenate([np.zeros(5 * grains), [1.0]])
    bounds = [(0.0, None)] * slips.shape[1] + [(None, None)] * 5
    found = linprog(cost, A_eq=rows, b_eq=right, bounds=bounds, method="highs")
    if not found.success:
        raise RuntimeError(f"taylor_yield: {found.message}")
    return float(found.fun)


def taylor_factors(orientations, direction, *, family: str = "octahedral") -> np.ndarray:
    """Taylor's factor of each grain in tension along ``direction``: the sum of the slips
    that cost least over a unit elongation, ``min Σ_s |γ_s|`` with ``Σ_s γ_s m_s = D``, for
    systems of one resistance. ``D`` is the strain rate of an isotropic polycrystal, whose
    sections shrink alike in all directions, ``3/2 n n - 1/2 I``.

    A grain of a factor above the mean of its polycrystal is a hard one: in a specimen of
    few grains the strain gathers where the factors are low."""
    from scipy import sparse
    from scipy.optimize import linprog

    g = _rotations(orientations)
    n = _unit(direction)
    rate = 1.5 * np.outer(n, n) - 0.5 * np.eye(3)
    systems = np.einsum("gsij,bij->gbs", _schmid(g, family), _BASIS)
    grains, _, count = systems.shape
    # one program for all the grains, whose blocks share nothing
    blocks = np.concatenate([systems, -systems], axis=2)
    rows = sparse.bsr_matrix((blocks, np.arange(grains), np.arange(grains + 1))).tocsr()
    right = np.tile(np.einsum("bij,ij->b", _BASIS, rate), grains)
    found = linprog(np.ones(rows.shape[1]), A_eq=rows, b_eq=right, bounds=(0.0, None),
                    method="highs")  # fmt: skip
    if not found.success:
        raise RuntimeError(f"taylor_factors: {found.message}")
    return found.x.reshape(grains, 2 * count).sum(axis=1)


def sachs_yield(
    orientations, resistances, direction, *, weights=None, family: str = "octahedral"
) -> float:
    """The mean over the grains of the uniaxial stress along ``direction`` at which each would
    yield alone (see the module); the arguments of :func:`taylor_yield`."""
    g = _rotations(orientations)
    n = _unit(direction)
    factors = np.abs(np.einsum("i,gsij,j->gs", n, _schmid(g, family), n))
    tau = np.broadcast_to(np.asarray(resistances, dtype=float), factors.shape)
    return float(_weights(weights, len(g)) @ (1.0 / (factors / tau).max(axis=1)))


def _unit(direction) -> np.ndarray:
    n = np.asarray(direction, dtype=float)
    if n.shape != (3,) or not np.linalg.norm(n) > 0:
        raise ValueError("direction: a vector of three components")
    return n / np.linalg.norm(n)
