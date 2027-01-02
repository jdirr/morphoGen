"""Random networks tuned by the beams taken out of them: their Poisson's ratio, or another
property, brought to a value by a few cuts.

The beams of a random network do not share the loads alike: those that carry the most of a
uniform compression are not those that carry the most of a shear (Goodrich, Liu & Nagel 2015;
Hexner, Liu & Nagel 2018). Taking out a few of the former lowers the bulk modulus and leaves
the shear modulus: the network becomes auxetic, with no designed cell (Reid et al. 2018, in
networks of laser-cut sheets, whose joints resist bending).

**The exact effect of a cut.** The periodic frame of
:mod:`morphogen.homogenization.networks`, welded or pinned, has the stiffness ``K`` of its
fluctuations and the effective stiffness ``C``. The element stiffness of a beam is ``k_b = S
S^T`` (``S`` of rank 3 for a beam of the plane that bends, 6 in space, 1 for a pinned bar).
Without it (Woodbury's identity),

    C' = C - (1 / V) t^T (1 - A)^-1 t,    t = S^T u_b,    A = S^T K_b^-1 S,

``u_b`` the displacements of its ends under the unit macroscopic strains and ``K_b^-1`` the
terms of ``K^-1`` at its ends. At each step :func:`tune_network` has so the whole stiffness
of the network without each of its beams, exactly, from one dense inverse updated cut after
cut; it takes out the beam that leaves the best property, among those that keep the
network's Young's modulus above a floor. An eigenvalue of ``A`` equal to 1 marks a beam whose cut
frees a part of the network, or a mechanism of a truss: these are kept.

Beams left with a free end carry nothing; they are trimmed from the network returned.

Limits: linear elasticity at small strains; the cuts are chosen one at a time, so that a pair
that would do better together is not seen; the inverse is dense (some thousands of nodes in
the plane).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla

from morphogen.homogenization.networks import _Periodic

#: The smallest eigenvalue of ``1 - A`` of a beam that may be taken out
LOOSE = 1e-7
#: The difference between the stiffness after a cut and the one foreseen, relative, above
#: which the stiffness of the fluctuations is inverted again
DRIFT = 1e-9
#: The cuts between two inversions of the stiffness
REFRESH = 20


def isotropic_moduli(stiffness) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The bulk and shear moduli, Young's modulus and Poisson's ratio of the isotropic
    stiffness nearest to each of ``stiffness`` (``(..., 3, 3)`` in the plane, the moduli of
    the plane, or ``(..., 6, 6)``; engineering shears): the means over the directions."""
    c = np.asarray(stiffness, dtype=float)
    if c.shape[-1] == 3:
        k = (c[..., 0, 0] + c[..., 1, 1] + 2.0 * c[..., 0, 1]) / 4.0
        g = (c[..., 0, 0] + c[..., 1, 1] - 2.0 * c[..., 0, 1]) / 8.0 + c[..., 2, 2] / 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            return k, g, 4.0 * k * g / (k + g), (k - g) / (k + g)
    trace = np.einsum("...ii->...", c[..., :3, :3])
    total = c[..., :3, :3].sum(axis=(-1, -2))
    k = total / 9.0
    g = (3.0 * trace - total) / 30.0 + np.einsum("...ii->...", c[..., 3:, 3:]) / 5.0
    with np.errstate(divide="ignore", invalid="ignore"):
        young = 9.0 * k * g / (3.0 * k + g)
        return k, g, young, (3.0 * k - 2.0 * g) / (6.0 * k + 2.0 * g)


def _poisson(c):
    return isotropic_moduli(c)[3]


@dataclass(frozen=True)
class TunedNetwork:
    """The network found (``frame``, trimmed), the beams taken out in their order (``cuts``,
    indices of the beams of the network given) and the stiffness after each (``stiffness``,
    the first that of the network given), the values of the property (``values``), and
    whether the aim was ``reached``."""

    frame: object = field(repr=False)
    cuts: np.ndarray
    stiffness: np.ndarray = field(repr=False)
    values: np.ndarray
    reached: bool
    kept: np.ndarray = field(repr=False)

    @property
    def share(self) -> float:
        """The share of the beams taken out (the trimmed ones not counted)."""
        return len(self.cuts) / len(self.kept)

    def moduli(self) -> dict[str, np.ndarray]:
        """The isotropic moduli after each cut (:func:`isotropic_moduli`)."""
        return dict(
            zip(("bulk", "shear", "young", "poisson"), isotropic_moduli(self.stiffness),
                strict=True)
        )  # fmt: skip


class _Network:
    """The dense inverse of the stiffness of the fluctuations, and what each beam brings."""

    def __init__(self, frame) -> None:
        self.problem = p = _Periodic(frame)
        ke = sum(p.of_frame().values())
        # the rotations counted in lengths of the beam, or its modes would depend on the unit
        end = ke.shape[1] // 2
        moves = 2 if end == 3 else 3  # (x, y, angle) in the plane, three and three in space
        unit = np.ones((len(ke), 2, end))
        unit[:, :, moves:] = 1.0 / p.lengths[:, None, None]
        unit = unit.reshape(len(ke), -1)
        values, vectors = np.linalg.eigh(ke * unit[:, :, None] * unit[:, None, :])
        rank = int((values > 1e-11 * values[:, -1:]).sum(axis=1).max())
        self.roots = (vectors[:, :, -rank:] * np.sqrt(np.maximum(values[:, None, -rank:], 0.0))
                      / unit[:, :, None])  # fmt: skip
        self.ke = ke
        self.alive = np.ones(len(ke), dtype=bool)
        p.factor(ke)  # refuses the mechanisms
        self.invert()

    def invert(self) -> None:
        p = self.problem
        k = np.zeros((p.n_dofs, p.n_dofs))
        d = p.dofs[self.alive]
        np.add.at(k, (d[:, :, None], d[:, None, :]), self.ke[self.alive])
        free = np.flatnonzero(p.free)
        inverse = np.zeros_like(k)
        factor = sla.cho_factor(k[np.ix_(free, free)], lower=True)
        inverse[np.ix_(free, free)] = sla.cho_solve(factor, np.eye(len(free)))
        self.inverse = 0.5 * (inverse + inverse.T)
        self.since = 0

    def state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The effective stiffness; that without each beam; the least eigenvalue of ``1 -
        A`` of each (0 for those already out)."""
        p, on = self.problem, self.alive
        forces = np.einsum("mab,mbj->maj", self.ke[on], p.affine[on])
        rhs = np.zeros((p.n_dofs, forces.shape[2]))
        np.add.at(rhs, p.dofs[on], forces)
        u = -(self.inverse @ rhs)[p.dofs] + p.affine
        c = p.energy(u[on], self.ke[on])
        t = np.einsum("mar,maj->mrj", self.roots, u)
        local = self.inverse[p.dofs[:, :, None], p.dofs[:, None, :]]
        a = np.einsum("mar,mab,mbs->mrs", self.roots, local, self.roots, optimize=True)
        gap = np.eye(a.shape[1]) - a
        w, v = np.linalg.eigh(0.5 * (gap + np.swapaxes(gap, 1, 2)))
        least = np.where(on, w[:, 0], 0.0)
        q = np.einsum("mrs,mrj->msj", v, t)
        safe = np.where(least[:, None] > LOOSE, w, 1.0)
        without = c - np.einsum("msi,ms,msj->mij", q, 1.0 / safe, q) / p.volume
        return c, without, least

    def cut(self, b: int) -> None:
        d, s = self.problem.dofs[b], self.roots[b]
        x = self.inverse[:, d] @ s
        gap = np.eye(s.shape[1]) - s.T @ x[d]
        self.alive[b] = False
        self.since += 1
        if self.since >= REFRESH:
            self.invert()
        else:
            self.inverse += x @ np.linalg.solve(gap, x.T)


def _trimmed(frame, alive: np.ndarray) -> tuple[object, np.ndarray]:
    """The frame of the beams ``alive`` without those of free ends, its nodes renumbered."""
    alive, beams, n = alive.copy(), np.asarray(frame.beams), len(frame.nodes)
    while True:
        degree = np.bincount(beams[alive].ravel(), minlength=n)
        loose = alive & np.any(degree[beams] < 2, axis=1)
        if not loose.any():
            break
        alive &= ~loose
    used = np.unique(beams[alive])
    number = np.full(n, -1)
    number[used] = np.arange(len(used))
    change = {"nodes": np.asarray(frame.nodes)[used], "beams": number[beams[alive]],
              "generators": []}  # fmt: skip
    for f in dataclasses.fields(frame):
        value = getattr(frame, f.name)
        if f.name in ("nodes", "beams", "generators", "lattice", "centre") or value is None:
            continue
        if np.ndim(value) and len(value) == len(beams):
            change[f.name] = np.asarray(value)[alive]
    return dataclasses.replace(frame, **change), alive


def tune_network(frame, objective: str | Callable = "poisson", *, until: float | None = None,
                 max_share: float = 0.2, floor: float = 0.05,
                 keep=None) -> TunedNetwork:  # fmt: skip
    """Take beams out of a periodic frame, each time the one without which ``objective`` is
    the lowest, down to ``until``, or while it falls.

    ``frame``: a :class:`~morphogen.homogenization.frames.Frame` or ``SpaceFrame``
    (:func:`~morphogen.homogenization.networks.network_frame` of a random network).
    ``objective``: ``"poisson"``, the Poisson's ratio of the nearest isotropic stiffness, or a
    function of an array of stiffnesses (k x s x s, Voigt's order of the frame) that returns
    k values to lower. ``max_share``: the largest share of the beams taken out; ``floor``:
    the Young's modulus (that of the nearest isotropic stiffness) kept, as a share of the
    first one (a pinned network near a mechanism has neither stiffness nor a ratio that can
    be computed); ``keep``: the beams that may not be taken out (indices or a mask)."""
    if isinstance(objective, str):
        if objective != "poisson":
            raise ValueError("objective: 'poisson' or a function of stiffnesses")
        value_of = _poisson
    else:
        value_of = objective
    if not 0.0 < max_share < 1.0 or not 0.0 <= floor < 1.0:
        raise ValueError("max_share between 0 and 1, floor from 0 to 1")
    net = _Network(frame)
    count = len(net.alive)
    allowed = np.ones(count, dtype=bool)
    if keep is not None and np.size(keep):
        allowed[np.asarray(keep)] = False
    c, without, least = net.state()
    young = float(isotropic_moduli(c)[2])
    history, values, cuts = [c], [float(np.asarray(value_of(c[None]))[0])], []
    while len(cuts) < int(max_share * count):
        if until is not None and values[-1] <= until:
            break
        ok = allowed & net.alive & (least > LOOSE)
        ok[ok] &= isotropic_moduli(without[ok])[2] >= floor * young
        if not ok.any():
            break
        candidates = np.flatnonzero(ok)
        found = np.asarray(value_of(without[candidates]), dtype=float)
        best = int(np.nanargmin(found))
        if not found[best] < values[-1]:
            break
        foreseen = without[candidates[best]]
        net.cut(int(candidates[best]))
        cuts.append(int(candidates[best]))
        c, without, least = net.state()
        if np.abs(c - foreseen).max() > DRIFT * np.abs(c).max():  # the errors of the updates
            net.invert()
            c, without, least = net.state()
        history.append(c)
        values.append(float(np.asarray(value_of(c[None]))[0]))
    reached = until is None or values[-1] <= until
    final, kept = _trimmed(frame, net.alive)
    return TunedNetwork(final, np.array(cuts, dtype=int), np.array(history), np.array(values),
                        bool(reached), kept)  # fmt: skip


__all__ = ["TunedNetwork", "isotropic_moduli", "tune_network"]
