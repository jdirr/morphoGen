"""Form-finding: the shapes at which a tensegrity holds itself (theory.md §504).

The members of a tensegrity alone do not say its shape: at most positions of its nodes no
self-stress exists, and the members go slack or the module folds. From the connectivity (a
:class:`~morphogen.lattices.tensegrity.Tensegrity` at any rough shape) three ways lead to one:

:func:`force_density_form`
    from **force densities** ``q = t / L`` of its members, or of groups of them: the nodes are
    in equilibrium, ``Ω x = 0``, when the stress matrix ``Ω = Σ q b bᵀ`` has four null vectors
    (the ones, and the three coordinates). The densities are moved to the nearest ones of which
    it is so, by turns: the four least eigenvalues of ``Ω`` set to zero, then the densities
    whose stress matrix is nearest (Zhang and Ohsaki 2006). Any affine image of a shape in
    equilibrium is another one: the nearest to the nodes given is taken. ``Ω`` has no negative
    eigenvalue, so that the module is super-stable when its members point in enough directions.
:func:`longest_struts`
    from the **lengths** of its cables: the struts, in given proportions, as long as the cables
    allow (Pellegrino 1986). At the optimum the taut cables pull against the struts: the
    multipliers of the lengths are the force densities of a self-stress.
:meth:`~morphogen.lattices.tensegrity.Tensegrity.equilibrium`
    from the **lengths at rest and the stiffness** of its members: the shape that its shortened
    cables pull it into, with its forces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize

from morphogen.lattices.tensegrity import Tensegrity

#: The eigenvalue of the stress matrix taken as zero, relative to the largest
NULL_TOLERANCE = 1e-10


@dataclass(frozen=True)
class Form:
    """A shape found: the ``tensegrity`` at it, the ``densities`` of force of its members (``t /
    L``, the largest of a strut -1), the ``unbalance`` of its nodes (their largest resultant
    over the largest force of a member) and the ``iterations``."""

    tensegrity: Tensegrity
    densities: np.ndarray
    unbalance: float
    iterations: int

    @property
    def forces(self) -> np.ndarray:
        """The forces of the members (tension positive)."""
        return self.densities * self.tensegrity.lengths

    def summary(self) -> dict:
        t = self.tensegrity
        length = t.lengths
        return {
            **t.rigidity(self.forces),
            "unbalance": float(self.unbalance),
            "iterations": int(self.iterations),
            "strut_lengths": [float(length[~t.cables].min()), float(length[~t.cables].max())],
            "cable_lengths": [float(length[t.cables].min()), float(length[t.cables].max())],
        }


def _form(tensegrity: Tensegrity, densities, iterations: int) -> Form:
    forces = densities * tensegrity.lengths
    r = tensegrity.equilibrium_matrix() @ forces
    top = float(np.abs(forces).max())
    return Form(tensegrity, densities, float(np.abs(r).max()) / top, int(iterations))


def _groups(tensegrity: Tensegrity, groups) -> np.ndarray:
    """The rank of the group of each member."""
    if groups is None:
        return np.arange(tensegrity.n_members)
    if isinstance(groups, str):
        if groups != "kind":
            raise ValueError("groups: kind, or the rank of the group of each member")
        return tensegrity.cables.astype(np.int64)
    rank = np.unique(np.asarray(groups).reshape(-1), return_inverse=True)[1].reshape(-1)
    if len(rank) != tensegrity.n_members:
        raise ValueError("groups: the rank of the group of each member")
    return rank


def force_density_form(
    tensegrity: Tensegrity,
    densities=None,
    *,
    groups="kind",
    tol: float = NULL_TOLERANCE,
    max_iterations: int = 20000,
) -> Form:
    """The shape of a tensegrity free in space at force densities near the ones given (see the
    module): ``densities`` a value per member or per group (1 for the cables and -1 for the
    struts by default), equal within each of the ``groups`` (``kind``: the struts together, the
    cables together; the rank of the group of each member; None: each member alone). Raises
    when the densities lead to none, or to a flat shape."""
    t = tensegrity
    if t.periodic:
        raise ValueError("force_density_form: a tensegrity free in space")
    rank = _groups(t, groups)
    count = int(rank.max()) + 1
    size = np.bincount(rank, minlength=count)
    if densities is None:
        q = np.bincount(rank, np.where(t.cables, 1.0, -1.0), count) / size
    else:
        q = np.asarray(densities, dtype=float).reshape(-1)
        if len(q) == t.n_members:
            q = np.bincount(rank, q, count) / size
        elif len(q) != count:
            raise ValueError("densities: a value per member or per group")
    n, m = t.n_nodes, t.n_members
    b = np.zeros((m, n))
    b[np.arange(m), t.members[:, 0]] = -1.0
    b[np.arange(m), t.members[:, 1]] = 1.0
    # the stress matrices of unit densities of the groups, and the nearest densities
    parts = np.stack([b[rank == g].T @ b[rank == g] for g in range(count)])
    inverse = np.linalg.pinv(parts.reshape(count, -1).T)
    it, values = 0, None
    for _ in range(int(max_iterations)):
        it += 1
        omega = np.einsum("g,gij->ij", q, parts)
        values, vectors = np.linalg.eigh(omega)
        top = float(np.abs(values).max())
        if not top > 0:
            raise ValueError("force_density_form: the densities vanish")
        if np.abs(values[:4]).max() <= tol * top:
            break
        kept = np.maximum(values, 0.0)
        kept[:4] = 0.0
        q = inverse @ ((vectors * kept) @ vectors.T).ravel()
        q /= np.abs(q).max()
    else:
        raise ValueError(
            "force_density_form: no densities of equilibrium found near the ones given "
            "(more groups, or other densities)"
        )
    per_member = q[rank]
    if np.any(per_member[t.cables] <= 0) or np.any(per_member[~t.cables] > 0):
        raise ValueError("force_density_form: densities that slacken a cable or pull a strut")
    null = vectors[:, np.abs(values) <= 1e3 * tol * top]
    nodes = null @ (null.T @ t.nodes)  # the nearest shape in equilibrium
    spread = np.linalg.svd(nodes - nodes.mean(axis=0), compute_uv=False)
    if spread[2] <= 1e-3 * spread[0]:
        raise ValueError("force_density_form: a flat shape (start from nodes in space)")
    length = float(t.lengths[~t.cables].mean())
    found = t.with_nodes(nodes)
    found = found.with_nodes(nodes * length / float(found.lengths[~t.cables].mean()))
    return _form(found, per_member / -per_member.min(), it)


def longest_struts(
    tensegrity: Tensegrity,
    cables=1.0,
    struts=1.0,
    *,
    start=None,
    tol: float = 1e-12,
    max_iterations: int = 1000,
) -> Form:
    """The shape of a tensegrity free in space whose struts are the longest that its cables
    allow (see the module): ``cables`` their lengths (one, or one per cable), ``struts`` the
    proportions of the lengths of the struts (one, or one per strut), from the nodes given or
    those of ``start``. A local optimum: another start may lead to another shape."""
    t = tensegrity
    if t.periodic:
        raise ValueError("longest_struts: a tensegrity free in space")
    a, b = t.members.T
    c, s = np.flatnonzero(t.cables), np.flatnonzero(~t.cables)
    if not len(c) or not len(s):
        raise ValueError("longest_struts: struts and cables")
    most = np.broadcast_to(np.asarray(cables, dtype=float), c.shape)
    share = np.broadcast_to(np.asarray(struts, dtype=float), s.shape)
    if np.any(most <= 0) or np.any(share <= 0):
        raise ValueError("longest_struts: positive lengths")
    x0 = t.nodes if start is None else np.asarray(start, dtype=float).reshape(-1, 3)
    d = x0[b] - x0[a]
    length = np.linalg.norm(d, axis=1)
    x0 = (x0 - x0.mean(axis=0)) * float((most / length[c]).min())
    n = t.n_nodes
    d = x0[b] - x0[a]
    z0 = np.r_[x0.ravel(), float((np.linalg.norm(d, axis=1)[s] / share).min())]
    sign = np.where(t.cables, -1.0, 1.0)
    bound = np.zeros(t.n_members)
    bound[c] = most**2

    def room(z):  # the slack of each length: cables below theirs, struts above theirs
        d = z[:-1].reshape(n, 3)
        d = d[b] - d[a]
        out = sign * (d * d).sum(axis=1) + bound
        out[s] -= (z[-1] * share) ** 2
        return out

    rows = np.arange(t.n_members)

    def slope(z):
        d = z[:-1].reshape(n, 3)
        d = 2.0 * sign[:, None] * (d[b] - d[a])
        out = np.zeros((t.n_members, 3 * n + 1))
        for k in range(3):
            out[rows, 3 * b + k] = d[:, k]
            out[rows, 3 * a + k] = -d[:, k]
        out[s, -1] = -2.0 * z[-1] * share**2
        return out

    goal = np.zeros(3 * n + 1)
    goal[-1] = -1.0
    result = optimize.minimize(
        lambda z: -z[-1], z0, jac=lambda z: goal, method="SLSQP",
        constraints=[{"type": "ineq", "fun": room, "jac": slope}],
        options={"maxiter": int(max_iterations), "ftol": float(tol)},
    )  # fmt: skip
    if np.min(room(result.x)) < -1e-6 * float(bound.max()) or not result.x[-1] > 0:
        raise ValueError(f"longest_struts: no shape found ({result.message})")
    # the multipliers of the lengths, all of one sign: the force densities
    jac = slope(result.x)
    multipliers, _ = optimize.nnls(jac.T, goal, maxiter=50 * t.n_members)
    densities = -sign * multipliers
    if not np.any(densities[s] < 0):
        raise ValueError("longest_struts: no self-stress at the shape found")
    found = t.with_nodes(result.x[:-1].reshape(n, 3))
    return _form(found, densities / -densities.min(), int(result.nit))


__all__ = ["Form", "force_density_form", "longest_struts"]
