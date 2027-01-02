"""Surrogates of the Schur complements of the cells of lattice structures (Cadart et al.
2026): the stiffness of a unit cell condensed on its interface
(:mod:`morphogen.lattices.decomposition`), computed at training radii (*snapshots*),
reduced on a basis chosen greedily and its coefficients interpolated in the radii.

**The unit cell.** A cell of edge 1 and Young's modulus 1 holding the struts of its
families at the relative radii ``μ = r / a`` (one per family); the joints of its struts are
those of the cell in a periodic lattice of the same radii (its nodes on opposite faces
meet). Its Schur complement ``S̃(μ)`` is on the nodes of its interface in the order of
their positions in the cell: that of any cubic cell of the same families is ``E a D S̃(r /
a) D``, ``D = diag(1, 1, 1, a, a, a)`` on each node.

**The reduced basis.** Each snapshot ``S̃_j`` is a vector of its upper triangle, the terms
off the diagonal times √2 (the norm of the vector is that of the matrix), normalized. The
greedy algorithm (Cadart et al. 2026, eq. 4) adds to the basis the residual whose
largest term is the largest, orthonormalized, until the largest sum of the absolute terms
of the residuals falls below ``tolerance`` times that of the snapshots.

**The interpolation.** The Schur complements vary as powers of the radii (``r²`` in
tension, ``r⁴`` in bending), over decades across the box of the radii: the coefficients of
the *normalized* snapshots on the basis and the logarithm of their norms are interpolated
in the coordinates ``log μ`` scaled to the unit cube (``scale="log"``; ``linear``: ``μ``
itself, as Cadart et al. 2026 interpolate the coefficients of the snapshots), so that the
relative error is even across the box, by

- ``nearest``: those of the nearest snapshot (no derivative);
- ``linear``: piecewise linear (one family), barycentric in the Delaunay simplices of the
  snapshots (several);
- ``rbf``: thin-plate splines ``φ(ρ) = ρ² log ρ`` with a linear tail, in the box of the
  radii scaled to the unit cube (Duchon 1977; Wendland 2004).

Every snapshot of a cell annihilates its rigid motions, and so do the interpolated Schur
complements. Their derivatives with respect to ``μ`` are those of the interpolation (the
nearest: none, zero).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen.lattices.analysis import (
    BeamModel,
    material_values,
    periodic_groups,
)
from morphogen.lattices.decomposition import Decomposition
from morphogen.lattices.joints import END_FRACTION, JOINTS, PENALTY_FACTOR
from morphogen.lattices.structure import family_spec, family_to_config, lattice_structure

#: The coordinates of the radii in the interpolation
SCALES = ("log", "linear")

#: The interpolations of the coefficients of the reduced basis
INTERPOLATIONS = ("rbf", "linear", "nearest")
#: The samplings of the training radii
SAMPLINGS = ("grid", "halton")
#: The tolerance of the greedy algorithm by default
GREEDY_TOLERANCE = 1e-8
#: The relative margin of the box of the radii a surrogate covers
BOX_MARGIN = 1e-9
#: The format of the files of the surrogates
FORMAT = "morphogen-schur-surrogate"


# -- symmetric matrices as vectors ---------------------------------------------------------------


def symmetric_vector(matrices) -> np.ndarray:
    """The upper triangles of symmetric ``matrices`` (..., n, n) as vectors (..., n(n+1)/2),
    the terms off the diagonal times √2 (the Euclidean norm of a vector is the Frobenius
    norm of its matrix)."""
    a = np.asarray(matrices, dtype=float)
    n = a.shape[-1]
    i, j = np.triu_indices(n)
    weight = np.where(i == j, 1.0, np.sqrt(2.0))
    return a[..., i, j] * weight


def symmetric_matrix(vectors, n: int) -> np.ndarray:
    """The symmetric matrices (..., n, n) of vectors of :func:`symmetric_vector`."""
    v = np.asarray(vectors, dtype=float)
    i, j = np.triu_indices(n)
    weight = np.where(i == j, 1.0, 1.0 / np.sqrt(2.0))
    out = np.zeros((*v.shape[:-1], n, n))
    out[..., i, j] = v * weight
    out[..., j, i] = v * weight
    return out


# -- the greedy basis ------------------------------------------------------------------------------


def greedy_basis(snapshots, tolerance: float = GREEDY_TOLERANCE, max_size: int | None = None):
    """An orthonormal basis (n x k) of ``snapshots`` (N x n) chosen greedily (see the
    module): the basis, the indices of the snapshots chosen in order and the history of
    the largest ℓ1 norm of the residuals, relative to that of the normalized snapshots."""
    x = np.asarray(snapshots, dtype=float)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("greedy_basis: snapshots N x n, N >= 1")
    if not tolerance > 0:
        raise ValueError("greedy_basis: tolerance > 0")
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms == 0):
        raise ValueError("greedy_basis: a snapshot is zero")
    residual = (x / norms[:, None]).T.copy()  # n x N
    reference = float(np.abs(residual).sum(axis=0).max())
    limit = min(len(x), x.shape[1]) if max_size is None else int(max_size)
    basis: list[np.ndarray] = []
    chosen: list[int] = []
    history = [1.0]
    while len(basis) < limit:
        j = int(np.argmax(np.abs(residual).max(axis=0)))
        v = residual[:, j].copy()
        for b in basis:  # twice is enough (Giraud et al. 2005)
            v -= (b @ v) * b
        norm = float(np.linalg.norm(v))
        if norm <= 1e-14:
            break
        v /= norm
        basis.append(v)
        chosen.append(j)
        residual -= np.outer(v, v @ residual)
        history.append(float(np.abs(residual).sum(axis=0).max()) / reference)
        if history[-1] < tolerance:
            break
    return np.array(basis).T.reshape(x.shape[1], len(basis)), np.array(chosen), history


# -- the interpolations of the coefficients --------------------------------------------------------


def _tps(rho):
    """``ρ² log ρ`` (0 at 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(rho > 0, rho**2 * np.log(np.where(rho > 0, rho, 1.0)), 0.0)


class Interpolation:
    """The interpolation of values ``y`` (N x k) at points ``x`` (N x d, the unit cube)."""

    def __init__(self, kind: str, x, y, regularization: float = 0.0):
        if kind not in INTERPOLATIONS:
            raise ValueError(f"interpolation: one of {', '.join(INTERPOLATIONS)}")
        self.kind = kind
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.regularization = float(regularization)
        n, d = self.x.shape
        if kind == "rbf":
            if n < d + 1:
                raise ValueError(f"interpolation rbf: at least {d + 1} points")
            r = np.linalg.norm(self.x[:, None, :] - self.x[None, :, :], axis=2)
            p = np.hstack([np.ones((n, 1)), self.x])
            a = np.zeros((n + d + 1, n + d + 1))
            a[:n, :n] = _tps(r) + self.regularization * np.eye(n)
            a[:n, n:] = p
            a[n:, :n] = p.T
            rhs = np.vstack([self.y, np.zeros((d + 1, self.y.shape[1]))])
            sol = np.linalg.solve(a, rhs)
            self.weights, self.tail = sol[:n], sol[n:]
        elif kind == "linear" and d > 1:
            from scipy.spatial import Delaunay

            self.triangulation = Delaunay(self.x)
        elif kind == "linear":
            self.order = np.argsort(self.x[:, 0])
            if np.any(np.diff(self.x[self.order, 0]) <= 0):
                raise ValueError("interpolation linear: distinct points")
        if kind == "nearest" or (kind == "linear" and d > 1):
            from scipy.spatial import cKDTree

            self.tree = cKDTree(self.x)

    def __call__(self, points, derivatives: bool = False):
        """The values at ``points`` (q x d): q x k, and their derivatives (q x d x k)."""
        p = np.atleast_2d(np.asarray(points, dtype=float))
        q, d = p.shape
        k = self.y.shape[1]
        grad = np.zeros((q, d, k))
        if self.kind == "nearest":
            _, idx = self.tree.query(p)
            values = self.y[idx]
        elif self.kind == "rbf":
            diff = p[:, None, :] - self.x[None, :, :]  # q x N x d
            r = np.linalg.norm(diff, axis=2)
            values = _tps(r) @ self.weights + self.tail[0] + p @ self.tail[1:]
            if derivatives:
                with np.errstate(divide="ignore", invalid="ignore"):
                    factor = np.where(r > 0, 2.0 * np.log(np.where(r > 0, r, 1.0)) + 1.0, 0.0)
                grad = np.einsum("qn,qnd,nk->qdk", factor, diff, self.weights)
                grad += self.tail[1:][None, :, :]
        elif d == 1:
            xs = self.x[self.order, 0]
            ys = self.y[self.order]
            t = np.clip(p[:, 0], xs[0], xs[-1])
            seg = np.clip(np.searchsorted(xs, t, side="right") - 1, 0, len(xs) - 2)
            h = xs[seg + 1] - xs[seg]
            w = ((t - xs[seg]) / h)[:, None]
            values = (1 - w) * ys[seg] + w * ys[seg + 1]
            grad[:, 0, :] = (ys[seg + 1] - ys[seg]) / h[:, None]
        else:
            tri = self.triangulation
            simplex = tri.find_simplex(p)
            if np.any(simplex < 0):
                raise ValueError("interpolation linear: a point outside the training points")
            t = tri.transform[simplex, :d]  # q x d x d
            r0 = tri.transform[simplex, d]
            lam = np.einsum("qij,qj->qi", t, p - r0)
            lam = np.hstack([lam, 1.0 - lam.sum(axis=1, keepdims=True)])
            vertices = tri.simplices[simplex]  # q x (d+1)
            yv = self.y[vertices]  # q x (d+1) x k
            values = np.einsum("qi,qik->qk", lam, yv)
            grad = np.einsum("qij,qik->qjk", t, yv[:, :d] - yv[:, d:])
        return (values, grad) if derivatives else values


# -- the unit cell ---------------------------------------------------------------------------------


class UnitCell:
    """The unit cell of ``families`` (edge 1, Young's modulus 1, Poisson's ratio
    ``poisson``; its joints those of a periodic lattice) and the Schur complements of its
    inner struts on its interface."""

    def __init__(
        self,
        families,
        *,
        poisson: float = 0.3,
        shear="cowper",
        joints: str = "penalized",
        rule="angle",
        factor: float = PENALTY_FACTOR,
        fraction: float = END_FRACTION,
    ):
        families = tuple(
            family_spec(f)
            for f in (families if isinstance(families, (list, tuple)) else [families])
        )
        if joints not in JOINTS:
            raise ValueError(f"joints: one of {', '.join(JOINTS)}")
        if any(f.mirrored for f in families):
            raise ValueError("unit cell: the cells of mirrored families are not all the same")
        s = lattice_structure((1, 1, 1), 1.0, families, 0.05)
        group, _, _ = periodic_groups(s)
        self.structure = s
        self.model = BeamModel(
            s.nodes,
            s.struts,
            s.radii,
            young=1.0,
            poisson=poisson,
            shear=shear,
            joints=joints,
            rule=rule,
            factor=factor,
            fraction=fraction,
            structure=s,
            groups=group,
        )
        self.decomposition = Decomposition(self.model)
        if len(self.decomposition.cells) != 1:
            raise ValueError("unit cell: no struts inside the cell")
        self.block = self.decomposition.cells[0]
        self.families = families

    @property
    def n_families(self) -> int:
        return len(self.families)

    def schur(self, mu) -> np.ndarray:
        """The Schur complements at relative radii ``mu`` (q x families): q x n x n."""
        mu = np.atleast_2d(np.asarray(mu, dtype=float))
        if mu.shape[1] != self.n_families or np.any(mu <= 0):
            raise ValueError(f"unit cell: {self.n_families} positive radii per point")
        out = np.empty((len(mu), 6 * len(self.block.interface), 6 * len(self.block.interface)))
        for row, values in enumerate(mu):
            radii = self.structure.radii_of(values[None, :])
            e = self.model.elements(radii)
            out[row] = self.decomposition.condense(e, [0])[0]["S"]
        return out


def to_unit(mu, lower, upper, scale: str = "log") -> np.ndarray:
    """The coordinates of radii ``mu`` in the unit cube of the box ``[lower, upper]``
    (those of ``log μ`` with ``scale="log"``)."""
    mu = np.atleast_2d(np.asarray(mu, dtype=float))
    if scale == "log":
        return (np.log(mu) - np.log(lower)) / (np.log(upper) - np.log(lower))
    if scale == "linear":
        return (mu - lower) / (upper - lower)
    raise ValueError(f"scale: one of {', '.join(SCALES)}")


def from_unit(x, lower, upper, scale: str = "log") -> np.ndarray:
    """The radii at coordinates ``x`` of the unit cube (inverse of :func:`to_unit`)."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if scale == "log":
        return np.exp(np.log(lower) + x * (np.log(upper) - np.log(lower)))
    if scale == "linear":
        return lower + x * (upper - lower)
    raise ValueError(f"scale: one of {', '.join(SCALES)}")


def training_radii(
    lower, upper, samples=9, sampling: str = "grid", scale: str = "log", seed: int = 0
):
    """Training radii in the box ``[lower, upper]`` (one bound per family), even in the
    coordinates of ``scale``: ``grid`` of ``samples`` per family, or ``halton``:
    ``samples`` points of a scrambled Halton sequence and the corners of the box; an array
    of points as they are."""
    lower = np.atleast_1d(np.asarray(lower, dtype=float))
    upper = np.atleast_1d(np.asarray(upper, dtype=float))
    if lower.shape != upper.shape or np.any(lower <= 0) or np.any(upper <= lower):
        raise ValueError("radii: 0 < lower < upper, one bound per family")
    if scale not in SCALES:
        raise ValueError(f"scale: one of {', '.join(SCALES)}")
    d = len(lower)
    if not np.isscalar(samples):
        pts = np.atleast_2d(np.asarray(samples, dtype=float))
        if pts.shape[1] != d:
            raise ValueError(f"samples: points of {d} radii")
        return pts
    n = int(samples)
    if sampling == "grid":
        if n < 2:
            raise ValueError("samples: at least 2 per family")
        axis = np.linspace(0.0, 1.0, n)
        unit = np.stack(np.meshgrid(*[axis] * d, indexing="ij"), axis=-1).reshape(-1, d)
    elif sampling == "halton":
        from scipy.stats import qmc

        corners = np.array(np.meshgrid(*[[0.0, 1.0]] * d, indexing="ij")).reshape(d, -1).T
        unit = np.vstack([corners, qmc.Halton(d, seed=seed).random(n)])
    else:
        raise ValueError(f"sampling: one of {', '.join(SAMPLINGS)}")
    return np.clip(from_unit(unit, lower, upper, scale), lower, upper)


# -- the surrogate ---------------------------------------------------------------------------------


@dataclass
class SchurSurrogate:
    """The surrogate of the Schur complements of the unit cell of ``families`` (see the
    module): its settings (``poisson``, ``shear``, ``joints``, ``rule``, ``factor``,
    ``fraction``), the box of the relative radii it covers (``lower``, ``upper``), the
    layout of the interface (``interface_positions``, ``n_interior``, the local node
    pairs of its struts ``layout``), the training radii (``samples``), the reduced
    ``basis``, the ``coefficients`` of the normalized snapshots and their ``norms``, the
    snapshots chosen (``chosen``), the greedy ``history``, the ``interpolation`` and the
    ``scale`` of its coordinates."""

    families: tuple
    poisson: float
    shear: object
    joints: str
    rule: object
    factor: float
    fraction: float
    lower: np.ndarray
    upper: np.ndarray
    interface_positions: np.ndarray
    n_interior: int
    layout: np.ndarray
    samples: np.ndarray
    basis: np.ndarray
    coefficients: np.ndarray
    norms: np.ndarray
    chosen: np.ndarray
    history: list
    tolerance: float = GREEDY_TOLERANCE
    interpolation: str = "rbf"
    regularization: float = 0.0
    scale: str = "log"
    _interpolant: Interpolation | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        self.families = tuple(family_spec(f) for f in self.families)
        self.lower = np.asarray(self.lower, dtype=float)
        self.upper = np.asarray(self.upper, dtype=float)
        if self.scale not in SCALES:
            raise ValueError(f"scale: one of {', '.join(SCALES)}")
        values = np.hstack([self.coefficients, np.log(self.norms)[:, None]])
        self._interpolant = Interpolation(
            self.interpolation, self._unit(self.samples), values, self.regularization
        )

    # -- the layout --------------------------------------------------------------------

    @property
    def n_families(self) -> int:
        return len(self.families)

    @property
    def n_interface(self) -> int:
        return len(self.interface_positions)

    @property
    def size(self) -> int:
        """The order of the Schur complements (6 per interface node)."""
        return 6 * self.n_interface

    @property
    def rank(self) -> int:
        """The size of the reduced basis."""
        return self.basis.shape[1]

    def _unit(self, mu) -> np.ndarray:
        return to_unit(mu, self.lower, self.upper, self.scale)

    def matches(self, block) -> bool:
        """Whether a cell of a decomposition has the layout of the surrogate."""
        nb, ni, pairs = block.signature
        return (
            nb == self.n_interface
            and ni == self.n_interior
            and np.array_equal(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), self.layout)
            and np.allclose(block.positions, self.interface_positions, atol=1e-7)
        )

    def compatible(self, model) -> bool:
        """Whether the struts of a :class:`~morphogen.lattices.analysis.BeamModel` have the
        settings of the surrogate (shear, joints)."""
        same_rule = (
            model.rule == self.rule
            if isinstance(self.rule, str) or isinstance(model.rule, str)
            else abs(float(model.rule) - float(self.rule)) <= 1e-12
        )
        return (
            str(model.shear) == str(self.shear)
            and model.joints_kind == self.joints
            and same_rule
            and bool(np.all(np.abs(model.factor - self.factor) <= 1e-12))
            and abs(model.fraction - self.fraction) <= 1e-12
        )

    def contains(self, mu) -> bool:
        """Whether all the points ``mu`` (q x families) lie in the box of the surrogate."""
        mu = np.atleast_2d(np.asarray(mu, dtype=float))
        margin = BOX_MARGIN * (self.upper - self.lower)
        return bool(
            mu.shape[1] == self.n_families
            and np.all(mu >= self.lower - margin)
            and np.all(mu <= self.upper + margin)
        )

    # -- the values --------------------------------------------------------------------

    def evaluate(self, mu, derivatives: bool = False):
        """The Schur complements at relative radii ``mu`` (q x families): q x n x n, and
        with ``derivatives`` those with respect to each radius (q x families x n x n)."""
        mu = np.atleast_2d(np.asarray(mu, dtype=float))
        if not self.contains(mu):
            raise ValueError(f"surrogate: radii in [{self.lower.tolist()}, {self.upper.tolist()}]")
        mu = np.clip(mu, self.lower, self.upper)
        x = self._unit(mu)
        if not derivatives:
            y = self._interpolant(x)
            return symmetric_matrix((y[:, :-1] * np.exp(y[:, -1:])) @ self.basis.T, self.size)
        y, grad = self._interpolant(x, derivatives=True)
        c, w = y[:, :-1], np.exp(y[:, -1])
        values = symmetric_matrix((c * w[:, None]) @ self.basis.T, self.size)
        # S = exp(ℓ) Σ c_k Φ_k: dS/dx = exp(ℓ) Σ (dc_k/dx + c_k dℓ/dx) Φ_k
        d_vec = w[:, None, None] * (grad[:, :, :-1] + grad[:, :, -1:] * c[:, None, :])
        if self.scale == "log":
            dx = 1.0 / (mu * (np.log(self.upper) - np.log(self.lower)))
        else:
            dx = np.broadcast_to(1.0 / (self.upper - self.lower), mu.shape)
        d_vec = d_vec * dx[:, :, None]
        return values, symmetric_matrix(d_vec @ self.basis.T, self.size)

    def unit_cell(self) -> UnitCell:
        """The unit cell of the surrogate (for its exact Schur complements)."""
        return UnitCell(
            self.families,
            poisson=self.poisson,
            shear=self.shear,
            joints=self.joints,
            rule=self.rule,
            factor=self.factor,
            fraction=self.fraction,
        )

    def errors(self, mu) -> np.ndarray:
        """The relative errors (Frobenius) of the surrogate at ``mu`` against the exact
        Schur complements of its unit cell."""
        exact = self.unit_cell().schur(mu)
        approx = self.evaluate(mu)
        return np.linalg.norm(approx - exact, axis=(1, 2)) / np.linalg.norm(exact, axis=(1, 2))

    def summary(self) -> dict:
        from morphogen.lattices.structure import family_label

        return {
            "families": [family_label(f) for f in self.families],
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "snapshots": len(self.samples),
            "rank": self.rank,
            "interface_nodes": self.n_interface,
            "interior_nodes": int(self.n_interior),
            "interpolation": self.interpolation,
            "scale": self.scale,
            "joints": self.joints,
            "shear": str(self.shear),
            "poisson": self.poisson,
            "residual": self.history[-1] if self.history else None,
        }

    # -- files ---------------------------------------------------------------------------

    def save(self, path) -> Path:
        """Writes the surrogate (``.npz``)."""
        path = Path(path)
        meta = {
            "format": FORMAT,
            "families": [family_to_config(f) for f in self.families],
            "poisson": self.poisson,
            "shear": self.shear if isinstance(self.shear, str) else str(self.shear),
            "joints": self.joints,
            "rule": self.rule,
            "factor": self.factor,
            "fraction": self.fraction,
            "n_interior": int(self.n_interior),
            "history": list(map(float, self.history)),
            "tolerance": self.tolerance,
            "interpolation": self.interpolation,
            "regularization": self.regularization,
            "scale": self.scale,
        }
        with path.open("wb") as handle:
            np.savez_compressed(
                handle,
                meta=np.array(json.dumps(meta)),
                lower=self.lower,
                upper=self.upper,
                interface_positions=self.interface_positions,
                layout=self.layout,
                samples=self.samples,
                basis=self.basis,
                coefficients=self.coefficients,
                norms=self.norms,
                chosen=self.chosen,
            )
        return path

    @classmethod
    def load(cls, path, interpolation: str | None = None) -> SchurSurrogate:
        """Reads a surrogate of :meth:`save` (with another ``interpolation``)."""
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta.get("format") != FORMAT:
                raise ValueError(f"{path}: not a surrogate of Schur complements")
            arrays = {k: data[k] for k in data.files if k != "meta"}
        return cls(
            families=tuple(meta["families"]),
            poisson=meta["poisson"],
            shear=meta["shear"],
            joints=meta["joints"],
            rule=meta["rule"],
            factor=meta["factor"],
            fraction=meta["fraction"],
            n_interior=meta["n_interior"],
            history=meta["history"],
            tolerance=meta["tolerance"],
            interpolation=interpolation or meta["interpolation"],
            regularization=meta["regularization"],
            scale=meta["scale"],
            **arrays,
        )

    def with_interpolation(self, interpolation: str, regularization: float = 0.0):
        """The same surrogate with another interpolation of its coefficients."""
        return SchurSurrogate(
            self.families,
            self.poisson,
            self.shear,
            self.joints,
            self.rule,
            self.factor,
            self.fraction,
            self.lower,
            self.upper,
            self.interface_positions,
            self.n_interior,
            self.layout,
            self.samples,
            self.basis,
            self.coefficients,
            self.norms,
            self.chosen,
            self.history,
            self.tolerance,
            interpolation,
            regularization,
            self.scale,
        )


def train_surrogate(
    families,
    lower,
    upper,
    *,
    samples=9,
    sampling: str = "grid",
    material=None,
    units=None,
    shear="cowper",
    joints: str = "penalized",
    rule="angle",
    factor: float = PENALTY_FACTOR,
    fraction: float = END_FRACTION,
    tolerance: float = GREEDY_TOLERANCE,
    interpolation: str = "rbf",
    regularization: float = 0.0,
    scale: str = "log",
    seed: int = 0,
) -> SchurSurrogate:
    """A surrogate of the Schur complements of the cells of ``families`` (see the module)
    over the relative radii ``r / a`` in ``[lower, upper]`` (one bound per family, or one
    for all): the snapshots at the training radii (:func:`training_radii`), Poisson's ratio
    that of ``material`` (Young's modulus scales out), the ``shear``, ``joints``,
    ``rule``, ``factor`` and ``fraction`` of the frames it stands for, the ``tolerance`` of
    the greedy basis, the ``interpolation`` of its coefficients and the ``scale`` of its
    coordinates (that of the training radii too)."""
    cell = UnitCell(
        families,
        poisson=material_values(material, units)[1],
        shear=shear,
        joints=joints,
        rule=rule,
        factor=factor,
        fraction=fraction,
    )
    f = cell.n_families
    lower = np.broadcast_to(np.asarray(lower, dtype=float), (f,)).copy()
    upper = np.broadcast_to(np.asarray(upper, dtype=float), (f,)).copy()
    mu = training_radii(lower, upper, samples, sampling, scale, seed)
    if not np.all((mu >= lower) & (mu <= upper)):
        raise ValueError("samples: training radii inside the box [lower, upper]")
    snapshots = symmetric_vector(cell.schur(mu))
    basis, chosen, history = greedy_basis(snapshots, tolerance)
    norms = np.linalg.norm(snapshots, axis=1)
    coefficients = (snapshots / norms[:, None]) @ basis
    block = cell.block
    return SchurSurrogate(
        cell.families,
        float(cell.model.poisson[0]),
        shear,
        joints,
        rule,
        float(factor),
        float(fraction),
        lower,
        upper,
        block.positions,
        len(block.interior),
        np.asarray(block.signature[2], dtype=np.int64).reshape(-1, 2),
        mu,
        basis,
        coefficients,
        norms,
        chosen,
        history,
        float(tolerance),
        interpolation,
        float(regularization),
        scale,
    )
