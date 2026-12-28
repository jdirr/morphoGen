"""The largest stress of each point of a cell over all the macroscopic loadings.

The loads of an architectured part change from place to place and are rarely known when its
cell is chosen. In linear elasticity the stress at a point ``x`` of the cell is ``σ(x) =
A(x) : Σ``, ``Σ`` the macroscopic stress and ``A(x)`` six local fields, those of the unit
macroscopic stresses. The square of the von Mises stress is then a quadratic form of ``Σ``,

    σ_vm(x)² = Σ : M(x) : Σ,    M = Aᵀ : P : A,    σ : P : σ = 3/2 dev σ : dev σ,

whose largest value over the macroscopic stresses of unit norm (``Σ : Σ = 1``) is the
largest eigenvalue of ``M(x)``, a 6 x 6 matrix, and the worst loading its eigenvector
(Panetta, Rahimian & Zorin 2017). One small eigenvalue problem per point, after the six
solutions that the effective stiffness needs already: no loading is sampled. The norm does
not depend on the axes (the shear components count twice), and a homogeneous solid gives
``√(3/2)``, under any deviatoric stress.

:func:`worst_stress` computes it on a voxel image (FFT) or a mesh (finite elements, in space
or of the plane) and :class:`WorstStress` holds the field, the worst loading of each point,
the peak, the quantiles over the volume of the solid and the norm of the macroscopic stress
below which no point yields, whatever the loading (:meth:`WorstStress.limit`).

The stresses are the means of the voxels or of the elements. At a sharp re-entrant corner
(the crease of two struts, the steps of the voxels) the elastic stress is singular: the
peak grows as the mesh is refined, while a quantile of the volume settles. Compare cells by
a quantile; a peak asks for rounded nodes (``fillet`` of the strut lattices) and a mesh
refined until it settles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from morphogen.homogenization.core import Loading
from morphogen.homogenization.elements import voigt_to_tensor
from morphogen.stopping import checkpoint

#: The quadratic form of the von Mises stress on the components 11 22 33 23 31 12
_VON_MISES = np.diag([1.0, 1.0, 1.0, 3.0, 3.0, 3.0])
_VON_MISES[:3, :3] -= 0.5 * (1.0 - np.eye(3))
#: The components 11 22 33 23 31 12 of the stresses of unit norm of a basis of the
#: symmetric tensors (a unit shear component counts twice in the norm)
_UNIT = np.array([1.0, 1.0, 1.0, *[math.sqrt(0.5)] * 3])
#: The points of each batch of eigenvalue problems
_BATCH = 1 << 16
#: The least stiffness of a cell, over its largest, that carries every macroscopic stress
_LEAST = 1e-9
#: The scalar results of the property ``worst_stress`` of :func:`~morphogen.homogenization.
#: apparent.homogenize`: the peak, the quantiles 0.99 and 0.95 of the volume of the solid
#: and its mean
WORST_ENTRIES = ("peak", "q99", "q95", "mean")


def worst_von_mises(amplification) -> tuple[np.ndarray, np.ndarray]:
    """The largest von Mises stress of points over the macroscopic stresses of unit norm
    and the stress that gives it. ``amplification`` (... x 6 x 6): the local stress of each
    unit component of the macroscopic stress (one column per component; 23, 31 and 12 with
    their symmetric), in the order 11 22 33 23 31 12. Returns the values (...) and the
    loadings (... x 6, the same order), their largest component positive."""
    a = np.asarray(amplification, dtype=float)
    if a.shape[-2:] != (6, 6):
        raise ValueError(f"amplification: ... x 6 x 6, got {a.shape}")
    flat = a.reshape(-1, 6, 6)
    values, loadings = np.empty(len(flat)), np.empty((len(flat), 6))
    for start in range(0, len(flat), _BATCH):
        checkpoint()
        part = flat[start : start + _BATCH] * _UNIT
        w, v = np.linalg.eigh(np.swapaxes(part, 1, 2) @ _VON_MISES @ part)
        values[start : start + _BATCH] = np.sqrt(np.maximum(w[:, -1], 0.0))
        loadings[start : start + _BATCH] = v[:, :, -1] * _UNIT
    if len(flat):  # a loading and its opposite give the same stress: one of them
        largest = np.argmax(np.abs(loadings), axis=1)
        loadings *= np.sign(loadings[np.arange(len(flat)), largest])[:, None]
    return values.reshape(a.shape[:-2]), loadings.reshape(*a.shape[:-2], 6)


@dataclass
class WorstStress:
    """The worst stresses of a cell (:func:`worst_stress`): of each point (voxel or
    element) of its solid, the largest von Mises stress over the macroscopic stresses of
    unit norm (``values``; NaN in the voids) and the loading that gives it (``loadings``,
    ... x 6, the components 11 22 33 23 31 12), with the ``phases`` of the points, their
    ``weights`` (volumes) and their ``support`` (image or mesh)."""

    values: np.ndarray
    loadings: np.ndarray = field(repr=False)
    phases: np.ndarray = field(repr=False)
    weights: np.ndarray = field(repr=False)
    support: object = field(repr=False)

    def _solid(self, phase: int | None = None) -> np.ndarray:
        solid = ~np.isnan(self.values)
        if phase is not None:
            solid &= self.phases == phase
            if not solid.any():
                raise ValueError(f"worst stress: no point of phase {phase} carries stress")
        return solid

    @property
    def solid_phases(self) -> tuple[int, ...]:
        """The phases that carry stress."""
        return tuple(int(p) for p in np.unique(self.phases[self._solid()]))

    def critical(self, phase: int | None = None) -> tuple[int, ...]:
        """The index of the most stressed point (of a ``phase``)."""
        values = np.where(self._solid(phase), self.values, -np.inf)
        return tuple(int(i) for i in np.unravel_index(np.argmax(values), values.shape))

    def peak(self, phase: int | None = None) -> float:
        """The largest stress of the points (of a ``phase``) per unit macroscopic stress."""
        return float(self.values[self.critical(phase)])

    def loading(self, index=None) -> np.ndarray:
        """The worst macroscopic stress (3 x 3, of unit norm) of a point, by default the
        most stressed one: it and its opposite."""
        index = self.critical() if index is None else index
        return voigt_to_tensor(self.loadings[index], strain=False)

    def quantile(self, q: float, phase: int | None = None) -> float:
        """The worst stress that a share ``q`` of the volume of the solid (or of a
        ``phase``) does not exceed."""
        if not 0.0 <= q <= 1.0:
            raise ValueError("quantile: between 0 and 1")
        solid = self._solid(phase)
        values, weights = self.values[solid], self.weights[solid]
        order = np.argsort(values)
        share = np.cumsum(weights[order])
        k = int(np.searchsorted(share, q * share[-1] * (1.0 - 1e-12)))
        return float(values[order[min(k, len(order) - 1)]])

    def mean(self, phase: int | None = None) -> float:
        """The mean worst stress over the volume of the solid (or of a ``phase``)."""
        solid = self._solid(phase)
        return float(np.average(self.values[solid], weights=self.weights[solid]))

    def limit(self, strengths, q: float = 1.0) -> float:
        """The norm ``√(Σ : Σ)`` of the macroscopic stress below which no point yields,
        whatever the loading: the least over the phases of their yield stress over their
        peak, or over their quantile ``q``. ``strengths``: one yield stress, or one per
        phase (``{phase: value}``)."""
        out = math.inf
        for p in self.solid_phases:
            strength = strengths.get(p) if isinstance(strengths, dict) else strengths
            if strength is None or not float(strength) > 0.0:
                raise ValueError(f"worst stress: a positive yield stress for phase {p}")
            out = min(out, float(strength) / self.quantile(q, p))
        return out

    def fields(self) -> dict[str, np.ndarray]:
        """The fields of the points, by name (for the writers of fields; zero in the
        voids)."""
        return {
            "worst_stress": np.nan_to_num(self.values),
            "worst_loading": np.nan_to_num(self.loadings),
        }

    def to_dict(self) -> dict:
        """The scalar results (:data:`WORST_ENTRIES`), the ``phase`` of the most stressed
        point and its worst ``loading``, and with several solid phases the ``peaks`` of
        each."""
        out = {
            "peak": self.peak(),
            "q99": self.quantile(0.99),
            "q95": self.quantile(0.95),
            "mean": self.mean(),
            "phase": int(self.phases[self.critical()]),
            "loading": self.loading(),
        }
        if len(self.solid_phases) > 1:
            out["peaks"] = {p: self.peak(p) for p in self.solid_phases}
        return out


def worst_stress(
    sample, materials, *, bc: str = "periodic", problem=None, **options
) -> WorstStress:
    """The largest von Mises stress of each point of a cell over all the macroscopic
    stresses of unit norm (see the module). ``sample``: a voxel image or a mesh;
    ``materials``: the linear elastic materials of its phases; ``bc``: ``periodic``,
    ``kubc`` or ``subc``; ``problem``: an elastic problem of the same sample already built
    (:func:`~morphogen.homogenization.apparent.make_problem`), whose unit solutions are
    reused; ``options``: those of ``make_problem`` (``solver``, ``tol``, ``device``...)."""
    from morphogen.homogenization.apparent import make_problem, stiffness_tensor
    from morphogen.homogenization.xfem import LevelSetSample

    if isinstance(sample, LevelSetSample):
        raise ValueError(
            "worst_stress: a voxel image or a mesh (the elements cut by a level set give the "
            "means of both sides)"
        )
    if problem is None:
        problem = make_problem(sample, materials, "elastic", bc, **options)
    if getattr(problem, "plane", None) == "strain":
        raise ValueError("worst_stress: every macroscopic stress, not those of a plane strain")
    if problem.bc == "mixed":
        raise ValueError("worst_stress: kubc, periodic or subc conditions")
    if problem.empty:
        raise ValueError("worst_stress: no phase carries stress")
    stiffness = stiffness_tensor(problem)[0]
    scale = np.outer(1.0 / _UNIT, 1.0 / _UNIT)
    least, *_, largest = np.linalg.eigvalsh(stiffness * scale)
    if not least > _LEAST * largest:
        raise ValueError(
            "worst_stress: the cell does not carry every macroscopic stress (its effective "
            "stiffness is singular: a solid cut in pieces, or a mechanism)"
        )
    solid = columns = support = shape = None
    for j in range(6):
        checkpoint()
        unit = np.zeros(6)
        unit[j] = 1.0
        solution = problem.solve(Loading.stress(unit), fields=True)
        stress = np.asarray(solution.fields["stress"], dtype=float)
        if columns is None:
            shape, support = stress.shape[:-1], solution.support
            solid = ~np.isnan(stress).any(axis=-1)
            columns = np.empty((int(solid.sum()), 6, 6))
        columns[:, :, j] = stress[solid]
    found, loads = worst_von_mises(columns)
    values, loadings = np.full(shape, np.nan), np.full((*shape, 6), np.nan)
    values[solid], loadings[solid] = found, loads
    if hasattr(support, "phase"):  # a mesh, without its voids
        phases = np.asarray(support.phase)
        weights = support.volumes() if hasattr(support, "volumes") else support.areas()
    else:
        phases, weights = np.asarray(support.data), np.ones(shape)
    return WorstStress(values, loadings, phases, np.asarray(weights, dtype=float), support)


__all__ = ["WORST_ENTRIES", "WorstStress", "worst_stress", "worst_von_mises"]
