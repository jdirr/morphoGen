"""Limits on the stresses of the parts designed for their stiffness
(:mod:`morphogen.optimization.solid_parts`): the stress of von Mises of every voxel, in every case,
under the one allowed.

**The stress** of a voxel is that of the solid at the centres of its six faces, ``σ = D ε(u)``,
whatever its density: that of the walls of a porous voxel. (At the centre of a voxel, half a voxel
under the surface, a web of ``n`` voxels that bends shows ``1 - 1/n`` of the stress of its skin; its
faces show all of it.) It does not vanish with the density, so that a limit on it would keep the
voxels from emptying (the singular optima of Sved & Ginos 1968; Kirsch 1990). It is therefore
relaxed, ``s = √x σ_vm / σ_allowed`` (Bruggi 2008; Le, Norato, Bruns, Ha & Tortorelli 2010): an
empty voxel meets the limit whatever its strain, a solid one bears the true stress.

**One limit for each case**, on the largest over the faces of its voxels. A maximum has no gradient;
the norm of order :data:`ORDER` has one, but passes it, by a factor that depends on how many voxels
are close to the limit. The norm is therefore multiplied by the ratio of the true maximum to it,
taken from the iterations before (Le et al. 2010):

    c (Σ s^P)^(1/P) ≤ 1,   c ← 0.3 (max σ_vm / σ_allowed) / (Σ s^P)^(1/P) + 0.7 c,

so that what is limited in the end is the largest stress itself. Its gradient takes one more
solution for each case, ``K ψ = ∂/∂u``: ``d/dx = ∂/∂x + ψᵀ (∂f/∂x - ∂K/∂x u)``.

**Where they are not limited.** Along the edge of what is held the stresses of elasticity grow
without end as the mesh is refined, and mean nothing: the voxels whose centre is closer than
``apart`` to a held face are left out, as are the nodes of the smooth body.

**What the voxels do not see.** The corners where the members meet, whose shape is that of the steps
of the voxels: when the members are three voxels wide or more the smooth body passes the limit by
some 5 to 10 %, when they are one or two wide by half as much again or more. The smooth body has the
last word (:meth:`~morphogen.optimization.solid_parts.body.DesignBody.check`):
:meth:`StressLimits.tighten` lowers the limits of the voxels by what it shows, for another design
(:meth:`~morphogen.optimization.solid_parts.optimizer.SolidPartOptimization.refine`).
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from morphogen.optimization.multigrid import CORNERS, brick_stresses

__all__ = ["StressLimits"]

#: The order of the norm that stands for the largest stress
ORDER = 8.0
#: The power of the density in the relaxed stress
RELAXED = 0.5
#: The share of the last ratio of the largest stress to the norm in the correction of the latter
MIX = 0.3
#: The most by which the limits of the voxels are lowered at a time
LEAST = 0.7


class StressLimits:
    """The limits ``allowed`` (a mapping of the cases of a ``part`` to the largest stress of von
    Mises) on the voxels farther than ``apart`` from what holds it (see the module)."""

    def __init__(self, part, allowed: dict, apart: float):
        self.part, self.apart = part, float(apart)
        self.allowed = {str(n): float(v) for n, v in allowed.items()}
        self.cases = np.array([part.case_names.index(n) for n in self.allowed], dtype=int)
        #: The limits of the voxels, those ``allowed`` or lower ones (:meth:`tighten`)
        self.limits = np.array(list(self.allowed.values()))
        #: The voxels whose stresses are limited
        self.bounded = part.inside & (self.distance_to_supports(part.centres()) > self.apart)
        if not self.bounded.any():
            raise ValueError("limits.stress: every voxel is within the distance apart of what "
                             "is held")  # fmt: skip
        self.places = np.flatnonzero(self.bounded.ravel())
        self.restart()

    def restart(self) -> None:
        """The norms without a correction, as in the first iteration."""
        self.factor = self._ratio = np.ones(len(self.cases))
        self._adjoint = None

    def tighten(self, stresses: dict) -> bool:
        """Lower the limits of the voxels of the cases whose ``stresses`` (of the smooth body)
        pass those allowed, in the same ratio, :data:`LEAST` at the least; whether any was."""
        ratios = np.array([v / max(float(stresses[n]), 1e-300) for n, v in self.allowed.items()])
        self.limits = self.limits * np.clip(ratios, LEAST, 1.0)
        return bool(np.any(ratios < 1.0))

    def distance_to_supports(self, points) -> np.ndarray:
        """That of points (... x 3) to the held faces of the voxels."""
        from scipy.spatial import cKDTree

        part = self.part
        held = part.held.any(axis=1)[part.faces].all(axis=1)
        corners = part.nodes[part.faces[held]]  # (k, 4, 3), in the order 00, 01, 10, 11
        if not len(corners):
            corners = part.nodes[part.held.any(axis=1)][:, None, :].repeat(4, axis=1)
        s, t = (v.ravel() for v in np.meshgrid(*[np.linspace(0.0, 1.0, 5)] * 2, indexing="ij"))
        weights = np.stack([(1 - s) * (1 - t), (1 - s) * t, s * (1 - t), s * t], axis=1)
        samples = np.einsum("pc,fcx->fpx", weights, corners).reshape(-1, 3)
        points = np.asarray(points, dtype=float)
        return cKDTree(samples).query(points.reshape(-1, 3))[0].reshape(points.shape[:-1])

    # -- the stresses ------------------------------------------------------------------------

    @cached_property
    def _nodes(self) -> np.ndarray:
        """Those of the limited voxels (k x 8)."""
        n = np.array(self.part.shape) + 1
        cells = np.stack(np.unravel_index(self.places, self.part.shape), axis=1)
        return (cells[:, None, :] + CORNERS) @ np.array([n[1] * n[2], n[2], 1])

    @cached_property
    def _operator(self) -> np.ndarray:
        """The stresses at the centres of the faces of a voxel from the displacements of its nodes
        (6 points x 6 x 24)."""
        part = self.part
        points = np.concatenate([-np.eye(3), np.eye(3)])
        return brick_stresses(part.spacing, part.poisson, part.young, points)

    #: The form of von Mises: ``σ_vm² = σᵀ V σ``
    FORM = np.block([[1.5 * np.eye(3) - 0.5, np.zeros((3, 3))], [np.zeros((3, 3)), 3 * np.eye(3)]])

    def stresses(self, displacements) -> tuple[np.ndarray, np.ndarray]:
        """The stresses of the solid (k x 6 points x 6 x c) on the faces of the limited voxels, and
        those of von Mises over the ones allowed (k x 6 points x c), for the displacements of the
        cases of the part (n x 3 x c)."""
        u = np.asarray(displacements)[..., self.cases][self._nodes]
        u = u.reshape(len(self._nodes), 24, -1)
        stress = np.einsum("psd,kdc->kpsc", self._operator, u, optimize=True)
        squares = np.einsum("kpsc,st,kptc->kpc", stress, self.FORM, stress, optimize=True)
        return stress, np.sqrt(np.maximum(squares, 0.0)) / self.limits

    def worst(self, displacements, density=None) -> np.ndarray:
        """The largest stress of von Mises of each case, over the one allowed, among the voxels at
        least half full (all without a ``density``)."""
        ratios = self.stresses(displacements)[1].max(axis=1)
        if density is not None:
            ratios = ratios * (np.asarray(density).ravel()[self.places, None] >= 0.5)
        return ratios.max(axis=0)

    def passed(self, displacements, layout) -> np.ndarray:
        """The voxels of a layout (a mask) whose stresses pass their limits (a mask)."""
        over = (self.stresses(displacements)[1] > 1.0).any(axis=(1, 2))
        out = np.zeros(self.part.inside.size, dtype=bool)
        out[self.places] = over & np.asarray(layout, dtype=bool).ravel()[self.places]
        return out.reshape(self.part.shape)

    def field(self, displacements, density) -> np.ndarray:
        """The largest stress of von Mises of every voxel of a layout over the one allowed, of
        all the cases; zero in the void and in the voxels that are not limited."""
        ratios = self.stresses(displacements)[1].max(axis=1) * self.limits
        ratios = (ratios / np.array(list(self.allowed.values()))).max(axis=1)
        out = np.zeros(self.part.inside.size)
        out[self.places] = np.where(np.asarray(density).ravel()[self.places] >= 0.5, ratios, 0.0)
        return out.reshape(self.part.shape)

    # -- the limits --------------------------------------------------------------------------

    def measure(self, density, state, d_scale, d_weight,
                tolerance: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """The limits of the module (c, met when they are zero or less) and their gradients with
        respect to the densities (c x N), of a part just solved (its stiffness must be that of the
        ``state``); ``d_scale`` and ``d_weight``: the derivatives of the stiffness and of the
        weight of the voxels with respect to them."""
        part = self.part
        x = np.asarray(density, dtype=float).ravel()
        own = np.maximum(x[self.places], 1e-9)[:, None, None]
        stress, ratios = self.stresses(state.displacements)
        relaxed = own**RELAXED * ratios
        top = np.maximum(relaxed.max(axis=(0, 1)), 1e-300)
        norm = top * np.sum((relaxed / top) ** ORDER, axis=(0, 1)) ** (1.0 / ORDER)
        norm = np.maximum(norm, 1e-300)  # (a case whose loads strain nothing)
        self._ratio = np.where(own >= 0.5, ratios, 0.0).max(axis=(0, 1)) / norm
        slope = (relaxed / norm) ** (ORDER - 1.0)  # that of the norm with the relaxed stresses
        gradients = np.zeros((len(self.cases), x.size))
        gradients[:, self.places] = (slope * RELAXED * relaxed / own).sum(axis=1).T
        # with the displacements: that of σ_vm is V σ / σ_vm, through the strains
        slope = slope * own**RELAXED / (self.limits**2 * np.maximum(ratios, 1e-300))
        forces = np.einsum("kpc,st,kptc,psd->kdc", slope, self.FORM, stress, self._operator,
                           optimize=True)  # fmt: skip
        places, n = self._nodes.ravel(), part.n_nodes
        first, answers = self._adjoint, []
        for i, c in enumerate(self.cases):
            load = np.stack([np.bincount(places, forces[:, a::3, i].ravel(), n)
                             for a in range(3)], axis=1)  # fmt: skip
            answer = part.stiffness.solve(load, None if first is None else first[i],
                                          tolerance=tolerance)  # fmt: skip
            gradients[i] -= part.strain_energies(answer, state.displacements[..., c]) * d_scale
            if part.density > 0 and np.any(part.accelerations[:, c]):
                work = part.spread(answer @ part.accelerations[:, c])
                gradients[i] += part.density * part.voxel * work * d_weight
            answers.append(answer)
        self._adjoint = answers
        return self.factor * norm - 1.0, self.factor[:, None] * gradients

    def update(self) -> None:
        """The correction of the norms, from the last :meth:`measure`."""
        self.factor = MIX * self._ratio + (1.0 - MIX) * self.factor
