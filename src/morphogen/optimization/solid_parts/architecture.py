"""Oriented architectures: parts designed for their stiffness whose voxels are not solid or void but
hold walls or struts, turned along what they bear (:class:`ArchitectedOptimization`).

**Why.** The stiffness of an isotropic porous solid is at most that of Hashin & Shtrikman, always
less than its share of material: solid and void designs beat it. Walls along the loads are not so
limited: along its plane a wall is as stiff as its material. A part that may vary them from place to
place, on a scale finer than its voxels, is lighter than any solid and void one on the same grid.

**The architecture** of a voxel of density ``ρ`` is made of three orthogonal families, of the
``shares`` ``m₁ + m₂ + m₃ = 1`` of its material, in a frame ``R`` of its own:

* ``walls``: families of parallel walls. At scales that are far apart they are the laminates of
  rank 3, the stiffest of all architectures under a single load whose principal directions are ``R``
  (Avellaneda 1987; Allaire 2002), and their stiffness is exact:

      ``C⁻¹ = S + (1 - ρ)/ρ A⁻¹``,  ``A = Σ mᵢ Pᵢ``,

  ``S`` the compliance of the solid and ``Pᵢ`` the stiffness of a wall in its plane (plane stress);
* ``struts``: families of parallel struts. The same formula, with ``Pᵢ`` the stiffness ``E`` of a
  strut along its axis and :data:`STRUT_SHEAR` of the shear modulus: right when the struts are
  slender and when they fill the voxel, an interpolation between.

**The frames and the shares** are the best ones for the stresses that the voxel bears (Pedersen
1989; Allaire, Bonnetier, Francfort & Jouve 1997): given the stresses, the energy ``(1 - ρ)/ρ
⟨A⁻¹, Σ w σσᵀ⟩`` is least. ``w`` weighs the cases and the modes as the optimizer does (its
multipliers). The frames tried are that of the voxel, the principal directions of the stresses of
each field and those of ``Σ w σ²``; the shares come from ``mᵢ ← mᵢ ⟨Pᵢ, A⁻¹ Σ w σσᵀ A⁻¹⟩^½``, scaled
to a sum of 1. These steps never make the part less stiff.

**The densities** are those of :mod:`morphogen.optimization.solid_parts` (the same objectives and
limits, but for the stresses; the same optimizer), without a penalty or a projection. The bound of
that module (:meth:`~morphogen.optimization.solid_parts.optimizer.SolidPartOptimization.bound`), for
voxels as stiff as their share of the solid, holds for these parts too: nothing is stiffer.

What comes out is a map of densities, shares and frames. :mod:`morphogen.optimization.
solid_parts.drawing` draws the walls and the struts themselves.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from morphogen.optimization.multigrid import CORNERS, GAUSS, _brick_law, _brick_strains
from morphogen.optimization.solid_parts.optimizer import (
    CLOSE,
    ROUGH,
    SolidPartBound,
    SolidPartOptimization,
    _Steps,
)
from morphogen.optimization.solid_parts.part import SolidPart, SolidPartState
from morphogen.settings import without_blas_threads
from morphogen.stopping import checkpoint

__all__ = ["ArchitectedDesign", "ArchitectedOptimization", "Architecture"]

log = logging.getLogger("morphogen")

KINDS = ("walls", "struts")
#: The stiffness of an empty voxel over that of the solid
VOID = 1e-4
#: The shear stiffness of the lattices of struts, over that of the same material as walls
STRUT_SHEAR = 0.02
#: The least share of a family, and the least density of a voxel
LEAST = 1e-3
#: The updates of the shares of a frame that is tried, and of the one that is kept
TRIED, KEPT = 15, 30
#: What a mode that limits nothing yet weighs in the choice of the frames, over the first ones
ASIDE = 0.05
#: What the weights of the cases and of the modes keep of those of the iteration before: the
#: multipliers of the optimizer go from one limit to another, and the frames would with them
SETTLED = 0.7
#: The voxels whose matrices are made at once
CHUNK = 4000
#: The components of a tensor (xx, yy, zz, yz, zx, xy)
PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))


@njit(cache=True, parallel=True)
def _fitted_shares(normal, shear, block, squares, start, count, shares, energy):
    """The shares (n x 3) of the families whose stiffnesses are ``normal`` (3 x 3 x 3) and
    ``shear`` (3 x 3), for the second moments of the stresses in their frames: ``block`` (n x 3 x 3)
    of the normal ones and ``squares`` (n x 3) of the shears; and the energy that is left."""
    for e in prange(len(start)):
        m, new, a, inverse, half, y = (np.empty(3), np.empty(3), np.empty((3, 3)),
                                       np.empty((3, 3)), np.empty((3, 3)),
                                       np.empty((3, 3)))  # fmt: skip
        m[:] = start[e]
        for step in range(count + 1):
            for p in range(3):
                for q in range(3):
                    a[p, q] = (m[0] * normal[0, p, q] + m[1] * normal[1, p, q]
                               + m[2] * normal[2, p, q])  # fmt: skip
            for p in range(3):
                for q in range(3):
                    r0, r1, c0, c1 = (q + 1) % 3, (q + 2) % 3, (p + 1) % 3, (p + 2) % 3
                    inverse[p, q] = a[r0, c0] * a[r1, c1] - a[r0, c1] * a[r1, c0]
            d = a[0, 0] * inverse[0, 0] + a[0, 1] * inverse[1, 0] + a[0, 2] * inverse[2, 0]
            inverse /= d
            if step == count:
                break
            for p in range(3):
                for q in range(3):
                    half[p, q] = 0.0
                    for r in range(3):
                        half[p, q] += inverse[p, r] * block[e, r, q]
            for p in range(3):
                for q in range(3):
                    y[p, q] = 0.0
                    for r in range(3):
                        y[p, q] += half[p, r] * inverse[r, q]
            total = 0.0
            for i in range(3):
                g = 0.0
                for p in range(3):
                    for q in range(3):
                        g += normal[i, p, q] * y[p, q]
                    if shear[i, p] > 0.0:
                        s = m[0] * shear[0, p] + m[1] * shear[1, p] + m[2] * shear[2, p]
                        g += shear[i, p] * squares[e, p] / (s * s)
                new[i] = m[i] * np.sqrt(max(g, 0.0))
                total += new[i]
            if not total > 0.0:  # no stress at all
                m[:] = start[e]
                continue
            for i in range(3):
                m[i] = max(new[i] / total, LEAST)
            m /= m.sum()
        value = 0.0
        for p in range(3):
            for q in range(3):
                value += inverse[p, q] * block[e, q, p]
            s = m[0] * shear[0, p] + m[1] * shear[1, p] + m[2] * shear[2, p]
            value += squares[e, p] / s
        shares[e] = m
        energy[e] = value


def _turned(frames) -> np.ndarray:
    """The matrices (n x 6 x 6) that take strains (their shears doubled) to the axes that are the
    columns of ``frames`` (n x 3 x 3)."""
    out = np.empty((len(frames), 6, 6))
    for a, (m, n) in enumerate(PAIRS):
        for b, (s, t) in enumerate(PAIRS):
            v = frames[:, s, m] * frames[:, t, n]
            if s != t:  # the strain st is half of the shear, twice in the sum
                v = 0.5 * (v + frames[:, t, m] * frames[:, s, n])
            out[:, a, b] = v if a < 3 else 2.0 * v
    return out


#: The change of the shears between strains and stresses
_HALVES = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])


class Architecture:
    """The stiffness of three orthogonal families of ``walls`` or ``struts`` (``kind``) of a solid
    of ``young`` modulus and ``poisson`` ratio, homogenized (see the module)."""

    def __init__(self, kind: str, young: float, poisson: float):
        if kind not in KINDS:
            raise ValueError(f"architecture: one of {', '.join(KINDS)}, got {kind!r}")
        self.kind = kind
        self.solid = _brick_law(young, poisson)
        self.compliance = np.linalg.inv(self.solid)
        shear = self.solid[3, 3]
        #: The stiffnesses of the families: of the normal strains (3 x 3 x 3) and the shears (3 x 3)
        self.normal, self.shear = np.zeros((3, 3, 3)), np.zeros((3, 3))
        for i in range(3):
            if kind == "walls":  # of normal i, in plane stress
                j, k = (a for a in range(3) if a != i)
                flat = young / (1.0 - poisson**2)
                self.normal[i, [j, k], [j, k]] = flat
                self.normal[i, [j, k], [k, j]] = flat * poisson
                self.shear[i, i] = shear  # (the shear yz is that of the plane of normal x)
            else:
                self.normal[i, i, i] = young
                self.shear[i] = STRUT_SHEAR * shear

    def _families(self, shares) -> np.ndarray:
        """``A`` of the module, in the frame of the families (n x 6 x 6)."""
        out = np.zeros((len(shares), 6, 6))
        out[:, :3, :3] = np.tensordot(shares, self.normal, axes=1)
        out[:, range(3, 6), range(3, 6)] = shares @ self.shear
        return out

    def stiffness(self, density, shares, frames, slope: bool = False):
        """The stiffness (n x 6 x 6) of voxels of a ``density`` (n), of ``shares`` (n x 3) and
        ``frames`` (n x 3 x 3, the axes in columns); with ``slope``, its derivative with the
        density too."""
        rho = np.maximum(np.asarray(density, dtype=float), LEAST)[:, None, None]
        a = self._families(shares)
        # C = ρ [(1 - ρ) I + ρ A S]⁻¹ A: without the inverse of A, small when a family is missing
        c = np.linalg.solve((1.0 - rho) * np.eye(6) + rho * (a @ self.compliance), a)
        turn = _turned(frames)
        back = turn.transpose(0, 2, 1)
        stiffness = back @ (rho * c) @ turn
        if not slope:
            return stiffness
        # dC/dρ = C A⁻¹ C / ρ², and C A⁻¹ / ρ = [(1 - ρ) I + ρ S A]⁻¹ transposed
        left = np.linalg.solve((1.0 - rho) * np.eye(6) + rho * (a @ self.compliance),
                               np.broadcast_to(np.eye(6), a.shape))  # fmt: skip
        return stiffness, back @ (left @ c) @ turn

    def fitted(self, moments, shares, frames, tried=()):
        """The shares and the frames of the least energy for the second ``moments`` (n x 6 x 6) of
        the stresses, among the ``frames`` of the voxels, the principal directions of the mean of
        their squares, and those ``tried``; and that energy."""
        best, energy = None, None
        for k, r in enumerate([frames, _principal(moments), *tried]):
            m, value = self._shares(moments, r, shares if k == 0 else None, TRIED)
            if best is None:
                best, energy = (m, np.array(r)), value
                continue
            better = value < energy * (1.0 - 1e-9)
            best[0][better], best[1][better] = m[better], r[better]
            energy = np.where(better, value, energy)
        m, energy = self._shares(moments, best[1], best[0], KEPT)
        return m, best[1], energy

    def _shares(self, moments, frames, start, count: int):
        turn = _HALVES[:, None] * _turned(frames) / _HALVES  # that of the stresses
        local = turn @ moments @ turn.transpose(0, 2, 1)
        n = len(local)
        start = np.full((n, 3), 1.0 / 3.0) if start is None else np.ascontiguousarray(start)
        shares, energy = np.empty((n, 3)), np.empty(n)
        _fitted_shares(self.normal, self.shear, np.ascontiguousarray(local[:, :3, :3]),
                       np.ascontiguousarray(local[:, range(3, 6), range(3, 6)]), start, count,
                       shares, energy)  # fmt: skip
        return shares, energy


def _principal(moments) -> np.ndarray:
    """The principal directions of the mean of ``σ²`` from the second moments of the stresses."""
    place = np.empty((3, 3), dtype=int)
    for a, (i, j) in enumerate(PAIRS):
        place[i, j] = place[j, i] = a
    square = np.zeros((len(moments), 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                square[:, i, j] += moments[:, place[i, k], place[k, j]]
    return np.linalg.eigh(square)[1]


class _Bricks:
    """The matrices of the voxels of a part from their stiffnesses, and the moments of their
    strains."""

    def __init__(self, part: SolidPart):
        h = np.asarray(part.spacing)
        self.weight = part.voxel / 8.0
        self.strains = np.array([_brick_strains(h, p) for p in GAUSS])  # (8, 6, 33)
        products = np.einsum("gia,gjb->ijab", self.strains, self.strains, optimize=True)
        self.products = self.weight * products.reshape(36, 33 * 33)
        n = np.array(part.shape) + 1
        cells = np.stack(np.unravel_index(np.arange(part.n_elements), part.shape), axis=1)
        self.nodes = (cells[:, None, :] + CORNERS.astype(int)) @ np.array([n[1] * n[2], n[2], 1])

    def matrices(self, stiffness) -> tuple[np.ndarray, np.ndarray]:
        """Those of voxels of a ``stiffness`` (n x 6 x 6), their incompatible modes condensed (n x
        24 x 24), and these modes from the displacements of the nodes (n x 9 x 24)."""
        n = len(stiffness)
        out, modes = np.empty((n, 24, 24)), np.empty((n, 9, 24))
        for first in range(0, n, CHUNK):
            part = slice(first, first + CHUNK)
            k = (stiffness[part].reshape(-1, 36) @ self.products).reshape(-1, 33, 33)
            inner = -np.linalg.solve(k[:, 24:, 24:], k[:, 24:, :24])
            whole = k[:, :24, :24] + k[:, :24, 24:] @ inner
            out[part], modes[part] = 0.5 * (whole + whole.transpose(0, 2, 1)), inner
        return out, modes

    def moments(self, u, modes) -> np.ndarray:
        """``∫ ε εᵀ`` over each voxel (n x 6 x 6) for the displacements ``u`` of the nodes (n x
        3)."""
        own = np.asarray(u)[self.nodes].reshape(len(self.nodes), 24)
        own = np.concatenate([own, np.einsum("eab,eb->ea", modes, own)], axis=1)
        strains = np.einsum("gia,ea->egi", self.strains, own, optimize=True)
        return self.weight * np.einsum("egi,egj->eij", strains, strains, optimize=True)


@dataclass
class _Fields:
    """A part of an architecture solved: its ``state`` and, on the voxels of the part, the moments
    of the strains of its cases and of its modes, and the ``stiffness`` of the voxels."""

    state: SolidPartState
    moments: list
    stiffness: np.ndarray
    shares: np.ndarray
    frames: np.ndarray


class ArchitectedOptimization(SolidPartOptimization):
    """The design of a ``part`` whose voxels hold an ``architecture``, ``"walls"`` or ``"struts"``
    (see the module), for an ``objective`` under ``limits``; the options are those of
    :class:`~morphogen.optimization.solid_parts.optimizer.SolidPartOptimization` that keep a sense.
    Its ``filter_radius`` (1.5 voxels by default) only smooths the densities."""

    joins = False

    def __init__(self, part: SolidPart, objective: str = "compliance", *, limits: dict,
                 architecture: str = "walls", weights: dict | None = None,
                 filter_radius: float | None = None, symmetry: str = "", modes: int = 4,
                 iterations: int = 150, tolerance: float = 1e-3,
                 move: float = 0.15):  # fmt: skip
        if "stress" in limits:
            raise ValueError("limits: no stress with an architecture (that of its walls is known "
                             "once they are drawn)")  # fmt: skip
        _, largest = part.edges
        super().__init__(part, objective, limits=limits, weights=weights, penalty=1.0,
                         filter_radius=1.5 * largest if filter_radius is None else filter_radius,
                         projection=0.0, symmetry=symmetry, modes=modes, iterations=iterations,
                         tolerance=tolerance, move=move)  # fmt: skip
        self.architecture = Architecture(architecture, part.young, part.poisson)
        self._bricks = _Bricks(part)

    def settings(self) -> dict:
        out = super().settings()
        for key in ("penalty", "projection", "apart"):
            out.pop(key)
        return {**out, "architecture": self.architecture.kind}

    # -- the responses -----------------------------------------------------------------------

    def solve_with(self, density, shares, frames, start=None, tolerance=ROUGH):
        """The part of an architecture solved: its fields (:class:`_Fields`) and the values and the
        gradients of the responses, as :meth:`~morphogen.optimization.solid_parts.
        SolidPartOptimization.analyse` gives them."""
        part = self.part
        rho = np.asarray(density, dtype=float).ravel()
        inside, solid = part.inside.ravel(), part.solid.ravel()
        law, slope = self.architecture.stiffness(rho, shares, frames, slope=True)
        law[solid], slope[solid] = self.architecture.solid, self.architecture.solid
        law = np.where(inside[:, None, None], law + VOID * self.architecture.solid, 0.0)
        elements, modes = np.zeros((rho.size, 24, 24)), np.zeros((rho.size, 9, 24))
        elements[inside], modes[inside] = self._bricks.matrices(law[inside])
        state = part.solve(elements, rho, modes=self.modes if self.vibrates else 0, start=start,
                           tolerance=tolerance[0], mode_tolerance=tolerance[1])  # fmt: skip
        fields = [state.displacements[..., c] for c in range(len(part.case_names))]
        fields += [state.shapes[..., m] for m in range(len(state.frequencies))]
        moments = [self._bricks.moments(u, modes) for u in fields]
        softer = [np.einsum("eij,eij->e", slope, m) for m in moments]
        cases = len(part.case_names)
        gradients = np.array([-g for g in softer[:cases]]).reshape(cases, rho.size)
        if part.density > 0 and cases:
            for c in np.flatnonzero(np.any(part.accelerations, axis=0)):
                work = part.spread(state.displacements[..., c] @ part.accelerations[:, c])
                gradients[c] += 2.0 * part.density * part.voxel * work
        out = {"compliances": (state.compliances, gradients),
               "fraction": float(rho.sum() / inside.sum())}  # fmt: skip
        if self.vibrates:
            values = (2.0 * np.pi * state.frequencies) ** 2
            heavy = part.mass_energies(state.shapes)
            out["eigenvalues"] = (values, np.array(softer[cases:]) - values[:, None] * heavy.T)
        return _Fields(state, moments, law, shares, frames), out

    def _shares_of_fields(self, out, scale: float, multipliers, raised: int) -> np.ndarray:
        """What the energy of each field (the cases, then the modes) weighs in the Lagrangian of
        the optimizer."""
        cases = len(self.part.case_names)
        weights = np.zeros(cases)
        given = iter(np.maximum(multipliers, 0.0))
        if self.objective == "compliance":
            weights += scale * self.weights
        modal = np.zeros(0)
        if self.vibrates:
            values = out["eigenvalues"][0]
            near = np.exp(-((np.log(values[:, None] / values) / CLOSE) ** 2))
            near /= near.sum(axis=1, keepdims=True)
            modal = np.zeros(len(values))
            for i in range(raised):
                modal += next(given) * scale / values[i] * near[i] / values
        if self.fraction is not None:
            next(given)
        if "frequency" in self.limits:
            goal = (2.0 * np.pi * float(self.limits["frequency"])) ** 2
            for i in range(len(modal)):
                modal += next(given) * goal / values[i] * near[i] / values
        for name, cap in self.limits.get("compliance", {}).items():
            weights[self.part.case_names.index(name)] += next(given) / cap
        if len(modal):  # the modes above the first ones, that would fall under them
            modal += ASIDE * modal.max() * (values[0] / values) ** 2
        return np.concatenate([weights, modal])

    def _refitted(self, fields: _Fields, weights) -> tuple[np.ndarray, np.ndarray]:
        """The shares and the frames of the least energy for the stresses of the ``fields``."""
        shares, frames = fields.shares.copy(), fields.frames.copy()
        chosen = np.flatnonzero(self.free.ravel())
        weights = np.asarray(weights, dtype=float)
        if not weights.max() > 0:
            return shares, frames
        law = fields.stiffness[chosen]
        moments, tried = np.zeros((len(chosen), 6, 6)), []
        for w, m in zip(weights, fields.moments, strict=True):
            if w > 1e-3 * weights.max():
                own = law @ m[chosen] @ law
                moments += w * own
                tried.append(_principal(own))
        size = np.maximum(np.einsum("eii->e", moments), 1e-300)
        moments /= size[:, None, None]
        shares[chosen], frames[chosen], _ = self.architecture.fitted(
            moments, shares[chosen], frames[chosen], tried if len(tried) > 1 else ()
        )
        return shares, frames

    # -- the optimization --------------------------------------------------------------------

    @without_blas_threads
    def run(self, callback=None) -> ArchitectedDesign:
        """Optimize; ``callback(iteration, density, value)`` follows the iterations and stops
        them there when it returns True."""
        t0 = time.perf_counter()
        x, n = self._start(), self.part.n_elements
        shares, frames = np.full((n, 3), 1.0 / 3.0), np.tile(np.eye(3), (n, 1, 1))
        history = {k: [] for k in ("iteration", "objective", "fraction", "compliance",
                                   "frequency", "excess", "change")}  # fmt: skip
        steps, fields, scale, weights, converged, it = None, None, None, None, False, 0
        for it in range(1, self.iterations + 1):
            checkpoint()
            rho, slope = self.physical(x, 0.0)
            start = None if fields is None else fields.state
            fields, out = self.solve_with(rho, shares, frames, start)
            state = fields.state
            value = self.value(state, out["fraction"])
            scale, f0, df0, values, slopes, raised = self._functions(state, out, scale)
            if steps is None:
                steps = _Steps(x.size, len(values), raised, self.move)
            worst = float(max(values[raised:]))
            log.debug("architecture %d: %s %.6g, worst limit %+.2e, iterations %s", it,
                      self.objective, value, worst, state.iterations)  # fmt: skip
            new, kept, fields = steps.next(
                x, f0, self.backward(df0, slope), values,
                [self.backward(s, slope) for s in slopes], fields, self.objective != "mass",
            )  # fmt: skip
            if kept:
                compliance = float(self.weights @ state.compliances) if self.weights.size else 0.0
                frequency = float(state.frequencies[0]) if self.vibrates else 0.0
                change = float(np.abs(new - x).max())
                for key, one in (("iteration", it), ("objective", value),
                                 ("fraction", out["fraction"]), ("compliance", compliance),
                                 ("frequency", frequency), ("excess", worst),
                                 ("change", change)):  # fmt: skip
                    history[key].append(one)
            if callback is not None and callback(it, rho, value) is True:
                break
            recent = history["objective"][-10:]
            if (len(recent) == 10 and np.ptp(recent) <= self.tolerance * abs(value)
                    and kept and worst <= 1e-3):  # fmt: skip
                converged = True
                break
            shares, frames = fields.shares, fields.frames
            if kept:
                now = self._shares_of_fields(out, scale, steps.mma.multipliers, raised)
                now = now / max(float(np.sum(now)), 1e-300)
                weights = now if weights is None else SETTLED * weights + (1.0 - SETTLED) * now
                shares, frames = self._refitted(fields, weights)
            x = new
        x = steps.last["functions"][0]
        fields = steps.last["state"]
        rho, _ = self.physical(x, 0.0)
        fields, _ = self.solve_with(rho, fields.shares, fields.frames, fields.state, (1e-8, 1e-8))
        return ArchitectedDesign(self, rho, fields.shares.reshape(*self.part.shape, 3),
                                 fields.frames.reshape(*self.part.shape, 3, 3), fields.state,
                                 history=history, iterations=it, converged=converged,
                                 time_s=time.perf_counter() - t0)  # fmt: skip


class HomogenizedDesign:
    """What the designs of parts of homogenized voxels have in common: their ``optimization``, the
    ``density`` of the voxels (the share of material of each) and the ``state`` of the part
    solved."""

    @property
    def part(self) -> SolidPart:
        return self.optimization.part

    @property
    def fraction(self) -> float:
        """The share of the part, void zones apart, that is material."""
        return float(self.density.sum() / self.part.inside.sum())

    @property
    def mass(self) -> float:
        """The mass of the part (its volume without a density), without those it carries."""
        return self.fraction * self.optimization.full_mass

    @property
    def value(self) -> float:
        """The objective."""
        return self.optimization.value(self.state, self.fraction)

    @property
    def compliances(self) -> dict:
        """The work of the loads of each case."""
        return dict(zip(self.part.case_names, self.state.compliances.tolist(), strict=True))

    @property
    def frequencies(self) -> np.ndarray:
        return self.state.frequencies

    @property
    def excess(self) -> float:
        """The worst of the limits, relative: negative or zero when all are met."""
        return self.optimization.excess(self.state, self.density)

    def certify(self, **options) -> SolidPartBound:
        """The bound of every design (:meth:`~morphogen.optimization.solid_parts.
        SolidPartOptimization.bound`), kept in ``bound``."""
        self.bound = self.optimization.bound(**options)
        return self.bound

    @property
    def distance(self) -> float | None:
        """How far the objective is from the bound, relative (:meth:`~morphogen.optimization.
        solid_parts.SolidPartBound.distance`; None before :meth:`certify`)."""
        return None if self.bound is None else self.bound.distance(self.value)

    def summary(self) -> dict:
        """The settings and the results, for a report."""
        out = {
            "grid": self.part.shape,
            "optimization": self.optimization.settings(),
            "iterations": self.iterations,
            "converged": self.converged,
            "time_s": round(self.time_s, 2),
            "objective": self.value,
            "fraction": self.fraction,
            "mass" if self.part.density > 0 else "volume": self.mass,
            "compliances": self.compliances,
            "frequencies": self.frequencies.tolist(),
            "excess": self.excess,
        }
        if self.bound is not None:
            out["bound"] = {"value": self.bound.value, "possible": self.bound.possible,
                            "relaxed": self.bound.relaxed, "gap": self.bound.gap,
                            "iterations": self.bound.iterations,
                            "distance": self.distance}  # fmt: skip
        return out


@dataclass
class ArchitectedDesign(HomogenizedDesign):
    """A design of :class:`ArchitectedOptimization`: on the voxels of its part, the ``density``,
    the ``shares`` of the three families (... x 3) and their ``frames`` (... x 3 x 3, the normals of
    the walls or the axes of the struts in columns), solved in ``state`` as homogeneous voxels; the
    ``history`` of the iterations."""

    optimization: ArchitectedOptimization = field(repr=False)
    density: np.ndarray = field(repr=False)
    shares: np.ndarray = field(repr=False)
    frames: np.ndarray = field(repr=False)
    state: SolidPartState = field(repr=False)
    history: dict = field(default_factory=dict, repr=False)
    iterations: int = 0
    converged: bool = False
    time_s: float = 0.0
    #: What no design on this grid can do better than (:meth:`certify`)
    bound: SolidPartBound | None = None

    def draw(self, **options):
        """Its walls or its struts, drawn (:func:`morphogen.optimization.solid_parts.drawing.
        draw`)."""
        from morphogen.optimization.solid_parts.drawing import draw

        return draw(self, **options)

    def fields(self) -> dict[str, np.ndarray]:
        """The fields of the voxels: the ``density``, and the largest share of the three families
        (``share``)."""
        share = np.where(self.density > 0.01, self.shares.max(axis=-1), 0.0)
        return {"density": self.density, "share": share}
