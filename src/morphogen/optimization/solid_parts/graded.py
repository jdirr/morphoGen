"""Graded parts: parts designed for their stiffness whose voxels hold the cells of a family, each
of its own density (:class:`GradedPartOptimization`).

**Why.** A part may have to be porous: for a fluid or a tissue to go through it, for a skin to be
held by something, or because one architecture is the only one that the process makes. Its cells
need not be the same everywhere: where the part bears more, they are denser. This module is the
elastic counterpart of the ``graded`` cells of :mod:`morphogen.optimization.heat`. It seeks no
stiffer part than the solid and void ones of :mod:`~morphogen.optimization.solid_parts.optimizer`
or the walls of :mod:`~morphogen.optimization.solid_parts.architecture`: no cell of a family is as
stiff in every direction as they are in the one that matters.

**The cells** are those of a :class:`~morphogen.optimization.family.CellFamily`, or its
:class:`~morphogen.optimization.family.DensityLaw`: the stiffness ``C(ρ)`` homogenized at some
densities and interpolated, their axes those of the part. The stiffness of a family is not that of
an interpolation scheme: every density of the design is that of a cell, and nothing is penalized.

**The design** has two fields, each filtered: the density ``ρ`` of the cells, from the least of the
family to 1, and with ``layout`` the presence ``χ`` of a cell in the voxel, projected as the
densities of a solid and void design. The stiffness of a voxel is ``χ³ C(ρ)`` (``penalty``) and its
mass ``χ ρ``. Below the least density of its cells a family has nothing to offer but the void,
which only the layout can tell.

**Two stages.** When the projection is sharp, the voxels whose presence is above one half keep their
cell, those that the supports do not hold are taken away, and the others are void, for good. The
densities of the cells that stay are then optimized again under the same limits, so that the design
that comes out meets them with a layout that is no longer an approximation.

**The bound** is that of every design of the grid (:meth:`~morphogen.optimization.solid_parts.
optimizer.SolidPartOptimization.bound`), for voxels as stiff as their share of the solid: no cell is
stiffer than that (Voigt), which is checked of the law.

**What the numbers mean.** The part is homogenized: its cells are much smaller than itself. Where a
part is three cells thick they are not. :meth:`GradedPartDesign.resolve` draws the cells at a size
and solves the drawing, every strut of it, for the distance between the two.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from morphogen.homogenization.materials import Material
from morphogen.optimization.family import CellFamily, DensityLaw, filled
from morphogen.optimization.multigrid import _brick_law
from morphogen.optimization.solid_parts.architecture import HomogenizedDesign, _Bricks
from morphogen.optimization.solid_parts.optimizer import (
    GENTLE,
    ROUGH,
    SHARPEN,
    SolidPartBound,
    SolidPartOptimization,
    _least,
    _Steps,
    _vibrating,
)
from morphogen.optimization.solid_parts.part import SolidPart, SolidPartState
from morphogen.settings import without_blas_threads
from morphogen.stopping import checkpoint

__all__ = ["GradedPartDesign", "GradedPartOptimization"]

log = logging.getLogger("morphogen")

#: The stiffness of an empty voxel over that of the solid, while the layout is sought
VOID = 1e-5
#: How far the last sample of a law may be from an isotropic solid of the Poisson's ratio of the
#: part, relative
SAME = 5e-3


def _law_of(cells, samples: int, young: float, poisson: float) -> tuple[DensityLaw, float]:
    """The law of the stiffness of a family, and what it is multiplied by for a solid of
    ``young`` and ``poisson``."""
    solid = _brick_law(1.0, poisson)
    if isinstance(cells, CellFamily):
        material = Material(young=1.0, poisson=poisson)
        law = cells.law(samples, physics="elastic", material=material)
    elif isinstance(cells, DensityLaw):
        law = cells
    else:
        raise ValueError("cells: a CellFamily or its DensityLaw")
    if law.stiffness is None or law.max_density < 1.0 - 1e-6:
        raise ValueError("cells: a law with the stiffness of the cells, up to that of their solid "
                         "(density 1)")  # fmt: skip
    last = law.stiffness[-1]
    scale = float(last[3, 3] / solid[3, 3])
    if np.abs(last - scale * solid).max() > SAME * scale * solid[0, 0]:
        raise ValueError(f"cells: a law made of an isotropic solid of Poisson's ratio {poisson:g}, "
                         "that of the part")  # fmt: skip
    over = [np.linalg.eigvalsh(rho * last - c)[0]
            for rho, c in zip(law.densities, law.stiffness, strict=True)]  # fmt: skip
    if min(over) < -SAME * last[0, 0]:
        raise ValueError("cells: a law stiffer than its share of the solid")
    return law, young / scale


@dataclass
class _Stage:
    """Where a stage of the optimization ended: its variables, the sharpness, and the state."""

    x: np.ndarray
    beta: float
    state: SolidPartState
    converged: bool


class GradedPartOptimization(SolidPartOptimization):
    """The design of a ``part`` whose voxels hold the ``cells`` of a family (a
    :class:`~morphogen.optimization.family.CellFamily`, its law homogenized at ``samples``
    densities, or its :class:`~morphogen.optimization.family.DensityLaw`, for the Poisson's ratio
    of the part), for an ``objective`` under ``limits`` (see the module); the options are those of
    :class:`~morphogen.optimization.solid_parts.optimizer.SolidPartOptimization` but for the
    stresses, which a homogenized cell does not tell.

    ``layout``: whether a voxel may be void (else every voxel to design holds a cell);
    ``filter_radius``: that of both fields, also how fast the densities change: cells that are to
    be drawn at a size change little across themselves when it is about that size; ``finish``: the
    iterations of the densities once the layout is fixed, at the most."""

    def __init__(self, part: SolidPart, objective: str = "compliance", *, limits: dict, cells,
                 samples: int = 9, layout: bool = True, weights: dict | None = None,
                 penalty: float = 3.0, filter_radius: float | None = None,
                 projection: float = 32.0, symmetry: str = "", modes: int = 4,
                 iterations: int = 200, finish: int = 50, tolerance: float = 1e-3,
                 move: float = 0.2):  # fmt: skip
        if "stress" in limits:
            raise ValueError("limits: no stress with graded cells (that of their walls is not that "
                             "of the homogenized part)")  # fmt: skip
        super().__init__(part, objective, limits=limits, weights=weights, penalty=penalty,
                         filter_radius=filter_radius, projection=projection if layout else 0.0,
                         symmetry=symmetry, modes=modes, iterations=iterations,
                         tolerance=tolerance, move=move)  # fmt: skip
        if int(finish) < 1:
            raise ValueError("finish: one iteration at least")
        self.layout, self.finish = bool(layout), int(finish)
        self.family = cells if isinstance(cells, CellFamily) else None
        self.law, self._scale = _law_of(cells, int(samples), part.young, part.poisson)
        #: The least density of the cells
        self.least = self.law.min_density
        fixed, free = int(part.solid.sum()), int(self.free.sum())
        if not layout and self.fraction is not None:
            lightest = (fixed + self.least * free) / (fixed + free)
            if lightest >= self.fraction:
                raise ValueError(f"limits: the lightest cells everywhere are {lightest:.4g} of the "
                                 f"part, and {self.fraction:.4g} is allowed: give it a layout, or "
                                 "thinner cells")  # fmt: skip
        self._bricks = _Bricks(part)
        self._full = _brick_law(part.young, part.poisson)

    def settings(self) -> dict:
        out = super().settings()
        del out["apart"]
        if not self.layout:
            del out["penalty"], out["projection"]
        return {**out, "cells": self.law.name, "layout": self.layout, "finish": self.finish,
                "densities": [self.least, self.law.max_density]}  # fmt: skip

    # -- the cells ---------------------------------------------------------------------------

    def cells(self, x, beta: float, kept=None):
        """The presence and the density of the cells of the voxels (nx x ny x nz each) for the
        variables ``x`` (the presence, then the density, one each per voxel to design; the density
        alone when the layout is given, ``kept``), and the slope of the projection."""
        shape, free = self.part.shape, int(self.free.sum())
        inside = self.part.inside
        if kept is None:
            present, slope = self.physical(x[:free], beta)
            x = x[free:]
        else:
            present, slope = np.asarray(kept, dtype=float), np.zeros(shape)
        grade, _ = self.physical(x, 0.0)
        return present, np.where(inside, self.least + (1.0 - self.least) * grade, 0.0), slope

    def stiffness(self, present, density, sought: bool = True):
        """The stiffness of the voxels (N x 6 x 6) and its derivatives with the presence and with
        the density of their cells; ``sought``: with what is left to the empty ones while the
        layout is sought."""
        part = self.part
        chi, rho = np.asarray(present, dtype=float).ravel(), np.asarray(density).ravel()
        solid = part.solid.ravel()
        own = part.inside.ravel() & ~solid & (chi > 0.0)
        law, by_presence, by_density = np.zeros((3, rho.size, 6, 6))
        c = self._scale * self.law.stiffness_at(rho[own])
        d = self._scale * self.law.stiffness_at(rho[own], slope=True)
        power = (chi[own] ** self.penalty)[:, None, None]
        law[own], by_density[own] = power * c, power * d
        by_presence[own] = self.penalty * (chi[own] ** (self.penalty - 1.0))[:, None, None] * c
        if sought:
            law[part.inside.ravel()] += VOID * self._full
        law[solid] = self._full
        return law, by_presence, by_density

    def solve_with(self, present, density, start=None, tolerance=ROUGH, sought: bool = True):
        """The part of these cells solved, and the values and the gradients of the responses with
        the presence and the density of the cells (2 N), as :meth:`~morphogen.optimization.
        solid_parts.SolidPartOptimization.analyse` gives them."""
        part = self.part
        chi, rho = np.asarray(present, dtype=float).ravel(), np.asarray(density).ravel()
        n = rho.size
        laws = self.stiffness(present, density, sought)
        there = np.flatnonzero(laws[0][:, 3, 3] > 0.0)
        elements, modes = np.zeros((n, 24, 24)), np.zeros((n, 9, 24))
        elements[there], modes[there] = self._bricks.matrices(laws[0][there])
        heavy, d_heavy = (_vibrating(chi) if sought and self.layout
                          else (chi, np.ones_like(chi)))  # fmt: skip
        heavy, d_heavy = heavy * part.inside.ravel(), d_heavy * part.inside.ravel()
        state = part.solve(elements, heavy * rho, modes=self.modes if self.vibrates else 0,
                           start=start, tolerance=tolerance[0],
                           mode_tolerance=tolerance[1])  # fmt: skip
        fields = [state.displacements[..., c] for c in range(len(part.case_names))]
        fields += [state.shapes[..., m] for m in range(len(state.frequencies))]
        softer = np.zeros((len(fields), 2 * n))
        for k, u in enumerate(fields):
            moments = self._bricks.moments(u, modes)
            softer[k] = np.concatenate([np.einsum("eij,eij->e", d, moments) for d in laws[1:]])
        weight = np.concatenate([d_heavy * rho, heavy])  # the derivatives of the masses
        cases = len(part.case_names)
        gradients = -softer[:cases]
        if part.density > 0:
            for c in np.flatnonzero(np.any(part.accelerations, axis=0)):
                work = part.spread(state.displacements[..., c] @ part.accelerations[:, c])
                gradients[c] += 2.0 * part.density * part.voxel * np.tile(work, 2) * weight
        count = part.inside.sum()
        out = {"compliances": (state.compliances, gradients),
               "fraction": float((chi * rho).sum() / count),
               "material": np.concatenate([rho, chi]) / count}  # fmt: skip
        if self.vibrates:
            values = (2.0 * np.pi * state.frequencies) ** 2
            moving = np.tile(part.mass_energies(state.shapes), (2, 1)) * weight[:, None]
            out["eigenvalues"] = (values, softer[cases:] - values[:, None] * moving.T)
        return state, out

    # -- the optimization --------------------------------------------------------------------

    def _first(self) -> np.ndarray:
        """Everywhere the same: the presence and the density share the material allowed."""
        fill, high = self._start(), 1.0 - self.least
        if not self.layout:
            return np.clip((fill - self.least) / high, 0.0, 1.0)
        rho = np.maximum(self.least, np.sqrt(fill))
        return np.concatenate([np.minimum(fill / rho, 1.0), (rho - self.least) / high])

    @without_blas_threads
    def run(self, callback=None) -> GradedPartDesign:
        """Optimize; ``callback(iteration, density, value)`` follows the iterations and stops
        them there when it returns True."""
        t0 = time.perf_counter()
        history = {k: [] for k in ("iteration", "objective", "fraction", "compliance", "frequency",
                                   "excess", "change", "beta")}  # fmt: skip
        kept, x, state = None, self._first(), None
        if not self.layout:
            kept = self.part.inside
        else:
            stage = self._stage(x, None, None, self.iterations, history, callback)
            present, density, _ = self.cells(stage.x, stage.beta)
            kept = self._kept(self.physical(stage.x[: self.free.sum()], 0.0)[0], present)
            x, state = stage.x[self.free.sum() :], stage.state
        relaxed = history["objective"][-1] if self.layout else None
        limit = self.finish if self.layout else self.iterations
        stage = self._stage(x, kept, state, limit, history, callback)
        present, density, _ = self.cells(stage.x, 0.0, kept)
        density = np.where(kept, density, 0.0)
        state, _ = self.solve_with(present, density, stage.state, (1e-8, 1e-8), sought=False)
        return GradedPartDesign(self, kept, density, state, relaxed=relaxed, history=history,
                                iterations=history["iteration"][-1], converged=stage.converged,
                                time_s=time.perf_counter() - t0)  # fmt: skip

    def _stage(self, x, kept, state, limit: int, history, callback) -> _Stage:
        """The iterations of the two fields, or of the densities of a layout ``kept``."""
        sought = kept is None
        beta = 1.0 if sought and self.projection > 0 else 0.0
        move = self.move
        steps, scale, since, converged, ended = None, None, 0, False, False
        before = history["iteration"][-1] if history["iteration"] else 0
        first = len(history["objective"])
        for it in range(before + 1, before + limit + 1):
            checkpoint()
            present, density, slope = self.cells(x, beta, kept)
            state, out = self.solve_with(present, density, state, sought=sought)
            value = self.value(state, out["fraction"])
            scale, f0, df0, values, slopes, raised = self._functions(state, out, scale)
            if steps is None:
                steps = _Steps(x.size, len(values), raised, move)
            worst = float(max(values[raised:]))
            log.debug("graded %d: %s %.6g, worst limit %+.2e, beta %g, iterations %s", it,
                      self.objective, value, worst, beta, state.iterations)  # fmt: skip
            around = np.where(self.free, 1.0 - self.least, 0.0)

            def back(g, slope=slope, around=around):
                n = len(g) // 2
                graded = self.backward(g[n:], around)
                return np.concatenate([self.backward(g[:n], slope), graded]) if sought else graded

            new, good, state = steps.next(x, f0, back(df0), values, [back(s) for s in slopes],
                                          state, self.objective != "mass")  # fmt: skip
            change = float(np.abs(new - x).max())
            x = new
            since += 1
            if good:
                compliance = float(self.weights @ state.compliances) if self.weights.size else 0.0
                frequency = float(state.frequencies[0]) if self.vibrates else 0.0
                for key, one in (("iteration", it), ("objective", value),
                                 ("fraction", out["fraction"]), ("compliance", compliance),
                                 ("frequency", frequency), ("excess", worst), ("change", change),
                                 ("beta", beta)):  # fmt: skip
                    history[key].append(one)
            ended = callback is not None and callback(it, present * density, value) is True
            recent = history["objective"][first:][-10:]
            settled = since >= 10 and len(recent) == 10 and (
                np.ptp(recent) <= self.tolerance * abs(value)
            )  # fmt: skip
            sharp = beta == 0.0 or beta >= self.projection
            converged = bool(settled and sharp and good and worst <= 1e-3)
            if ended or converged:
                break
            if not sharp and ((settled and worst < 1e-2) or since >= SHARPEN):
                beta = min(2.0 * beta, self.projection)
                steps.sharpened(move * min(1.0, GENTLE / beta))
                since = 0
        return _Stage(steps.last["functions"][0], beta, steps.last["state"], converged)

    def _kept(self, rho, present) -> np.ndarray:
        """The layout: the voxels whose presence is above one half, or as few more as hold what is
        solid, or fewer when the lightest cells would pass the mass allowed."""
        solid, most = self.part.solid, int(self.free.sum())
        _, layout, _ = self._ranked(rho)
        count = int((present[self.free] >= 0.5).sum())
        if not layout(count)[solid].all():
            count = _least(lambda n: layout(n)[solid].all(), count, most)
        if self.fraction is not None:
            allowed = 0.98 * self.fraction * self.part.inside.sum()

            def lightest(n: int) -> float:
                return solid.sum() + self.least * (layout(n) & ~solid).sum()

            if lightest(count) > allowed:
                fewer = max(_least(lambda n: lightest(n) > allowed, 0, count) - 1, 0)
                if not layout(fewer)[solid].all():
                    raise RuntimeError("the lightest cells that join what is solid to the supports "
                                       "pass the mass allowed: a family with thinner cells, or a "
                                       "larger mass")  # fmt: skip
                count = fewer
        return layout(count)


@dataclass
class GradedPartDesign(HomogenizedDesign):
    """A design of :class:`GradedPartOptimization`: on the voxels of its part, the ``layout`` (a
    cell or a solid, or the void), the ``density`` (1 in the solid zones, 0 in the void), solved in
    ``state`` as homogeneous voxels; the objective ``relaxed`` before the layout was fixed (None
    without one); the ``history`` of the iterations of the two stages."""

    optimization: GradedPartOptimization = field(repr=False)
    layout: np.ndarray = field(repr=False)
    density: np.ndarray = field(repr=False)
    state: SolidPartState = field(repr=False)
    relaxed: float | None = None
    history: dict = field(default_factory=dict, repr=False)
    iterations: int = 0
    converged: bool = False
    time_s: float = 0.0
    #: What no design on this grid can do better than (:meth:`certify`)
    bound: SolidPartBound | None = None
    #: The drawings solved (:meth:`resolve`)
    resolved: list = field(default_factory=list)

    def summary(self) -> dict:
        """The settings and the results, for a report."""
        out = super().summary()
        graded = self.density[self.layout & ~self.part.solid]
        out["cells"] = {"share": float(self.layout.sum() / self.part.inside.sum()),
                        "least": float(graded.min(initial=1.0)),
                        "mean": float(graded.mean()) if graded.size else None,
                        "largest": float(graded.max(initial=0.0))}  # fmt: skip
        if self.relaxed is not None:
            out["relaxed"] = self.relaxed
        if self.resolved:
            out["resolved"] = list(self.resolved)
        return out

    def fields(self) -> dict[str, np.ndarray]:
        """The fields of the voxels: the ``density``, and the ``layout``."""
        return {"density": self.density, "layout": self.layout.astype(float)}

    # -- the cells drawn -----------------------------------------------------------------------

    def _fine(self, cell_size: float, voxels: int) -> SolidPart:
        """The part on the voxels of a drawing."""
        times = np.array(self.part.spacing) * int(voxels) / float(cell_size)
        if np.any(np.abs(times - np.rint(times)) > 1e-6 * times) or np.rint(times).min() < 1:
            raise ValueError("cell_size: its voxels are a whole number of times smaller than those "
                             "of the part, along every axis")  # fmt: skip
        if np.ptp(np.rint(times)) > 0:
            raise ValueError("cell_size: a part whose voxels are cubes")
        return self.part.refined(round(times[0]))

    def draw(self, cell_size: float, voxels: int = 16) -> np.ndarray:
        """The cells drawn at the size ``cell_size``, ``voxels`` along each edge, in the box of the
        part: the solid fraction of each voxel, the densities interpolated between the voxels of
        the part so that the walls run on from a cell to the next, and all moved by the one amount
        that gives the drawing the material of the design (a cell across which the density changes
        much does not hold the mean of it); the solid zones are drawn again on these voxels, and
        what bears a load or a mass is as thick as in the design."""
        return self._drawn(self._fine(cell_size, voxels), int(voxels))

    def _drawn(self, fine: SolidPart, voxels: int) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        family = self.optimization.family
        if family is None:
            raise ValueError("draw: the cells of a CellFamily, not of its law alone")
        part, times = self.part, fine.shape[0] // self.part.shape[0]
        places = np.meshgrid(*[(np.arange(n) + 0.5) / times - 0.5 for n in fine.shape],
                             indexing="ij")  # fmt: skip
        cells = self.layout & ~part.solid  # (the solid zones do not thicken those around)
        rho = map_coordinates(filled(self.density, cells), places, order=1, mode="nearest")
        nearest = np.ix_(*[np.arange(n) // times for n in fine.shape])
        inside = self.layout[nearest] & fine.inside
        # the voxels that bear a load or a mass as thick as in the design, the zones as they are
        solid = fine.solid | ((part.solid & (part.zone < 0))[nearest] & fine.inside)
        inside &= ~solid
        wanted = self.density.sum() * times**3 - solid.sum()

        def cells_moved(by: float) -> np.ndarray:
            return np.where(inside, family.drawn(rho + by, voxels), 0.0)

        low, high = -1.0, 1.0
        for _ in range(20):
            middle = 0.5 * (low + high)
            if cells_moved(middle).sum() < wanted:
                low = middle
            else:
                high = middle
        return np.where(solid, 1.0, cells_moved(high))

    def drawing(self, cell_size: float, voxels: int = 16):
        """The cells drawn (:meth:`draw`) as an image of the box of the part, from which
        :func:`~morphogen.mesh.surface.surface_mesh` takes their surface."""
        from morphogen.image import VoxelImage

        cover = self.draw(cell_size, voxels)
        h = float(cell_size) / int(voxels)
        return VoxelImage(cover.astype(np.float32), (h, h, h), self.part.origin, name="fraction")

    def resolve(self, cell_size: float, voxels: int = 16) -> dict:
        """The part solved with its cells drawn (:meth:`draw`), one element per voxel, without the
        pieces of cells cut from the others: its objective, compliances, frequencies and share of
        material, beside those of the homogenized design; also kept in ``resolved``. The voxels
        covered in part have their share of the stiffness of the solid."""
        o = self.optimization
        fine = self._fine(cell_size, voxels)
        cover = self._drawn(fine, int(voxels))
        cover = cover * fine.joined(cover > 0.0)
        if not np.all(cover[fine.solid] > 0.0):
            raise RuntimeError("the cells drawn do not join what is solid to the supports: smaller "
                               "cells, or more voxels")  # fmt: skip
        state = fine.solve(cover.ravel(), cover.ravel(), modes=o.modes if o.vibrates else 0,
                           tolerance=1e-6, mode_tolerance=1e-6)  # fmt: skip
        fraction = float(cover.sum() * fine.voxel / (self.part.inside.sum() * self.part.voxel))
        value = o.value(state, fraction)
        out = {
            "cell_size": float(cell_size),
            "voxels": int(voxels),
            "objective": value,
            "ratio": value / self.value,
            "fraction": fraction,
            "compliances": dict(zip(self.part.case_names, state.compliances.tolist(), strict=True)),
            "frequencies": state.frequencies.tolist(),
        }
        self.resolved.append(out)
        return out
