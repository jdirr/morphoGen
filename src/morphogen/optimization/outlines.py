"""Cells that keep their properties when they are made thinner or thicker than drawn.

A process moves the outline of a cell: struts come out thicker or thinner by about the same
distance everywhere. An optimized cell, whose members are as thin as its grid lets them be,
may lose its stiffness, or its negative Poisson's ratio, with a fraction of a voxel.

**The three outlines** (Sigmund 2009; Wang, Lazarov & Sigmund 2011). The densities of a
design are its variables filtered over a ball of radius ``R``, and projected about a
threshold ``eta``. Against a straight edge, the filtered density at the distance ``x`` of the
edge is the share ``F(x / R)`` of the weights of the ball beyond it: a threshold ``eta_t =
1/2 - int_0^t g / int_-R^R g``, ``g`` the weights of the ball over the planes parallel to the
edge, moves the outline by ``t`` (:func:`outline_threshold`)::

    g(x) = R s - x^2 log((R + s) / |x|),  s = sqrt(R^2 - x^2)     in the plane,
    g(x) = pi (R - |x|)^2 (R + 2 |x|) / 3                         in space.

With ``CellOptimization(..., outline_tolerance=t)`` (in voxels; method ``mma``) each iteration
computes the cell with its outline thinner by ``t``, as drawn and thicker by ``t``, and
lowers the worst of the three objectives, by the soft maximum ``m + (s / P) log mean
exp(P (f_i - m) / s)`` (``P = 20``); the volume fraction is that of the cell as drawn, and the
constraints of the objective (the least stiffness of an auxetic cell, the largest
conductivities) hold for all three. Members thinner than ``2 t`` vanish from the first
outline, and gaps narrower than ``2 t`` close in the last: the design does without them.

**The check** (:func:`moved_outlines`) owes nothing to the filter: the cell drawn on a finer
grid, its outline moved by true distances (an Euclidean distance transform, periodic), is
computed again with true voids. It serves any design, and gives the ``outlines`` of those
made here (4 voxels for one in the plane, 2 in space).
"""

from __future__ import annotations

import math
import time

import numpy as np

from morphogen.homogenization.materials import Material
from morphogen.optimization.cell import PeriodicCell
from morphogen.optimization.filters import (
    DensityFilter,
    Symmetry,
    heaviside,
    heaviside_derivative,
)
from morphogen.optimization.mma import MMA

#: The sharpness of the soft maximum of the objectives of the outlines
SHARPNESS = 20.0


def outline_threshold(radius: float, offset: float, dims: int = 3) -> float:
    """The threshold of the filtered densities (linear-hat filter of ``radius``) whose
    outline is that of the threshold 1/2 moved outwards by ``offset`` (negative: inwards),
    for a straight edge (see the module)."""
    r, t = float(radius), abs(float(offset))
    if not t < r:
        raise ValueError("outline_threshold: an offset below the radius of the filter")
    if dims == 3:  # the integral of g from 0 to x over that from -R to R
        x = t / r
        share = x - x**3 + 0.5 * x**4
    else:
        nodes, weights = np.polynomial.legendre.leggauss(64)

        def integral(b):  # x = b u^2 softens the ends of the integrand
            u = 0.5 * (nodes + 1.0)
            x = b * u * u
            s = np.sqrt(np.maximum(1.0 - x * x, 0.0))
            g = s - x * x * np.log((1.0 + s) / np.maximum(x, 1e-300))
            return float(np.sum(0.5 * weights * 2.0 * b * u * g))

        share = integral(t / r) / (2.0 * integral(1.0))
    return 0.5 - math.copysign(share, offset)


def moved_outline(design, offset: float, factor: int = 3) -> np.ndarray:
    """The cell of a design drawn ``factor`` times finer, its outline moved outwards by
    ``offset`` voxels of the design (negative: inwards): solid voxels True."""
    from scipy.ndimage import distance_transform_edt

    f = int(factor)
    if f < 1:
        raise ValueError("factor: a positive integer")
    shape = design.density.shape
    fine = tuple(n * f if n > 1 else 1 for n in shape)
    solid = design.to_microstructure().voxelize(shape=fine).data > 0
    if offset == 0 or solid.all() or not solid.any():
        return solid
    margin = math.ceil(abs(offset) * f) + 2
    pad = [(margin, margin) if n > 1 else (0, 0) for n in fine]
    wide = np.pad(solid, pad, mode="wrap")
    spacing = [1.0 / f if n > 1 else 1e6 for n in fine]
    depth = distance_transform_edt(wide, sampling=spacing)
    gap = distance_transform_edt(~wide, sampling=spacing)
    signed = np.where(wide, 0.5 / f - depth, gap - 0.5 / f)  # the distance to the outline
    inner = tuple(slice(a, n - b) for (a, b), n in zip(pad, wide.shape, strict=True))
    return (signed < offset)[inner]


def moved_outlines(design, offsets=(-1.0, -0.5, 0.0, 0.5, 1.0), *, factor: int = 3,
                   tol: float = 1e-6) -> list[dict]:  # fmt: skip
    """The properties of a design (:class:`~morphogen.optimization.topology.CellDesign`)
    whose outline is moved by each of ``offsets`` (voxels of the design, outwards), on a grid
    ``factor`` times finer: ``offset``, ``volume_fraction``, ``tensor`` and ``properties``."""
    from morphogen.optimization.topology import THERMAL, tensor_properties

    settings = design.settings
    thermal = settings.get("objective") in THERMAL
    material = Material.from_config(
        settings.get("material", {"young": 1.0, "poisson": 0.3, "conductivity": 1.0})
    )
    voxel = float(settings.get("voxel_size", 1.0)) / int(factor)
    out = []
    for offset in offsets:
        solid = moved_outline(design, float(offset), factor)
        cell = PeriodicCell(solid.shape, (voxel,) * 3, material=material, tol=tol,
                            physics="thermal" if thermal else "elastic")  # fmt: skip
        tensor, _ = cell.solve(solid.astype(float))
        out.append({
            "offset": float(offset),
            "volume_fraction": float(solid.mean()),
            "tensor": tensor,
            "properties": tensor_properties(tensor, planar=design.planar),
        })  # fmt: skip
    return out


def optimize_outlines(problem, rng, callback=None):
    """The design of a :class:`~morphogen.optimization.topology.CellOptimization` with an
    ``outline_tolerance`` (see the module); its :meth:`run` calls it."""
    from morphogen.optimization.topology import CellDesign

    start = time.perf_counter()
    o, shape = problem, problem.shape
    n = int(np.prod(shape))
    dims = 2 if o.planar else 3
    offsets = (-o.outline_tolerance, 0.0, o.outline_tolerance)
    thresholds = [outline_threshold(o.filter_radius, t, dims) for t in offsets]
    voxel = (o.voxel_size,) * 3
    cells = [
        PeriodicCell(shape, voxel, physics=o.physics, material=o.material, cases=o.cases,
                     tol=o.solver_tol)
        for _ in offsets
    ]  # fmt: skip
    filt, sym = DensityFilter(shape, o.filter_radius), Symmetry(shape, o.symmetry)
    p, eps = o.penalty, o.eps
    x = o._hold(sym(o.initial_design(rng)))
    free = o._hold(np.ones(shape), 0.0, 0.0)  # 0 where a voxel is held
    mma = MMA(n, 1 + 3 * o.extra_constraints(), 0.0, 1.0, move=o.move)
    # a cell given as the start stays itself: a soft projection would melt its outlines
    beta = 1.0 if isinstance(o.initial, str) else min(8.0, o.projection)
    hist = {k: [] for k in ("iteration", "objective", "volume", "change", "beta",
                            "solver_iterations", "thinner", "drawn", "thicker")}  # fmt: skip
    scale = span = None
    converged, it, value = False, 0, math.nan

    def outline(filtered, eta):
        return o._hold(heaviside(filtered, beta, eta))

    for it in range(1, o.iterations + 1):
        filtered = filt(x)
        before = sum(c.iterations for c in cells)
        values, slopes, cons, grads, volume = [], [], [], [], 0.0
        for cell, eta, offset in zip(cells, thresholds, offsets, strict=True):
            density = outline(filtered, eta)
            dproj = free * heaviside_derivative(filtered, beta, eta)
            ds = (1.0 - eps) * p * np.maximum(density, 1e-12) ** (p - 1) * dproj

            def to_design(g, factor):
                return sym(filt.transpose(np.reshape(g, shape) * factor)).ravel()

            tensor, energies = cell.solve(eps + (1.0 - eps) * density**p)
            v, g, extra = o.objective_value(tensor, cell, energies, it)
            values.append(float(v))
            slopes.append(to_design(g, ds))
            cons += [c for c, _ in extra]
            grads += [to_design(g, ds) for _, g in extra]
            if offset == 0.0:
                volume = float(density.mean())
                cons.append(volume / o.volume_fraction - 1.0)
                grads.append(to_design(np.full(shape, 1.0 / n), dproj) / o.volume_fraction)
                drawn = tensor
        values = np.array(values)
        worst = values.max()
        if span is None:  # a ratio is compared with 1, the others with their first value
            span = 1.0 if o.objective == "poisson_ratio" else max(np.abs(values).max(), 1e-12)
        weights = np.exp(SHARPNESS * (values - worst) / span)
        value = float(worst + span / SHARPNESS * math.log(weights.mean()))
        weights /= weights.sum()
        if scale is None:
            scale = 10.0 / max(abs(value), 0.1 * span)
        g_x = sum(w * s for w, s in zip(weights, slopes, strict=True))
        new = mma.update(x.ravel(), scale * value, scale * g_x, cons, np.array(grads))
        new = sym(np.clip(new.reshape(shape), 0.0, 1.0))
        change = float(np.max(np.abs(new - x)))
        x = new
        for key, item in (
            ("iteration", it), ("objective", value), ("volume", volume), ("change", change),
            ("beta", beta), ("solver_iterations", sum(c.iterations for c in cells) - before),
            ("thinner", float(values[0])), ("drawn", float(values[1])),
            ("thicker", float(values[2])),
        ):  # fmt: skip
            hist[key].append(item)
        if callback is not None and callback(it, outline(filtered, 0.5), value) is True:
            break
        sharp = beta >= o.projection
        if change < o.tolerance and sharp:
            converged = True
            break
        if not sharp and (change < o.tolerance or it % 40 == 0):
            beta = min(2.0 * beta, o.projection)
            mma.reset()
    filtered = filt(x)
    density = outline(filtered, 0.5)
    binary = (density > 0.5).astype(float)
    exact = PeriodicCell(shape, voxel, physics=o.physics, material=o.material, tol=1e-6)
    design = CellDesign(
        density=density,
        design=x,
        tensor=drawn,
        binary_tensor=exact.solve(binary)[0],
        objective=value,
        volume_fraction=float(density.mean()),
        binary_fraction=float(binary.mean()),
        iterations=it,
        converged=converged,
        history=hist,
        settings=o.settings(),
    )
    design.outlines = moved_outlines(design, offsets, factor=4 if o.planar else 2)
    design.time_s = time.perf_counter() - start
    return design


__all__ = [
    "SHARPNESS",
    "moved_outline",
    "moved_outlines",
    "optimize_outlines",
    "outline_threshold",
]
