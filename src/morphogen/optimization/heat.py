"""Parts designed for the conduction of heat: where to put a given volume of a conductor, as
solid or as graded cells, turned along the flux or not, and how far the design is from the best
that any structure can do.

**The problem.** A part (:mod:`morphogen.optimization.heat_parts`: a grid, or the tetrahedra of
a CAD file) receives heat (sources, fluxes) that leaves at one temperature. The design minimizes
its compliance ``C = f · θ``, the heat times the rise of the temperature where it enters, with
at most a ``volume_fraction`` of the part made of the material; the rest conducts ``void`` times
as well.

**The cells** (``cell``), each element of the part holding one:

``solid``
    the material or the void: the topology optimization of a massive part;
``uniform``
    one cell of one ``density``, or the void;
``graded``
    the cells of a family (:class:`~morphogen.optimization.family.CellFamily` or its
    :class:`~morphogen.optimization.family.DensityLaw`), their axes those of the part, their
    density free from one place to another;
``aligned``
    the same, each cell turned so that its best principal direction follows the flux: the
    turn that minimizes the complementary energy ``∫ q · K⁻¹ q`` of the fluxes ``q`` (Pedersen
    1989, Allaire et al. 2019), found again at every iteration;
``walls``
    cells of walls normal to the axes of the part, of independent thicknesses ``w_i``
    (fractions of the cell, :func:`wall_conductivity`), closed forms, no family needed.

With ``layout`` (always for ``solid`` and ``uniform``, by default for the others) an element may
also be void, whatever the least density of its cells. The layout is filtered, projected and
penalized (``χ^penalty``), the grading is filtered; the method of moving asymptotes updates
them. At the end the layout is made void or solid, the elements of the largest values kept up
to the volume, and the part solved again: :attr:`HeatDesign.compliance` is that of this design.

**The bound.** No mixture of the material and the void conducts better, in any direction, than
their arithmetic mean (Wiener 1912). With ``k = k0 + (k1 - k0) ρ`` the problem is convex, and
its minimum is below the compliance of every structure of the same volume, whatever its scale.
:func:`conduction_bound` minimizes it on simplices and certifies the value by duality: the
bound is not the minimum found, but what the dual energy proves of it. No cell reaches the mean
in two directions at once: the bound is met where the flux runs one way in layers along it.

**What the numbers mean.** The compliance of graded cells is that of the homogenized part, of
cells much finer than the part. :meth:`HeatDesign.resolve` draws the cells at a size and solves
the drawing. It draws ``graded``, ``uniform``, ``solid`` and ``walls``, whose neighbours meet
face to face; not ``aligned``: neighbouring cells turned by different angles do not join, and
its compliance tells only what turning them could bring.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from morphogen.optimization.family import CellFamily, DensityLaw
from morphogen.optimization.filters import heaviside, heaviside_derivative
from morphogen.optimization.heat_parts import GridPart, HeatPart, HeatState
from morphogen.optimization.mma import MMA

__all__ = ["CELLS", "ConductionBound", "HeatDesign", "HeatOptimization", "conduction_bound",
           "wall_conductivity"]  # fmt: skip

#: What the elements of a part may hold
CELLS = ("solid", "uniform", "graded", "aligned", "walls")
#: The iterations between two sharpenings of the projection of the layout
SHARPEN = 25
#: The sharpness of the projection beyond which the steps shrink in proportion
GENTLE = 8.0
#: The densities at which the cells of a family are drawn, the others interpolated
SHADES = 101


def wall_conductivity(widths, high: float = 1.0, low: float = 0.0, *, slope: bool = False):
    """The principal conductivities of cells of walls normal to the axes, of thicknesses
    ``widths`` (n x d, fractions of the cell; ``w_i`` that of the wall normal to the axis
    ``i``), of conductivity ``high`` in a void ``low``, and their densities ``1 - Π (1 -
    w_i)``. Along the axis ``i``, the walls normal to the others conduct in parallel, and what
    is between them is the wall ``i`` and the void in series::

        k_i = (1 - p_i) k1 + p_i / (w_i / k1 + (1 - w_i) / k0),     p_i = Π_{j ≠ i} (1 - w_j)

    A flux uniform in each tube along the axis is admissible: ``k_i`` is a lower bound of the
    conductivity of the cell (exact for walls of one direction; against the cells solved in a void
    of 1/1000, at most 15 % below along the thickest walls and 60 % across thick walls joined by
    thin ones), so that a design made with it promises no more than its cells give. Returns ``(k,
    density)``, and with ``slope`` their derivatives ``dk_i / dw_j`` (n x d x d) and ``dρ / dw_j``
    too."""
    w = np.atleast_2d(np.asarray(widths, dtype=float))
    d = w.shape[1]
    if d not in (2, 3) or np.any(w < 0) or np.any(w > 1):
        raise ValueError("widths: two or three fractions of the cell each, in [0, 1]")
    if not 0 <= low < high:
        raise ValueError("0 <= low < high")
    free = 1.0 - w
    # the wall and the void in series (k0 = 0: insulating, but for a full wall)
    if low > 0:
        series = 1.0 / (w / high + free / low)
        d_series = -(series**2) * (1.0 / high - 1.0 / low)
    else:
        series = np.where(w >= 1.0, high, 0.0)
        d_series = np.zeros_like(w)
    others = np.stack([np.prod(np.delete(free, i, axis=1), axis=1) for i in range(d)], axis=1)
    k = (1.0 - others) * high + others * series
    density = 1.0 - np.prod(free, axis=1)
    if not slope:
        return k, density
    dk = np.zeros((len(w), d, d))
    for i in range(d):
        dk[:, i, i] = others[:, i] * d_series[:, i]
        for j in range(d):
            if j != i:
                rest = np.prod(np.delete(free, [i, j], axis=1), axis=1)
                dk[:, i, j] = rest * (high - series[:, i])
    return k, density, dk, others


@dataclass
class ConductionBound:
    """The lower bound of the compliance of every structure of a part (:func:`
    conduction_bound`): its ``value``, certified; the compliance ``relaxed`` of the best
    distribution of ideal mixtures found, which the bound cannot exceed, and its ``density``
    on the elements of the part; the ``iterations``."""

    value: float
    relaxed: float
    density: np.ndarray = field(repr=False)
    iterations: int = 0

    @property
    def gap(self) -> float:
        """What the certificate leaves open: ``relaxed / value - 1``."""
        return self.relaxed / self.value - 1.0


def conduction_bound(part: HeatPart, volume_fraction: float, *, conductivity: float = 1.0,
                     void: float = 1e-3, tolerance: float = 2e-3,
                     iterations: int = 100) -> ConductionBound:  # fmt: skip
    """The bound of the module: no structure of a ``part`` made of a ``volume_fraction`` of a
    material of ``conductivity`` in a void ``void`` times as conducting has a lower compliance
    than its ``value``. The convex problem is solved on the simplices of the part until its
    minimum and the bound are within ``tolerance``, or for ``iterations``: the bound holds
    whenever it stops."""
    if not 0.0 < volume_fraction <= 1.0:
        raise ValueError("volume_fraction: in (0, 1]")
    if not conductivity > 0 or not 0.0 < void < 1.0:
        raise ValueError("conductivity: positive; void: in (0, 1)")
    mesh = part.simplicial
    high, low = float(conductivity), float(void) * float(conductivity)
    unit = np.eye(mesh.dims)
    limit = float(volume_fraction) * mesh.volume
    x = np.full(mesh.n_elements, float(volume_fraction))
    best, relaxed, kept, mean, state = 0.0, math.inf, x, None, None
    done = 0
    for done in range(1, int(iterations) + 1):  # noqa: B007
        state = mesh.solve(low + (high - low) * x, start=None if state is None else state.rise)
        if state.compliance < relaxed:
            relaxed, kept = state.compliance, x
        # the dual energy is concave: the mean of the last fields often proves more
        mean = state.rise if mean is None else 0.8 * mean + 0.2 * state.rise
        for rise in (state.rise, mean):
            best = max(best, mesh.dual(rise, low * unit, high * unit, limit))
        if relaxed <= best * (1.0 + tolerance):
            break
        energy = np.trace(state.gram, axis1=1, axis2=2) / mesh.volumes
        x = _fill(x * energy**0.5, mesh.volumes, limit)
    density = np.bincount(mesh.owner, kept * mesh.volumes) / np.bincount(mesh.owner, mesh.volumes)
    return ConductionBound(best, relaxed, density, done)


def _fill(x, volumes, limit: float) -> np.ndarray:
    """``x`` scaled by the factor that fills the volume ``limit``, cut at 1 (and at 1e-9, so
    that a place left empty may be filled again)."""
    top = float(x.max())
    if not top > 0:
        return np.full(x.size, limit / float(volumes.sum()))
    x = x / top
    low, high = 1e-12, 1e18
    for _ in range(200):
        middle = math.sqrt(low * high)
        if np.clip(middle * x, 1e-9, 1.0) @ volumes > limit:
            high = middle
        else:
            low = middle
        if high <= low * (1.0 + 1e-13):
            break
    return np.clip(low * x, 1e-9, 1.0)


class HeatOptimization:
    """The design of a ``part`` (:class:`~morphogen.optimization.heat_parts.GridPart` or
    :class:`~morphogen.optimization.heat_parts.MeshPart`) with a ``volume_fraction`` of a
    material of ``conductivity`` (see the module), and :meth:`run`.

    ``family``: the :class:`~morphogen.optimization.family.CellFamily` of ``uniform``,
    ``graded`` and ``aligned`` cells, or its :class:`~morphogen.optimization.family.DensityLaw`
    (which cannot be drawn); ``density``: that of ``uniform`` cells; ``widths``: the least and
    the largest thickness of ``walls``; ``filter_radius``: a length of the part (3 elements by
    default); ``projection``: the final sharpness of the layout; ``move``: the largest step of
    a variable; ``tolerance``: the change of the compliance over 10 iterations, relative, at
    which the design is taken as converged once the projection is sharp."""

    def __init__(self, part: HeatPart, volume_fraction: float, *, cell: str = "solid",
                 conductivity: float = 1.0, void: float = 1e-3, family=None,
                 density: float | None = None, widths=(0.05, 1.0), layout: bool | None = None,
                 penalty: float = 3.0, filter_radius: float | None = None,
                 projection: float = 64.0, iterations: int = 300, tolerance: float = 1e-4,
                 move: float = 0.2, law_samples: int = 9):  # fmt: skip
        if cell not in CELLS:
            raise ValueError(f"cell: one of {', '.join(CELLS)}, got {cell!r}")
        if not 0.0 < float(volume_fraction) < 1.0:
            raise ValueError("volume_fraction: between 0 and 1")
        if not float(conductivity) > 0 or not 0.0 < float(void) < 1.0:
            raise ValueError("conductivity: positive; void: in (0, 1)")
        if not float(penalty) >= 1.0 or not 0.0 < float(move) <= 1.0 or int(iterations) < 1:
            raise ValueError("penalty: 1 or more; move: in (0, 1]; iterations: 1 or more")
        self.part = part
        self.volume_fraction = float(volume_fraction)
        self.cell = cell
        self.conductivity, self.void = float(conductivity), float(void)
        self.penalty, self.projection = float(penalty), float(projection)
        self.iterations, self.tolerance = int(iterations), float(tolerance)
        self.move = float(move)
        self.filter_radius = (3.0 * part.element_size if filter_radius is None
                              else float(filter_radius))  # fmt: skip
        always = cell in ("solid", "uniform")
        self.layout = always if layout is None and always else True if layout is None else layout
        if always and not self.layout:
            raise ValueError(f"layout: cells {cell} need one (what else would vary?)")
        self.family, self.law, self.density, self.widths = None, None, None, None
        if cell in ("uniform", "graded", "aligned"):
            self._set_family(family, int(law_samples))
        elif family is not None:
            raise ValueError(f"family: not for cells {cell}")
        if cell == "uniform":
            if density is None:
                raise ValueError("density: that of the uniform cells")
            self.density = float(density)
            self.law.conductivity_at(self.density)  # within the law
            if self.density < self.volume_fraction:
                raise ValueError("density: the volume fraction of the part at least")
        elif density is not None:
            raise ValueError("density: for uniform cells")
        if cell == "walls":
            low, high = (float(v) for v in widths)
            if not 0.0 <= low < high <= 1.0:
                raise ValueError("widths: [least, largest], fractions of the cell in [0, 1]")
            self.widths = (low, high)
        if not self.layout and self._least() > self.volume_fraction:
            raise ValueError(
                f"volume_fraction: {self.volume_fraction:.4g} is less than the least density of "
                f"the cells, {self._least():.4g}: allow a layout, or thinner cells"
            )

    def _set_family(self, family, samples: int) -> None:
        if isinstance(family, CellFamily):
            self.family = family
            from morphogen.homogenization.materials import Material

            solid = Material(young=1.0, poisson=0.3, conductivity=self.conductivity)
            law = family.law(samples, material=solid, void=self.void)
        elif isinstance(family, DensityLaw):
            law = family
        else:
            raise ValueError(f"family: the cells of a design {self.cell!r} (a CellFamily or its "
                             "DensityLaw)")  # fmt: skip
        if law.conductivity is None or law.solid_conductivity is None:
            raise ValueError("family: a law with the conductivity of the cells and of the solid")
        if law.void > self.void * (1.0 + 1e-9):
            raise ValueError(f"family: its void conducts {law.void:g} times as well as the solid, "
                             f"more than that of the part ({self.void:g})")  # fmt: skip
        self.law = law
        self._scale = self.conductivity / law.solid_conductivity

    def _least(self) -> float:
        """The least density of the cells."""
        if self.cell == "walls":
            return 1.0 - (1.0 - self.widths[0]) ** self.part.dims
        return self.law.min_density if self.law is not None else 1.0

    # -- the cells ---------------------------------------------------------------------------

    @property
    def n_grading(self) -> int:
        """The variables of the cell of an element."""
        return {"solid": 0, "uniform": 0, "graded": 1, "aligned": 1}.get(self.cell, self.part.dims)

    def _range(self) -> tuple[float, float]:
        if self.cell == "walls":
            return self.widths
        return self.law.min_density, self.law.max_density

    def cells(self, grading, frames=None):
        """The conductivity (n x d x d) and the density of the cells of a ``grading`` (g x n:
        a density, or the widths of the walls), turned by ``frames`` (n x d x d, the principal
        directions in columns, the best first; for ``aligned`` cells), and their derivatives
        with respect to it (g x n x d x d, g x n)."""
        n, d = self.part.n_elements, self.part.dims
        unit = np.eye(d)
        if self.cell == "solid":
            k = np.broadcast_to(self.conductivity * unit, (n, d, d))
            return k, np.ones(n), np.zeros((0, n, d, d)), np.zeros((0, n))
        if self.cell == "uniform":
            one = self._scale * self.law.conductivity_at(self.density)[:d, :d]
            return (np.broadcast_to(one, (n, d, d)), np.full(n, self.density),
                    np.zeros((0, n, d, d)), np.zeros((0, n)))  # fmt: skip
        if self.cell == "walls":
            k, rho, dk, d_rho = wall_conductivity(
                grading.T, self.conductivity, self.void * self.conductivity, slope=True
            )
            return (k[:, :, None] * unit, rho,
                    np.einsum("nij,ik->jnik", dk, unit), d_rho.T)  # fmt: skip
        rho = grading[0]
        k = self._scale * self.law.conductivity_at(rho)[:, :d, :d]
        dk = self._scale * self.law.conductivity_at(rho, slope=True)[:, :d, :d]
        if self.cell == "aligned":
            values, vectors = np.linalg.eigh(k)
            values, vectors = values[:, ::-1], vectors[:, :, ::-1]  # the best first
            slopes = np.einsum("nai,nab,nbi->ni", vectors, dk, vectors)
            frames = np.broadcast_to(unit, (n, d, d)) if frames is None else frames
            k = np.einsum("nai,ni,nbi->nab", frames, values, frames)
            dk = np.einsum("nai,ni,nbi->nab", frames, slopes, frames)
        return k, rho, dk[None], np.ones((1, n))

    def _frames(self, state: HeatState, smooth) -> np.ndarray:
        """The principal directions of the fluxes about each element, the strongest first."""
        q = state.flux
        d = self.part.dims
        square = (q[:, :, None] * q[:, None, :]).reshape(len(q), -1)
        square = (smooth @ square).reshape(-1, d, d)
        _, vectors = np.linalg.eigh(square)
        return vectors[:, :, ::-1]

    # -- the optimization ----------------------------------------------------------------------

    def settings(self) -> dict:
        out = {"cell": self.cell, "volume_fraction": self.volume_fraction,
               "conductivity": self.conductivity, "void": self.void, "layout": self.layout,
               "penalty": self.penalty, "filter_radius": self.filter_radius,
               "projection": self.projection, "iterations": self.iterations,
               "tolerance": self.tolerance, "move": self.move}  # fmt: skip
        if self.cell == "walls":
            out["widths"] = list(self.widths)
        if self.law is not None:
            out["family"] = self.law.name
            out["densities"] = [self.law.min_density, self.law.max_density]
        if self.density is not None:
            out["density"] = self.density
        return out

    def _start(self) -> np.ndarray:
        """Everywhere the same: the layout at the volume fraction and cells of the middle of
        their range, or without a layout cells of the volume fraction."""
        n, g = self.part.n_elements, self.n_grading
        v = self.volume_fraction
        if not self.layout:
            low, high = self._range()
            rho = v
            if self.cell == "walls":
                rho = 1.0 - (1.0 - v) ** (1.0 / g)  # the width of equal walls
            return np.full((g, n), (rho - low) / (high - low))
        if g == 0:
            fill = v if self.cell == "solid" else v / self.density
            return np.full((1, n), min(fill, 1.0))
        low, high = self._range()
        rho = max(low, min(high, math.sqrt(v)))  # the layout and the cells share the volume
        if self.cell == "walls":
            width = min(max(1.0 - (1.0 - rho) ** (1.0 / g), low), high)
            grade, rho = (width - low) / (high - low), 1.0 - (1.0 - width) ** g
        else:
            grade = (rho - low) / (high - low)
        return np.vstack([np.full((1, n), min(v / rho, 1.0)), np.full((g, n), grade)])

    def run(self, callback=None) -> HeatDesign:
        """Optimize; ``callback(iteration, density, compliance)`` follows the iterations and
        stops them there when it returns True."""
        t0 = time.perf_counter()
        part = self.part
        n, d, g = part.n_elements, part.dims, self.n_grading
        smooth = part.filter(self.filter_radius)
        back = smooth.T.tocsr()
        low = self.void * self.conductivity * np.eye(d)
        x = self._start()
        mma = MMA(x.size, 1, 0.0, 1.0, move=self.move)
        beta = 1.0 if self.layout and self.projection > 0 else 0.0
        share = part.volumes / (part.volume * self.volume_fraction)
        history = {"iteration": [], "compliance": [], "volume": [], "change": [], "beta": []}
        frames, state, scale = np.broadcast_to(np.eye(d), (n, d, d)), None, None
        since = 0
        converged = False
        it = 0
        for it in range(1, self.iterations + 1):
            chi, grading, slope = self._physical(x, smooth, beta)
            if self.cell == "aligned" and state is not None:
                frames = self._frames(state, smooth)
            k, rho, dk, d_rho = self.cells(grading, frames)
            power = chi**self.penalty
            state = part.solve(low + power[:, None, None] * (k - low),
                               start=None if state is None else state.rise)  # fmt: skip
            gram = state.gram
            gradient, volume_gradient = [], []
            if self.layout:
                gain = np.einsum("nij,nij->n", gram, k - low)
                inner = self.penalty * np.maximum(chi, 1e-12) ** (self.penalty - 1.0) * gain
                gradient.append(-(back @ (inner * slope)))
                volume_gradient.append(back @ (share * rho * slope))
            if g:
                a, b = self._range()
                for j in range(g):
                    inner = power * np.einsum("nij,nij->n", gram, dk[j])
                    gradient.append(-(b - a) * (back @ inner))
                    volume_gradient.append((b - a) * (back @ (share * chi * d_rho[j])))
            value, volume = state.compliance, float(share @ (chi * rho))
            if scale is None:
                scale = 10.0 / max(abs(value), 1e-300)
            new = mma.update(x.ravel(), scale * value, scale * np.concatenate(gradient),
                             [volume - 1.0], np.concatenate(volume_gradient)[None])  # fmt: skip
            new = np.clip(new, 0.0, 1.0).reshape(x.shape)
            change = float(np.abs(new - x).max())
            x = new
            history["iteration"].append(it)
            history["compliance"].append(value)
            history["volume"].append(volume * self.volume_fraction)
            history["change"].append(change)
            history["beta"].append(beta)
            since += 1
            if callback is not None and callback(it, chi * rho, value) is True:
                break
            last = history["compliance"][-10:]
            settled = since >= 10 and np.ptp(last) <= self.tolerance * abs(value)
            sharp = beta == 0.0 or beta >= self.projection
            if settled and sharp and volume <= 1.0 + 1e-3:
                converged = True
                break
            if not sharp and (settled or since >= SHARPEN):
                beta = min(2.0 * beta, self.projection)
                mma.reset()
                # steps that the sharper projection does not turn into jumps
                mma.move = self.move * min(1.0, GENTLE / beta)
                since = 0
        chi, grading, _ = self._physical(x, smooth, beta)
        return self._finish(chi, grading, frames, state, smooth, history, it, converged, t0)

    def _physical(self, x, smooth, beta: float):
        """The layout, the grading of the cells (g x n) and the slope of the projection."""
        n = self.part.n_elements
        if self.layout:
            filtered = np.clip(smooth @ x[0], 0.0, 1.0)
            chi = np.clip(heaviside(filtered, beta), 0.0, 1.0)
            slope = heaviside_derivative(filtered, beta)
            x = x[1:]
        else:
            chi, slope = np.ones(n), np.ones(n)
        if not self.n_grading:
            return chi, np.zeros((0, n)), slope
        low, high = self._range()
        return chi, low + (high - low) * np.clip((smooth @ x.T).T, 0.0, 1.0), slope

    def _finish(self, chi, grading, frames, state, smooth, history, it, converged, t0):
        """The design with its layout void or solid, solved again."""
        part = self.part
        d = part.dims
        low = self.void * self.conductivity * np.eye(d)
        rho = self.cells(grading, frames)[1]
        kept = np.ones(part.n_elements, dtype=bool)
        if self.layout:  # the largest values of the layout, up to the volume
            order = np.argsort(-chi, kind="stable")
            filled = np.cumsum((part.volumes * rho)[order])
            limit = self.volume_fraction * part.volume * (1.0 + 1e-9)
            kept[order] = (filled <= limit) & (chi[order] > 0.05)
        if self.cell == "aligned":  # the turns of the fluxes of the design itself
            for _ in range(20):
                k = self.cells(grading, frames)[0]
                state = part.solve(np.where(kept[:, None, None], k, low))
                before = frames
                frames = self._frames(state, smooth)
                turned = 1.0 - np.abs(np.einsum("na,na->n", before[:, :, 0], frames[:, :, 0]))
                if float(turned[kept].max(initial=0.0)) < 1e-6:
                    break
        k = self.cells(grading, frames)[0]
        k = np.where(kept[:, None, None], k, low)
        state = part.solve(k)
        return HeatDesign(
            optimization=self,
            layout=kept,
            grading=grading,
            density=np.where(kept, rho, 0.0),
            frames=frames if self.cell == "aligned" else None,
            state=state,
            relaxed_compliance=history["compliance"][-1],
            history=history,
            iterations=it,
            converged=converged,
            time_s=time.perf_counter() - t0,
        )


@dataclass
class HeatDesign:
    """A design of :class:`HeatOptimization`: which elements hold a cell (``layout``), the
    ``grading`` of the cells (their density, or the widths of their walls; g x n), the
    ``density`` of the material (n, zero in the void), the ``frames`` of the cells turned
    along the flux (n x d x d, in columns, the best direction first), the ``state`` of the
    part and the ``history``. ``relaxed_compliance`` is the last of the iterations, before the
    layout was made void or solid."""

    optimization: HeatOptimization = field(repr=False)
    layout: np.ndarray = field(repr=False)
    grading: np.ndarray = field(repr=False)
    density: np.ndarray = field(repr=False)
    frames: np.ndarray | None = field(repr=False)
    state: HeatState = field(repr=False)
    relaxed_compliance: float
    history: dict = field(default_factory=dict, repr=False)
    iterations: int = 0
    converged: bool = False
    time_s: float = 0.0
    #: The bound of every structure (:meth:`certify`), and the drawings solved (:meth:`resolve`)
    bound: ConductionBound | None = None
    resolved: list = field(default_factory=list)

    @property
    def part(self) -> HeatPart:
        return self.optimization.part

    @property
    def compliance(self) -> float:
        return self.state.compliance

    @property
    def temperature(self) -> np.ndarray:
        """The temperature of the nodes."""
        return self.state.temperature

    @property
    def max_rise(self) -> float:
        """The largest rise of the temperature above that of the sinks."""
        return float(self.state.rise.max())

    @property
    def volume_fraction(self) -> float:
        return float(self.density @ self.part.volumes / self.part.volume)

    def certify(self, **options) -> ConductionBound:
        """The bound of every structure of the same volume fraction (:func:`
        conduction_bound`), kept in ``bound``."""
        o = self.optimization
        self.bound = conduction_bound(self.part, o.volume_fraction, conductivity=o.conductivity,
                                      void=o.void, **options)  # fmt: skip
        return self.bound

    @property
    def excess(self) -> float | None:
        """How far the compliance is above the bound, relative (None before
        :meth:`certify`)."""
        return None if self.bound is None else self.compliance / self.bound.value - 1.0

    # -- drawings ----------------------------------------------------------------------------

    def draw(self, cell_size: float, voxels: int, *, binary: bool = False) -> np.ndarray:
        """The cells drawn at the size ``cell_size``, ``voxels`` along each edge, in the box of
        a grid: the solid fraction of each voxel (see the module). The densities and the
        widths are interpolated between the elements, so that the walls run on from one cell
        to the next. A wall thinner than a voxel is a voxel filled in part; ``binary`` leaves
        solid the voxels filled by half at least and the others void: such a wall is then lost
        or thickened."""
        cover = self._cover(cell_size, voxels)
        return (cover >= 0.5 - 1e-9).astype(float) if binary else cover

    def _cover(self, cell_size: float, voxels: int) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        part, o = self.part, self.optimization
        if not isinstance(part, GridPart):
            raise ValueError("draw: the design of a grid")
        if o.cell == "aligned":
            raise ValueError("draw: cells turned by different angles do not join their "
                             "neighbours; draw cells 'graded' or 'walls'")  # fmt: skip
        if o.cell in ("uniform", "graded") and o.family is None:
            raise ValueError("draw: the cells of a CellFamily, not of its law alone")
        h = float(cell_size) / int(voxels)
        d = part.dims
        shape = []
        for a in range(d):
            count = part.size[a] / h
            if not h > 0 or abs(count - round(count)) > 1e-6 * count or round(count) < 1:
                raise ValueError("cell_size: a whole number of voxels in the part")
            shape.append(round(count))
        axes = [(np.arange(n) + 0.5) * h for n in shape]
        places = list(np.meshgrid(*[x / part.spacing[a] - 0.5 for a, x in enumerate(axes)],
                                  indexing="ij"))  # fmt: skip
        if d == 2:
            places.append(np.zeros_like(places[0]))
            places = [p[..., None] for p in places]

        nearest = tuple(np.clip(np.rint(p), 0, n - 1).astype(np.int64)
                        for p, n in zip(places, part.shape, strict=True))  # fmt: skip

        def spread(values):
            grid = _filled(part, values, self.layout)
            return map_coordinates(grid, places, order=1, mode="nearest")

        inside = np.zeros(part.shape, dtype=bool)
        inside[part.mask] = self.layout
        inside = inside[nearest]
        if o.cell == "solid":
            return inside.astype(float)
        phase = [np.mod(x / float(cell_size), 1.0) for x in axes]
        if o.cell == "walls":
            free = np.ones(inside.shape)
            for a in range(d):
                width = spread(self.grading[a])
                x = phase[a].reshape([-1 if b == a else 1 for b in range(3)])
                # the part of the voxel that a wall in the middle of the cell covers
                reach = 0.5 / int(voxels)
                over = np.minimum(x + reach, 0.5 + 0.5 * width) - np.maximum(
                    x - reach, 0.5 - 0.5 * width
                )
                free = free * (1.0 - np.clip(over / (2.0 * reach), 0.0, 1.0))
            return np.where(inside, 1.0 - free, 0.0)
        family = o.family
        if d == 2 and not family.planar:
            raise ValueError("draw: planar cells in a planar part")
        fine, m = family.shape[0], int(voxels)
        if any(n not in (1, fine) for n in family.shape) or fine % m:
            raise ValueError(f"draw: cells of a cubic box (square for a planar cell) whose "
                             f"{fine} voxels are a multiple of those drawn ({m})")  # fmt: skip
        # the cover of each voxel of the cell at some densities, linear between them
        densities = np.linspace(family.min_density, 1.0, SHADES)
        f = fine // m
        deep = 1 if family.planar else m
        table = np.empty((SHADES, m, m, deep))
        for k, value in enumerate(densities):
            cover = family.member(value)
            blocks = cover.reshape(m, f, m, f, deep, cover.shape[2] // deep)
            table[k] = blocks.mean(axis=(1, 3, 5))
        rho = (spread(self.grading[0]) if o.cell == "graded"
               else np.full(inside.shape, o.density))  # fmt: skip
        index = [np.arange(n) % m for n in shape] + ([np.zeros(1, dtype=int)] if d == 2 else [])
        if d == 3 and family.planar:
            index[2] = np.zeros_like(index[2])
        index = np.meshgrid(*index, indexing="ij")
        place = np.clip((rho - densities[0]) / (densities[1] - densities[0]), 0, SHADES - 1)
        k = np.minimum(place.astype(np.int64), SHADES - 2)
        t = place - k
        return np.where(inside, (1.0 - t) * table[(k, *index)] + t * table[(k + 1, *index)], 0.0)

    def drawing(self, cell_size: float, voxels: int = 16, *, binary: bool = False):
        """The cells drawn (:meth:`draw`) as an image of the box of the grid."""
        from morphogen.image import VoxelImage

        cover = self.draw(cell_size, voxels, binary=binary)
        h = float(cell_size) / int(voxels)
        spacing = (h, h, self.part.size[2] if self.part.dims == 2 else h)
        return VoxelImage(cover.astype(np.float32), spacing, self.part.origin, name="solid")

    def resolve(self, cell_size: float, voxels: int = 16, *, binary: bool = False) -> dict:
        """The part solved with its cells drawn (:meth:`draw`), one element per voxel: its
        ``compliance``, largest rise and volume fraction, beside those of the homogenized
        design; also kept in ``resolved``. The voxels covered in part have the mean of the
        conductivities, which keeps walls thinner than a voxel: with ``binary`` there are none,
        and the ``volume_fraction`` of the drawing tells what the voxels gained or lost."""
        part, o = self.part, self.optimization
        cover = self.draw(cell_size, voxels, binary=binary)
        places = [np.minimum((np.arange(n) * m) // n, m - 1)
                  for n, m in zip(cover.shape, part.shape, strict=True)]  # fmt: skip
        fine = GridPart(part.size, cover.shape, part.conditions, origin=part.origin,
                        mask=part.mask[np.ix_(*places)])  # fmt: skip
        value = cover[fine.mask]
        state = fine.solve(o.conductivity * (o.void + (1.0 - o.void) * value))
        out = {
            "cell_size": float(cell_size),
            "voxels": int(voxels),
            "binary": bool(binary),
            "compliance": state.compliance,
            "ratio": state.compliance / self.compliance,
            "max_rise": float(state.rise.max()),
            "volume_fraction": float(value.mean()),
        }
        self.resolved.append(out)
        return out

    # -- results -------------------------------------------------------------------------------

    def summary(self) -> dict:
        """The results in a mapping of plain values (JSON)."""
        out = {
            "settings": self.optimization.settings(),
            "elements": self.part.n_elements,
            "compliance": self.compliance,
            "relaxed_compliance": self.relaxed_compliance,
            "volume_fraction": self.volume_fraction,
            "max_rise": self.max_rise,
            "sink": self.part.sink,
            "iterations": self.iterations,
            "converged": self.converged,
            "time_s": round(self.time_s, 2),
        }
        if self.bound is not None:
            out["bound"] = {"compliance": self.bound.value, "excess": self.excess,
                            "gap": self.bound.gap}  # fmt: skip
        if self.resolved:
            out["resolved"] = list(self.resolved)
        return out

    def fields(self) -> dict[str, np.ndarray]:
        """The fields of the elements: the ``density``, the heat ``flux`` and, for graded
        cells, their ``grading`` and the ``direction`` along which they are turned."""
        out = {"density": self.density, "flux": self.state.flux}
        for j, row in enumerate(self.grading):
            name = f"width_{'xyz'[j]}" if self.optimization.cell == "walls" else "grading"
            out[name] = np.where(self.layout, row, 0.0)
        if self.frames is not None:
            out["direction"] = self.frames[:, :, 0] * self.layout[:, None]
        return out


def _filled(part: GridPart, values, chosen) -> np.ndarray:
    """A field of the elements on the whole grid, those not ``chosen`` taking the value of the
    nearest that is (nothing to interpolate towards in the void)."""
    from scipy.ndimage import distance_transform_edt

    grid = np.zeros(part.shape)
    grid[part.mask] = values
    known = np.zeros(part.shape, dtype=bool)
    known[part.mask] = chosen
    if known.all() or not known.any():
        return grid
    index = distance_transform_edt(~known, return_distances=False, return_indices=True)
    return grid[tuple(index)]
