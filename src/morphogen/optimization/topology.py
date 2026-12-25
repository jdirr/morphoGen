"""Topology optimization of periodic cells by inverse homogenization.

The cell is a grid of voxels of relative density ``rho`` (SIMP: stiffness
``eps + (1 - eps) rho^p`` times the base material, Bendsøe 1989). Its homogenized tensor
(FFT solver, :mod:`morphogen.optimization.cell`) and the exact derivatives give the
objective and its gradient (Sigmund 1994). Objectives:

``bulk_modulus``, ``shear_modulus``
    maximize the mean of the normal block of the stiffness tensor (bulk modulus of a
    cubic material) or of its shear moduli;
``poisson_ratio``
    minimize ``mean(C_ij, i != j) / mean(C_ii)`` over the normal block (``C_12 / C_11``
    for square or cubic symmetry: the Poisson's ratio under uniaxial strain), with the
    mean normal stiffness kept above ``min_stiffness`` times the Young's modulus of the
    base material (a second constraint, mma only): negative Poisson's ratios (auxetics);
``conductivity``
    maximize the mean of the diagonal of the conductivity tensor;
``target``
    reach a target stiffness tensor (least squares, NaN entries ignored);
``target_conductivity``
    reach target conductivities: those along the axes of the cell (an anisotropic
    conductor) or the whole tensor (least squares, NaN entries ignored), within the
    bounds that any cell of the two phases obeys (:func:`conductivity_bounds`).

The misfits of the targets are absolute by default, ``sum (C_ij - T_ij)^2 / sum T_ij^2``,
which weighs small targets little (0.01 across a conductor of 0.2 along x, 400 times less);
``target_error="relative"`` takes the mean of ``((C_ij - T_ij) / S_ij)^2``, ``S_ij =
sqrt(T_ii T_jj)`` (the target of a diagonal entry itself). ``max_conductivity``
(``target_conductivity``) bounds conductivities along the axes from above, constraints
``k_ii <= M_i`` beside the targets: a conductor insulated across is a target along x and
maxima across, which a target would miss from above or below alike.

Planar cells (one voxel through the thickness, prismatic microstructures) use the
in-plane components. The design is constrained to a volume fraction, regularized by a
density filter, a Heaviside projection with continuation and a symmetry group.

Methods: ``oc`` (optimality criteria, monotone objectives), ``mma`` (method of moving
asymptotes, any objective), ``beso`` (bi-directional evolutionary structural
optimization: solid or void voxels, the volume decreasing to the target, Huang and Xie
2010), ``hca`` (hybrid cellular automaton, Tovar et al. 2006: every voxel adjusts its
density to bring the mean stimulus of its Moore neighbourhood to a common set point) and
``tobs`` (topology optimization of binary structures, Sivapuram and Picelli 2018: solid or
void voxels at every iteration, each step an integer linear program of the linearized
objective and constraints, any objective; :mod:`morphogen.optimization.tobs`).
"""

from __future__ import annotations

import contextlib
import itertools
import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from morphogen._utils import as_integer, as_number, as_numbers, check_positive
from morphogen.automata.lattice import kernel_sum, offsets
from morphogen.homogenization.materials import Material
from morphogen.optimization.cell import PeriodicCell
from morphogen.optimization.filters import (
    SYMMETRIES,
    DensityFilter,
    Symmetry,
    heaviside,
    heaviside_derivative,
)
from morphogen.optimization.mma import MMA, check_move
from morphogen.optimization.tobs import SLACK

OBJECTIVES = (
    "bulk_modulus",
    "shear_modulus",
    "poisson_ratio",
    "conductivity",
    "target",
    "target_conductivity",
)
#: Objectives of conduction: the thermal problem of the cell (its conductivity tensor).
THERMAL = ("conductivity", "target_conductivity")
#: The misfits of the target objectives: absolute, or each entry relative to its target
TARGET_ERRORS = ("absolute", "relative")
METHODS = ("oc", "mma", "beso", "hca", "tobs")
INITIAL = ("centered_void", "random", "uniform")
#: Monotone objectives (negative sensitivities), as needed by oc, beso and hca.
MONOTONE = ("bulk_modulus", "shear_modulus", "conductivity")


@dataclass
class CellDesign:
    """Result of a topology optimization."""

    density: np.ndarray
    design: np.ndarray
    tensor: np.ndarray
    binary_tensor: np.ndarray
    objective: float
    volume_fraction: float
    binary_fraction: float
    iterations: int
    converged: bool
    history: dict[str, list] = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    time_s: float = 0.0
    #: Constants on a finer grid (``refinement``, ``properties``), when checked.
    check: dict = field(default_factory=dict)

    @property
    def planar(self) -> bool:
        return self.density.shape[2] == 1

    @property
    def binary(self) -> np.ndarray:
        """Black-and-white design: voxels of density above 1/2."""
        return (self.density > 0.5).astype(np.uint8)

    @property
    def hinges(self) -> int:
        """Hinges of the black-and-white design (see :func:`count_hinges`)."""
        return count_hinges(self.binary)

    def properties(self, tensor: np.ndarray | None = None) -> dict[str, float]:
        """Engineering constants of the thresholded design (or of ``tensor``)."""
        c = self.binary_tensor if tensor is None else np.asarray(tensor)
        return tensor_properties(c, planar=self.planar)

    def refined_properties(self, factor: int = 2, *, tol: float = 1e-6) -> dict[str, float]:
        """Engineering constants of the design voxelized ``factor`` times finer from the
        level set of its densities, with true voids. Trilinear voxels overestimate thin
        members and hinges: moduli that drop on refinement call for a finer grid, a
        larger filter radius or a softer projection."""
        f = int(factor)
        if f < 1:
            raise ValueError("factor: a positive integer")
        shape = tuple(n * f if n > 1 else 1 for n in self.density.shape)
        image = self.to_microstructure().voxelize(shape=shape).data
        material = self.settings.get(
            "material", {"young": 1.0, "poisson": 0.3, "conductivity": 1.0}
        )
        cell = PeriodicCell(
            shape,
            (float(self.settings.get("voxel_size", 1.0)) / f,) * 3,
            physics="thermal" if self.settings.get("objective") in THERMAL else "elastic",
            material=Material.from_config(material),
            tol=tol,
        )
        tensor, _ = cell.solve(image.astype(float))
        return tensor_properties(tensor, planar=self.planar)

    def to_microstructure(self, domain=None, *, smoothing: float = 0.0):
        """The design as a lattice microstructure of the periodic cell: phase 1 where the
        density exceeds 1/2, the density field giving smooth interfaces (level set),
        optionally smoothed by a Gaussian of ``smoothing`` voxels (rounding the staircases
        of nearly black-and-white designs, for conforming meshes and sections)."""
        from morphogen.domain import Domain
        from morphogen.models.lattice_field import LatticeField

        if domain is None:
            h = float(self.settings.get("voxel_size", 1.0))
            domain = Domain(size=tuple(n * h for n in self.density.shape), periodic=True)
        return LatticeField(
            domain,
            self.binary,
            field=self.density.astype(np.float32),
            threshold=0.5,
            smoothing=smoothing,
            attributes={"optimization": {k: v for k, v in self.settings.items()}},
        )


def _hinge_table(dims: int) -> np.ndarray:
    """For each pattern of a 2 x 2 (x 2) block (bit ``k``: voxel at the binary digits of
    ``k``), whether its solid voxels form several face-connected groups."""
    corners = list(itertools.product((0, 1), repeat=dims))
    table = np.zeros(2 ** len(corners), dtype=bool)
    for pattern in range(len(table)):
        solid = {k for k in range(len(corners)) if pattern >> k & 1}
        groups, seen = 0, set()
        for start in solid:
            if start in seen:
                continue
            groups += 1
            stack = [start]
            seen.add(start)
            while stack:
                a = corners[stack.pop()]
                for k in solid - seen:
                    if sum(abs(u - v) for u, v in zip(a, corners[k], strict=True)) == 1:
                        seen.add(k)
                        stack.append(k)
        table[pattern] = groups > 1
    return table


_HINGES = {2: _hinge_table(2), 3: _hinge_table(3)}


def count_hinges(binary) -> int:
    """Number of 2 x 2 blocks (2 x 2 x 2 in 3D) of a periodic black-and-white design
    whose solid voxels touch only along an edge or at a corner. Trilinear voxels make
    such contacts stiff hinges, which a continuum does not have (planar designs: one
    voxel through the thickness)."""
    b = np.asarray(binary) > 0
    if b.ndim != 3:
        raise ValueError("count_hinges: a 3D array ((nx, ny, 1) for planar designs)")
    axes = (0, 1) if b.shape[2] == 1 else (0, 1, 2)
    code = np.zeros(b.shape, dtype=np.int64)
    for k, shift in enumerate(itertools.product((0, 1), repeat=len(axes))):
        code |= np.roll(b, tuple(-s for s in shift), axis=axes).astype(np.int64) << k
    return int(np.count_nonzero(_HINGES[len(axes)][code]))


def tensor_properties(c: np.ndarray, *, planar: bool = False) -> dict[str, float]:
    """Moduli of a stiffness (6 x 6) or conductivity (3 x 3) tensor.

    Elastic: bulk modulus (mean of the normal block), shear modulus (mean of the shear
    diagonal), Young's moduli and Poisson's ratio ``nu_12`` from the compliance of the
    normal block (the full compliance for orthotropic cells); planar cells use the
    in-plane block (plane strain). Conductivity: the mean of the diagonal
    (``conductivity``), the conductivities along the axes (``conductivity_x``, ``_y``,
    ``_z``; in the plane for planar cells) and their ratio, the largest to the least
    (``anisotropy``).
    """
    c = np.asarray(c, dtype=float)
    if c.shape == (3, 3):
        idx = [0, 1] if planar else [0, 1, 2]
        diagonal = np.diag(c)[idx]
        out = {"conductivity": float(np.mean(diagonal))}
        out.update({f"conductivity_{'xyz'[i]}": float(diagonal[i]) for i in idx})
        largest, least = float(diagonal.max()), float(diagonal.min())
        out["anisotropy"] = largest / least if least > 1e-9 * largest else math.inf
        return out
    normal = [0, 1] if planar else [0, 1, 2]
    shear = [5] if planar else [3, 4, 5]
    out = {
        "bulk_modulus": float(c[np.ix_(normal, normal)].mean()),
        "shear_modulus": float(np.mean(np.diag(c)[shear])),
    }
    sub = c[np.ix_(normal, normal)]
    if np.all(np.isfinite(sub)):
        try:
            s = np.linalg.inv(sub)
            out["young_1"] = float(1.0 / s[0, 0])
            out["young_2"] = float(1.0 / s[1, 1])
            out["poisson_12"] = float(-s[0, 1] / s[0, 0])
        except np.linalg.LinAlgError:
            pass
    return out


def conductivity_bounds(conductivities, fraction: float, low: float, high: float):
    """How far principal conductivities lie from those of the composites of two isotropic
    phases: ``low`` and ``high`` (``high`` at volume fraction ``fraction``), in the
    dimension of the number of conductivities given (2 or 3). The principal
    conductivities ``k_i`` of any such composite (the G-closure: Lurie and Cherkaev 1984,
    Murat and Tartar 1985) satisfy ``lower <= 0`` and ``upper <= 0``, with
    ``lambda_+`` and ``lambda_-`` the arithmetic and harmonic means of the phases::

        lower = sum 1 / (k_i - low) - 1 / (lambda_- - low) - (d - 1) / (lambda_+ - low)
        upper = sum 1 / (high - k_i) - (d - 1) / (high - lambda_+) - 1 / (high - lambda_-)

    The simple laminate (``d - 1`` conductivities ``lambda_+`` along its layers,
    ``lambda_-`` across) reaches both with equality; isotropic composites reach ``lower``
    at the lower bound of Hashin and Shtrikman and ``upper`` at their upper bound. Returns
    ``(lower, upper)``; conductivities outside ``[lambda_-, lambda_+]`` (the bounds of
    Wiener, in every direction) give ``inf``."""
    k = np.asarray(conductivities, dtype=float).ravel()
    d = k.size
    if d not in (2, 3):
        raise ValueError("conductivities: 2 (the plane) or 3 (space) principal values")
    if not 0.0 < fraction < 1.0 or not 0.0 < low < high:
        raise ValueError("fraction in (0, 1) and 0 < low < high")
    mean = fraction * high + (1.0 - fraction) * low
    harmonic = 1.0 / (fraction / high + (1.0 - fraction) / low)
    if np.any(k < harmonic * (1 - 1e-12)) or np.any(k > mean * (1 + 1e-12)):
        return math.inf, math.inf
    lower = float(np.sum(1.0 / (k - low)) - 1.0 / (harmonic - low) - (d - 1) / (mean - low))
    upper = float(np.sum(1.0 / (high - k)) - (d - 1) / (high - mean) - 1.0 / (high - harmonic))
    return lower, upper


def _cell_shape(shape) -> tuple[int, int, int]:
    """The numbers of voxels of a cell, or a ``ValueError``."""
    with contextlib.suppress(TypeError):  # (one number)
        shape = tuple(as_integer(n, "shape") for n in shape)
        if len(shape) == 3 and min(shape) > 0:
            return shape
    raise ValueError("shape: three positive numbers of voxels")


def initial_density(micro, shape, *, phase: int = 1, supersampling: int = 4) -> np.ndarray:
    """The densities of a microstructure on the grid of a cell optimization (``shape``;
    ``nz = 1``: its middle section, a slab one voxel thick): the fraction of ``phase`` in
    each voxel (``supersampling**3`` samples), to start an optimization from it (the
    ``initial`` of :class:`CellOptimization`)."""
    from morphogen.domain import Domain, Grid

    shape = _cell_shape(shape)
    domain = micro.domain
    if shape[2] == 1:
        lower, lengths = np.asarray(domain.lower, float), np.asarray(domain.lengths, float)
        thickness = float(min(lengths[0] / shape[0], lengths[1] / shape[1]))
        middle = lower[2] + 0.5 * lengths[2] - 0.5 * thickness
        domain = Domain(
            size=(lengths[0], lengths[1], thickness),
            origin=(lower[0], lower[1], middle),
            periodic=domain.periodic,
        )
    n = as_integer(supersampling, "supersampling")
    if n < 1:
        raise ValueError("supersampling: 1 or more")
    fine = micro.voxelize(grid=Grid(domain, tuple(n * k for k in shape)))
    inside = np.asarray(fine.data) == int(phase)
    parts = inside.reshape(shape[0], n, shape[1], n, shape[2], n)
    return parts.mean(axis=(1, 3, 5), dtype=np.float32).astype(float)


def _tolerance_of(method: str, move, tolerance) -> float:
    """The change below which the iterations of ``method`` end: of the design, whose variables
    change by ``move`` at most an iteration, or of the objective (``tobs``, ``beso``)."""
    by_steps = method not in ("tobs", "beso")
    if tolerance is None:
        tolerance = 1e-3 if method == "tobs" else 0.01
        tolerance = min(tolerance, 0.5 * float(move)) if by_steps else tolerance
    tolerance = as_number(tolerance, "tolerance")
    if np.isnan(tolerance):
        raise ValueError("tolerance: a number, the change below which the iterations end")
    if by_steps:
        check_move(move, tolerance)
    return tolerance


class CellOptimization:
    """Settings of the optimization of a periodic cell of ``shape`` voxels (``nz = 1``
    for planar cells), and :meth:`run`.

    The iterations of the methods ``mma``, ``oc`` and ``hca``, which change each variable by
    ``move`` at most, end when none changes by ``tolerance`` (0.01 by default, half the move for a
    move below 0.02; it is below the move, or the first iteration would end them), those of ``beso``
    when the objective of the last ten is within ``tolerance`` of its value; without any
    (``iterations=0``) the design is the start, evaluated.

    ``method="tobs"`` keeps the voxels solid or void at every iteration (TOBS,
    :mod:`morphogen.optimization.tobs`): ``flip_limit``, the largest fraction of the voxels
    that flip an iteration (the truncation limit, an exchange of two orbits of the symmetry
    at least; 0.02 as in Sivapuram, Picelli & Xie 2018); ``relaxation``, the fraction of its
    value by which a constraint moves toward its bound an iteration at most (the volume, from
    the start down to the volume fraction; 0.02 as theirs for the volume); ``filter_radius``,
    that of the filter of the flip estimates, which the void voxels take from the solid around
    them; and the stopping rule, the sum of the objectives of the last ``window`` iterations
    within ``tolerance`` (0.001 by default for TOBS, as in the scripts of the authors'
    repository, against 1e-4 in the listing of Picelli, Sivapuram & Xie 2021; 0.01 for the
    other methods, whose rules differ) of that of the ``window`` before, the constraints
    met."""

    def __init__(
        self,
        shape,
        volume_fraction: float,
        *,
        objective: str = "bulk_modulus",
        material: Material | None = None,
        voxel_size: float = 1.0,
        method: str = "mma",
        penalty: float = 3.0,
        filter_radius: float = 1.5,
        projection: float = 0.0,
        symmetry: str = "cubic",
        stiffness_floor: float = 1e-3,
        iterations: int = 200,
        tolerance: float | None = None,
        move: float = 0.2,
        target=None,
        min_stiffness: float = 0.05,
        evolution_rate: float = 0.02,
        initial="centered_void",
        solver_tol: float = 1e-4,
        target_error: str = "absolute",
        max_conductivity=None,
        flip_limit: float = 0.02,
        relaxation: float = 0.02,
        window: int = 5,
    ):
        self.shape = _cell_shape(shape)
        self.planar = self.shape[2] == 1
        if objective not in OBJECTIVES:
            raise ValueError(f"objective: one of {OBJECTIVES}")
        if method not in METHODS:
            raise ValueError(f"method: one of {METHODS}")
        for name, value in (("volume_fraction", volume_fraction), ("penalty", penalty),
                            ("projection", projection), ("stiffness_floor", stiffness_floor),
                            ("min_stiffness", min_stiffness), ("solver_tol", solver_tol),
                            ("evolution_rate", evolution_rate), ("move", move)):  # fmt: skip
            as_number(value, name)
        check_positive(voxel_size, "voxel_size")
        check_positive(filter_radius, "filter_radius", allow_zero=True)
        if as_integer(iterations, "iterations") < 0:
            raise ValueError("iterations: 0 (the start as it is) or more")
        if not 0.0 < float(solver_tol) < 1.0:
            raise ValueError("solver_tol: in (0, 1), the residual relative to the load")
        if method == "beso" and not 0.0 < float(evolution_rate) <= 1.0:
            raise ValueError("evolution_rate: in (0, 1], a fraction of the volume an iteration")
        if not 0.0 < volume_fraction < 1.0:
            raise ValueError("volume_fraction: in (0, 1)")
        tolerance = _tolerance_of(method, move, tolerance)
        if method not in ("mma", "tobs") and objective not in MONOTONE:
            raise ValueError(
                f"method {method} needs a monotone objective {MONOTONE}; use mma or tobs"
            )
        if not 0.0 < flip_limit <= 1.0:
            raise ValueError("flip_limit: in (0, 1], a fraction of the variables an iteration")
        if not 0.0 < relaxation <= 1.0:
            raise ValueError("relaxation: in (0, 1], a fraction of the value of a constraint")
        if isinstance(window, bool) or int(window) != window or window < 1:
            raise ValueError("window: a positive number of iterations")
        self.flip_limit = float(flip_limit)
        self.relaxation = float(relaxation)
        self.window = int(window)
        if symmetry not in SYMMETRIES:
            raise ValueError(f"symmetry: one of {SYMMETRIES}")
        if isinstance(initial, str):
            if initial not in INITIAL:
                raise ValueError(f"initial: one of {INITIAL}, or densities of the cell")
        else:  # the densities of a microstructure (initial_density)
            initial = as_numbers(initial, "initial", mask=True)  # (true: solid)
            if initial.shape != self.shape:
                raise ValueError(f"initial: densities of the shape of the cell {self.shape}")
            if not np.all(np.isfinite(initial)) or initial.min() < 0.0 or initial.max() > 1.0:
                raise ValueError("initial: densities in [0, 1]")
        if not 1.0 <= penalty < np.inf:
            raise ValueError("penalty: at least 1")
        if not 0 < stiffness_floor < 0.1:
            raise ValueError("stiffness_floor: in (0, 0.1)")
        if not projection >= 0.0:
            raise ValueError("projection: a non-negative final sharpness (0: no projection)")
        if target_error not in TARGET_ERRORS:
            raise ValueError(f"target_error: one of {TARGET_ERRORS}")
        self.target_error = target_error
        self.volume_fraction = float(volume_fraction)
        self.objective = objective
        self.material = material or Material(young=1.0, poisson=0.3, conductivity=1.0)
        self.voxel_size = float(voxel_size)
        self.method = method
        self.penalty = float(penalty)
        self.filter_radius = float(filter_radius)
        self.projection = float(projection)
        self.symmetry = symmetry
        self.eps = float(stiffness_floor)
        self.iterations = int(iterations)
        self.tolerance = float(tolerance)
        self.move = float(move)
        if not 0.0 <= min_stiffness < 1.0:
            raise ValueError("min_stiffness: in [0, 1) times the Young's modulus")
        self.min_stiffness = float(min_stiffness)
        self.evolution_rate = float(evolution_rate)
        self.initial = initial
        self.solver_tol = float(solver_tol)
        self.physics = "thermal" if objective in THERMAL else "elastic"
        self.reachable = None
        if objective == "target":
            self.target = self._stiffness_target(target)
        elif objective == "target_conductivity":
            self.target = self._conductivity_target(target)
        else:
            self.target = None
        self.ceiling = self._conductivity_ceiling(max_conductivity)
        if objective == "target_conductivity" and not (
            np.isfinite(self.target).any() or np.isfinite(self.ceiling).any()
        ):
            raise ValueError("target: one conductivity at least (None: free), or max_conductivity")
        self.normal = [0, 1] if self.planar else [0, 1, 2]
        self.shear = [5] if self.planar else [3, 4, 5]
        if self.physics == "thermal":
            self.cases = self.normal
            if objective == "target_conductivity":  # the gradients of the entries targeted
                d = len(self.normal)
                block = np.isfinite(self.target[:d, :d])
                needed = set(np.flatnonzero(block.any(axis=0) | block.any(axis=1)).tolist())
                needed |= set(np.flatnonzero(np.isfinite(self.ceiling[:d])).tolist())  # maxima
                self.cases = [i for i in self.normal if i in needed] or self.normal
        elif objective == "shear_modulus":
            self.cases = self.shear
        elif objective == "target":
            given = np.isfinite(self.target)
            self.cases = np.flatnonzero(given.any(axis=0) | given.any(axis=1)).tolist()
        else:
            self.cases = self.normal
        self._scale = self._reference_scale()

    def _conductivity_ceiling(self, maxima) -> np.ndarray:
        """The largest conductivities along the axes (``max_conductivity``: two for a planar
        cell, three in space; None or NaN for a free one), NaN where there is none (and for
        the shears, the last three cases of an elastic cell)."""
        out = np.full(6, np.nan)
        if maxima is None:
            return out
        if self.objective != "target_conductivity":
            raise ValueError("max_conductivity: for the target_conductivity objective")
        d = 2 if self.planar else 3
        values = as_numbers(maxima, "max_conductivity", free=True)
        if values.shape != (d,):
            raise ValueError(f"max_conductivity: {d} conductivities along the axes (None: free)")
        given = values[np.isfinite(values)]
        if not given.size or np.any(given <= 0):
            raise ValueError("max_conductivity: positive conductivities, one at least")
        out[:d] = values
        return out

    def extra_constraints(self) -> int:
        """The constraints beside the volume that :meth:`objective_value` returns: the
        stiffness of auxetic designs, the largest conductivities along the axes."""
        stiff = int(self.objective == "poisson_ratio" and self.min_stiffness > 0)
        return stiff + int(np.isfinite(self.ceiling).sum())

    def _stiffness_target(self, target) -> np.ndarray:
        """The target of ``target`` as a 6 x 6 tensor, NaN where it is free: an entry beside the
        diagonal may be given on both sides of it or on one, which is the same. The entries that
        the mirror planes of the design make zero are told."""
        if target is None:
            raise ValueError("the target objective needs a target tensor (6 x 6)")
        tensor = as_numbers(target, "target", free=True)
        if tensor.size != 36:
            raise ValueError(f"target: a stiffness of 6 x 6 entries (None: free), got {target!r}")
        tensor = tensor.reshape(6, 6)
        given = np.isfinite(tensor)
        if not given.any():
            raise ValueError("target: one entry at least of the 6 x 6 stiffness (None: free)")
        both, largest = given & given.T, float(np.abs(tensor[given]).max())
        if np.any(np.abs(tensor[both] - tensor.T[both]) > 1e-3 * largest):
            raise ValueError("target: a symmetric tensor (the stiffness is symmetric)")
        tensor = np.where(given, tensor, tensor.T)
        # (the entries aimed at, not the round-off of the stiffness of another cell)
        i, j = np.nonzero(np.triu(np.isfinite(tensor) & (np.abs(tensor) > 1e-6 * largest)))
        flat = np.zeros(len(i), dtype=bool)
        for across, n in zip(((4, 5), (3, 5), (3, 4)), self.shape, strict=True):
            # one voxel thick, a cell is its own mirror: it couples no shear across it to the rest
            flat |= (n == 1) & (np.isin(i, across) != np.isin(j, across))
        mirrored = (self.symmetry != "none") & (i != j) & (j > 2) & ~flat
        for zero, why in (
            (flat, "a planar cell has {} zero whatever the design"),
            (mirrored, f"the mirror planes of the {self.symmetry} symmetry make {{}} zero whatever "
                       "the design (symmetry: none, to aim at them)"),
        ):  # fmt: skip
            if np.any(zero):
                names = (f"C{a}{b}" for a, b in zip(i[zero] + 1, j[zero] + 1, strict=True))
                warnings.warn(f"target: {why.format(', '.join(names))}", stacklevel=3)
        return tensor

    def _conductivity_target(self, target) -> np.ndarray:
        """The target of ``target_conductivity`` as a 3 x 3 tensor, NaN where it is free:
        from the conductivities along the axes (two for a planar cell, three in space; None
        or NaN for a free one) or the tensor itself (2 x 2 for a planar cell, 3 x 3). The
        symmetry of the design must allow it, and a target that no cell of the two phases
        reaches at this volume fraction is told (:func:`conductivity_bounds`)."""
        if target is None:
            raise ValueError("the target_conductivity objective needs target conductivities")
        d = 2 if self.planar else 3
        values = as_numbers(target, "target", free=True)
        tensor = np.full((3, 3), np.nan)
        if values.shape == (d,):
            tensor[range(d), range(d)] = values
        elif values.shape == (d, d):
            tensor[:d, :d] = values
        else:
            raise ValueError(f"target: {d} conductivities along the axes, or the {d} x {d} tensor")
        k = float(self.material.conductivity)
        if not k > 0:
            raise ValueError("target_conductivity: the material needs a positive conductivity")
        block = tensor[:d, :d]
        both = np.isfinite(block) & np.isfinite(block.T)
        if not np.allclose(block[both], block.T[both]):
            raise ValueError("target: a symmetric tensor (the conductivity is symmetric)")
        block[:] = np.where(np.isfinite(block), block, block.T)  # (one side is enough)
        diagonal = np.diag(block)
        given = diagonal[np.isfinite(diagonal)]
        # (below it, the round-off of the conductivity of another cell)
        small = 1e-6 * float(np.abs(block[np.isfinite(block)]).max(initial=0.0))
        if np.any(given < -small) or np.any(given > k * (1 + 1e-12)):
            raise ValueError(
                f"target: conductivities along the axes in [0, {k:g}], the conductivity of "
                "the solid (no cell of it conducts more)"
            )
        if self.symmetry == "cubic" and given.size > 1 and np.ptp(given) > small:
            raise ValueError(
                "target: conductivities that differ along the axes need the symmetry "
                "'orthotropic' or 'none' (cubic or square symmetry makes them equal)"
            )
        off = block[~np.eye(d, dtype=bool)]
        coupled = bool(np.any(np.isfinite(off) & (np.abs(off) > small)))
        if self.symmetry != "none" and coupled:
            raise ValueError(
                "target: off-diagonal conductivities need the symmetry 'none' (the mirror "
                "planes of the orthotropic and cubic symmetries make them zero)"
            )
        principal = None  # the principal conductivities of the target, to check them
        if np.all(np.isfinite(block)):
            principal = np.linalg.eigvalsh(block)
        elif np.all(np.isfinite(diagonal)) and not coupled:
            # free off-diagonal entries: the diagonal of a tensor obeys the bounds that its
            # principal values obey (they are convex, the diagonal majorized: Schur-Horn)
            principal = diagonal
        if principal is not None:
            # (the void of a cell conducts nothing, that of the optimization a little: any smaller
            # conductivity is within reach, down to zero across layers, and the upper bound decides;
            # none is negative)
            f, low = self.volume_fraction, self.eps * k
            across = 1.0 / (f / k + (1.0 - f) / low)
            _, upper = conductivity_bounds(np.maximum(principal, across), f, low, k)
            self.reachable = bool(upper <= 1e-9 and principal.min() >= -small)
            if not self.reachable:
                warnings.warn(
                    "target: no cell of the solid and the void reaches these conductivities "
                    f"at a volume fraction of {self.volume_fraction:g} (the bounds of Lurie "
                    "and Cherkaev, Murat and Tartar): the design comes as close as it can",
                    stacklevel=3,
                )
        return tensor

    def settings(self) -> dict:
        target = None
        if self.target is not None:
            target = [[float(v) if np.isfinite(v) else None for v in row] for row in self.target]
        maxima = None
        if np.isfinite(self.ceiling).any():
            d = len(self.normal)
            maxima = [float(v) if np.isfinite(v) else None for v in self.ceiling[:d]]
        binary = {}  # the settings of TOBS
        if self.method == "tobs":
            binary = {"flip_limit": self.flip_limit, "relaxation": self.relaxation,
                      "window": self.window, "tolerance": self.tolerance}  # fmt: skip
        return {
            "shape": list(self.shape),
            "volume_fraction": self.volume_fraction,
            "objective": self.objective,
            "method": self.method,
            "penalty": self.penalty,
            "filter_radius": self.filter_radius,
            "projection": self.projection,
            "symmetry": self.symmetry,
            "stiffness_floor": self.eps,
            "min_stiffness": self.min_stiffness,
            "voxel_size": self.voxel_size,
            "material": self.material.to_config(),
            "initial": self.initial if isinstance(self.initial, str) else "given",
            **({"target": target} if target is not None else {}),
            **({"target_error": self.target_error} if target is not None else {}),
            **({"max_conductivity": maxima} if maxima is not None else {}),
            **binary,
        }

    def _reference_scale(self) -> float:
        """Modulus of the base material used to normalize the objective."""
        m = self.material
        if self.physics == "thermal":
            return float(m.conductivity)
        if self.objective == "shear_modulus":
            return float(m.shear)
        return float(m.young)

    # -- objective -----------------------------------------------------------------------

    def objective_value(self, tensor, cell: PeriodicCell, energies, iteration: int):
        """Objective (to minimize), its derivatives with respect to the voxel scales, and
        the extra constraints ``g <= 0`` as (value, derivatives) pairs."""
        ref = self._scale
        n_idx = self.normal
        if self.objective in ("bulk_modulus", "conductivity"):
            if self.physics == "thermal":
                pairs = [(i, i) for i in n_idx]
            else:
                pairs = [(i, j) for i in n_idx for j in n_idx]
            value = -np.mean([tensor[i, j] for i, j in pairs]) / ref
            grad = -sum(cell.derivative(energies, i, j) for i, j in pairs) / (len(pairs) * ref)
            return value, grad, []
        if self.objective == "shear_modulus":
            value = -np.mean([tensor[i, i] for i in self.shear]) / ref
            grad = -sum(cell.derivative(energies, i, i) for i in self.shear) / (
                len(self.shear) * ref
            )
            return value, grad, []
        if self.objective == "poisson_ratio":
            off = [(i, j) for i in n_idx for j in n_idx if i != j]
            num = float(np.mean([tensor[i, j] for i, j in off]))
            den = float(np.mean([tensor[i, i] for i in n_idx]))
            d_num = sum(cell.derivative(energies, i, j) for i, j in off) / len(off)
            d_den = sum(cell.derivative(energies, i, i) for i in n_idx) / len(n_idx)
            value = num / den
            grad = (d_num * den - num * d_den) / den**2
            c_min = self.min_stiffness * ref
            constraints = []
            if c_min > 0:
                constraints.append((1.0 - den / c_min, -d_den / c_min))
            return value, grad, constraints
        # target tensor
        t = self.target
        mask = np.isfinite(t)
        weight = self._target_weights()  # 1 / the square of the scale of each entry's error
        value = 0.0
        grad = np.zeros(cell.n_voxels)
        for i in self.cases:
            for j in self.cases:
                if not mask[i, j]:
                    continue
                diff = tensor[i, j] - t[i, j]
                value += diff * diff * weight[i, j]
                grad += 2.0 * diff * weight[i, j] * cell.derivative(energies, i, j)
        constraints = []  # the largest conductivities: k_ii / M_i - 1 <= 0
        for i in self.cases:
            if np.isfinite(self.ceiling[i]):
                m = float(self.ceiling[i])
                constraints.append((tensor[i, i] / m - 1.0, cell.derivative(energies, i, i) / m))
        return value, grad, constraints

    def _target_weights(self) -> np.ndarray:
        """The weight of the square of the error of each entry of the target: ``1 / sum
        T_ij^2`` for absolute misfits, ``1 / (n S_ij^2)`` for relative ones (``n`` the
        entries targeted, ``S_ij = sqrt(T_ii T_jj)``, or the mean of the diagonal targets
        where one of the two is free, or zero to round-off; for conductivities, across layers of
        void, zero is what the void of the optimization conducts)."""
        t = self.target
        mask = np.isfinite(t)
        if self.target_error == "absolute":
            return np.full(t.shape, 1.0 / (float(np.sum(t[mask] ** 2)) or 1.0))
        diagonal, zero = np.abs(np.diag(t)), 1e-6 * float(np.abs(t[mask]).max(initial=0.0))
        if self.objective == "target_conductivity":
            zero = max(zero, self.eps * self._scale)
        given = np.isfinite(diagonal) & (diagonal > zero)
        fallback = float(diagonal[given].mean()) if given.any() else 1.0
        d = np.where(given, diagonal, fallback)
        scale2 = np.outer(d, d)  # S_ij^2 = T_ii T_jj
        return 1.0 / (max(int(mask.sum()), 1) * scale2)

    def tell(self, extra, binary_tensor=None) -> None:
        """Warns of a design that is not what was asked: of the constraints that it does not meet
        (``extra``, those of :meth:`objective_value`), and of the axes along which its solid has no
        path (``binary_tensor``: that of the design in black and white) though the conductivity
        targeted is not zero: with the last path cut, no derivative tells where to build one."""
        names = [f"min_stiffness ({self.min_stiffness:g})"]
        if self.objective == "target_conductivity":
            names = [f"max_conductivity along {'xyz'[i]} ({self.ceiling[i]:g})"
                     for i in self.cases if np.isfinite(self.ceiling[i])]  # fmt: skip
        worst = {}  # (those of every realization of a design of intensity, in turn)
        for name, (excess, _) in zip(itertools.cycle(names), extra, strict=False):
            worst[name] = max(excess, worst.get(name, excess))
        missed = [f"{name} by {100.0 * e:.2g} %" for name, e in worst.items() if e > SLACK]
        if missed:
            warnings.warn(f"the design misses {', '.join(missed)}", stacklevel=3)
        if self.objective != "target_conductivity" or binary_tensor is None:
            return
        k = float(self.material.conductivity)
        aimed = [i for i in self.normal if self.target[i, i] > self.eps * k]
        cut = [i for i in aimed if not binary_tensor[i, i] > 1e-6 * k]  # (one voxel carries more)
        if cut:
            axes = " nor ".join("xyz"[i] for i in cut)
            warnings.warn(f"the solid of the design has no path along {axes}, where the target is "
                          "not zero: with the last one cut, no derivative tells where to build "
                          "another (another start, or the method mma)", stacklevel=3)  # fmt: skip

    # -- design --------------------------------------------------------------------------

    def initial_design(self, rng: np.random.Generator) -> np.ndarray:
        """``centered_void``: a void ball (disc) of radius 0.3 cell edges in a uniform
        matrix of the target volume; ``random``: noise around the volume fraction;
        ``uniform``: the volume fraction everywhere (a stationary point: only useful with
        asymmetric objectives); or the densities given (e.g. :func:`initial_density` of a
        microstructure), which the symmetry of the design then averages."""
        if not isinstance(self.initial, str):
            return np.array(self.initial, dtype=float)
        v = self.volume_fraction
        x = np.full(self.shape, v)
        if self.initial == "centered_void":
            c = [(np.arange(n) + 0.5) / n - 0.5 for n in self.shape]
            r2 = c[0][:, None, None] ** 2 + c[1][None, :, None] ** 2
            if not self.planar:
                r2 = r2 + c[2][None, None, :] ** 2
            hole = r2 < 0.3**2
            x[hole] = 0.0
            x[~hole] = min(1.0, v / max(1e-12, 1.0 - hole.mean()))
        elif self.initial == "random":
            x = np.clip(v + 0.25 * min(v, 1 - v) * (2 * rng.random(self.shape) - 1), 0, 1)
        return x

    def run(self, rng: np.random.Generator | None = None, callback=None) -> CellDesign:
        """Optimize; ``callback(iteration, density, objective)`` is called every iteration,
        and stops the optimization there when it returns True (the design so far, not
        converged)."""
        rng = np.random.default_rng() if rng is None else rng
        if self.method == "tobs":
            return self._tobs(rng, callback)
        t0 = time.perf_counter()
        n = int(np.prod(self.shape))
        cell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics=self.physics,
            material=self.material,
            cases=self.cases,
            tol=self.solver_tol,
        )
        filt = DensityFilter(self.shape, self.filter_radius)
        sym = Symmetry(self.shape, self.symmetry)
        p, eps = self.penalty, self.eps
        beso = self.method == "beso"
        hca = self.method == "hca"
        use_filter = not (beso or hca)
        beta = 1.0 if (self.projection > 0 and not (beso or hca)) else 0.0
        x = sym(self.initial_design(rng))
        if beso:
            x = np.where(self.initial_design(rng) < self.volume_fraction, 1e-3, 1.0)
            x = sym(x)
            current_volume = float(x.mean())
        n_cons = 1 + self.extra_constraints()
        mma = MMA(n, n_cons, 0.0, 1.0, move=self.move) if self.method == "mma" else None
        hood = offsets("moore", 1, dims=2 if self.planar else 3, include_center=True)

        def to_design(g, factor):
            """Derivatives with respect to the design variables (chain rule through the
            interpolation, projection, filter and symmetry)."""
            g = g.reshape(self.shape) * factor
            return sym(filt.transpose(g) if use_filter else g)

        hist = {
            "iteration": [],
            "objective": [],
            "volume": [],
            "change": [],
            "beta": [],
            "solver_iterations": [],
        }
        if self.extra_constraints():
            hist["constraint"] = []  # the largest, relative: met at 0 and below
        scale0 = None
        alpha_old = None
        converged = False
        it = 0
        extra = []
        density = x
        tensor = np.full((6, 6), np.nan)
        value = np.nan
        for it in range(1, self.iterations + 1):
            xt = filt(x) if use_filter else x
            density = heaviside(xt, beta) if beta > 0 else xt
            s = eps + (1.0 - eps) * density**p
            ds = (1.0 - eps) * p * np.maximum(density, 1e-12) ** (p - 1)
            before = cell.iterations
            tensor, energies = cell.solve(s)
            value, grad_s, extra = self.objective_value(tensor, cell, energies, it)
            dproj = heaviside_derivative(xt, beta) if beta > 0 else np.ones(self.shape)
            g_x = to_design(grad_s, ds * dproj)
            g_v = to_design(np.full(self.shape, 1.0 / n), dproj)
            volume = float(density.mean())
            if self.method == "oc":
                x_new = self._oc(x, g_x, g_v, filt, beta, sym)
            elif self.method == "mma":
                if scale0 is None:
                    scale0 = 10.0 / max(abs(value), 1e-12)
                cons = [volume / self.volume_fraction - 1.0] + [c for c, _ in extra]
                grads = [g_v.ravel() / self.volume_fraction]
                grads += [to_design(g, ds * dproj).ravel() for _, g in extra]
                x_new = mma.update(
                    x.ravel(), scale0 * value, scale0 * g_x.ravel(), cons, np.array(grads)
                )
                x_new = sym(np.clip(x_new.reshape(self.shape), 0.0, 1.0))
            elif beso:
                current_volume = max(
                    self.volume_fraction, current_volume * (1.0 - self.evolution_rate)
                )
                alpha = filt(-g_x)
                if alpha_old is not None:
                    alpha = 0.5 * (alpha + alpha_old)
                alpha_old = alpha
                x_new = sym(self._beso_threshold(sym(alpha), current_volume))
                x_new = np.where(x_new >= 0.5, 1.0, 1e-3)
            else:
                x_new = self._hca(x, -g_x, hood, sym)
            change = float(np.max(np.abs(x_new - x)))
            x = x_new
            hist["iteration"].append(it)
            hist["objective"].append(float(value))
            hist["volume"].append(volume)
            hist["change"].append(change)
            hist["beta"].append(beta)
            hist["solver_iterations"].append(cell.iterations - before)
            if "constraint" in hist:
                hist["constraint"].append(float(max(c for c, _ in extra)))
            if callback is not None and callback(it, density, value) is True:
                break  # stopped by the caller: the design so far
            if beso:
                done = (
                    current_volume <= self.volume_fraction + 1e-12
                    and len(hist["objective"]) > 10
                    and np.ptp(hist["objective"][-10:]) <= self.tolerance * abs(value)
                )
            else:
                done = change < self.tolerance
            sharp = beta == 0.0 or beta >= self.projection
            if done and sharp:
                converged = True
                break
            if beta > 0 and not sharp and (done or it % 40 == 0):
                beta = min(2.0 * beta, self.projection)
                if mma is not None:
                    mma.reset()
        xt = filt(x) if use_filter else x
        density = heaviside(xt, beta) if beta > 0 else xt
        if it == 0:  # no iteration: the start as it is
            tensor, energies = cell.solve(eps + (1.0 - eps) * density**p)
            value, _, extra = self.objective_value(tensor, cell, energies, 0)
        binary = density > 0.5
        # the black-and-white design, with true voids and a tight tolerance
        bcell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics=self.physics,
            material=self.material,
            tol=1e-6,
        )
        binary_tensor, _ = bcell.solve(binary.astype(float))
        self.tell(extra, binary_tensor)
        return CellDesign(
            density=density,
            design=x,
            tensor=tensor,
            binary_tensor=binary_tensor,
            objective=float(value),
            volume_fraction=float(density.mean()),
            binary_fraction=float(binary.mean()),
            iterations=it,
            converged=converged,
            history=hist,
            settings=self.settings(),
            time_s=time.perf_counter() - t0,
        )

    # -- binary designs (TOBS) -------------------------------------------------------------

    def _flip_estimates(self, gradient, solid, filt: DensityFilter | None = None) -> np.ndarray:
        """The changes of a function of the voxel scales estimated for every voxel turning
        solid, from its derivatives ``gradient`` with respect to the scales (the flip
        estimates of TOBS): ``(1 - eps) dF / ds_e`` on the ``solid`` voxels, the change of
        their removal to the first order reversed (their mutual energies, as eq. 5 of
        Sivapuram & Picelli 2018 and eq. 10 of Sivapuram, Picelli & Xie 2018: the derivative
        of SIMP, ``p`` times more, eq. 19 of Picelli et al. 2021, would count every flip ``p``
        times over), and none of its own on a void voxel, whose tangent at the floor would
        weigh the large strains of the void with the moduli of the solid (SIMP's derivative
        vanishes there too); the filter ``filt`` then gives the void voxels near the solid the
        estimates of the solid around them (Huang and Xie 2007)."""
        g = np.asarray(gradient, dtype=float).reshape(self.shape)
        out = np.where(np.asarray(solid, dtype=bool).reshape(self.shape), (1.0 - self.eps) * g, 0.0)
        return out if filt is None else filt(out)

    def _binary_start(self, rng, sym: Symmetry) -> np.ndarray:
        """The binary start of TOBS: as for BESO, the voxels of the start below the volume
        fraction void and the others solid (``uniform``: all solid; densities given: those
        of 1/2 or more solid), then the voxels of 1/2 or more of its mean over the symmetry
        group."""
        start = self.initial_design(rng)
        solid = start >= (self.volume_fraction if isinstance(self.initial, str) else 0.5)
        return (sym(solid.astype(float)) >= 0.5).astype(float)

    def _tobs(self, rng, callback) -> CellDesign:
        """TOBS (:mod:`morphogen.optimization.tobs`): voxels solid or void at every
        iteration, the steps integer linear programs on the orbits of the symmetry, the flip
        estimates filtered (:meth:`_flip_estimates`) and averaged with those of the iteration
        before (eq. 27 of Picelli et al. 2021, whatever the constraints: they turn it off with
        two, their section 4.6); the volume exact, the other constraints those of
        :meth:`objective_value`.
        Every iterate is a design: the one returned is the best evaluated that meets the
        constraints (the last, when none does)."""
        from morphogen.optimization.tobs import binary_step, relaxed_changes, settled

        t0 = time.perf_counter()
        n = int(np.prod(self.shape))
        cell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics=self.physics,
            material=self.material,
            cases=self.cases,
            tol=self.solver_tol,
        )
        filt = DensityFilter(self.shape, self.filter_radius)
        sym = Symmetry(self.shape, self.symmetry)
        orbit = sym.orbits()
        size = np.bincount(orbit).astype(float)  # the voxels of each orbit
        first = np.unique(orbit, return_index=True)[1]  # a voxel of each
        eps = self.eps
        x = self._binary_start(rng, sym)
        flips = max(self.flip_limit * n, 2.0 * float(size.max()))  # an exchange at least
        keys = ("iteration", "objective", "volume", "change", "beta", "solver_iterations",
                "added", "removed")  # fmt: skip
        hist = {key: [] for key in keys}
        if self.extra_constraints():
            hist["constraint"] = []  # the largest, relative: met at 0 and below
        previous = None
        evaluated = None  # the solution of the design, kept while no voxel flips
        converged = False
        best = None  # the best design evaluated that meets the constraints
        it = 0
        if self.iterations == 0:  # the start as it is
            tensor, energies = cell.solve(eps + (1.0 - eps) * x)
            value, _, extra = self.objective_value(tensor, cell, energies, 0)
        for it in range(1, self.iterations + 1):
            if evaluated is None:
                before = cell.iterations
                tensor, energies = cell.solve(eps + (1.0 - eps) * x)
                evaluated = (tensor, energies, cell.iterations - before)
                solved = evaluated[2]
            else:  # the same design: its solution again
                tensor, energies, _ = evaluated
                solved = 0
            value, grad_s, extra = self.objective_value(tensor, cell, energies, it)
            solid = x > 0.5
            gradients = [grad_s, *(g for _, g in extra)]
            estimates = [self._flip_estimates(g, solid, filt) for g in gradients]
            if previous is not None:  # the mean with the last iteration's, for stability
                estimates = [0.5 * (a + b) for a, b in zip(estimates, previous, strict=True)]
            previous = estimates
            volume = float(x.mean())
            hist["iteration"].append(it)
            hist["objective"].append(float(value))
            hist["volume"].append(volume)
            hist["beta"].append(0.0)
            hist["solver_iterations"].append(solved)
            if "constraint" in hist:
                hist["constraint"].append(float(max(c for c, _ in extra)))
            met = volume <= self.volume_fraction + 1e-12 and all(c <= SLACK for c, _ in extra)
            if met and (best is None or value < best[0]):
                best = (float(value), x.copy(), tensor)
            done = met and settled(hist["objective"], self.window, self.tolerance)
            stop = callback is not None and callback(it, x, value) is True
            if done or stop or it == self.iterations:
                converged = done
                for key in ("added", "removed", "change"):
                    hist[key].append(0)
                break
            values = [volume, *(c + 1.0 for c, _ in extra)]  # the others: g / G - 1 <= 0
            limits = [self.volume_fraction] + [1.0] * len(extra)
            rows = [size / n] + [np.bincount(orbit, e.ravel(), len(size)) for e in estimates[1:]]
            dx, _ = binary_step(
                x.ravel()[first],
                np.bincount(orbit, estimates[0].ravel(), len(size)),
                np.array(rows),
                relaxed_changes(values, limits, self.relaxation),
                flips,
                weights=size,
            )
            added, removed = int(size[dx > 0].sum()), int(size[dx < 0].sum())
            hist["added"].append(added)
            hist["removed"].append(removed)
            hist["change"].append((added + removed) / n)
            if added + removed:
                x = (x.ravel()[first] + dx)[orbit].reshape(self.shape).astype(float)
                evaluated = None
        if best is not None:
            value, x, tensor = best
            extra = []  # (met)
        # the black-and-white design, with true voids and a tight tolerance
        bcell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics=self.physics,
            material=self.material,
            tol=1e-6,
        )
        binary_tensor, _ = bcell.solve(x)
        self.tell(extra, binary_tensor)
        return CellDesign(
            density=x.copy(),
            design=x.copy(),
            tensor=tensor,
            binary_tensor=binary_tensor,
            objective=float(value),
            volume_fraction=float(x.mean()),
            binary_fraction=float(x.mean()),
            iterations=it,
            converged=converged,
            history=hist,
            settings=self.settings(),
            time_s=time.perf_counter() - t0,
        )

    # -- updates -------------------------------------------------------------------------

    def _volume_of(self, x, filt, beta) -> float:
        xt = filt(x)
        return float((heaviside(xt, beta) if beta > 0 else xt).mean())

    def _oc(self, x, g_x, g_v, filt, beta, sym):
        """Optimality criteria with a bisection on the Lagrange multiplier."""
        b0 = np.maximum(-g_x, 1e-30) / np.maximum(g_v, 1e-30)
        lo, hi = 0.0, float(b0.max()) * 1e3 + 1e-30
        x_new = x
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            x_new = np.clip(
                x * np.sqrt(b0 / mid),
                np.maximum(0.0, x - self.move),
                np.minimum(1.0, x + self.move),
            )
            if self._volume_of(x_new, filt, beta) > self.volume_fraction:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-9 * (hi + lo):
                break
        return sym(x_new)

    def _beso_threshold(self, alpha, volume) -> np.ndarray:
        """Solid voxels: the ``volume`` fraction of highest sensitivity numbers."""
        n_solid = round(volume * alpha.size)
        out = np.zeros(alpha.size)
        if n_solid > 0:
            order = np.argsort(-alpha.ravel(), kind="stable")
            out[order[:n_solid]] = 1.0
        return out.reshape(alpha.shape)

    def _hca(self, x, stimulus, hood, sym):
        """Hybrid cellular automaton: proportional control of each voxel's density by the
        mean stimulus of its Moore neighbourhood, around a set point fixed by the volume."""
        local = kernel_sum(np.maximum(stimulus, 0.0), hood) / len(hood)
        local = sym(local)
        lo, hi = 1e-30, float(local.max()) * 1e3 + 1e-30
        x_new = x
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            x_new = np.clip(
                x + self.move * (local / mid - 1.0),
                np.maximum(1e-3, x - self.move),
                np.minimum(1.0, x + self.move),
            )
            if x_new.mean() > self.volume_fraction:
                lo = mid
            else:
                hi = mid
            if hi / lo < 1.0 + 1e-9:
                break
        return sym(x_new)
