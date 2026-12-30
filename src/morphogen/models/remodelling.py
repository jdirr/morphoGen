"""Trabecular bone shaped by its remodelling: packets of bone exchanged at random at its surface,
resorbed at random and deposited where the mechanical stimulus is high.

Bone is renewed through life by its remodelling: osteoclasts resorb packets of bone at its
surface and osteoblasts deposit new ones, in trabecular bone half-cylindrical trenches on the
surface of the trabeculae (Hartmann et al. 2011). The renewal is controlled mechanically: the
osteocytes in the bone sense its loading and signal to the cells at its surface (Hartmann et
al. 2011; Fratzl and Weinkamer 2007, section 6.2). The lattice model of Weinkamer et al.
(2004), Dunlop et al. (2009) and Hartmann et al. (2011) describes it with cubic cells (voxels,
17 um in the articles, a scale set by the thickness of the trabeculae), each bone or marrow:

* at a step, the sites of the interface between bone and marrow are visited: a bone cell is
  resorbed (becomes marrow) with the probability ``p_res``, a marrow cell becomes bone with
  the probability ``p_dep(s)``, ``s`` the stimulus that reaches the site from its bone
  neighbours (Dunlop et al. 2009; Hartmann et al. 2011);
* the local stimulus of a bone cell is its volume change under the load, the trace of its
  strain (Dunlop et al. 2009; Hartmann et al. 2011), or its strain energy density ``W``
  (Ruimerman et al. 2005, as cited by Hartmann et al. 2011), here as the equivalent strain
  ``sqrt(2 W / E)``. The articles estimate the strains by a "painting" algorithm, about a
  hundred times faster than finite elements: a loaded trabecula takes a strain along the load
  inversely proportional to its cross-section, and these strains, summed over the three
  directions of the load, are the volume changes of its cells (Dunlop et al. 2009). For a
  trabecula loaded along its axis, ``sqrt(2 W / E)`` is that strain; the trace of the elastic
  strain is ``1 - 2 nu`` times it;
* the stimuli of the bone neighbours of a site add up by one of the rules of Hartmann et al.
  (2011): ``sum`` (Dunlop et al. 2009), ``total`` (the sum over the faces of the cell, 6 in
  space, 4 in the plane), ``mean`` (over the bone neighbours), ``maximum``;
* the remodelling rules of Dunlop et al. (2009, Table 1), the stimulus in microstrain:
  ``linear`` (``p_res`` constant, ``p_dep = beta s``, ``beta = 1e-5``), ``step``
  (``p_dep = alpha`` above ``eps_c``, 0 below: ``alpha = 0.1``, ``eps_c = 2000``), ``frost``
  (``p_dep = beta s`` below ``eps_c``, ``beta eps_c`` over the lazy zone of width
  ``Delta eps`` above it, ``beta (s - Delta eps)`` beyond: ``beta = 1e-5``, ``eps_c = 870``,
  ``Delta eps = 500``) and ``linear2`` (``p_res = alpha - beta s``, ``p_dep = gamma + beta
  s``: ``alpha = 0.015``, ``gamma = 0.005``, ``beta = 5e-6``); ``p_res = 0.01`` with the
  first three (Dunlop et al. 2009, Fig. 5a). ``random`` is the control of Hartmann et al.
  (2011, Fig. 8a): every bone cell, inside the bone as at its surface, is renewed in place
  with the probability ``p_res`` (a Poisson process, the structure unchanged).

The strains here are those of linear elasticity, computed at each step (or every
``solve_every`` steps) by the FFT solver of morphoGen (:mod:`morphogen.homogenization.fft`) on
the image of the lattice, periodic, under a macroscopic stress, the marrow (empty in the
articles) a compliant phase. The load of the articles is a stress of 1.7 MPa along the spine
(2000 N on about 1200 mm^2 of a vertebra during physical activity), with lateral loads from the
bulging of the vertebra, on bone of Young's modulus 15 GPa (Dunlop et al. 2009; Hartmann et
al. 2011).

Closed forms (Hartmann et al. 2011, Eq. 1 to 3). The stimulus of a column of cross-section
``A`` loaded along its axis is ``K / A``, so that the linear rule deposits with ``p_dep = beta K
/ A`` and the area changes at ``dA/dt = beta (K / A) S_dep - p_res S_res``, linear in ``1 / A``
(``S_dep``, ``S_res``: the surfaces available to deposition and to resorption): the column
reaches ``A_ss = (beta / p_res) (S_dep / S_res) K`` whatever its start, 12 % of the volume in
their simulations with the total stimulus (Fig. 3). In a plane lattice loaded along its
extrusion, every cell of bone is a prism that carries the load, and with the Poisson ratio of
the marrow that of the bone the fields are uniform: the local stimulus is exactly ``|sigma| /
(E (phi + r (1 - phi)))`` (energy; ``1 - 2 nu`` times it for the volume change), ``phi`` the
volume fraction of the bone and ``r`` the stiffness of the marrow over that of the bone, and
the volume fraction reaches the closed form. From a dense start the stochastic remodelling
forms a network of trabeculae along the main loads (Dunlop et al. 2009, Fig. 2; Hartmann et al.
2011, Fig. 7) whose volume fraction settles at about 15 % with the three first rules (Dunlop
et al. 2009, Fig. 3a), grows linearly with the load, about 8 % for 10 % more load (Fig. 5a),
and which coarsens: fewer, thicker trabeculae (Table 2).

Time: the turnover of trabecular bone, the time to remodel once its volume, is about 4 years
in a healthy adult (Eriksen 1986, as cited by Dunlop et al. 2009 and Hartmann et al. 2011);
about 25 % of trabecular bone is renewed each year (Fratzl and Weinkamer 2007). A step lasts
``step_time``, by default the turnover times the fraction of the bone resorbed at a step over
the second half of the run. The age of each bone cell is kept: renewed at random, the bone has
exponentially distributed ages of mean the turnover; renewed only at its surface, it has more
old bone, in the cores of the trabeculae (Hartmann et al. 2011, Fig. 8a).

Mineral content. A new packet is not mineralized; it reaches more than half of its final
mineral content in about 10 days, then mineralizes slowly over years (Fratzl and Weinkamer
2007, section 6.2). Hartmann et al. (2011) convert the ages with the law of Ruffoni et al.
(2007), which their article does not write, derived from the BMDD of healthy adults with a
resorption independent of the age of the bone, that is exponential ages. Here the law has a
fast primary phase and a secondary one logarithmic in the age (:func:`mineral_content`), its
form and its constants chosen so that the bone mineralization density distribution (BMDD) of
bone renewed at random is the reference BMDD of healthy adults: a peak at 23.0 wt% Ca, 3.0
wt% Ca wide at half maximum (Hartmann et al. 2011, Fig. 8b, from Roschger et al. 2003; read
from the figure). The BMDD of their remodelling at the surface peaks lower, at 22.2 to 22.6
wt% Ca, with a longer tail of highly mineralized bone (Hartmann et al. 2011, Fig. 8b).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy import special

from morphogen._utils import check_fraction, check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.automata import _LatticeModel
from morphogen.models.base import Model, param, register, register_kind
from morphogen.models.lattice_field import LatticeField, _decode, _encode, lattice_shape
from morphogen.models.nested import _child_seeds
from morphogen.seeding import SeedLike, make_rng

MARROW, BONE = 0, 1

RULES = ("linear", "step", "frost", "linear2", "random")
STIMULI = ("energy", "volumetric")
INTEGRATIONS = ("sum", "total", "mean", "maximum")
INITIALS = ("dense", "column")

#: The constants of the remodelling rules (Dunlop et al. 2009, Table 1; the stimulus in
#: microstrain), and the resorption probability of the load scan of their Fig. 5a
RULE_CONSTANTS = {
    "linear": {"resorption": 0.01, "slope": 1e-5},
    "step": {"resorption": 0.01, "deposition": 0.1, "threshold": 2000.0},
    "frost": {"resorption": 0.01, "slope": 1e-5, "threshold": 870.0, "lazy_zone": 500.0},
    "linear2": {"resorption": 0.015, "deposition": 0.005, "slope": 5e-6},
    "random": {"resorption": 0.01},
}

#: Days in a year (the ages and the turnover in years, the constants of mineralization in days)
DAYS = 365.25

#: The relative residual of the conjugate gradients of the elastic problems (the local
#: stimulus of a remodelled structure within 0.5 % of that of a converged solve, 4.5e-4 on
#: average)
TOLERANCE = 1e-3
#: The fraction of the norm of the forces of the cells (without their cancellation) below
#: which the residual is not taken relative to the right-hand side (see :class:`_Elasticity`)
FLOOR = 0.25
#: The macroscopic strain of a step is that of the previous one, scaled to the load (one
#: solve), and corrected for the next step when the stress so obtained departs from the load
#: by more than :data:`CORRECT`; the stiffness of the structure is computed again (one solve
#: per unit strain) when it departs by more than :data:`MISMATCH`, and at least every
#: EXACT_EVERY steps
EXACT_EVERY = 100
#: The departure of the stress of a step from the load (relative) beyond which the stiffness of
#: the structure is computed again
MISMATCH = 0.1
#: The departure of the stress of a step from the load (relative) beyond which its strain is
#: corrected for the next step
CORRECT = 0.005
#: The strains of a two-dimensional lattice: the plane and the axial strain (generalized plane
#: strain), the anti-plane shears (23, 31) uncoupled from them
PLANE_COMPONENTS = (0, 1, 2, 5)

#: The width at half maximum of the density ``w exp(-w)`` of ``ln w``: ``ln(w2 / w1)``
_GUMBEL_WIDTH = 2.4464


# -- the rules ------------------------------------------------------------------------------


def deposition_probability(rule: str, s, constants: dict) -> np.ndarray:
    """The probability that a marrow cell of the surface becomes bone at a step, for the
    stimulus ``s`` (microstrain) that reaches it (Dunlop et al. 2009, Table 1)."""
    s = np.asarray(s, dtype=float)
    if rule == "linear":
        p = constants["slope"] * s
    elif rule == "step":
        p = np.where(s >= constants["threshold"], constants["deposition"], 0.0)
    elif rule == "frost":
        eps_c, width = constants["threshold"], constants["lazy_zone"]
        p = constants["slope"] * np.where(s < eps_c, s, np.where(s < eps_c + width, eps_c,
                                                                 s - width))  # fmt: skip
    elif rule == "linear2":
        p = constants["deposition"] + constants["slope"] * s
    else:
        p = np.zeros_like(s)
    return np.clip(p, 0.0, 1.0)


def resorption_probability(rule: str, s, constants: dict) -> np.ndarray:
    """The probability that a bone cell of the surface is resorbed at a step: constant, or
    ``alpha - beta s`` for the rule ``linear2`` (Dunlop et al. 2009, Table 1)."""
    s = np.asarray(s, dtype=float)
    if rule == "linear2":
        p = constants["resorption"] - constants["slope"] * s
    else:
        p = np.full(s.shape, constants["resorption"])
    return np.clip(p, 0.0, 1.0)


def mineral_content(age, primary: float = 17.5, primary_time: float = 3.0,
                    rate: float = 1.23, secondary_time: float = 16.5) -> np.ndarray:  # fmt: skip
    """The calcium content (wt% Ca) of bone of ``age`` years: a primary phase that reaches
    ``primary`` with the time constant ``primary_time`` (days), and a secondary one that adds
    ``rate`` per unit of the natural logarithm of ``1 + age / secondary_time`` (days)::

        c(a) = primary (1 - exp(-a / tau_p)) + rate ln(1 + a / tau_s).

    New bone mineralizes to more than half its final content in about 10 days, then slowly over
    years (Fratzl and Weinkamer 2007, section 6.2); the form of the secondary phase and the
    constants are chosen here (see :func:`random_bmdd`)."""
    a = np.asarray(age, dtype=float) * DAYS
    return primary * (-np.expm1(-a / primary_time)) + rate * np.log1p(a / secondary_time)


def random_bmdd(calcium, turnover: float = 4.0, primary: float = 17.5, rate: float = 1.23,
                secondary_time: float = 16.5) -> np.ndarray:  # fmt: skip
    """The BMDD (density per wt% Ca) of bone renewed at random with the ``turnover`` (years):
    its ages are exponential of mean the turnover, ``w = (tau_s + a) / T`` is exponential from
    ``tau_s / T``, and ``c = c_p + k ln(w T / tau_s)`` (:func:`mineral_content` without its
    primary phase, which concerns about 1 % of the bone): ``p(c) = (w / k) exp(tau_s / T - w)``,
    zero below ``c_p``. It peaks at ``c_p + k ln(T / tau_s)`` (``w = 1``), ``2.446 k`` wide at
    half maximum, its tail longer on the side of young bone."""
    c = np.asarray(calcium, dtype=float)
    ratio = secondary_time / (DAYS * turnover)
    with np.errstate(over="ignore"):
        w = ratio * np.exp((c - primary) / rate)
        out = (w / rate) * np.exp(ratio - w)
    return np.where(c >= primary, out, 0.0)


# -- the mechanics --------------------------------------------------------------------------


@functools.cache
def _elasticity():
    """The class of the elastic problems of the states of the lattice, defined when first
    needed (the solver imports the models)."""
    from morphogen.homogenization.fft import (
        FFTElasticProblem,
        FourierPreconditioner,
        apply_operator,
    )
    from morphogen.homogenization.solvers import SolveInfo, conjugate_gradient, norm

    class _Elasticity(FFTElasticProblem):
        """The periodic elastic problem of a state of the lattice, whose conjugate gradients start
        from ``guess`` (the fluctuation of a previous state, when given: the structure changes by a
        few cells from a step to the next) and stop when the residual is below the tolerance times
        the norm of the right-hand side, or :data:`FLOOR` times the norm of the forces of the cells
        without their cancellation, whichever is larger: the right-hand sides of heterogeneous
        structures are 0.26 to 0.7 of it, a nearly uniform field needs no more."""

        guess: np.ndarray | None = None

        def _solve(self, rhs, scale: float):
            nx, ny, nz = self.shape
            mats = self.element_matrices
            if self._preconditioner is None:
                self._preconditioner = FourierPreconditioner.from_element(
                    self.shape, self._reference_element(), 3
                )

            def apply(v):
                out = np.empty_like(v)
                apply_operator(nx, ny, nz, 3, self.mat, mats, v, out)
                return out

            x0 = np.zeros_like(rhs) if self.guess is None else self.guess
            residual = rhs if self.guess is None else rhs - apply(x0)
            nb, nr = norm(rhs), norm(residual)
            target = self.tol * max(nb, FLOOR * scale)
            if nr <= target:
                return x0, SolveInfo("fft", rhs.size, 0, nr / max(nb, target), 0.0, 0.0)
            maxiter = self.maxiter or 20 * int(max(self.shape)) + 1000
            dx, it, res = conjugate_gradient(apply, self._preconditioner, residual, target / nr,
                                             maxiter)  # fmt: skip
            return x0 + dx, SolveInfo("fft", rhs.size, it, res * nr / max(nb, target), 0.0, 0.0)

    return _Elasticity


class _Mechanics:
    """The local strains of the cells of a periodic lattice of bone and marrow under a
    macroscopic stress (Voigt components), by the FFT solver of morphoGen.

    The stress is prescribed by condensation: one solve per unit strain gives the stiffness
    ``C`` of the structure, and the strain ``C^-1 Sigma`` its fields. At the next steps, one
    solve: the macroscopic strain of the previous step (plus ``C^-1`` times the stress it then
    missed, when more than :data:`CORRECT` of the load), scaled to the load in the sense of
    least squares; the condensation again when the stress misses the load by more than
    :data:`MISMATCH`, and every :data:`EXACT_EVERY` steps. Each solve starts from the fields
    of the previous one."""

    def __init__(self, shape, spacing, young: float, poisson: float, marrow: float, stress,
                 plane: bool) -> None:  # fmt: skip
        from morphogen.homogenization.fft import reference_moduli
        from morphogen.homogenization.materials import Material, isotropic_matrix, lame

        size = tuple(float(n * h) for n, h in zip(shape, spacing, strict=True))
        self.shape = tuple(int(n) for n in shape)
        self.grid = Grid(Domain(size=size, periodic=True), self.shape)
        self.young = float(young)
        self.materials = {
            MARROW: Material(young=marrow * young, poisson=poisson),
            BONE: Material(young=young, poisson=poisson),
        }
        lam, mu = lame(young, poisson)
        matrices = np.array(
            [isotropic_matrix(marrow * lam, marrow * mu), isotropic_matrix(lam, mu)]
        )
        self.reference = reference_moduli(matrices, True)
        self.stress = np.asarray(stress, dtype=float)
        self.components = list(PLANE_COMPONENTS if plane else range(6))
        self.units: dict[int, np.ndarray] = {}
        self.compliance: np.ndarray | None = None
        self.strain: np.ndarray | None = None
        self.field: np.ndarray | None = None
        self.correction = np.zeros(6)
        self.preconditioner = None
        self.missed = 0.0
        self.since_exact = 0
        self.solves = 0
        self.iterations = 0

    def _run(self, problem, x: np.ndarray, guess) -> np.ndarray:
        problem.guess = guess
        w, info = problem._field(np.asarray(x, dtype=float), 0.0)
        self.iterations += int(info.iterations)
        if self.preconditioner is None:
            self.preconditioner = problem._preconditioner
        return w

    def _condense(self, problem):
        """The macroscopic strain of the load and its fields, by the unit strains."""
        comps = self.components
        stiffness = np.zeros((6, 6))
        units = {}
        for j in comps:
            e = np.zeros(6)
            e[j] = 1.0
            units[j] = self._run(problem, e, self.units.get(j))
            stiffness[:, j] = problem._dual(units[j], e, 0.0)
        self.units = units
        self.compliance = np.linalg.inv(stiffness[np.ix_(comps, comps)])
        x = np.zeros(6)
        x[comps] = self.compliance @ self.stress[comps]
        # the sum of the unit fields, solved again: the next steps start from it
        w = self._run(problem, x, sum(x[j] * units[j] for j in comps))
        self.correction = np.zeros(6)
        self.since_exact = 0
        return x, w

    def solve(self, bone: np.ndarray):
        """The strains (tensor components, per cell: ``shape + (6,)``) and the energy densities
        ``sigma : eps`` of the cells, and the macroscopic strain (Voigt, engineering shears)."""
        from morphogen.homogenization import kernels

        self.solves += 1
        if not self.stress.any():
            zero = np.zeros(self.shape)
            return np.zeros((*self.shape, 6)), zero, np.zeros(6)
        image = VoxelImage.from_grid(bone.astype(np.uint8), self.grid, name="phase")
        problem = _elasticity()(image, self.materials, tol=TOLERANCE, reference=self.reference)
        problem._preconditioner = self.preconditioner
        comps = self.components
        if self.strain is None or self.since_exact >= EXACT_EVERY:
            x, w = self._condense(problem)
        else:
            x = self.strain + self.correction
            guess = self.field + sum(self.correction[j] * self.units[j] for j in comps)
            w = self._run(problem, x, guess)
            sigma = problem._dual(w, x, 0.0)[comps]
            target = self.stress[comps]
            scale = float(np.dot(target, sigma) / np.dot(sigma, sigma))
            missed = target - scale * sigma
            share = float(np.linalg.norm(missed) / np.linalg.norm(target))
            if share > MISMATCH:
                x, w = self._condense(problem)
            else:
                x, w = scale * x, scale * w
                self.correction = np.zeros(6)
                if share > CORRECT:
                    self.correction[comps] = self.compliance @ missed
                self.since_exact += 1
            self.missed = max(self.missed, share)
        self.strain, self.field = x, w
        el = problem.element
        nx, ny, nz = self.shape
        strain, _, energy = kernels.elastic_fields(
            nx, ny, nz, True, problem.mat, problem.table.matrices, problem.table.eigen, 0.0, w,
            el.affine_displacement(x), el.b_mean, el.b_gauss,
        )  # fmt: skip
        return strain.reshape(*self.shape, 6), energy.reshape(self.shape), x


# -- the lattice ----------------------------------------------------------------------------


def _axes(shape) -> list[int]:
    """The axes of a lattice along which the cells have neighbours (the plane: two)."""
    return [a for a in range(3) if shape[a] > 1]


def _bone_neighbours(bone: np.ndarray, axes) -> np.ndarray:
    """The number of bone face neighbours of each cell of a periodic lattice."""
    count = np.zeros(bone.shape, dtype=np.int16)
    for a in axes:
        for shift in (1, -1):
            count += np.roll(bone, shift, axis=a)
    return count


def _neighbour_stimuli(local: np.ndarray, axes) -> tuple[np.ndarray, np.ndarray]:
    """The sum and the largest of the local stimuli of the face neighbours of each cell of a
    periodic lattice (zero in the marrow)."""
    total = np.zeros(local.shape)
    largest = np.zeros(local.shape)
    for a in axes:
        for shift in (1, -1):
            neighbour = np.roll(local, shift, axis=a)
            total += neighbour
            np.maximum(largest, neighbour, out=largest)
    return total, largest


# -- realizations ---------------------------------------------------------------------------


@register_kind
class RemodelledBone(LatticeField):
    """Trabecular bone after its remodelling, on a lattice of the domain: bone (1) or marrow (0)
    in each cell, the age of the bone of each cell (``age``: years since its deposition, NaN in
    the marrow; the bone of the start counts as deposited at the start) and its calcium content
    (``mineral``: wt% Ca after the law of the model, None without it).

    ``attributes["history"]`` follows the remodelling, from the start (index 0) to the end
    (index ``steps``): the ``step`` and the ``time`` (years), the volume fraction of the bone
    (``bone_fraction``, BV/TV) and its surface per unit volume (``bone_surface``, BS/TV), the
    cells resorbed and deposited (or renewed, for the random control) at the step that led to
    the state, the bone cells of the surface (``resorption_sites``), the marrow cells of the
    surface (``deposition_sites``) and the faces between them (``interfaces``) of the state,
    the mean local stimulus of its bone (``stimulus``, microstrain) and the macroscopic strain
    along the axis of the load (``strain``). The other attributes: the time of a step
    (``step_time``) and of the run (``time``), the turnover, the macroscopic strain at the end
    (``macroscopic_strain``, Voigt), the elastic solves and their iterations.
    """

    kind = "bone_remodelling"

    def __init__(self, domain: Domain, phases, age, *, mineral=None, smoothing: float = 0.0,
                 attributes: dict | None = None, **kwargs) -> None:  # fmt: skip
        super().__init__(domain, phases, smoothing=smoothing, attributes=attributes, **kwargs)
        self.age = np.ascontiguousarray(age, dtype=np.float32)
        if self.age.shape != self.phases.shape:
            raise ValueError("age: same shape as phases")
        self.mineral = None if mineral is None else np.ascontiguousarray(mineral, dtype=np.float32)
        if self.mineral is not None and self.mineral.shape != self.phases.shape:
            raise ValueError("mineral: same shape as phases")

    # -- fields of the bone --------------------------------------------------------------

    @property
    def bone_fraction(self) -> float:
        """The volume fraction of the bone (BV/TV)."""
        return float(np.mean(self.phases == BONE))

    def _cell_image(self, values: np.ndarray, name: str, shape, voxel_size, grid) -> VoxelImage:
        if shape is None and voxel_size is None and grid is None:
            grid = self.lattice
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        if self._on_lattice(grid):
            data = values.copy()
        else:
            data = self._sample(grid, lambda p: values[self._nearest(p)])
        return VoxelImage.from_grid(data, grid, name=name, metadata=self.image_metadata())

    def age_image(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The age of the bone (years; NaN in the marrow) at the centres of the voxels of a grid
        (by default the lattice), from the cell of each: a packet has one age."""
        return self._cell_image(self.age, "age", shape, voxel_size, grid)

    def mineral_image(self, shape=None, *, voxel_size=None, grid: Grid | None = None):
        """The calcium content of the bone (wt% Ca; NaN in the marrow) at the centres of the
        voxels of a grid (by default the lattice), as a quantitative backscattered electron
        image shows it (Hartmann et al. 2011, Fig. 7)."""
        if self.mineral is None:
            raise ValueError("this structure has no mineral content (mineralization: false)")
        return self._cell_image(self.mineral, "mineral", shape, voxel_size, grid)

    def bmdd(self, bins=None) -> tuple[np.ndarray, np.ndarray]:
        """The bone mineralization density distribution: the centres of the ``bins`` of calcium
        content (wt% Ca; by default 0.25 wide from 0 to 30) and the density of the bone in each
        (per wt% Ca, of integral one)."""
        if self.mineral is None:
            raise ValueError("this structure has no mineral content (mineralization: false)")
        edges = np.arange(0.0, 30.0001, 0.25) if bins is None else np.asarray(bins, dtype=float)
        values = self.mineral[self.phases == BONE]
        density, edges = np.histogram(values, bins=edges, density=values.size > 0)
        return 0.5 * (edges[1:] + edges[:-1]), density

    def age_distribution(self, bins=None) -> tuple[np.ndarray, np.ndarray]:
        """The centres of the ``bins`` of age (years; by default 40, up to the oldest bone) and
        the density of the bone in each (per year, of integral one), to compare with the
        exponential law of a renewal at random (Hartmann et al. 2011, Fig. 8a)."""
        ages = self.age[self.phases == BONE].astype(float)
        if bins is None:
            bins = np.linspace(0.0, max(float(ages.max(initial=0.0)), 1e-9), 41)
        density, edges = np.histogram(ages, bins=bins, density=ages.size > 0)
        return 0.5 * (edges[1:] + edges[:-1]), density

    # -- description ---------------------------------------------------------------------

    def summary(self) -> dict:
        out = {"lattice": "x".join(str(n) for n in self.shape), "bone_fraction": self.bone_fraction}
        for key in ("steps", "time"):
            if key in self.attributes:
                out[key] = self.attributes[key]
        bone = self.phases == BONE
        if bone.any():
            out["mean_age"] = float(np.mean(self.age[bone], dtype=float))
        return out

    def _geometry(self) -> dict:
        geo = super()._geometry()
        geo["age"] = _encode(self.age)
        if self.mineral is not None:
            geo["mineral"] = _encode(self.mineral)
        return geo

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            _decode(geometry["phases"]),
            _decode(geometry["age"]),
            mineral=_decode(geometry["mineral"]) if "mineral" in geometry else None,
            smoothing=geometry.get("smoothing", 0.0),
            attributes=geometry.get("attributes"),
            **kwargs,
        )


# -- the model ------------------------------------------------------------------------------

_RULE_DOC = (
    "Remodelling rule (Dunlop et al. 2009, Table 1): linear (p_dep = slope s), step "
    "(p_dep = deposition above threshold), frost (slope s below threshold, slope threshold "
    "over the lazy zone above it, slope (s - lazy_zone) beyond), linear2 (p_res = resorption - "
    "slope s, p_dep = deposition + slope s), or random (the control of Hartmann et al. 2011: "
    "every bone cell renewed in place with the probability resorption, the structure unchanged)"
)


@register
@dataclass(frozen=True)
class BoneRemodelling(_LatticeModel):
    """Trabecular bone shaped by stochastic, mechanically regulated remodelling at its surface
    (Weinkamer et al. 2004; Dunlop et al. 2009; Hartmann et al. 2011).

    A lattice of cells of ``cell_size`` (17 um in the articles), bone or marrow, starts as a
    dense block of random porosity (``initial_fraction`` of bone, 0.95 in the articles), a
    column of ``column_diameter`` along the load, or the phase 1 of another model
    (``initial_structure``). At each of ``steps`` steps, the bone cells of its surface are
    resorbed with the probability ``resorption`` and the marrow cells of its surface become
    bone with a probability that grows with the mechanical stimulus that reaches them from their
    bone neighbours (``rule``, ``stimulus``, ``integration``), under the macroscopic ``stress``
    (``axis``: a uniaxial stress, -1.7 MPa along the spine in the articles), the strains by the
    FFT solver of morphoGen (``young``, ``poisson``; the marrow ``marrow`` times as stiff as the
    bone). ``dimension`` 2: a plane lattice, extruded through the thickness of the domain
    (``axis`` 2: the load along the extrusion, every cell of bone a prism that carries it; 0 or
    1: in the plane, its sections plates through the thickness). The realization keeps the age
    and the calcium content of the bone and the history of the remodelling
    (:class:`RemodelledBone`); :meth:`evolution` gives the states along it.
    """

    name = "bone_remodelling"
    phases: ClassVar[dict[int, str]] = {MARROW: "marrow", BONE: "bone"}

    rule: str = param("linear", doc=_RULE_DOC, kind="str")
    resorption: float | None = param(
        None,
        doc="Probability p_res that a bone cell of the surface is resorbed at a step (linear2: "
        "at zero stimulus, alpha; random: that a bone cell is renewed). Default: 0.01 (Dunlop "
        "et al. 2009, Fig. 5a), 0.015 for linear2 (Table 1)",
        kind="fraction",
    )
    slope: float | None = param(
        None,
        doc="beta of the rules linear, frost and linear2: the deposition probability per "
        "microstrain of stimulus. Default: 1e-5, 5e-6 for linear2 (Dunlop et al. 2009, Table 1)",
        unit="1/microstrain",
    )
    deposition: float | None = param(
        None,
        doc="Rule step: the deposition probability above the threshold (alpha, default 0.1); "
        "linear2: at zero stimulus (gamma, default 0.005) (Dunlop et al. 2009, Table 1)",
        kind="fraction",
    )
    threshold: float | None = param(
        None,
        doc="Rules step and frost: the stimulus eps_c above which the step deposits (default "
        "2000), where the lazy zone of frost starts (default 870) (Dunlop et al. 2009, Table 1)",
        unit="microstrain",
    )
    lazy_zone: float | None = param(
        None,
        doc="Rule frost: the width of the lazy zone, over which deposition does not grow with "
        "the stimulus (default 500; Dunlop et al. 2009, Table 1)",
        unit="microstrain",
    )
    stimulus: str = param(
        "energy",
        doc="Local stimulus of a bone cell: energy (the equivalent strain sqrt(2 W / E), W its "
        "strain energy density: the axial strain of a trabecula loaded along its axis, which "
        "the painting algorithm of the articles gives) or volumetric (|trace of the strain|, "
        "the volume change)",
        kind="str",
    )
    integration: str = param(
        "sum",
        doc="How the stimuli of the bone neighbours of a site add up (Hartmann et al. 2011): "
        "sum (Dunlop et al. 2009), total (the sum over the 6 faces, 4 in the plane), mean "
        "(over the bone neighbours) or maximum",
        kind="str",
    )
    stress: float | tuple = param(
        -1.7,
        doc="Macroscopic stress: a uniaxial stress along axis (negative: compression; 2000 N "
        "on about 1200 mm^2 of a vertebra, Dunlop et al. 2009), or its six Voigt components "
        "(11 22 33 23 31 12), in the unit of young",
        kind="vector",
        unit="MPa",
    )
    axis: int = param(
        2,
        doc="Axis of the uniaxial stress and of the initial column (0: x, 1: y, 2: z; in the "
        "plane, 2 is the direction of the extrusion)",
        kind="int",
    )
    young: float = param(
        15000.0,
        doc="Young's modulus of the bone (15 GPa, Dunlop et al. 2009; Hartmann et al. 2011)",
        unit="MPa",
    )
    poisson: float = param(0.3, doc="Poisson's ratio of the bone and of the marrow")
    marrow: float = param(
        1e-3,
        doc="Young's modulus of the marrow over that of the bone: a compliant phase (empty in "
        "the articles)",
        kind="fraction",
    )
    initial: str = param(
        "dense",
        doc="Structure at the start: dense (each cell bone with the probability "
        "initial_fraction) or column (a cylinder of column_diameter along axis, at the centre)",
        kind="str",
    )
    initial_fraction: float = param(
        0.95,
        doc="initial dense: the probability that a cell is bone at the start (0.95, Dunlop et "
        "al. 2009; Hartmann et al. 2011)",
        kind="fraction",
    )
    column_diameter: float | None = param(
        None,
        doc="initial column: its diameter (Hartmann et al. 2011: 170 to 1530 um), by default "
        "a third of the narrowest edge of the domain across the axis",
        unit="length",
    )
    initial_structure: Model | None = param(
        None,
        doc="Model whose phase 1 is the bone at the start, instead of initial",
        kind="model",
    )
    steps: int = param(500, doc="Number of remodelling steps", kind="int")
    turnover: float = param(
        4.0,
        doc="Time to remodel once the volume of the bone (about 4 years in a healthy adult, "
        "Hartmann et al. 2011; Dunlop et al. 2009)",
        unit="years",
    )
    step_time: float | None = param(
        None,
        doc="Time of a step; by default the turnover times the fraction of the bone resorbed "
        "at a step over the second half of the run",
        unit="years",
    )
    solve_every: int = param(
        1, doc="Steps between two computations of the strains (1: at every step)", kind="int"
    )
    mineralization: bool = param(
        True, doc="Keep the calcium content of the bone, from its age", kind="bool"
    )
    mineral_primary: float = param(
        17.5,
        doc="Calcium content reached by the primary mineralization (more than half of the "
        "final one in about 10 days, Fratzl and Weinkamer 2007)",
        unit="wt% Ca",
    )
    primary_time: float = param(3.0, doc="Time constant of the primary mineralization", unit="days")
    mineral_rate: float = param(
        1.23,
        doc="Secondary mineralization: the calcium gained per unit of ln(1 + age / "
        "secondary_time) (with secondary_time, the BMDD of bone renewed at random over 4 "
        "years peaks at 23.0 wt% Ca, 3.0 wt% Ca wide at half maximum: the reference of "
        "Hartmann et al. 2011, Fig. 8b)",
        unit="wt% Ca",
    )
    secondary_time: float = param(
        16.5, doc="Time scale of the start of the secondary mineralization", unit="days"
    )

    def _validate(self) -> None:
        self._validate_lattice()
        if self.rule not in RULES:
            raise ValueError(f"rule: one of {list(RULES)}")
        own = RULE_CONSTANTS[self.rule]
        for name in ("slope", "deposition", "threshold", "lazy_zone"):
            if getattr(self, name) is not None and name not in own:
                users = [r for r, c in RULE_CONSTANTS.items() if name in c]
                raise ValueError(f"{name}: a constant of the rules {', '.join(users)}")
        if self.resorption is not None:
            check_fraction(self.resorption, "resorption", open_interval=False)
        if self.deposition is not None:
            check_fraction(self.deposition, "deposition", open_interval=False)
        for name in ("slope", "threshold", "lazy_zone"):
            if getattr(self, name) is not None:
                check_positive(getattr(self, name), name, allow_zero=True)
        if self.stimulus not in STIMULI:
            raise ValueError(f"stimulus: one of {list(STIMULI)}")
        if self.integration not in INTEGRATIONS:
            raise ValueError(f"integration: one of {list(INTEGRATIONS)}")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        stress = np.atleast_1d(np.asarray(self.stress, dtype=float))
        if stress.size not in (1, 6) or not np.all(np.isfinite(stress)):
            raise ValueError("stress: a number (uniaxial along axis) or six Voigt components")
        if self.dimension == 2 and stress.size == 6 and np.any(stress[3:5]):
            raise ValueError("stress: no anti-plane shear (components 23, 31) in the plane")
        check_positive(self.young, "young")
        if not -1.0 < self.poisson < 0.5:
            raise ValueError("poisson: in (-1, 0.5)")
        check_fraction(self.marrow, "marrow")
        if self.initial not in INITIALS:
            raise ValueError(f"initial: one of {list(INITIALS)}")
        check_fraction(self.initial_fraction, "initial_fraction", open_interval=False)
        if self.column_diameter is not None:
            if self.initial != "column":
                raise ValueError("column_diameter: the diameter of the initial column")
            check_positive(self.column_diameter, "column_diameter")
        if self.steps < 0:
            raise ValueError("steps: must be non-negative")
        check_positive(self.turnover, "turnover")
        if self.step_time is not None:
            check_positive(self.step_time, "step_time")
        if self.solve_every < 1:
            raise ValueError("solve_every: at least 1")
        for name in ("mineral_primary", "mineral_rate"):
            check_positive(getattr(self, name), name, allow_zero=True)
        for name in ("primary_time", "secondary_time"):
            check_positive(getattr(self, name), name)

    # -- constants -----------------------------------------------------------------------

    def constants(self) -> dict[str, float]:
        """The constants of the rule: those given, the others of Dunlop et al. (2009)."""
        out = dict(RULE_CONSTANTS[self.rule])
        for name in out:
            if getattr(self, name) is not None:
                out[name] = float(getattr(self, name))
        return out

    @property
    def mechanical(self) -> bool:
        """Whether the rule depends on the stimulus (all but the random control)."""
        return self.rule != "random"

    def stress_tensor(self) -> np.ndarray:
        """The macroscopic stress, six Voigt components."""
        stress = np.atleast_1d(np.asarray(self.stress, dtype=float))
        if stress.size == 6:
            return stress.copy()
        out = np.zeros(6)
        out[self.axis] = float(stress[0])
        return out

    def mineral(self, age) -> np.ndarray:
        """The calcium content (wt% Ca) of bone of ``age`` years (:func:`mineral_content`)."""
        return mineral_content(age, self.mineral_primary, self.primary_time, self.mineral_rate,
                               self.secondary_time)  # fmt: skip

    # -- generation ----------------------------------------------------------------------

    def _plan(self, domain: Domain):
        """The lattice of the domain, that of the computation (periodic: the domain, or the
        domain enlarged by a quarter of its lattice on each side, at most 32 cells, of which
        it is the window: the elastic fields reach far, the window is that of a larger
        sample), the window, the edges of the cells and the box of the computation."""
        shape = lattice_shape(domain, self.cell_size, self.dimension)
        _, sim, crop = self._window(domain, max(shape) / 4.0)
        h = domain.lengths / np.array(shape, dtype=float)
        lower = np.array([domain.lower[a] - (crop[a].start or 0) * h[a] for a in range(3)])
        box = Domain(size=tuple(np.array(sim) * h), origin=tuple(lower), periodic=domain.periodic,
                     unit=domain.unit)  # fmt: skip
        return shape, sim, crop, h, box

    def _initial(self, domain: Domain, box: Domain, sim, h, rng, seed_info) -> np.ndarray:
        """The bone of the start on the lattice of the computation."""
        if self.initial_structure is not None:
            child = _child_seeds(rng, seed_info, 1)[0]
            micro = self.initial_structure.generate(box, child)
            return micro.voxelize(grid=Grid(box, tuple(sim))).data == 1
        if self.initial == "dense":
            return rng.random(tuple(sim)) < self.initial_fraction
        # a column along the axis, at the centre of the domain
        centres = [box.lower[a] + (np.arange(sim[a]) + 0.5) * h[a] for a in range(3)]
        mesh = np.meshgrid(*centres, indexing="ij")
        across = [a for a in range(3) if a != self.axis and sim[a] > 1]
        if not across:
            return np.ones(tuple(sim), dtype=bool)
        centre = domain.lower + 0.5 * domain.lengths
        r2 = sum((mesh[a] - centre[a]) ** 2 for a in across)
        diameter = self.column_diameter
        if diameter is None:
            diameter = min(domain.lengths[a] for a in across) / 3.0
        return r2 <= (0.5 * diameter) ** 2

    def _local_stimulus(self, mechanics: _Mechanics, bone: np.ndarray):
        """The local stimulus (microstrain) of the cells, zero in the marrow, and the
        macroscopic strain."""
        strain, energy, macro = mechanics.solve(bone)
        if self.stimulus == "energy":
            local = np.sqrt(np.maximum(energy, 0.0) / self.young)
        else:
            local = np.abs(strain[..., 0] + strain[..., 1] + strain[..., 2])
        return np.where(bone, 1e6 * local, 0.0), macro

    def _site_stimulus(self, count, total, largest, z: int) -> np.ndarray:
        """The stimulus that reaches each cell from its bone neighbours."""
        if self.integration == "sum":
            return total
        if self.integration == "total":
            return total / z
        if self.integration == "mean":
            return np.where(count > 0, total / np.maximum(count, 1), 0.0)
        return largest

    def _simulate(self, domain: Domain, rng, seed_info, frames: int = 0):
        """The remodelling on the lattice of the computation: the bone and the step of birth of
        its cells in the window (0: the start), the history (of the window), the fractions of
        the bone resorbed at each step, the frames and the counts of the solves."""
        shape, sim, crop, h, box = self._plan(domain)
        sim = tuple(sim)
        bone = self._initial(domain, box, sim, h, rng, seed_info)
        birth = np.where(bone, 0, -1).astype(np.int32)
        axes = _axes(sim)
        z = 2 * len(axes)
        constants = self.constants()
        mechanics = None
        if self.mechanical and self.steps > 0:
            mechanics = _Mechanics(sim, h, self.young, self.poisson, self.marrow,
                                   self.stress_tensor(), plane=self.dimension == 2)  # fmt: skip
        areas = [float(np.prod([h[b] for b in range(3) if b != a])) for a in range(3)]
        volume = float(np.prod(domain.lengths))
        cells = int(np.prod(shape))
        keys = (
            "step",
            "bone_fraction",
            "bone_surface",
            "resorbed",
            "deposited",
            "resorption_sites",
            "deposition_sites",
            "interfaces",
            "stimulus",
            "strain",
        )
        history: dict[str, list] = {key: [] for key in keys}
        renewal: list[float] = []
        record: list[np.ndarray] = []
        every = max(1, round(self.steps / frames)) if frames > 0 else 0
        local = np.zeros(sim)
        macro = np.zeros(6)

        def observe(k: int, resorbed: int, deposited: int) -> None:
            window = bone[crop]
            count = _bone_neighbours(bone, axes)[crop]
            faces = [np.count_nonzero((bone != np.roll(bone, 1, axis=a))[crop]) for a in axes]
            in_bone = local[crop][window]
            history["step"].append(k)
            history["bone_fraction"].append(float(np.count_nonzero(window)) / cells)
            history["bone_surface"].append(
                float(sum(areas[a] * f for a, f in zip(axes, faces, strict=True))) / volume
            )
            history["resorbed"].append(int(resorbed))
            history["deposited"].append(int(deposited))
            history["resorption_sites"].append(int(np.count_nonzero(window & (count < z))))
            history["deposition_sites"].append(int(np.count_nonzero(~window & (count > 0))))
            history["interfaces"].append(int(sum(faces)))
            history["stimulus"].append(float(in_bone.mean()) if in_bone.size else 0.0)
            history["strain"].append(float(macro[self.axis]))
            if every and (k % every == 0 or k == self.steps):
                record.append(window.astype(np.uint8))

        if mechanics is not None:
            local, macro = self._local_stimulus(mechanics, bone)
        observe(0, 0, 0)
        for k in range(1, self.steps + 1):
            before = int(np.count_nonzero(bone[crop]))
            if self.mechanical:
                count = _bone_neighbours(bone, axes)
                total, largest = _neighbour_stimuli(local, axes)
                s = self._site_stimulus(count, total, largest, z)
                p = np.where(
                    bone,
                    np.where(count < z, resorption_probability(self.rule, s, constants), 0.0),
                    np.where(count > 0, deposition_probability(self.rule, s, constants), 0.0),
                )
                flip = rng.random(sim) < p
                resorbed = flip & bone
                deposited = flip & ~bone
                bone = bone ^ flip
                birth[deposited] = k
                birth[resorbed] = -1
                if k % self.solve_every == 0:
                    local, macro = self._local_stimulus(mechanics, bone)
                else:  # the strains of the last solve, none in the new bone
                    local = np.where(bone & ~deposited, local, 0.0)
            else:  # the random control: renewed in place
                resorbed = bone & (rng.random(sim) < constants["resorption"])
                deposited = resorbed
                birth[resorbed] = k
            n_res = int(np.count_nonzero(resorbed[crop]))
            renewal.append(n_res / before if before else 0.0)
            observe(k, n_res, int(np.count_nonzero(deposited[crop])))
        counts = {
            "solves": mechanics.solves if mechanics else 0,
            "iterations": mechanics.iterations if mechanics else 0,
            "macroscopic_strain": [float(v) for v in macro],
        }
        return bone[crop], birth[crop], history, renewal, record, counts

    def _step_time(self, renewal: list[float]) -> float:
        """The time of a step: given, or the turnover times the mean fraction of the bone
        resorbed at a step over the second half of the run (the bone resorbed in a turnover is
        its volume, Hartmann et al. 2011); the turnover times the resorption probability when
        no bone is resorbed then."""
        if self.step_time is not None:
            return float(self.step_time)
        half = renewal[len(renewal) // 2 :]
        rate = float(np.mean(half)) if half else 0.0
        if rate <= 0.0:
            rate = self.constants()["resorption"]
        return self.turnover * rate

    def generate(self, domain: Domain, seed: SeedLike = None) -> RemodelledBone:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        bone, birth, history, renewal, _, counts = self._simulate(domain, rng, seed_info)
        dt = self._step_time(renewal)
        n = self.steps
        # a cell deposited at the step k, at a time uniform over the step (a stream of its own,
        # the remodelling unchanged): n - k + u steps old; the bone of the start, n steps
        within = np.random.default_rng(_child_seeds(rng, seed_info, 2)[1]).random(bone.shape)
        steps_old = np.where(birth > 0, n - birth + within, float(n))
        age = np.where(bone, steps_old * dt, np.nan).astype(np.float32)
        mineral = None
        if self.mineralization:
            mineral = np.where(bone, self.mineral(np.nan_to_num(age)), np.nan).astype(np.float32)
        history["time"] = [float(k * dt) for k in history["step"]]
        attributes = {
            "steps": n,
            "time": float(n * dt),
            "step_time": float(dt),
            "turnover": float(self.turnover),
            **counts,
            "history": history,
        }
        return RemodelledBone(
            domain,
            bone.astype(np.uint8),
            age,
            mineral=mineral,
            smoothing=self.smoothing,
            attributes=attributes,
            model=self,
            seed=seed_info,
        )

    def evolution(self, domain: Domain, seed: SeedLike = None, frames: int = 20):
        """The phases of the lattice of the domain at about ``frames`` evenly spaced steps of the
        remodelling, from the start to the realization of ``generate(domain, seed)``."""
        rng, seed_info = make_rng(seed)
        *_, record, _ = self._simulate(domain, rng, seed_info, max(1, int(frames)))
        return record

    # -- theory --------------------------------------------------------------------------

    def equilibrium_stimulus(self) -> float | None:
        """The stimulus (microstrain) at which a site is as likely to gain bone as a bone site
        is to lose it: ``p_res / beta`` (linear; frost below the lazy zone, beyond it plus its
        width), the threshold (step), ``(alpha - gamma) / (2 beta)`` (linear2); None for the
        random control."""
        c = self.constants()
        if self.rule == "linear":
            return c["resorption"] / c["slope"] if c["slope"] > 0 else math.inf
        if self.rule == "step":
            return c["threshold"]
        if self.rule == "frost":
            if c["slope"] <= 0:
                return math.inf
            q = c["resorption"] / c["slope"]
            return q if q <= c["threshold"] else q + c["lazy_zone"]
        if self.rule == "linear2":
            return (c["resorption"] - c["deposition"]) / (2.0 * c["slope"])
        return None

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """Closed forms. The turnover and, for the random control, the mean age of the bone (an
        exponential law of mean the turnover). For a uniaxial stress: the stimulus of the
        balance (:meth:`equilibrium_stimulus`); ``strain_constant`` K (microstrain), the local
        stimulus times the volume fraction of bone that carries the load alone along its
        direction (prisms, columns: its stimulus is ``K / (phi + r (1 - phi))``, ``r`` the
        stiffness of the marrow over that of the bone; Hartmann et al. 2011, Eq. 1); for the
        linear rule, ``steady_fraction``, the steady volume fraction of such bone ``A_ss =
        (beta / p_res) (S_dep / S_res) K`` (Hartmann et al. 2011, Eq. 3) when every site of its
        surface has one bone neighbour (``S_dep = S_res``; a sixth of it, a fourth in the plane,
        with the total stimulus): the realizations exceed it by the roughness of their surface.
        With the mineralization, the peak, the width at half maximum and the mean of the BMDD
        of bone renewed at random (:func:`random_bmdd`)."""
        out: dict[str, float] = {"turnover": float(self.turnover)}
        if not self.mechanical:
            out["mean_age"] = float(self.turnover)
        else:
            out["equilibrium_stimulus"] = float(self.equilibrium_stimulus())
            stress = self.stress_tensor()
            if np.count_nonzero(stress) == 1 and stress[self.axis] != 0:
                k = 1e6 * abs(float(stress[self.axis])) / self.young
                if self.stimulus == "volumetric":
                    k *= 1.0 - 2.0 * self.poisson
                out["strain_constant"] = k
                if self.rule == "linear":
                    z = 4 if self.dimension == 2 else 6
                    flat = 1.0 / z if self.integration == "total" else 1.0
                    x = k * flat / out["equilibrium_stimulus"]
                    out["steady_fraction"] = (x - self.marrow) / (1.0 - self.marrow)
        if self.mineralization:
            ratio = self.secondary_time / (DAYS * self.turnover)
            out["bmdd_peak"] = self.mineral_primary + self.mineral_rate * math.log(1.0 / ratio)
            out["bmdd_width"] = _GUMBEL_WIDTH * self.mineral_rate
            out["bmdd_mean"] = self.mineral_primary + self.mineral_rate * math.exp(ratio) * float(
                special.exp1(ratio)
            )
        return out


__all__ = [
    "BoneRemodelling",
    "RemodelledBone",
    "deposition_probability",
    "mineral_content",
    "random_bmdd",
    "resorption_probability",
]
