"""Designs of the intensity of random models: the retention field of an independent
thinning of the units of a model, designed for the properties of its realizations.

The presences of a design of units (:mod:`morphogen.optimization.units`) are the
probabilities of an independent thinning of the units of one realization: the density of a
voxel, ``rho_e = 1 - prod_i (1 - a_ie y_i)``, is the probability that it is covered when
every unit ``i`` is kept with probability ``y_i``. Here the presences come from a field
instead, the retention ``p(x)``: the trilinear interpolation of values ``theta_k`` at the
nodes of a periodic grid over the cell (``controls`` nodes along each axis), at the centre
``c_ri`` of every unit of ``N`` realizations of a model (``realizations``),

    y_ri = H_beta(p(c_ri); u_ri),        p(c) = sum_k w_k(c) theta_k,

``H_beta(.; u)`` the projection of the designs of units of threshold ``u`` instead of 1/2
and ``u_ri`` uniform in [0, 1), drawn once for every unit (common random numbers). For a
small sharpness ``beta`` the projection is near the identity, ``y = p``: the density is the
mean coverage of the thinned realizations. For a large one, ``y = 1[u < p]``: unit ``i`` is
kept with probability ``p(c_i)``, the realizations are those of the model thinned
(:class:`~morphogen.models.thinned.ThinnedModel`, which draws the same thresholds from the
same seeds), and the objective, the mean of theirs, is a sample mean of that of the model.
The continuation of ``beta`` goes from the one to the other. The derivatives follow the
chain of the designs of units,

    d f / d theta_k = (1 / N) sum_r sum_i (d f_r / d y_ri) H'_beta(p(c_ri); u_ri) w_k(c_ri),

the volume is the mean of those of the realizations, and the maxima of conductivities bound
every realization (a constraint each). A risk-averse design (``risk="cvar"``) minimizes the
conditional value at risk of the objectives of the realizations instead of their mean: the
mean of the ``ceil(alpha N)`` worst (:func:`~morphogen.optimization.fracture.cvar`; ``alpha``
1/2 by default, ``1/N`` the worst realization alone), whose derivatives are the mean of theirs
(exact where no two of them tie), so that the design is made for its weak realizations
rather than for the mean of all. With ``refresh`` the realizations are drawn afresh as the
design goes, a new batch of ``N`` every ``refresh`` iterations (the stochastic
approximation of the designs of :mod:`~morphogen.optimization.fracture`, which draw a batch
every iteration): the design then meets the model through many more realizations than one
batch holds, and cannot fit the weak places of a few, which a risk-averse design on fixed
realizations does. Thinning Poisson germs of intensity ``λ`` by ``p``
keeps Poisson germs of intensity ``λ p(x)``: designing ``p`` designs the intensity of an
inhomogeneous Boolean model, whose realizations are drawn afresh at will
(:meth:`IntensityDesign.validate`: those the design never saw). A field coarser than the
units (by default a node every median diameter of the units, or every mean edge of the
grains) and several realizations keep the design from choosing the units of one
realization, which the design of units does (one realization, a node at every unit).
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from morphogen._utils import as_number
from morphogen.optimization.cell import PeriodicCell
from morphogen.optimization.filters import heaviside, heaviside_derivative
from morphogen.optimization.mma import MMA
from morphogen.optimization.topology import CellDesign, CellOptimization
from morphogen.optimization.units import UnitDesign

#: Starts of a design of intensity: a uniform retention, of the volume fraction, or noise
#: about it
INTENSITY_INITIAL = ("uniform", "random")
#: The measures of the objectives of the realizations that a design of intensity minimizes:
#: their mean, or their conditional value at risk (the mean of the worst of them)
RISKS = ("mean", "cvar")
#: The spawn keys of the realizations that train a design and of those that check it
TRAINING, CHECKING = 0, 1


def _domain_and_model(model, domain):
    from morphogen.domain import Domain
    from morphogen.models.base import Model, model_from_config

    model = model if isinstance(model, Model) else model_from_config(model)
    domain = Domain.cube(1.0, periodic=True) if domain is None else domain
    if not getattr(domain, "periodic", False):
        raise ValueError("domain: a periodic box (the cell repeats)")
    return model, domain


@dataclass
class _Sample:
    """A realization of the model that trains a design: its units, their coverage of the
    voxels, the weights of the field at their centres and their thresholds."""

    seed: np.random.SeedSequence
    units: object
    coverage: object
    weights: object
    thresholds: np.ndarray


class IntensityOptimization(CellOptimization):
    """The design of the retention field of an independent thinning of the units of a
    random ``model`` (spheres, fibres, struts or the grains of a tessellation, in the
    periodic box ``domain``, default the unit cube), for the properties of its realizations
    (see the module): the units of ``realizations`` realizations of it (seeds derived from
    ``seed``) are kept with the probability of the field at their centres, the trilinear
    interpolation of its values at ``controls`` nodes along each axis (default: one every
    median diameter of the units, or every mean edge of the grains, 2 at least). The box is
    cut into ``shape`` cubic voxels; ``volume_fraction`` bounds the mean volume of the units
    kept. ``initial``: a ``uniform`` retention (that of the volume fraction), ``random``
    values about it, or the values at the nodes. ``risk``: the measure of the objectives of
    the realizations minimized, their ``mean`` or their conditional value at risk
    (``"cvar"``: the mean of the ``ceil(alpha N)`` worst, ``alpha`` in (0, 1]).
    ``refresh``: a new batch of ``realizations`` every ``refresh`` iterations (0: the same
    realizations throughout; the batch ``b`` of the seeds of the spawn keys ``(0, b N + r)``,
    the first one that of the same realizations throughout). The other settings are those of
    :class:`CellOptimization`, with the method MMA, no symmetry and the continuation of the
    projection of the thresholds up to ``projection``."""

    def __init__(
        self,
        model,
        shape,
        volume_fraction: float,
        *,
        domain=None,
        realizations: int = 4,
        seed: int = 0,
        controls=None,
        projection: float = 32.0,
        initial="uniform",
        supersampling: int = 4,
        risk: str = "mean",
        alpha: float = 0.5,
        refresh: int = 0,
        **kwargs,
    ):
        from morphogen.models.thinned import retention_matrix
        from morphogen.seeding import derive_seed

        model, domain = _domain_and_model(model, domain)
        shape = tuple(int(n) for n in shape)
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError("shape: three positive numbers of voxels")
        lengths = np.asarray(domain.lengths, dtype=float)
        spacing = lengths / np.asarray(shape, dtype=float)
        if not np.allclose(spacing, spacing[0], rtol=1e-6):
            raise ValueError(
                "shape: cubic voxels, the numbers of voxels in the ratios of the sides of the "
                f"domain {tuple(float(v) for v in lengths)}"
            )
        for key, allowed in (("method", "mma"), ("symmetry", "none")):
            if kwargs.get(key, allowed) != allowed:
                raise ValueError(
                    f"{key}: a design of intensity takes {allowed!r} (method of moving "
                    "asymptotes; a random model has no symmetry)"
                )
        kwargs.update(method="mma", symmetry="none")
        kwargs.pop("filter_radius", None)  # the field is its own scale
        kwargs.pop("voxel_size", None)  # that of the domain and the grid
        if isinstance(realizations, bool) or not as_number(realizations, "realizations") >= 1:
            raise ValueError("realizations: a positive integer")
        if not float(realizations).is_integer():
            raise ValueError("realizations: a positive integer")
        if isinstance(seed, bool) or int(seed) != seed or int(seed) < 0:
            raise ValueError("seed: a non-negative integer")
        if risk not in RISKS:
            raise ValueError(f"risk: one of {RISKS}")
        if not (np.isfinite(alpha) and 0.0 < float(alpha) <= 1.0):
            raise ValueError("alpha: the fraction of the worst realizations, in (0, 1]")
        if isinstance(refresh, bool) or int(refresh) != refresh or int(refresh) < 0:
            raise ValueError("refresh: the iterations of a batch of realizations (0: one batch)")
        self.refresh = int(refresh)
        self.n_realizations = int(realizations)
        self.risk = risk
        self.alpha = float(alpha)
        self.model = model
        self.domain = domain
        self.seed = int(seed)
        self.supersampling = int(supersampling)
        self.samples = [self._sample(derive_seed(self.seed, TRAINING, r), shape)
                        for r in range(self.n_realizations)]  # fmt: skip
        sizes = [sample.units.size(1.0) for sample in self.samples]
        self.partition = self.samples[0].units.partition
        if controls is None:  # a node every median diameter (every mean edge of the grains)
            step = 2.0 * float(np.median(sizes))
            controls = np.clip(np.rint(lengths / step), 2, 32).astype(int)
        controls = np.broadcast_to(np.asarray(controls), (3,))
        if controls.dtype.kind not in "iu" or controls.min() < 1:
            raise ValueError("controls: positive numbers of nodes along each axis")
        self.controls = tuple(int(c) for c in controls)
        lower = np.asarray(domain.lower, dtype=float)
        for sample in self.samples:
            sample.weights = retention_matrix(sample.units.anchors(), self.controls, lower, lengths)
        everything = [float(s.coverage.union(np.ones(s.units.n))[0].mean()) for s in self.samples]
        self.full_fraction = float(np.mean(everything))
        if volume_fraction is None:
            raise ValueError("volume_fraction: the mean volume of the units kept, in (0, 1)")
        if volume_fraction >= self.full_fraction:
            warnings.warn(
                f"volume_fraction: {volume_fraction:.3g} is no less than that of all the units "
                f"of the model ({self.full_fraction:.3g}); the design keeps them all",
                stacklevel=2,
            )
        if isinstance(initial, str):
            if initial not in INTENSITY_INITIAL:
                raise ValueError(f"initial: one of {INTENSITY_INITIAL}, or values at the nodes")
        else:
            initial = np.asarray(initial, dtype=float).reshape(-1)
            if initial.size != int(np.prod(self.controls)):
                raise ValueError(f"initial: the values at the {self.controls} nodes")
            if not np.all(np.isfinite(initial)) or initial.min() < 0 or initial.max() > 1:
                raise ValueError("initial: values in [0, 1]")
        super().__init__(
            shape,
            volume_fraction,
            voxel_size=float(spacing[0]),
            projection=projection,
            initial="uniform",
            **kwargs,
        )
        self.initial = initial
        size = float(np.median(sizes)) / self.voxel_size
        if size < 2.0:
            warnings.warn(
                f"units: a median radius of {size:.1f} voxels; a finer grid (3 voxels or "
                "more) resolves their contacts, which carry the flux",
                stacklevel=2,
            )

    def settings(self) -> dict:
        out = super().settings()
        out.pop("filter_radius", None)
        out.update(
            design="intensity",
            model=self.model.to_config(),
            units=self.samples[0].units.noun,
            realizations=len(self.samples),
            seed=self.seed,
            controls=list(self.controls),
            supersampling=self.supersampling,
            initial=self.initial if isinstance(self.initial, str) else "given",
            risk=self.risk,
        )
        if self.risk == "cvar":
            out["alpha"] = self.alpha
        if self.refresh:
            out["refresh"] = self.refresh
        return out

    def _sample(self, ss, shape, controls=None) -> _Sample:
        """The realization of the seed ``ss``: its units, their coverage of the grid
        ``shape``, the weights of the field of ``controls`` nodes at their centres (none
        without them) and their thresholds."""
        from morphogen.models.thinned import retention_matrix, thresholds_stream
        from morphogen.optimization.units import UnitSet

        units = UnitSet(self.model.generate(self.domain, ss))
        cover = units.coverage(shape, supersampling=self.supersampling)
        weights = None
        if controls is not None:
            lower = np.asarray(self.domain.lower, dtype=float)
            lengths = np.asarray(self.domain.lengths, dtype=float)
            weights = retention_matrix(units.anchors(), controls, lower, lengths)
        return _Sample(ss, units, cover, weights, thresholds_stream(ss).random(units.n))

    def draw(self, batch: int) -> list[_Sample]:
        """The realizations of the batch ``batch`` (``N`` of them, the seeds of the spawn
        keys ``(0, batch N + r)``; the batch 0 is :attr:`samples`)."""
        from morphogen.seeding import derive_seed

        if batch == 0:
            return list(self.samples)
        n = self.n_realizations
        return [self._sample(derive_seed(self.seed, TRAINING, batch * n + r), self.shape,
                             self.controls) for r in range(n)]  # fmt: skip

    def risk_weights(self, losses) -> np.ndarray:
        """The weights of the objectives of the realizations in the measure minimized: all
        alike for their mean; for their conditional value at risk, ``1 / m`` for the ``m =
        ceil(alpha N)`` largest (the worst; ties go to the first realizations) and 0 for the
        others."""
        losses = np.asarray(losses, dtype=float)
        n = len(losses)
        if self.risk == "mean":
            return np.full(n, 1.0 / n)
        m = max(1, math.ceil(min(max(self.alpha, 1.0 / n), 1.0) * n))
        worst = np.argsort(-losses, kind="stable")[:m]
        out = np.zeros(n)
        out[worst] = 1.0 / m
        return out

    # -- the field and the presences ----------------------------------------------------------

    def presences(self, theta, beta: float) -> list[np.ndarray]:
        """The presences of the units of every realization for the values ``theta`` at the
        nodes and the sharpness ``beta`` of the projection of their thresholds."""
        return [
            heaviside(np.clip(s.weights @ theta, 0.0, 1.0), beta, s.thresholds)
            for s in self.samples
        ]

    def mean_volume(self, theta, beta: float) -> float:
        """The mean volume fraction of the realizations, their units of presences
        :meth:`presences`."""
        y = self.presences(theta, beta)
        pairs = zip(self.samples, y, strict=True)
        return float(np.mean([s.coverage.union(yy)[0].mean() for s, yy in pairs]))

    def initial_values(self, rng: np.random.Generator | None) -> np.ndarray:
        """The values at the nodes of the start: the uniform retention whose mean volume is
        the volume fraction (``uniform``; all the units when it is above theirs), noise about
        it (``random``), or those given."""
        n = int(np.prod(self.controls))
        if not isinstance(self.initial, str):
            return np.array(self.initial, dtype=float)
        lo, hi = 0.0, 1.0
        if self.mean_volume(np.ones(n), 1.0) <= self.volume_fraction:
            level = 1.0
        else:
            for _ in range(40):  # the volume grows with the retention
                mid = 0.5 * (lo + hi)
                if self.mean_volume(np.full(n, mid), 1.0) < self.volume_fraction:
                    lo = mid
                else:
                    hi = mid
            level = 0.5 * (lo + hi)
        if self.initial == "uniform":
            return np.full(n, level)
        rng = np.random.default_rng() if rng is None else rng
        return np.clip(level + 0.25 * min(level, 1 - level) * (2 * rng.random(n) - 1), 0, 1)

    # -- the optimization -------------------------------------------------------------------

    def _cells(self) -> list[PeriodicCell]:
        """A cell for each realization (each solve starts from its own last one)."""
        return [
            PeriodicCell(
                self.shape,
                (self.voxel_size,) * 3,
                physics=self.physics,
                material=self.material,
                cases=self.cases,
                tol=self.solver_tol,
            )
            for _ in self.samples
        ]

    def evaluate(self, theta, beta: float, cells=None, iteration: int = 1, samples=None):
        """The objective (the measure ``risk`` of those of the realizations), the mean
        volume, the constraints of the maxima of every realization and their derivatives
        with respect to the values at the nodes; the tensors and densities of the
        realizations, and their objectives (``losses``); the realizations ``samples``
        (default :attr:`samples`, the first batch)."""
        theta = np.asarray(theta, dtype=float)
        samples = self.samples if samples is None else samples
        cells = self._cells() if cells is None else cells
        p, eps = self.penalty, self.eps
        n_vox = int(np.prod(self.shape))
        n_samples = len(samples)
        volume = 0.0
        g_volume = np.zeros_like(theta)
        losses, gradients, extra, tensors, densities = [], [], [], [], []
        for sample, cell in zip(samples, cells, strict=True):
            field_values = sample.weights @ theta
            inside = (field_values > 0.0) & (field_values < 1.0)
            clipped = np.clip(field_values, 0.0, 1.0)
            y = heaviside(clipped, beta, sample.thresholds)
            dy = heaviside_derivative(clipped, beta, sample.thresholds) * inside
            density, other = sample.coverage.union(y)
            density = density.reshape(self.shape)
            s = eps + (1.0 - eps) * density**p
            ds = (1.0 - eps) * p * np.maximum(density, 1e-12) ** (p - 1)
            tensor, energies = cell.solve(s)
            v_r, grad_s, extra_r = self.objective_value(tensor, cell, energies, iteration)

            def to_theta(g, factor=ds, sample=sample, other=other, dy=dy):
                g = np.asarray(g).reshape(self.shape) * factor
                return sample.weights.T @ (sample.coverage.transpose(g, other) * dy)

            losses.append(float(v_r))
            gradients.append(to_theta(grad_s))
            volume += float(density.mean()) / n_samples
            g_volume += to_theta(np.full(self.shape, 1.0 / n_vox), 1.0) / n_samples
            extra += [(c, to_theta(g)) for c, g in extra_r]
            tensors.append(tensor)
            densities.append(density)
        weights = self.risk_weights(losses)
        value = float(weights @ np.asarray(losses))
        g_value = np.asarray(gradients).T @ weights
        return value, g_value, volume, g_volume, extra, tensors, densities, np.asarray(losses)

    def run(self, rng: np.random.Generator | None = None, callback=None) -> IntensityDesign:
        """Optimize the values of the field at its nodes; ``callback(iteration, density,
        objective)`` (the mean density of the realizations) is called every iteration and
        stops the optimization there when it returns True."""
        rng = np.random.default_rng() if rng is None else rng
        t0 = time.perf_counter()
        cells = self._cells()
        theta = self.initial_values(rng)
        n = len(theta)
        beta = 1.0 if self.projection > 0 else 0.0
        n_cons = 1 + self.extra_constraints() * len(self.samples)
        mma = MMA(n, n_cons, 0.0, 1.0, move=self.move)
        hist = {
            "iteration": [],
            "objective": [],
            "volume": [],
            "change": [],
            "beta": [],
            "solver_iterations": [],
            "retention": [],  # the mean of the field at the units, over the realizations
            "mean": [],  # the mean of the objectives of the realizations
            "worst": [],  # the worst of them
        }
        if self.refresh:
            hist["batch"] = []  # the batch of realizations of the iteration
        scale0 = None
        converged = False
        it = 0
        value = np.nan
        tensors = []
        samples, batch = self.samples, 0
        for it in range(1, self.iterations + 1):
            if self.refresh and it > 1 and (it - 1) % self.refresh == 0:  # a new batch
                batch += 1
                samples = self.draw(batch)
            before = sum(c.iterations for c in cells)
            value, g_value, volume, g_volume, extra, tensors, densities, losses = self.evaluate(
                theta, beta, cells, it, samples
            )
            if scale0 is None:
                scale0 = 10.0 / max(abs(value), 1e-12)
            cons = [volume / self.volume_fraction - 1.0] + [c for c, _ in extra]
            grads = [g_volume / self.volume_fraction] + [g for _, g in extra]
            new = mma.update(theta, scale0 * value, scale0 * g_value, cons, np.array(grads))
            new = np.clip(new, 0.0, 1.0)
            change = float(np.max(np.abs(new - theta)))
            theta = new
            hist["iteration"].append(it)
            hist["objective"].append(float(value))
            hist["volume"].append(volume)
            hist["change"].append(change)
            hist["beta"].append(beta)
            hist["solver_iterations"].append(sum(c.iterations for c in cells) - before)
            hist["retention"].append(float(np.mean([np.mean(s.weights @ theta) for s in samples])))
            if self.refresh:
                hist["batch"].append(batch)
            hist["mean"].append(float(losses.mean()))
            hist["worst"].append(float(losses.max()))
            if callback is not None and callback(it, np.mean(densities, axis=0), value) is True:
                break
            done = change < self.tolerance
            sharp = beta == 0.0 or beta >= self.projection
            if done and sharp:
                converged = True
                break
            if beta > 0 and not sharp and (done or it % 40 == 0):
                beta = min(2.0 * beta, self.projection)
                mma.reset()
        relaxed = np.mean(tensors, axis=0) if tensors else np.full((6, 6), np.nan)
        design = IntensityDesign(
            density=np.zeros(self.shape),
            design=theta,
            tensor=relaxed,
            binary_tensor=relaxed,
            objective=float(value),
            volume_fraction=float("nan"),
            binary_fraction=float("nan"),
            iterations=it,
            converged=converged,
            history=hist,
            settings=self.settings(),
            time_s=0.0,
            retention=theta.reshape(self.controls),
            base=self.model,
            domain=self.domain,
            seed=self.seed,
        )
        # the realizations that trained the design, thinned (their exact tensors)
        found = design.measure(seeds=[s.seed for s in samples], shape=self.shape)  # the last
        design.training = found
        design.density = np.mean(found["densities"], axis=0)
        design.binary_tensor = np.mean(found["tensors"], axis=0)
        design.volume_fraction = float(np.mean(found["volumes"]))
        design.binary_fraction = float(np.mean(design.density > 0.5))
        design.time_s = time.perf_counter() - t0
        return design


@dataclass
class IntensityDesign(CellDesign):
    """The result of a design of intensity: the values of the retention field at its nodes
    (``retention``; ``design`` flattened) and the random model they make
    (:attr:`model`, a :class:`~morphogen.models.thinned.ThinnedModel` of the model ``base``
    over the cell ``domain``), with the realizations that trained it, thinned
    (``training``: their tensors, volumes and densities, with the rule of the optimization),
    ``density`` their mean and ``binary_tensor`` the mean of their tensors, and those that
    it never saw when checked (``validation``, :meth:`validate`)."""

    retention: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 1)))
    base: object = None
    domain: object = None
    seed: int = 0
    training: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)

    #: Constants of the first realization that trained the design on a finer grid
    refined_properties = UnitDesign.refined_properties

    @property
    def model(self):
        """The random model designed: the base model thinned by the retention field over
        the cell (repeating beyond it)."""
        from morphogen.models.thinned import ThinnedModel

        return ThinnedModel(
            model=self.base,
            retention=self.retention.tolist(),
            field_size=tuple(float(v) for v in self.domain.lengths),
            field_origin=tuple(float(v) for v in self.domain.lower),
        )

    def retention_field(self, shape=None) -> np.ndarray:
        """The retention at the centres of the voxels of the grid ``shape`` (default that
        of the design) over the cell."""
        from morphogen.domain import Grid
        from morphogen.models.thinned import retention_matrix

        shape = self.density.shape if shape is None else tuple(int(n) for n in shape)
        points = Grid.for_domain(self.domain, shape=shape).center_points()
        matrix = retention_matrix(
            points, self.retention.shape, np.asarray(self.domain.lower, dtype=float),
            np.asarray(self.domain.lengths, dtype=float),
        )  # fmt: skip
        return (matrix @ self.retention.ravel()).reshape(shape)

    def realization(self, seed=None):
        """A realization of the model designed (the first that trained it by default)."""
        from morphogen.seeding import derive_seed

        seed = derive_seed(self.seed, TRAINING, 0) if seed is None else seed
        return self.model.generate(self.domain, seed)

    def to_microstructure(self, domain=None, *, smoothing: float = 0.0):
        """The first realization that trained the design, thinned (``domain`` and
        ``smoothing`` have nothing to change): one of the model designed (:attr:`model`)."""
        return self.realization()

    def measure(self, realizations: int = 0, *, seeds=None, shape=None) -> dict:
        """The tensors (with the rule of the optimization: the voxels conduct or stiffen as
        the ``p``-th power of their coverage, sampled as for it), volumes and densities of
        realizations of the model designed: ``realizations`` that it never saw (seeds of
        their own, derived from that of the design), or those of ``seeds``; on the grid
        ``shape`` (default that of the design)."""
        from morphogen.homogenization.materials import Material
        from morphogen.optimization.topology import THERMAL
        from morphogen.seeding import derive_seed

        if seeds is None:
            seeds = [derive_seed(self.seed, CHECKING, k) for k in range(int(realizations))]
        shape = self.density.shape if shape is None else tuple(int(n) for n in shape)
        settings = self.settings
        eps = float(settings.get("stiffness_floor", 1e-3))
        p = float(settings.get("penalty", 3.0))
        ss = int(settings.get("supersampling", 4))
        material = settings.get("material", {"young": 1.0, "poisson": 0.3, "conductivity": 1.0})
        h = float(self.domain.lengths[0]) / shape[0]
        cell = PeriodicCell(
            shape,
            (h,) * 3,
            physics="thermal" if settings.get("objective") in THERMAL else "elastic",
            material=Material.from_config(material),
            tol=1e-6,
        )
        model = self.model
        out = {"tensors": [], "volumes": [], "densities": [], "kept": []}
        for seed in seeds:
            units, kept, _ = model.thinning(self.domain, seed)  # the units kept, whole
            density = units.coverage(shape, supersampling=ss).union(kept.astype(float))[0]
            density = density.reshape(shape)
            tensor, _ = cell.solve(eps + (1.0 - eps) * density**p)
            out["tensors"].append(tensor)
            out["volumes"].append(float(density.mean()))
            out["densities"].append(density)
            out["kept"].append(int(np.count_nonzero(kept)))
        return out

    def validate(self, realizations: int = 16, *, shape=None) -> dict:
        """The properties of ``realizations`` realizations of the model designed that it
        never saw (:meth:`measure`): for each, its tensor, volume and units kept; their
        means and standard deviations (:func:`statistics`)."""
        return statistics(self.measure(realizations, shape=shape))

    def summary(self) -> dict:
        """The statistics of the realizations that trained the design and of those that it
        never saw, when checked (:func:`statistics`, without their densities)."""
        out = {"training": statistics(self.training)} if self.training else {}
        if self.validation:
            out["validation"] = {k: v for k, v in self.validation.items() if k != "densities"}
        return out


def statistics(found: dict) -> dict:
    """The tensors, volumes and units kept of realizations (:meth:`IntensityDesign.measure`)
    with their means and standard deviations."""
    tensors = np.asarray(found["tensors"])
    volumes = np.asarray(found["volumes"])
    spread = tensors.std(axis=0, ddof=1) if len(tensors) > 1 else np.zeros_like(tensors[0])
    return {
        "realizations": len(tensors),
        "tensors": tensors,
        "volumes": volumes,
        "kept": list(found["kept"]),
        "mean_tensor": tensors.mean(axis=0),
        "std_tensor": spread,
        "volume": float(volumes.mean()),
        "std_volume": float(volumes.std(ddof=1)) if len(volumes) > 1 else 0.0,
    }
