"""Fatigue indicator parameters of crystal plasticity: what the slip of a stabilized cycle says
of the grains where a fatigue crack forms, and the extreme values of a polycrystal.

A crack of high-cycle fatigue starts in the few grains that slip most. Their *fatigue
indicator parameters* (FIP) rank them, and rank microstructures against each other; they
are driving forces, not lives (McDowell & Dunne 2010). The definitions are those of
PRISMS-Fatigue (Yaghoobi et al. 2021; Stopka et al. 2021), written here anew, without its code:

*The indicator* of a slip system, at every element (:func:`fatemi_socie_indicator`): the
crystallographic form of Fatemi and Socie's parameter,

    FIP^s = Δγ^s / 2 (1 + k <σ_n^s> / σ_y),

``Δγ^s`` the range of the net plastic shear of the system over the cycle, ``σ_n^s`` the
normal stress on its plane at the peak of the load (or the larger of those at the peak and at
the valley: the plane is not pulled open under compression), ``σ_y`` the macroscopic yield
stress, ``k`` the share of the normal stress (10 in those papers). ``k = 0`` leaves half
the plastic shear strain range. :class:`SlipHistory` reads the slips and the normal
stresses along a loading path of the finite element and FFT solvers::

    problem = NonlinearFFTProblem(image, materials, grains=grains, orientations=angles)
    history = SlipHistory(problem, times=(5.0, 7.0))         # the last peak and valley
    problem.run(path, monitor=history)
    fips = cycle_indicators(history[5.0], history[7.0], yield_stress=517.0)

*The volumes* (:class:`SlipBands`). The largest value of an element depends on the mesh,
and a crack forms over a volume. A grain is cut into *bands* parallel to each of its slip
planes, one voxel thick: a voxel at ``x`` is in the band ``ceil((x - c)·n / t)`` of the plane
of normal ``n``, ``c`` the centre of the grain; the first and the last bands, when they have
fewer voxels than the cube root of the mean number of voxels of a grain, join their
neighbours (in grains of more than three bands). The indicator of a system is averaged
over

* a band of its plane (:meth:`SlipBands.band_maxima`);
* a *sub-band* of it, of a fixed number of voxels (8 there, :meth:`SlipBands.sub_band_maxima`):
  a voxel and those nearest to it in the band; where several are as far, every choice
  among them is a sub-band. The largest mean over these choices takes the largest values
  among the equidistant voxels: it is computed so, without listing them;
* the whole grain (:meth:`SlipBands.grain_means`: the mean of the largest indicator of each
  element),

and the grain keeps its largest value (:class:`GrainIndicators`). :func:`highest` gives the
``n`` highest grains of an ensemble of volumes.

*Extreme values* (:func:`fit_extremes`). The largest of many values follows Gumbel's law,
``F(x) = exp(-exp(-(x - λ) / δ))``, or Fréchet's, ``F(x) = exp(-(x / s)^(-α))``, that is
Gumbel's in ``ln x`` (``λ = ln s``, ``δ = 1 / α``); over ``m`` times the volume, the law of
the largest is the same with ``λ + δ ln m``. What the values are decides how to fit them:

* ``"likelihood"``: maxima of equal volumes (one per volume), by maximum likelihood;
* ``"largest"``: the ``r`` highest of one large sample (the grains of an ensemble), whose
  joint law gives the parameters in closed form (Weissman 1978), those of the law of the
  largest of the whole sample. In ``ln x``, the estimator of Hill (1975);
* ``"plotting"``: the line of least squares of ``-ln(-ln p_j)`` against the sorted values,
  ``p_j = (j - 0.3) / (n + 0.4)``, as PRISMS-Fatigue plots the 50 or 100 highest grains.
  Its slope ``1 / δ`` and its ``r²`` compare ensembles of one size. The ``n`` highest
  grains are not ``n`` maxima: the line does not extrapolate to other volumes."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, special

from morphogen.homogenization import finite as fin
from morphogen.homogenization.behaviours import CRYSTAL
from morphogen.homogenization.crystal import CP_ALPHA
from morphogen.orientations import euler_to_matrix

__all__ = [
    "SUB_BAND",
    "ExtremeValueFit",
    "ExtremeValueLaw",
    "GrainIndicators",
    "SlipBands",
    "SlipHistory",
    "SlipState",
    "cycle_indicators",
    "fatemi_socie_indicator",
    "fit_extremes",
    "highest",
]

#: The voxels of a sub-band (Stopka & McDowell 2020; Yaghoobi et al. 2021)
SUB_BAND = 8
#: The laws of the extreme values, and how they are fitted
LAWS = ("gumbel", "frechet")
METHODS = ("likelihood", "largest", "plotting")
#: The stress normal to the slip planes that enters the indicator
STRESSES = ("peak", "largest")
#: Two squared distances within this (relative) are the same
_SAME = 1e-9
#: The most squared distances computed at once
_CHUNK = 4_000_000


# -- the slips of a cycle ----------------------------------------------------------------------


@dataclass(frozen=True)
class SlipState:
    """The slip systems of a sample at a ``time`` of its loading path: the net plastic
    shears ``slips`` and the ``normal_stress`` on their planes, means over each element
    (elements x systems; voxels in the order of the image; NaN where there is no slip system)."""

    time: float
    slips: np.ndarray
    normal_stress: np.ndarray


class SlipHistory(Mapping):
    """The slips of the crystals of a ``problem`` (:class:`~morphogen.homogenization.
    fft_nonlinear.NonlinearFFTProblem` or :class:`~morphogen.homogenization.nonlinear.
    NonlinearFEProblem`, in small or finite strains), given as the ``monitor`` of its
    ``run``: a mapping of the ``times`` asked for, ends of steps of the path, to their
    :class:`SlipState`.

    The solvers keep the variable ``α`` of the kinematic hardening and the cumulated slip
    ``v`` of each system. The net slip is ``α`` without dynamic recovery (``D = 0``);
    otherwise it is summed step by step, ``Δγ = ±Δv`` with the sign of ``α' (1 + D Δv) -
    α`` (the update of the hardening inverted, exact but for a system that would reverse
    within a step). In finite strains the planes turn with the lattice, and the stress is
    Cauchy's. Twins and cleavage planes are left out; lattices turned by their twins
    are refused."""

    def __init__(self, problem, times: Iterable[float]):
        crystals = problem.behaviours.crystals
        if not crystals:
            raise ValueError("SlipHistory: no phase of the problem has a crystal plasticity")
        if any(c.reorients for c in crystals):
            raise ValueError("SlipHistory: not with twins that turn the lattice")
        if any(c.dislocations is not None for c in crystals):
            raise ValueError("SlipHistory: not with the law of the dislocations (its variables "
                             "are the densities, not the cumulated slips)")  # fmt: skip
        self.problem = problem
        self.times = tuple(float(t) for t in np.atleast_1d(np.asarray(times, dtype=float)))
        self.states: dict[float, SlipState] = {}
        self._width = max(c.n_slip for c in crystals)
        self._start()

    def _start(self) -> None:
        """No slip yet: the beginning of a path."""
        self.states.clear()
        self._last = 0.0
        self._parts = []
        for row, crystal in enumerate(self.problem.behaviours.crystals):
            points = np.flatnonzero((self.problem.kind == CRYSTAL) & (self.problem.pmat == row))
            if points.size and crystal.n_slip:
                recovery = crystal.params_array()[: crystal.n_slip, 4]
                zero = np.zeros((points.size, crystal.n_slip))
                self._parts.append([crystal, points, recovery, zero, zero, zero])

    def __getitem__(self, time: float) -> SlipState:
        for t, state in self.states.items():
            if math.isclose(t, time, rel_tol=1e-9):
                return state
        raise KeyError(time)

    def __iter__(self):
        return iter(self.states)

    def __len__(self) -> int:
        return len(self.states)

    def __call__(self, step) -> None:
        """The slips of a converged step (a :class:`~morphogen.homogenization.nonlinear.
        StepState`); one that does not follow the last begins another run."""
        if step.time <= self._last:
            self._start()
        self._last = step.time
        state, sigma, grads = step.disc.host(step.state, step.sigma, step.grads)
        for part in self._parts:
            crystal, points, recovery, alpha, cumulated, slips = part
            n = crystal.n_systems
            alpha1 = state[points, CP_ALPHA : CP_ALPHA + n][:, : crystal.n_slip]
            cumulated1 = state[points, CP_ALPHA + n : CP_ALPHA + 2 * n][:, : crystal.n_slip]
            more = cumulated1 - cumulated
            change = alpha1 * (1.0 + recovery * more) - alpha
            change = np.where(recovery > 0.0, np.copysign(more, change), change)
            part[3:] = alpha1, cumulated1, slips + change
        if any(math.isclose(step.time, t, rel_tol=1e-9) for t in self.times):
            self.states[float(step.time)] = self._state(float(step.time), state, sigma, grads)

    def _state(self, time: float, state, sigma, grads) -> SlipState:
        problem = self.problem
        size = problem.kind.size
        slips, normal = (np.full((size, self._width), np.nan) for _ in range(2))
        for crystal, points, _, _, _, slip in self._parts:
            n = crystal.n_slip
            slips[points, :n] = slip
            # the normals of the planes in the axes of the sample: g^T n
            axes = problem.table.rotations[problem.point_mat[points]]
            planes = np.einsum("sj,pjk->psk", crystal.systems()[0][:n], axes)
            stress = sigma[points]
            if problem.finite:
                stress = fin.cauchy(sigma[points], grads[points])
                first = CP_ALPHA + 2 * crystal.n_systems
                plastic = state[points, first : first + 9] + np.eye(3).ravel()
                turn = fin.lattice_rotations(grads[points], plastic)
                planes = np.einsum("pij,psj->psi", turn, planes)
            normal[points, :n] = _normal_stress(stress, planes)
        slips, normal = (problem._element_mean(v) for v in (slips, normal))
        elements = getattr(problem, "elem", None)  # the voxels that carry material
        if elements is not None:
            full = np.full((2, problem.mat.size, self._width), np.nan)
            full[0, elements], full[1, elements] = slips, normal
            slips, normal = full
        return SlipState(time, slips, normal)


def _normal_stress(stress, planes) -> np.ndarray:
    """``n·σ n`` (points x planes) of stresses (points x 6, Voigt) and of the unit normals of
    planes (points x planes x 3)."""
    x, y, z = np.moveaxis(planes, -1, 0)
    terms = (x * x, y * y, z * z, 2 * y * z, 2 * z * x, 2 * x * y)
    return sum(s[:, None] * t for s, t in zip(np.asarray(stress).T, terms, strict=True))


def fatemi_socie_indicator(shear_range, normal_stress, yield_stress=None, *, k: float = 10.0):
    """The crystallographic indicator of Fatemi and Socie, ``Δγ / 2 (1 + k <σ_n> / σ_y)``, of
    slip systems: their plastic ``shear_range`` over the cycle, the largest
    ``normal_stress`` on their planes (counted from zero, in the units of the
    ``yield_stress``) and the weight ``k`` of the latter. With ``k = 0``, half the plastic
    shear strain range."""
    if not (math.isfinite(k) and k >= 0):
        raise ValueError("fatemi_socie_indicator: k, a number of 0 or more")
    half = 0.5 * np.abs(np.asarray(shear_range, dtype=float))
    if k == 0.0:
        return half
    if yield_stress is None or not (math.isfinite(yield_stress) and yield_stress > 0):
        raise ValueError("fatemi_socie_indicator: a positive yield stress")
    opening = np.maximum(np.asarray(normal_stress, dtype=float), 0.0)
    return half * (1.0 + k * opening / yield_stress)


def cycle_indicators(peak: SlipState, valley: SlipState, yield_stress=None, *, k: float = 10.0,
                     stress: str = "peak"):  # fmt: skip
    """:func:`fatemi_socie_indicator` of each element and slip system over the half cycle
    between the ``peak`` of the load and its ``valley``: the range of the net slips between
    them, and the normal stress at the ``peak`` (the convention of PRISMS-Fatigue) or the
    ``"largest"`` of the two states."""
    if stress not in STRESSES:
        raise ValueError(f"cycle_indicators: stress, one of {STRESSES}, got {stress!r}")
    normal = peak.normal_stress
    if stress == "largest":
        normal = np.maximum(normal, valley.normal_stress)
    return fatemi_socie_indicator(peak.slips - valley.slips, normal, yield_stress, k=k)


# -- the volumes of a grain ----------------------------------------------------------------------


@dataclass(frozen=True)
class GrainIndicators:
    """The largest mean of an indicator over the volumes of each grain: the ``values`` of the
    ``grains`` (their labels), the slip ``systems`` that give them, the ``voxels`` of the
    volume and one of them, ``centres`` (an index of the flattened image): the voxel around
    which a sub-band is grown, that of the largest indicator of a band or of a grain."""

    grains: np.ndarray
    values: np.ndarray
    systems: np.ndarray
    voxels: np.ndarray
    centres: np.ndarray

    def __len__(self) -> int:
        return self.grains.size


def highest(values, count: int) -> np.ndarray:
    """The ``count`` highest values of an ensemble, in decreasing order: ``values``, an
    array, the :class:`GrainIndicators` of a volume or a list of either."""
    if isinstance(values, GrainIndicators):
        values = [values]
    parts = [v.values if isinstance(v, GrainIndicators) else np.ravel(v) for v in values]
    everything = np.sort(np.concatenate(parts))[::-1]
    if not 1 <= count <= everything.size:
        raise ValueError(f"highest: from 1 to {everything.size} values, got {count}")
    return everything[:count]


def _unwrapped(index: np.ndarray, period: int) -> np.ndarray:
    """The layers ``index`` of a grain along a periodic axis, laid side by side: the period is
    cut in the widest gap between the layers that the grain occupies."""
    layers = np.unique(index)
    gaps = np.diff(np.append(layers, layers[0] + period))
    first = layers[(int(np.argmax(gaps)) + 1) % layers.size]
    return (index - first) % period


class SlipBands:
    """The bands of the grains of a voxel image parallel to their slip planes, over which
    the indicators of their slip systems are averaged (see the module).

    ``grains``: the label of each voxel (negative: no grain); ``orientations``: the Bunge
    angles (degrees) of the grain of each label, as the solvers take them (one row per
    label), or their rotations (labels x 3 x 3, from the axes of the sample to those of the
    crystal); ``normals``: the normal of the plane of each slip system in the axes of
    the crystal (``crystal.systems()[0]``), those of one plane shared by its systems;
    ``spacing``: the size of a voxel (one, or one per axis); ``thickness`` of a band (the
    voxel by default, its smallest side); ``periodic``: whether the grains go on through
    the faces of the image (one flag, or one per axis); ``absorb``: whether the small
    outer bands join their neighbours.

    :attr:`bands` holds the band of each voxel for each plane (voxels x planes, -1 without a
    grain; numbered over the grains), :attr:`planes` the normals of the planes and
    :attr:`system_planes` the plane of each system."""

    def __init__(self, grains, orientations, normals, *, spacing=1.0, thickness=None,
                 periodic=True, absorb: bool = True):  # fmt: skip
        grains = np.asarray(grains)
        if grains.ndim != 3 or grains.dtype.kind not in "iu":
            raise ValueError("SlipBands: a three-dimensional image of integer labels")
        labels = grains.ravel().astype(np.int64)
        spacing = np.broadcast_to(np.asarray(spacing, dtype=float), 3)
        if not np.all(spacing > 0):
            raise ValueError("SlipBands: a positive spacing")
        thickness = float(spacing.min() if thickness is None else thickness)
        if not thickness > 0:
            raise ValueError("SlipBands: a positive thickness")
        periodic = np.broadcast_to(np.asarray(periodic, dtype=bool), 3)
        rotations = np.asarray(orientations, dtype=float)
        if rotations.ndim == 2:
            rotations = euler_to_matrix(rotations).reshape(-1, 3, 3)
        inside = np.flatnonzero(labels >= 0)
        self.grains, member = np.unique(labels[inside], return_inverse=True)
        if self.grains.size == 0 or self.grains[-1] >= len(rotations):
            raise ValueError("SlipBands: an orientation for the label of each grain")
        self.shape = grains.shape
        normals = np.asarray(normals, dtype=float).reshape(-1, 3)
        normals = normals / np.linalg.norm(normals, axis=1)[:, None]
        same = np.abs(normals @ normals.T) > 1.0 - 1e-6
        first = np.argmax(same, axis=1)  # the first system of the plane of each system
        kept, self.system_planes = np.unique(first, return_inverse=True)
        self.planes = normals[kept]
        # the voxels of each grain side by side, in the units of the spacing
        order = np.argsort(member, kind="stable")
        starts = np.append(np.flatnonzero(np.diff(member[order], prepend=-1)), order.size)
        index = np.stack(np.unravel_index(inside, self.shape), axis=1)
        for a, b in itertools.pairwise(starts):
            own = order[a:b]
            for axis in np.flatnonzero(periodic):
                index[own, axis] = _unwrapped(index[own, axis], self.shape[axis])
        count = np.diff(starts)
        position = index * spacing
        centre = np.stack([np.bincount(member, position[:, j]) for j in range(3)], axis=1)
        offset = position - (centre / count[:, None])[member]
        axes = np.einsum("pj,gjk->gpk", self.planes, rotations[self.grains])  # g^T n
        height = np.einsum("vpk,vk->vp", axes[member], offset) / thickness
        layer = np.ceil(np.round(height, 9)).astype(np.int64)
        least = np.cbrt(inside.size / self.grains.size) if absorb else 0.0
        self.bands = np.full((labels.size, len(self.planes)), -1, dtype=np.int64)
        for p in range(len(self.planes)):
            self.bands[inside, p] = _numbered(member, layer[:, p], least)
        #: The grain (its position in :attr:`grains`) and the place of each voxel
        self._member = np.full(labels.size, -1, dtype=np.int64)
        self._member[inside] = member
        self._position = np.zeros((labels.size, 3))
        self._position[inside] = position

    def _checked(self, values) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        values = values.reshape(self.bands.shape[0], -1)
        if values.shape[1] != self.system_planes.size:
            raise ValueError(
                f"SlipBands: the values of {self.system_planes.size} slip systems at each voxel"
            )
        if not np.all(np.isfinite(values[self._member >= 0])):
            raise ValueError("SlipBands: finite values in every voxel of the grains")
        return values

    def band_means(self, values) -> list[np.ndarray]:
        """The mean of the ``values`` (voxels x systems) over each band of the plane of each
        system: for each system, one number per band of its plane (:attr:`bands`)."""
        values = self._checked(values)
        inside = self._member >= 0
        out = []
        for s, plane in enumerate(self.system_planes):
            band = self.bands[inside, plane]
            out.append(np.bincount(band, values[inside, s]) / np.bincount(band))
        return out

    def _collect(self, candidates) -> GrainIndicators:
        """The largest candidate of each grain, the first of those as large: ``candidates``,
        tuples of arrays (grain, value, system, voxels, centre)."""
        grain, value, system, size, centre = (
            np.concatenate(c) for c in zip(*candidates, strict=True)
        )
        order = np.lexsort((system, -value, grain))
        first = order[np.flatnonzero(np.diff(grain[order], prepend=-1))]
        return GrainIndicators(
            self.grains.copy(), value[first], system[first], size[first], centre[first]
        )

    def band_maxima(self, values) -> GrainIndicators:
        """The largest mean of the ``values`` (voxels x systems) of each grain over its
        bands: that of each system over the bands of its plane."""
        values = self._checked(values)
        candidates = []
        for s, (plane, mean) in enumerate(
            zip(self.system_planes, self.band_means(values), strict=True)
        ):
            band = self.bands[:, plane]
            candidates.append(self._of_volumes(band, mean, values[:, s], s))
        return self._collect(candidates)

    def _of_volumes(self, volume, mean, value, system: int) -> tuple:
        """The candidates of volumes that hold the voxels ``volume >= 0``."""
        voxels = np.flatnonzero(volume >= 0)
        order = voxels[np.lexsort((-value[voxels], volume[voxels]))]
        peak = order[np.flatnonzero(np.diff(volume[order], prepend=-1))]
        size = np.bincount(volume[voxels])
        return self._member[peak], mean, np.full(mean.size, system), size, peak

    def grain_means(self, values) -> GrainIndicators:
        """The mean over each grain of the largest of the ``values`` (voxels x systems) of
        each voxel; the system given is that of the largest mean over the grain."""
        values = self._checked(values)
        largest = values.max(axis=1)
        inside = self._member >= 0
        own = self._member[inside]
        count = np.bincount(own)
        mean = np.bincount(own, largest[inside]) / count
        systems = np.stack([np.bincount(own, v) for v in values[inside].T], axis=1)
        _, _, _, size, peak = self._of_volumes(self._member, mean, largest, 0)
        return GrainIndicators(self.grains.copy(), mean, np.argmax(systems, axis=1), size, peak)

    def sub_band_maxima(self, values, voxels: int = SUB_BAND) -> GrainIndicators:
        """The largest mean of the ``values`` (voxels x systems) of each grain over the
        sub-bands of ``voxels`` voxels of its bands (the whole band where it has no
        more)."""
        if isinstance(voxels, bool) or int(voxels) != voxels or voxels < 2:
            raise ValueError("SlipBands: sub-bands of 2 voxels or more")
        voxels = int(voxels)
        values = self._checked(values)
        candidates = []
        for p in range(len(self.planes)):
            systems = np.flatnonzero(self.system_planes == p)
            band = self.bands[:, p]
            inside = np.flatnonzero(band >= 0)
            order = inside[np.argsort(band[inside], kind="stable")]
            size = np.bincount(band[inside])
            start = np.cumsum(size) - size
            for n in np.unique(size):
                first = start[size == n]
                step = max(1, _CHUNK // int(n * n))
                for low in range(0, first.size, step):
                    members = order[first[low : low + step, None] + np.arange(n)]
                    candidates += self._sub_bands(members, values, systems, voxels)
        return self._collect(candidates)

    def _sub_bands(self, members, values, systems, count: int) -> list[tuple]:
        """The largest means over the sub-bands of ``count`` voxels of bands of as many
        voxels (``members``, bands x voxels), a candidate per system."""
        rows, n = np.arange(len(members)), members.shape[1]
        out = []
        if n > count:
            place = self._position[members]
            apart = np.zeros((len(members), n, n))
            for axis in range(3):
                x = place[:, :, axis]
                apart += (x[:, :, None] - x[:, None, :]) ** 2
            # the distance of the last voxel of the sub-band grown around each voxel
            reach = np.partition(apart, count - 1, axis=2)[:, :, count - 1, None]
            nearer = apart < reach * (1.0 - _SAME)
            level = ~nearer & (apart <= reach * (1.0 + _SAME))
            missing = count - nearer.sum(axis=2) - 1
        for s in systems:
            own = values[members, s]
            if n <= count:
                mean, centre = own.mean(axis=1), np.argmax(own, axis=1)
            else:
                # of the voxels as far as the last one, those of the largest values
                tied = np.sort(np.where(level, -own[:, None, :], np.inf), axis=2)
                tied = np.cumsum(np.where(np.isfinite(tied), -tied, 0.0), axis=2)
                tied = np.take_along_axis(tied, missing[:, :, None], axis=2)[:, :, 0]
                total = np.einsum("bij,bj->bi", nearer.astype(float), own) + tied
                centre = np.argmax(total, axis=1)
                mean = total[rows, centre] / count
            centre = members[rows, centre]
            size = np.full(len(members), min(n, count))
            out.append((self._member[centre], mean, np.full(len(members), s), size, centre))
        return out


def _numbered(member, layer, least: float) -> np.ndarray:
    """The bands of the voxels numbered over the grains, from their grain ``member`` and
    their ``layer`` in it: the outer bands of the grains of more than three, when they have
    fewer than ``least`` voxels, join their neighbours."""
    layer = layer - layer.min()
    key = member * (int(layer.max()) + 1) + layer
    used, band, size = np.unique(key, return_inverse=True, return_counts=True)
    grain = used // (int(layer.max()) + 1)
    first = np.flatnonzero(np.diff(grain, prepend=-1))
    last = np.append(first[1:], grain.size) - 1
    many = last - first >= 3
    target = np.arange(used.size)
    small = first[many & (size[first] < least)]
    target[small] = small + 1
    small = last[many & (size[last] < least)]
    target[small] = small - 1
    return np.unique(target[band], return_inverse=True)[1]


# -- extreme values ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtremeValueLaw:
    """The law of the largest value of a volume: ``kind`` ``"gumbel"``, ``F(x) = exp(-exp(-(x
    - location) / scale))``, or ``"frechet"``, the same in ``ln x``: ``F(x) = exp(-(x /
    e^location)^(-1 / scale))``. ``location`` is the characteristic largest value (or its
    logarithm): the one exceeded once per volume on average."""

    kind: str
    location: float
    scale: float

    def __post_init__(self) -> None:
        if self.kind not in LAWS:
            raise ValueError(f"ExtremeValueLaw: one of {LAWS}, got {self.kind!r}")
        if not (math.isfinite(self.location) and math.isfinite(self.scale) and self.scale > 0):
            raise ValueError("ExtremeValueLaw: a finite location and a positive scale")

    def _variate(self, x):
        x = np.asarray(x, dtype=float)
        if self.kind == "frechet":
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), -np.inf)
        return (x - self.location) / self.scale

    def _value(self, y):
        x = self.location + self.scale * np.asarray(y, dtype=float)
        x = np.exp(x) if self.kind == "frechet" else x
        return float(x) if np.ndim(x) == 0 else x

    def cdf(self, x):
        """The probability that the largest value of the volume is below ``x``."""
        out = np.exp(-np.exp(-self._variate(x)))
        return float(out) if np.ndim(x) == 0 else out

    def quantile(self, probability=0.5):
        """The value that the largest one stays below with a ``probability``."""
        p = np.asarray(probability, dtype=float)
        if not np.all((p > 0) & (p < 1)):
            raise ValueError("ExtremeValueLaw.quantile: probabilities in ]0, 1[")
        return self._value(-np.log(-np.log(p)))

    def mean(self) -> float:
        """The mean of the largest value (infinite for Fréchet's law of ``scale >= 1``)."""
        if self.kind == "gumbel":
            return self.location + np.euler_gamma * self.scale
        if self.scale >= 1.0:
            return math.inf
        return math.exp(self.location) * math.gamma(1.0 - self.scale)

    def over(self, volume: float) -> ExtremeValueLaw:
        """The law of the largest value over ``volume`` times the volume of this one (as
        many independent volumes): the ``location`` moved by ``scale ln(volume)``."""
        if not (math.isfinite(volume) and volume > 0):
            raise ValueError("ExtremeValueLaw.over: a positive ratio of volumes")
        return ExtremeValueLaw(self.kind, self.location + self.scale * math.log(volume), self.scale)

    def sample(self, rng: np.random.Generator, size) -> np.ndarray:
        """Largest values drawn from the law."""
        return self._value(-np.log(rng.exponential(size=size)))


@dataclass(frozen=True)
class ExtremeValueFit:
    """An :class:`ExtremeValueLaw` fitted to ``values`` (sorted, the largest first) by a
    ``method`` (:func:`fit_extremes`); ``covariance`` of its location and scale (2 x 2; NaN for
    ``"plotting"``); ``r2``, the squared correlation of the values (or their logarithms) with
    the reduced variates of their ranks: that of the plotted line. To compare
    the two laws, compare their ``r2`` or, with ``"likelihood"``, their
    ``log_likelihood``."""

    law: ExtremeValueLaw
    method: str
    values: np.ndarray = field(repr=False)
    covariance: np.ndarray = field(repr=False)
    r2: float
    log_likelihood: float

    @property
    def line(self) -> tuple[float, float]:
        """The slope and the intercept of ``-ln(-ln F)`` against the values (Gumbel) or their
        logarithms (Fréchet): ``1 / scale`` and ``-location / scale``."""
        return 1.0 / self.law.scale, -self.law.location / self.law.scale

    def largest(self, volume: float = 1.0, probability: float = 0.5) -> float:
        """The value that the largest one over ``volume`` times the volume of the fit stays
        below with a ``probability`` (its median by default)."""
        return self.law.over(volume).quantile(probability)

    def deviation(self, volume: float = 1.0, probability: float = 0.5) -> float:
        """The standard deviation of :meth:`largest` that the number of values leaves
        (first order in ``covariance``)."""
        reach = math.log(volume) - math.log(-math.log(probability))
        row = np.array([1.0, reach])
        error = math.sqrt(float(row @ self.covariance @ row))
        if self.law.kind == "frechet":
            error *= self.largest(volume, probability)
        return error


def fit_extremes(values, kind: str = "gumbel", method: str = "likelihood") -> ExtremeValueFit:
    """The law of ``kind`` ``"gumbel"`` or ``"frechet"`` of the largest value of a volume,
    from ``values`` that are, by ``method`` (see the module):

    * ``"likelihood"``: the maxima of as many equal volumes. The law is that of one of them;
    * ``"largest"``: the highest values of a sample of many more. The law is that of the
      largest of the whole sample; unbiased estimates in ``x`` (or ``ln x``): ``δ`` the mean
      excess of the others over the least of the ``r`` values ``x_r``, ``λ = x_r + δ ψ(r)``,
      ``ψ`` the digamma function (Weissman 1978);
    * ``"plotting"``: any, by the line of their plot; for comparisons only."""
    if kind not in LAWS:
        raise ValueError(f"fit_extremes: one of {LAWS}, got {kind!r}")
    if method not in METHODS:
        raise ValueError(f"fit_extremes: method, one of {METHODS}, got {method!r}")
    values = np.sort(np.ravel(np.asarray(values, dtype=float)))[::-1]
    if values.size < 3 or not np.all(np.isfinite(values)) or values[0] == values[-1]:
        raise ValueError("fit_extremes: three finite values or more, not all equal")
    if kind == "frechet" and values[-1] <= 0:
        raise ValueError("fit_extremes: positive values for Fréchet's law")
    x = np.log(values) if kind == "frechet" else values
    n = x.size
    rank = np.arange(1, n + 1)
    if method == "largest":
        # the i-th highest is λ - δ ln(Γ_i), Γ_i the sum of i exponential variables
        scale = float((x[:-1] - x[-1]).mean())
        location = float(x[-1] + scale * special.digamma(n))
        psi = float(special.digamma(n))
        covariance = np.array([[special.polygamma(1, n) + psi**2 / (n - 1), psi / (n - 1)],
                               [psi / (n - 1), 1.0 / (n - 1)]])  # fmt: skip
        variate = -special.digamma(rank)
    else:
        variate = -np.log(-np.log((n - rank + 0.7) / (n + 0.4)))
        slope = float(np.cov(x, variate)[0, 1] / np.var(x, ddof=1))
        scale = 1.0 / slope
        location = float(x.mean() - scale * variate.mean())
        covariance = np.full((2, 2), np.nan)
        if method == "likelihood":
            location, scale = _gumbel_likelihood(x)
            # the inverse of Fisher's information of Gumbel's law, over n
            zeta = math.pi**2 / 6.0
            c = 1.0 - np.euler_gamma
            covariance = np.array([[zeta + c * c, c], [c, 1.0]]) / (zeta * n)
    r2 = float(np.corrcoef(x, variate)[0, 1] ** 2)
    law = ExtremeValueLaw(kind, location, scale)
    y = (x - location) / scale
    likelihood = -n * math.log(scale) - y.sum()
    likelihood -= math.exp(-y[-1]) if method == "largest" else np.exp(-y).sum()
    if kind == "frechet":
        likelihood -= x.sum()  # the density of x from that of ln x
    return ExtremeValueFit(law, method, values, covariance * scale**2, r2, float(likelihood))


def _gumbel_likelihood(x) -> tuple[float, float]:
    """The location and the scale of the largest likelihood of Gumbel's law: the scale
    solves ``δ = mean(x) - sum(x e^(-x/δ)) / sum(e^(-x/δ))``, whose right side less ``δ``
    decreases from a positive value."""
    low, mean = float(x.min()), float(x.mean())
    spread = float(x.std())
    z = (x - low) / spread

    def excess(scale):
        w = np.exp(-z / scale)
        return (mean - low) / spread - float((z * w).sum() / w.sum()) - scale

    top = 1.0
    while excess(top) > 0.0:
        top *= 2.0
    bottom = 0.5 * top
    while excess(bottom) < 0.0:
        bottom *= 0.5
    scale = optimize.brentq(excess, bottom, top, xtol=1e-14, rtol=1e-13)
    location = -scale * math.log(float(np.exp(-z / scale).mean()))
    return low + spread * location, spread * scale
