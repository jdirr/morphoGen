"""The crushing of graded stacks: the curve of layers crushed in series from the curves of
their uniform specimens, and the layers that absorb given energies under given stresses
(theory notes, §459).

*Layers in series.* The layers of a stack — lattices of several densities one above the
other, the zones of a tube whose wall thickens — carry the same force. Under a slow
compression, :func:`stack_curve` follows their equilibrium: the layers still rising take the
same stress together; the first one to pass a maximum of its curve crushes alone, the others
unloading elastically, until its stress is back to the resistance of the weakest of the
others. Zones of one kind then crush one after the other, the weakest first. Nothing is
fitted: the curve of each layer is that of its uniform specimen (:class:`CrushLayer`), and
what the prediction misses is what the layers do to each other.

*The grading for a limit of stress.* When the stress of a stack first reaches ``σ``, every
layer has absorbed what its uniform specimen absorbs until it first reaches ``σ`` itself,
``w_j(σ)`` per unit volume. The energy of the stack is then ``Σ h_j w_j(σ)``, linear in the
heights ``h_j``, whatever their order. Two consequences (:func:`graded_design`):

* under **one** limit of stress, no grading beats the best uniform layer;
* under **several** (a light shock below a low stress, a heavy one below a higher one), the
  lightest or the shortest stack is a linear program, and it needs no more kinds of layers
  than there are limits.

*Hypotheses.* A slow compression (no wave, no inertia: an impact crushes first the layer that
it meets); layers as wide as each other, several cells high, that touch without sliding; the
curves of the uniform specimens measured or computed at the same width and rate."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from morphogen.homogenization.absorption import EnergyAbsorption, energy_absorption

#: What a layer does once its curve is at its end (:func:`stack_curve`): it keeps its
#: compression (``rigid``) while the stress rises in the others, or ends the curve of the
#: stack (``stop``)
BEYOND = ("rigid", "stop")


@dataclass(frozen=True)
class CrushLayer:
    """A layer of a stack: its ``height`` and the curve of its uniform specimen, the nominal
    ``stress`` at the compressions ``strain`` (both positive, or both negative; the first
    passages of the curve, from no compression). ``density``: that of the layer, its mass
    over the volume of its box; ``stiffness``: the slope of its unloadings (None: the
    steepest chord of its curve up to its first maximum); ``name``: for the tables. The
    stress is over the area that all the layers share: for the zones of a tube, the force
    over the area of its outline."""

    height: float
    strain: np.ndarray = field(repr=False)
    stress: np.ndarray = field(repr=False)
    density: float | None = None
    stiffness: float | None = None
    name: str = ""

    def __post_init__(self) -> None:
        if not (math.isfinite(self.height) and self.height > 0):
            raise ValueError(f"layer {self.name!r}: a positive height")
        if self.density is not None and not self.density > 0:
            raise ValueError(f"layer {self.name!r}: a positive density")
        curve = energy_absorption(self.strain, self.stress)
        e, s = curve.strain, curve.stress
        if e[0] > 0:
            e, s = np.append(0.0, e), np.append(0.0, s)
        if not np.all(s[1:] > 0) or s[0] < 0:
            raise ValueError(f"layer {self.name!r}: a positive stress at every compression")
        object.__setattr__(self, "strain", e)
        object.__setattr__(self, "stress", s)
        if self.stiffness is None:
            falls = np.flatnonzero(np.diff(s) < 0)
            top = int(falls[0]) if falls.size else len(s) - 1
            top = max(top, 1)
            chords = s[1 : top + 1] / e[1 : top + 1]
            object.__setattr__(self, "stiffness", float(chords.max()))
        elif not self.stiffness > 0:
            raise ValueError(f"layer {self.name!r}: a positive stiffness")

    @property
    def mass(self) -> float | None:
        """The mass of the layer per unit area (None without its density)."""
        return None if self.density is None else self.density * self.height

    def of_height(self, height: float) -> CrushLayer:
        """The same layer with another ``height``."""
        return replace(self, height=float(height))

    def scaled(self, mass_ratio: float, exponent: float = 1.0, name: str | None = None):
        """The layer whose mass is ``mass_ratio`` times larger at the same height, its
        stresses and its stiffness multiplied by ``mass_ratio ** exponent`` at the same
        compressions: a wall of another thickness that crushes in the same way (the
        exponent of :func:`~morphogen.homogenization.crushing.mass_exponent`)."""
        if not mass_ratio > 0:
            raise ValueError("scaled: a positive ratio of the masses")
        k = float(mass_ratio) ** float(exponent)
        return CrushLayer(
            self.height,
            self.strain,
            k * self.stress,
            None if self.density is None else float(mass_ratio) * self.density,
            k * self.stiffness,
            self.name if name is None else name,
        )

    def energy_until(self, stress: float) -> float:
        """The energy ``w(σ)`` absorbed per unit volume until the stress first reaches
        ``stress``; that of the whole curve if it never does."""
        return float(_energies_until(self, np.array([float(stress)]))[0])


def _energies_until(layer: CrushLayer, stresses: np.ndarray) -> np.ndarray:
    """The energies per unit volume until the curve first reaches each of ``stresses``."""
    e, s = layer.strain, layer.stress
    work = np.concatenate([[0.0], np.cumsum(0.5 * (s[1:] + s[:-1]) * np.diff(e))])
    highest = np.maximum.accumulate(s)
    out = np.empty(len(stresses))
    for i, at in enumerate(stresses):
        k = int(np.searchsorted(highest, at, side="left"))
        if k >= len(s):
            out[i] = work[-1]
        elif k == 0:
            out[i] = 0.0
        else:  # the stress rises from below `at` to `at` or above over this segment
            share = (at - s[k - 1]) / (s[k] - s[k - 1])
            de = share * (e[k] - e[k - 1])
            out[i] = work[k - 1] + 0.5 * (s[k - 1] + at) * de
    return out


# -- the curve of a stack ----------------------------------------------------------------------


@dataclass(frozen=True)
class StackCurve:
    """The crushing of a stack of ``layers`` (:func:`stack_curve`). ``strain`` and ``stress``:
    the curve of a test that drives the displacement, the nominal compression over the
    height of the stack (where the stack would snap back, the stress falls at once).
    ``path_strain``, ``path_stress``: the states of equilibrium followed, the turns back
    included, and ``layer_strain`` the compression of each layer at each of them (a row per
    state). ``ended``: for each layer, the stress of the stack at which its own curve was at
    its end (None: it was not reached)."""

    layers: tuple[CrushLayer, ...]
    strain: np.ndarray = field(repr=False)
    stress: np.ndarray = field(repr=False)
    path_strain: np.ndarray = field(repr=False)
    path_stress: np.ndarray = field(repr=False)
    layer_strain: np.ndarray = field(repr=False)
    ended: tuple[float | None, ...] = ()

    @property
    def height(self) -> float:
        """The height of the stack."""
        return float(sum(one.height for one in self.layers))

    @property
    def mass(self) -> float | None:
        """The mass of the stack per unit area (None without the densities)."""
        masses = [one.mass for one in self.layers]
        return None if any(m is None for m in masses) else float(sum(masses))

    def absorption(self, window: tuple[float, float] | None = None) -> EnergyAbsorption:
        """The measures of the energy absorbed along the curve
        (:func:`~morphogen.homogenization.absorption.energy_absorption`)."""
        options = {} if window is None else {"window": window}
        density = None if self.mass is None else self.mass / self.height
        return energy_absorption(self.strain, self.stress, density=density, **options)

    def order(self) -> list[int]:
        """The layers in the order in which they crush: that in which each one reaches
        half of its largest compression along the path."""
        half = 0.5 * self.layer_strain.max(axis=0)
        reached = [int(np.argmax(self.layer_strain[:, i] >= half[i])) for i in range(len(half))]
        return sorted(range(len(half)), key=lambda i: (reached[i], i))

    def rows(self) -> list[dict]:
        """One row per state of equilibrium: the compression of the stack, its stress and
        the compression of each layer."""
        names = [one.name or f"layer {i + 1}" for i, one in enumerate(self.layers)]
        return [
            {"compression": float(e), "stress": float(s),
             **{f"compression of {n}": float(x) for n, x in zip(names, each, strict=True)}}
            for e, s, each in zip(self.path_strain, self.path_stress, self.layer_strain,
                                  strict=True)
        ]  # fmt: skip


def stack_curve(layers, *, beyond: str = "rigid") -> StackCurve:
    """The curve of ``layers`` (:class:`CrushLayer`) crushed in series by a slow compression
    (see the module). ``beyond``: what a layer whose curve is at its end does
    (:data:`BEYOND`); with ``rigid`` the compression of the stack is a lower bound from the
    stresses of :attr:`StackCurve.ended` on. Layers of several rows of cells that fall one
    after the other are given row by row if the peaks of the rows are wanted."""
    layers = tuple(layers)
    if not layers:
        raise ValueError("stack_curve: at least one layer")
    if beyond not in BEYOND:
        raise ValueError(f"beyond: one of {', '.join(BEYOND)}, got {beyond!r}")
    n = len(layers)
    heights = np.array([one.height for one in layers])
    weights = heights / heights.sum()
    stiffness = np.array([one.stiffness for one in layers])
    at = np.array([one.strain[0] for one in layers])  # the largest compression so far
    top = np.array([one.stress[0] for one in layers])  # the stress there: its resistance
    after = np.ones(n, dtype=int)  # the next point of its curve
    ended: list[float | None] = [None] * n
    going = np.ones(n, dtype=bool)
    sigma = float(top.min())

    def compressions() -> np.ndarray:
        """Those of the layers under ``sigma``: on their curves, or unloaded from them."""
        slope = np.maximum(stiffness, top / np.where(at > 0, at, 1.0))
        return at - np.maximum(top - sigma, 0.0) / slope

    states, stresses = [compressions()], [sigma]

    def record() -> None:
        states.append(compressions())
        stresses.append(sigma)

    while going.any():
        weakest = float(top[going].min())
        if weakest > sigma:  # the others are at their ends: the stress rises elastically
            sigma = weakest
            record()
        active = np.flatnonzero(going & (top <= sigma))
        done = [i for i in active if after[i] >= len(layers[i].strain)]
        if done:
            for i in done:
                ended[i], going[i] = sigma, False
            if beyond == "stop":
                break
            continue
        ahead = np.array([layers[i].stress[after[i]] for i in active])
        falls = np.flatnonzero(ahead <= top[active])
        if falls.size:  # one layer goes on alone, the others unload
            i = int(active[falls[np.argmin(ahead[falls] - top[active][falls])]])
            at[i], top[i] = layers[i].strain[after[i]], layers[i].stress[after[i]]
            after[i] += 1
            sigma = float(top[i])
            record()
            continue
        others = going.copy()
        others[active] = False
        target = float(ahead.min())
        if others.any():
            target = min(target, float(top[others].min()))
        for i, s in zip(active, ahead, strict=True):
            share = (target - top[i]) / (s - top[i])
            at[i] += share * (layers[i].strain[after[i]] - at[i])
            top[i] = target
            if target >= s:
                at[i] = layers[i].strain[after[i]]
                after[i] += 1
        sigma = target
        record()
    each = np.array(states)
    path = each @ weights
    path_stress = np.array(stresses)
    strain, stress = _driven(path, path_stress)
    return StackCurve(layers, strain, stress, path, path_stress, each, tuple(ended))


def _driven(u: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The curve of a test that drives ``u`` along a path of equilibrium: where the path
    turns back, the stress falls at once to where the path comes again through the same
    ``u``."""
    out_u, out_s = [float(u[0])], [float(s[0])]
    far = float(u[0])
    for k in range(1, len(u)):
        if u[k] <= far:
            if u[k] == far and u[k - 1] == far:  # upright: the stress moves at the same u
                out_u.append(far)
                out_s.append(float(s[k]))
            continue
        if u[k - 1] < far:  # back through the largest displacement
            share = (far - u[k - 1]) / (u[k] - u[k - 1])
            out_u.append(far)
            out_s.append(float(s[k - 1] + share * (s[k] - s[k - 1])))
        out_u.append(float(u[k]))
        out_s.append(float(s[k]))
        far = float(u[k])
    return np.array(out_u), np.array(out_s)


# -- the grading for limits of stress ----------------------------------------------------------


@dataclass(frozen=True)
class GradedDesign:
    """The stack of :func:`graded_design`: its ``layers`` from the softest to the stiffest
    (their heights chosen), its ``requirements`` (pairs of an energy per unit area and the
    largest stress under which it is absorbed) and the energies ``absorbed`` under each of
    these stresses, its ``curve``, and the best stack of one layer that meets the same
    requirements (``uniform``, None if none does)."""

    layers: tuple[CrushLayer, ...]
    requirements: tuple[tuple[float, float], ...]
    absorbed: tuple[float, ...]
    minimize: str
    uniform: CrushLayer | None
    curve: StackCurve = field(repr=False)

    @property
    def height(self) -> float:
        """The height of the stack."""
        return float(sum(one.height for one in self.layers))

    @property
    def mass(self) -> float | None:
        """The mass of the stack per unit area (None without the densities)."""
        return self.curve.mass

    @property
    def saving(self) -> float | None:
        """What the grading saves of the mass (or of the height) of the best uniform layer:
        a fraction, 0 when one layer does as well; None without a uniform layer."""
        if self.uniform is None:
            return None
        if self.minimize == "height":
            return 1.0 - self.height / self.uniform.height
        return 1.0 - self.mass / self.uniform.mass

    def rows(self) -> list[dict]:
        """One row per layer: its name, height, density and mass per unit area."""
        return [
            {"layer": one.name, "height": one.height, "density": one.density, "mass": one.mass}
            for one in self.layers
        ]


def _level(layer: CrushLayer) -> float:
    """The mean stress of a layer up to half of the compressions of its curve, by which the
    softest comes first."""
    half = layer.strain <= 0.5 * layer.strain[-1]
    return float(np.trapezoid(layer.stress[half], layer.strain[half]) / layer.strain[half][-1])


def graded_design(
    candidates,
    requirements,
    *,
    minimize: str = "mass",
    height: float | None = None,
    row: float | None = None,
) -> GradedDesign:
    """The lightest stack (``minimize="mass"``, every candidate with its density) or the
    shortest one (``"height"``) that absorbs each energy of ``requirements`` before its
    stress passes the limit that goes with it: pairs ``(energy per unit area, stress)``.
    ``candidates``: the layers to choose from (:class:`CrushLayer`; their heights are not
    read); ``height``: the largest height of the stack; ``row``: the height of one row of
    cells, for heights that are whole numbers of rows. The program is linear (or with whole
    numbers) and its solution is the best one: with ``K`` requirements and no ``height``
    nor ``row``, at most ``K`` kinds of layers. A ``ValueError`` says that no stack of these
    candidates meets the requirements."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    candidates = tuple(candidates)
    wanted = tuple((float(w), float(s)) for w, s in requirements)
    if not candidates or not wanted:
        raise ValueError("graded_design: at least one candidate and one requirement")
    if any(not (w > 0 and s > 0) for w, s in wanted):
        raise ValueError("requirements: pairs of a positive energy and a positive stress")
    if minimize not in ("mass", "height"):
        raise ValueError(f"minimize: mass or height, got {minimize!r}")
    if minimize == "mass" and any(one.density is None for one in candidates):
        raise ValueError("graded_design: the density of every candidate, to minimize the mass")
    for value, name in ((height, "height"), (row, "row")):
        if value is not None and not value > 0:
            raise ValueError(f"{name}: positive")
    unit = 1.0 if row is None else float(row)
    energy = np.array([w for w, _ in wanted])
    limits = np.array([s for _, s in wanted])
    per_volume = np.array([_energies_until(one, limits) for one in candidates])  # (j, k)
    cost = np.array([one.density if minimize == "mass" else 1.0 for one in candidates])
    # scaled by the energies required, so that the program does not depend on the units
    rows = [LinearConstraint(per_volume.T * unit / energy[:, None], lb=1.0)]
    if height is not None:
        rows.append(LinearConstraint(np.full((1, len(candidates)), unit / float(height)), ub=1.0))
    found = milp(
        cost / cost.max(),
        constraints=rows,
        bounds=Bounds(0.0, np.inf),
        integrality=np.zeros(len(candidates)) if row is None else np.ones(len(candidates)),
    )
    if not found.success:
        room = np.inf if height is None else float(height)
        short = [
            f"{w:g} under {s:g}"
            for (w, s), best in zip(wanted, per_volume.max(axis=0), strict=True)
            if not best > 0 or best * room < w
        ]
        why = f": no candidate absorbs {', '.join(short)}" if short else ""
        raise ValueError(f"graded_design: no stack of these candidates meets the limits{why}")
    amount = found.x if row is None else np.rint(found.x)
    heights = unit * amount
    keep = np.flatnonzero(heights > 1e-9 * heights.max())
    keep = sorted(keep, key=lambda j: (_level(candidates[j]), j))
    layers = tuple(candidates[j].of_height(heights[j]) for j in keep)
    with np.errstate(divide="ignore"):
        alone = np.max(energy / per_volume, axis=1)
    if row is not None:
        alone = unit * np.ceil(alone / unit - 1e-9)
    if height is not None:
        alone = np.where(alone > height * (1.0 + 1e-9), np.inf, alone)
    uniform = None
    if np.isfinite(alone).any():
        j = int(np.argmin(alone * cost))
        uniform = candidates[j].of_height(alone[j])
    return GradedDesign(
        layers,
        wanted,
        tuple(float(x) for x in per_volume[keep].T @ heights[keep]),
        minimize,
        uniform,
        stack_curve(layers),
    )
