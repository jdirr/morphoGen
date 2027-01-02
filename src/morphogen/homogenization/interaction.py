"""What the phases of a composite give each other: each phase alone, their sum and the bonded
composite, and where a measurement falls between them (theory notes, §472).

Take an interpenetrating composite apart: each phase keeps its shape, the others replaced by
voids. The stiffnesses of the phases alone add up to less than that of the composite, whose
phases hold each other, whatever their shapes and moduli; the same holds for conduction. So

* the **sum** of the moduli of the phases tested alone is the least that the same phases can
  give together, when nothing ties them: no bond, no contact;
* the **bonded** composite, which homogenization computes, is the most, when nothing slips or
  opens between them;
* a test between the two tells how much of the bond the interface gives
  (:meth:`PhaseInteraction.place`); a test below the sum tells that the phases are not those
  measured alone (voids, poorer prints), not that their interface is weak.

:func:`phase_interaction` solves the three on a voxel image or a mesh::

    lattice = mg.models.TPMS(surface="gyroid", variant="sheet", wall_thickness=0.13)
    image = lattice.generate(mg.Domain.cube(1.0)).voxelize(48)
    found = phase_interaction(image, {1: pla, 0: tpu})
    found.moduli("x")          # each phase alone, the sum, the composite, the gain in %
    found.place(308.0, "x")    # where a modulus measured along x falls

*Which phase gains.* Under the same macroscopic strain, each phase stores more energy in the
composite than alone, since alone it takes the displacements that cost it least. The ratio of
the two (:attr:`PhaseInteraction.amplification`) is one at least, and tells which phase the
other makes work harder."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from morphogen.homogenization.apparent import (
    TRANSPORT_PROPERTIES,
    conductivity_tensor,
    make_problem,
    stiffness_tensor,
)
from morphogen.homogenization.core import Loading
from morphogen.homogenization.elements import VOIGT
from morphogen.homogenization.materials import Material
from morphogen.stopping import checkpoint

log = logging.getLogger("morphogen")

__all__ = ["INTERACTION_ENTRIES", "PhaseInteraction", "Placement", "phase_interaction"]

#: The scalar results of the property ``phase_interaction``: along each axis, the Young's modulus
#: of the composite, the sum of those of the phases alone and the gain of the one on the other (%)
INTERACTION_ENTRIES = tuple(f"E{i}{end}" for i in (1, 2, 3) for end in ("", "_sum", "_gain"))
#: The eigenvalues of a stiffness below this share of the largest modulus of the phases are those
#: of a structure that does not hold in that direction
_MECHANISM = 1e-5


def _unit(direction) -> np.ndarray:
    """A direction: an axis (``"x"``, ``"y"``, ``"z"`` or 0, 1, 2) or a vector, of length one."""
    if isinstance(direction, str):
        if direction not in ("x", "y", "z"):
            raise ValueError(f"direction: x, y, z or a vector, got {direction!r}")
        return np.eye(3)["xyz".index(direction)]
    n = np.asarray(direction, dtype=float)
    if n.ndim == 0:
        return np.eye(3)[int(n)]
    if n.shape != (3,) or not np.linalg.norm(n) > 0.0:
        raise ValueError("direction: x, y, z or a vector of three components")
    return n / np.linalg.norm(n)


def _modulus(tensor: np.ndarray, direction, scale: float) -> float:
    """The modulus of a tensor along a direction, under a uniaxial stress (a flux): ``1 / (n n :
    S : n n)`` (``1 / (n . K^-1 . n)``), zero where the structure does not hold along it."""
    n = _unit(direction)
    if tensor.shape == (6, 6):
        load = np.array([n[a] * n[b] for a, b in VOIGT])
    else:
        load = n
    values, vectors = np.linalg.eigh(0.5 * (tensor + tensor.T))
    amounts = vectors.T @ load
    soft = values <= _MECHANISM * scale
    if np.sum(amounts[soft] ** 2) > 1e-6 * np.sum(load**2):
        return 0.0
    held = ~soft
    return float(1.0 / np.sum(amounts[held] ** 2 / values[held]))


@dataclass(frozen=True)
class Placement:
    """Where a measured modulus falls between the phases without any tie and the bonded
    composite: ``index`` is 0 at the sum of the phases alone and 1 at the bonded composite, and
    ``error`` its standard error from that of the measurement (None without one)."""

    measured: float
    separate: float
    bonded: float
    index: float
    error: float | None = None

    @property
    def gain(self) -> float:
        """The measured modulus over the sum of the phases alone, less one (%)."""
        return 100.0 * (self.measured / self.separate - 1.0) if self.separate > 0 else np.inf

    def report(self) -> str:
        """What the place of the measurement says, in a sentence."""
        margin = 2.0 * (self.error or 0.0)
        if self.index + margin < 0.0:
            return ("below the sum of the phases alone: these phases, bonded or not, give more; "
                    "those of the composite are not those measured alone (voids, poorer prints), "
                    "or the test shows less than their stiffness")  # fmt: skip
        if self.index - margin > 1.0:
            return ("above the bonded composite: the phases of the composite are stiffer than "
                    "the materials given, or the computation is too coarse")  # fmt: skip
        if self.index < 0.0 or self.index > 1.0 or margin >= 1.0:
            return "between the phases alone and the bonded composite, within its error"
        return (
            f"{100.0 * self.index:.0f} % of the way from the phases alone to the bonded composite"
        )


@dataclass
class PhaseInteraction:
    """The stiffness (6 x 6, Voigt order 11 22 33 23 31 12) or the conductivity (3 x 3) of each
    part of a composite alone (``alone``, by name) and of the whole (``bonded``)."""

    alone: dict[str, np.ndarray]
    bonded: np.ndarray
    fractions: dict[str, float]
    #: The largest modulus (conductivity) of the phases: the scale of the mechanisms
    scale: float
    #: The energy of each part in the composite, over its energy alone, for a macroscopic strain
    #: of each component (elasticity: those of a uniaxial stress along x, y and z), at least one
    amplification: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def sum(self) -> np.ndarray:
        """The sum of the tensors of the parts alone: under one macroscopic strain, without any
        tie between them."""
        return np.sum(list(self.alone.values()), axis=0)

    def moduli(self, direction="x") -> dict[str, float]:
        """The moduli along a direction: of each part alone, free to widen (by name); their
        ``sum``; ``together``, that of the sum of their tensors, which widen alike; ``bonded``;
        and the ``gain`` of the last on the sum (%)."""
        out = {name: _modulus(c, direction, self.scale) for name, c in self.alone.items()}
        total = float(np.sum(list(out.values())))
        bonded = _modulus(self.bonded, direction, self.scale)
        together = max(_modulus(self.sum, direction, self.scale), total)
        gain = 100.0 * (bonded / total - 1.0) if total > 0 else np.inf
        return {**out, "sum": total, "together": together, "bonded": bonded, "gain": gain}

    def place(self, measured: float, direction="x", *, error: float | None = None) -> Placement:
        """Where a modulus measured along a direction falls (:class:`Placement`), with the
        standard ``error`` of its measurement."""
        found = self.moduli(direction)
        low, high = found["sum"], found["bonded"]
        if not high > low:
            raise ValueError("place: the phases give each other nothing along this direction")
        span = high - low
        return Placement(float(measured), low, high, (float(measured) - low) / span,
                         None if error is None else float(error) / span)  # fmt: skip

    def rows(self) -> list[dict]:
        """A row per axis: the moduli of each part alone, their sum, the composite, the gain."""
        return [{"axis": axis, **self.moduli(axis)} for axis in "xyz"]

    def to_dict(self) -> dict:
        """The tensors and, for an elastic composite, :data:`INTERACTION_ENTRIES` with the
        moduli of each part alone (``E1_<part>``)."""
        out: dict = {"tensor": self.bonded, "sum": self.sum, "alone": dict(self.alone)}
        letter = "E" if self.bonded.shape == (6, 6) else "K"
        for i, axis in enumerate("xyz"):
            found = self.moduli(axis)
            name = f"{letter}{i + 1}"
            out |= {name: found["bonded"], f"{name}_sum": found["sum"]}
            out[f"{name}_gain"] = found["gain"]
            out |= {f"{name}_{part}": found[part] for part in self.alone}
        return out


def _energies(problem, tensor: np.ndarray, elastic: bool) -> list[tuple[str, np.ndarray, dict]]:
    """The macroscopic strain and the energy of each phase for three loadings: a uniaxial stress
    along each axis (a gradient along it), at a strain of one along the axis."""
    out = []
    for axis in range(3):
        if elastic:
            load = np.zeros(6)
            load[axis] = 1.0
            try:
                strain = np.linalg.solve(tensor, load)
            except np.linalg.LinAlgError:
                continue
            strain = strain / strain[axis]
            solution = problem.solve(Loading.strain(strain))
        else:
            strain = np.eye(3)[axis]
            solution = problem.solve(Loading.gradient(strain))
        # twice the energy of each phase, per volume of the box
        name = "energy" if elastic else "dissipation"
        shares = {p.phase: p.fraction * float(np.ravel(p.mean[name])[0]) for p in solution.phases}
        out.append(("xyz"[axis], strain, shares))
    return out


def phase_interaction(
    sample,
    materials: dict[int, Material],
    *,
    parts: dict[str, object] | None = None,
    physics: str = "elastic",
    bc: str = "periodic",
    amplification: bool = True,
    **options,
) -> PhaseInteraction:
    """Each phase of ``sample`` alone, the others replaced by voids, and the bonded composite.

    ``sample`` is a voxel image (solved by FFT, periodic) or a mesh (finite elements), whose
    phases have the ``materials``; the void phases are of no part. ``parts`` groups the phases by
    name (``{"lattice": 1, "filler": [0, 2]}``); by default each phase that is not void is a
    part, named by its number. ``physics``: ``"elastic"``, or a transport phenomenon
    (``"thermal"``, ``"electrical"``, ``"diffusion"``...), whose conductivities add up alike.
    ``amplification``: the energies of the phases too, in the composite over alone. The
    ``options`` are those of :func:`~morphogen.homogenization.apparent.make_problem`
    (``tol``, ``solver``, ``device``...)."""
    if physics != "elastic" and physics not in TRANSPORT_PROPERTIES:
        raise ValueError(
            f"physics: elastic or one of {sorted(TRANSPORT_PROPERTIES)}, got {physics}"
        )
    if bc not in ("periodic", "kubc"):
        raise ValueError("phase_interaction: periodic conditions or strains imposed on the "
                         "boundary (kubc), under which the phases alone are defined")  # fmt: skip
    elastic = physics == "elastic"
    solid = [int(p) for p, m in materials.items() if not m.void]
    if parts is None:
        groups = {str(p): (p,) for p in solid}
    else:
        groups = {str(k): tuple(int(p) for p in np.atleast_1d(v)) for k, v in parts.items()}
        named = [p for g in groups.values() for p in g]
        if sorted(named) != sorted(solid):
            raise ValueError("parts: each phase that is not void in one part: "
                             f"{sorted(solid)}, got {sorted(named)}")  # fmt: skip
    if len(groups) < 2:
        raise ValueError("phase_interaction: two parts at least (phases that are not void)")
    reserved = {"sum", "together", "bonded", "gain"} & set(groups)
    if reserved:
        raise ValueError(f"parts: another name than {sorted(reserved)}")

    def tensor_of(laws):
        problem = make_problem(sample, laws, physics, bc, **options)
        found = stiffness_tensor(problem) if elastic else conductivity_tensor(problem)
        return problem, np.asarray(found[0], dtype=float)

    void = Material(void=True)
    alone = {}
    for name, phases in groups.items():
        checkpoint()
        laws = {p: (m if int(p) in phases else void) for p, m in materials.items()}
        _, alone[name] = tensor_of(laws)
        log.info("phase interaction: part %s alone", name)
    checkpoint()
    problem, bonded = tensor_of(dict(materials))
    scale = max(_largest(m, physics) for m in materials.values() if not m.void)
    fractions: dict[str, float] = {}
    gains: dict[str, dict[str, float]] = {}
    for axis, strain, shares in _energies(problem, bonded, elastic) if amplification else ():
        for name, phases in groups.items():
            inside = sum(shares.get(p, 0.0) for p in phases)
            by_itself = float(strain @ alone[name] @ strain)
            least = _MECHANISM * scale * float(strain @ strain)
            gains.setdefault(name, {})[axis] = inside / by_itself if by_itself > least else np.inf
    unit = problem.solve(Loading.strain([1, 0, 0, 0, 0, 0]) if elastic
                         else Loading.gradient([1, 0, 0]))  # fmt: skip
    of_phase = {p.phase: p.fraction for p in unit.phases}
    for name, phases in groups.items():
        fractions[name] = float(sum(of_phase.get(p, 0.0) for p in phases))
    return PhaseInteraction(alone, bonded, fractions, scale, gains)


def _largest(material: Material, physics: str) -> float:
    """The largest modulus (conductivity) of a phase."""
    tensor = material.matrix(physics)
    return float(np.linalg.eigvalsh(0.5 * (tensor + tensor.T))[-1])
