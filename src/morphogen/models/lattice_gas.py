"""Lattice gases of random media (Jeulin 2021, §16.5.5–16.5.6; Decker & Jeulin 1997):
``lattice_gas``, the planar structures of a gas of particles on a hexagonal lattice
(:mod:`morphogen.automata.lattice_gas`), extruded through the thickness of the domain.

* ``schlogl``: the creation–annihilation reaction of Dab & Boon with the book's
  probabilities, from the book's 0.2 particle per velocity (1.4 per node); the nodes
  settle at 0 or 6 particles, and the phase 1 is where the number of particles over a node
  and its six neighbours exceeds 3 per node;
* ``decomposition``: ``k`` species changing to the others where they are scarce at a node
  (``P(1) = 0.1``, ``P(2) = 0.05``), from 0.25 particle of each species per node; the phase
  of each species is where it holds more than half of the particles over a node and its
  neighbours, the phase 0 the rest (the black of the book's figures);
* ``aggregation``: a suspension sticking on an aggregate grown from a seed (or from Poisson
  seeds) by the rule A, B or C; the phase 1 is the aggregate, of a mass–radius dimension
  near that of diffusion-limited aggregation (the book: 1.736 for the rule A). Its variants
  of §16.5.5: the ``disintegration`` ``p-`` (more compact aggregates), the continuous
  ``germination`` of seeds (aggregates of dispersed sizes), a ``deflection`` of the suspension
  downward over a cold ``plate`` (dendritic solidification; a packing with a
  disintegration), and multiphase aggregates of ``colours`` sticking with the ``affinities``
  ``p_ij`` (the phases: the colours);
* ``coating``: droplets of an immiscible gas projected on a substrate (Fig. 16.21),
  solidifying with the probabilities ``solidification = (low, high, share of high)`` of the
  nodes: the phase 1 is the coating, the phase 2 the substrate (the bottom row).

``scatterers`` (any mode): a fraction of the nodes reversing the velocities of the particles
instead of colliding them, slowing the diffusion (§16.5.6).

The phases are those of the nearest node of each point: a hexagonal lattice of ``nx`` nodes
along ``x`` and an even number of rows along ``y``, its node spacing ``cell_size``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_positive
from morphogen.automata import lattice_gas as lg
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Model, param, register, register_kind
from morphogen.models.image import ImageStructure
from morphogen.seeding import SeedLike, make_rng

MODES = ("schlogl", "decomposition", "aggregation", "coating")
_DENSITY = {"schlogl": 1.4, "decomposition": 0.75, "aggregation": 1.4, "coating": 0.7}


@register_kind
class LatticeGasStructure(ImageStructure):
    """The phases of a lattice gas, as an image of the domain (its own data kept)."""

    kind = "lattice_gas"

    def _geometry(self) -> dict:
        data = np.asarray(self.image.data)
        return {"corner": self.corner.tolist(), "shape": list(data.shape),
                "phases": data.astype(int).ravel().tolist()}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        phases = np.asarray(geometry["phases"], dtype=np.uint8).reshape(geometry["shape"])
        image = VoxelImage.from_grid(phases, Grid(domain, phases.shape), name="phase")
        return cls(domain, image, ("phases", phases), geometry["corner"], **kwargs)


@register
@dataclass(frozen=True)
class LatticeGas(Model):
    """Planar structures of lattice gases: the Schlögl reaction, the decomposition of
    several species, or the aggregation of a suspension (Jeulin 2021, §16.5; see
    :mod:`morphogen.models.lattice_gas`)."""

    name = "lattice_gas"
    family = "Automata and growth"
    phases: ClassVar[dict[int, str]] = {0: "phase 0", 1: "phase 1"}

    mode: str = param("decomposition", doc="schlogl, decomposition or aggregation", kind="str")
    steps: int = param(300, doc="Cycles of propagation, collision and reaction", kind="int")
    cell_size: float = param(1.0, doc="Spacing of the nodes of the hexagonal lattice",
                             unit="length")  # fmt: skip
    density: float | None = param(
        None, doc="Particles per node at the start (of 7; default: 1.4, the book's 0.2 per "
        "velocity, for schlogl and aggregation; 0.75 for decomposition)",
    )  # fmt: skip
    species: int = param(3, doc="Decomposition: the number of species", kind="int")
    rounds: int = param(3, doc="Reaction steps per cycle (the book's R^3 o C o T)", kind="int")
    rule: str = param("A", doc="Aggregation: A (ahead), B (a cone of 120°) or C (two of "
                      "its three nodes)", kind="str")  # fmt: skip
    sticking: float = param(1.0, doc="Aggregation: the probability p+ of sticking",
                            kind="fraction")  # fmt: skip
    suspension: float = param(0.15, doc="Aggregation: the share of suspended particles",
                              kind="fraction")  # fmt: skip
    seeds: int = param(1, doc="Aggregation: 1 (a seed at the centre; none over a plate) or "
                       "the number of Poisson seeds", kind="int")  # fmt: skip
    disintegration: float = param(
        0.0, doc="Aggregation: the probability p- that a node of the aggregate with a free "
        "neighbour leaves it in a cycle", kind="fraction",
    )  # fmt: skip
    germination: float = param(
        0.0, doc="Aggregation: the probability that a free node becomes a new seed in a cycle "
        "(continuous germination)", kind="fraction",
    )  # fmt: skip
    deflection: float | None = param(
        None, doc="Aggregation, coating: the probability that a particle of the suspension (of "
        "the droplets) moving up is turned down in a cycle, a vertical force (default: the "
        "book's 0.15 for the coating, none otherwise)",
    )  # fmt: skip
    plate: bool = param(
        False, doc="Aggregation: a cold plate closing the bottom row (the top row an inert wall)",
        kind="bool",
    )  # fmt: skip
    colours: int = param(1, doc="Aggregation: the colours of the suspension (and of the phases "
                         "of the aggregate)", kind="int")  # fmt: skip
    affinities: tuple[float, ...] | None = param(
        None, doc="Aggregation: the probabilities p_ij that a particle of colour i sticks to the "
        "aggregate of colour j, by rows (default: the sticking for all)", kind="floats",
    )  # fmt: skip
    scatterers: float = param(
        0.0, doc="The fraction of nodes reversing the velocities of the particles", kind="fraction"
    )
    droplets: int = param(3, doc="Coating: the number of droplets", kind="int")
    droplet_radius: float = param(
        8.0, doc="Coating: the radius of the droplets, in nodes (the book: 32)"
    )
    solidification: tuple[float, ...] = param(
        (0.01, 0.8, 0.2), doc="Coating: the probabilities of solidification of the nodes, low "
        "and high, and the share of the high one (the book: 0.01 and 0.8, 20 %)", kind="floats",
    )  # fmt: skip

    supports_periodic: ClassVar[bool] = True

    def _validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode: one of {', '.join(MODES)}, got {self.mode!r}")
        check_positive(self.cell_size, "cell_size")
        if self.steps < 0 or self.rounds < 1:
            raise ValueError("steps: non-negative; rounds: at least 1")
        if self.mode == "decomposition" and not 2 <= self.species <= 6:
            raise ValueError("species: 2 to 6")
        if self.rule not in ("A", "B", "C"):
            raise ValueError("rule: A, B or C")
        if self.seeds < 1:
            raise ValueError("seeds: at least 1")
        if self.density is not None and not 0.0 < self.density <= 7.0:
            raise ValueError("density: particles per node, in (0, 7]")
        if self.deflection is not None and not 0.0 <= self.deflection <= 1.0:
            raise ValueError("deflection: a probability in [0, 1]")
        if not 1 <= self.colours <= 6:
            raise ValueError("colours: 1 to 6")
        if self.affinities is not None and len(self.affinities) != self.colours**2:
            raise ValueError("affinities: colours × colours probabilities, by rows")
        if self.affinities is not None and not all(0.0 <= a <= 1.0 for a in self.affinities):
            raise ValueError("affinities: probabilities in [0, 1]")
        if len(self.solidification) != 3 or not all(0 <= v <= 1 for v in self.solidification):
            raise ValueError("solidification: (low, high, share of high), each in [0, 1]")
        if self.droplets < 1 or self.droplet_radius <= 0:
            raise ValueError("droplets: at least 1, of a positive radius")

    def active_phases(self) -> dict[int, str]:
        return {k: f"phase {k}" for k in range(self.classes)}

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return self.classes == 2

    @property
    def classes(self) -> int:
        """The number of phases."""
        if self.mode == "decomposition":
            return self.species + 1
        if self.mode == "aggregation":
            return self.colours + 1
        return 3 if self.mode == "coating" else 2

    @property
    def deflection_probability(self) -> float:
        """The deflection of the mode: the given one, or the book's 0.15 for the coating."""
        if self.deflection is not None:
            return float(self.deflection)
        return 0.15 if self.mode == "coating" else 0.0

    def lattice_shape(self, domain: Domain) -> tuple[int, int]:
        """The nodes along ``x`` and the (even) number of rows along ``y``."""
        nx = max(4, round(domain.lengths[0] / self.cell_size))
        ny = max(4, 2 * round(domain.lengths[1] / (np.sqrt(3.0) * self.cell_size)))
        return int(nx), int(ny)

    def simulate(self, domain: Domain, rng):
        """The occupation bits, species and aggregate of the gas after its cycles."""
        nx, ny = self.lattice_shape(domain)
        seeds = None
        if self.mode == "aggregation" and (self.seeds > 1 or self.plate):
            count = self.seeds if self.seeds > 1 else 0
            seeds = [(int(rng.integers(nx)), int(rng.integers(ny))) for _ in range(count)]
        return lg.simulate(
            self.mode, (nx, ny), rng, steps=self.steps,
            density=self.density if self.density is not None else _DENSITY[self.mode],
            species=self.species, rounds=self.rounds, rule=self.rule, sticking=self.sticking,
            suspension=self.suspension, seeds=seeds, disintegration=self.disintegration,
            germination=self.germination, deflection=self.deflection_probability, plate=self.plate,
            colours=self.colours, affinities=self.affinities, scatterers=self.scatterers,
            droplets=self.droplets, droplet_radius=self.droplet_radius,
            solidification=self.solidification, full=True,
        )  # fmt: skip

    def node_phases(self, occ, spec, solid, colour=None, fixed=None) -> np.ndarray:
        """The phase of each node of the lattice, from what :meth:`simulate` returns (``fixed``
        is not needed): the colours of the aggregate; the coating (1) and its substrate (2)."""
        if self.mode == "aggregation":
            if colour is None:
                return (solid == 1).astype(np.uint8)
            return np.where(solid == 1, np.maximum(colour, 1), 0).astype(np.uint8)
        if self.mode == "coating":
            out = (solid == 1).astype(np.uint8)
            out[:, 0] = 2
            return out
        if self.mode == "schlogl":
            return (lg.neighbourhood_sum(lg.counts(occ)) > 3.0 * 7.0).astype(np.uint8)
        counts = [lg.neighbourhood_sum((spec == s).sum(axis=2)) for s in range(1, self.species + 1)]
        total = sum(counts)
        out = np.zeros(occ.shape, np.uint8)
        for s, c in enumerate(counts):
            out[(c > 0.5 * total) & (total > 0)] = s + 1
        return out

    def generate(self, domain: Domain, seed: SeedLike = None) -> LatticeGasStructure:
        rng, seed_info = make_rng(seed)
        nodes = self.node_phases(*self.simulate(domain, rng))
        nx, ny = nodes.shape
        # the image: square pixels of the node spacing, each the phase of its nearest node
        px = max(1, round(domain.lengths[0] / self.cell_size))
        py = max(1, round(domain.lengths[1] / self.cell_size))
        x = (np.arange(px) + 0.5) / px  # in units of the domain
        y = (np.arange(py) + 0.5) / py
        j = np.minimum((y * ny).astype(int), ny - 1)
        i = np.floor(x[:, None] * nx - 0.5 * (j[None, :] % 2)).astype(int) % nx
        phases = nodes[i, j[None, :].repeat(px, axis=0)][:, :, None].astype(np.uint8)
        image = VoxelImage.from_grid(phases, Grid(domain, phases.shape), name="phase")
        return LatticeGasStructure(domain, image, ("phases", phases), domain.lower,
                                   model=self, seed=seed_info)  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """What is known: the conserved particles (decomposition), the stable states of the
        reaction (schlogl), the fractions of the species by their symmetry; no closed form of
        the textures (the book: their covariances are unknown)."""
        density = self.density if self.density is not None else _DENSITY[self.mode]
        out = {"initial_particles_per_node": float(density)}
        if self.mode == "coating":  # the mean probability of solidification of a node
            low, high, share = self.solidification
            out["mean_solidification"] = float(low + share * (high - low))
            out["deflection"] = self.deflection_probability
        if self.mode == "schlogl":
            out.update(stable_low=0.0, stable_high=6.0)
        if self.mode == "decomposition":
            out["particles_per_node"] = float(density)  # the reaction keeps them
        return out


__all__ = ["MODES", "LatticeGas", "LatticeGasStructure"]
