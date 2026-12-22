"""Precipitates in a matrix: particles of a shape (spheres, spheroids, rounded or sharp cuboids,
plates, rods, needles, lenses, polyhedra), of a law of sizes, turned at random, aligned, along
the variants of a family of planes or directions of the crystal of the matrix or after a law of
their axes, and placed at random without overlap (a minimal gap between their surfaces), as a
Boolean model, on a lattice with a disorder, in clusters, in rows or in bands.

The sizes are equivalent diameters ``d`` (the diameter of the sphere of the same volume), of
any law (:mod:`morphogen.distributions`; ``lsw``: the law of Lifshitz, Slyozov and Wagner of
precipitates coarsened by Ostwald ripening), and the proportions of the shapes their aspect
ratios or relative semi-axes (:func:`morphogen.models.particles.shape_spec`).

Orientations (``orientation``): ``random`` (uniform rotations), ``aligned`` (the axes of each
particle those of the crystal of the matrix, ``crystal``, or of the box), or a family of the
cubic crystal of the matrix, ``"{100}"``, ``"{111}"``, ``"<110>"``...: the third axis of each
particle (the normal of a plate, the axis of a needle) along one of the variants of the
family, drawn with equal probabilities — the θ' plates of Al–Cu on {100}, the T1 and η' plates
of Al–Li–Cu and Al–Zn–Mg on {111}, the β'' needles of Al–Mg–Si along <100>, the γ'' discs of
Inconel 718 on {100}. ``axis_law`` draws the third axes from a law of directions instead
(:mod:`morphogen.orientations`: a fibre about an axis), each turned at random about it;
``spread`` scatters every orientation by a normal law of angles about random axes.

Placements (``placement``):

* ``random``: random sequential addition, the largest first, each particle where it comes no
  closer than ``gap`` to those placed, its distance to the others exact (the algorithm of
  Gilbert, Johnson & Keerthi, :mod:`morphogen.kernels.convex`): a hard-core process whose
  ``gap`` is the smallest distance between the surfaces of two precipitates;
* ``boolean``: independent uniform centres, the particles free to overlap (a Boolean model);
* ``lattice``: the sites of a ``cubic``, ``bcc``, ``fcc`` or ``hexagonal`` lattice of the box,
  of the spacing of the number density (whole cells along each side of the box), each moved
  along each axis by up to half the ``disorder`` times the side of the cells and kept away
  from the others by ``gap`` (the sizes then scaled together to the volume fraction);
* ``clustered``: a Matérn cluster process, each particle uniform in the ball of radius
  ``cluster_radius`` about one of the centres of the clusters (uniform, ``cluster_size``
  particles each on average), without overlap (a particle that finds no room in its cluster
  after a thousand trials goes to another);
* ``rows``: along lines parallel to the axis ``axis`` placed at random across it, at a mean
  ``spacing`` along them (precipitates on dislocations, stringers of inclusions; a
  precipitate that finds no room on its row after a thousand trials goes to another);
* ``bands``: in slabs across the axis ``axis``, of period ``spacing`` and width
  ``band_width`` (segregation bands).

Theory, for a number density ``n_V = f / E[v]`` (``E[v] = π E[d³] / 6``): the specific surface
``S_V = n_V E[A]`` (the shapes of a closed-form area), the mean width ``w̄`` (the mean caliper
diameter, :meth:`~morphogen.models.particles.ShapeSpec.unit_width`) and the number of
sections per unit area of a plane ``N_A = n_V E[w̄]`` (exact for isotropic orientations or
isotropic sections), the mean free path in the matrix ``λ = 4 (1 - f) / S_V`` (the mean chord
of the matrix), the mean distance from a Poisson point to the nearest other ``Γ(4/3) (4π n_V /
3)^(-1/3) ≈ 0.554 n_V^(-1/3)`` and the spacing of the sections in a plane ``N_A^(-1/2)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.particles import (
    PARTICLE_SHAPES,
    Bodies,
    ParticleStructure,
    PolyhedronTable,
    axes_from_directions,
    family_directions,
    random_addition,
    random_rotations,
    shape_spec,
    small_rotations,
    variant_frames,
)
from morphogen.orientations import OrientationDistribution, euler_to_matrix
from morphogen.seeding import SeedLike, make_rng

PLACEMENTS = ("random", "boolean", "lattice", "clustered", "rows", "bands")
LATTICES = {"cubic": 1, "bcc": 2, "fcc": 4, "hexagonal": 1}


def particle_axes(rng, n: int, orientation: str, axis_law, crystal, spread: float) -> np.ndarray:
    """The axes (columns, in the sample) of ``n`` particles (see the module)."""
    g = None if crystal is None else euler_to_matrix(crystal)[0]
    host = np.eye(3) if g is None else g.T  # the axes of the crystal in the sample
    if axis_law is not None:
        dirs = np.asarray(axis_law.sample(rng, int(n)), dtype=float).reshape(-1, 3)
        axes = axes_from_directions(dirs, rng)
    elif orientation == "random":
        axes = random_rotations(rng, n)
    elif orientation == "aligned":
        axes = np.broadcast_to(host, (int(n), 3, 3)).copy()
    else:
        frames = variant_frames(orientation)
        pick = rng.integers(0, len(frames), int(n))
        axes = np.einsum("ij,njk->nik", host, frames[pick])
    if spread > 0:
        axes = np.einsum("nij,njk->nik", small_rotations(rng, n, spread), axes)
    return axes


def check_orientation(orientation: str) -> None:
    if orientation in ("random", "aligned"):
        return
    try:
        family_directions(orientation)
    except ValueError:
        raise ValueError(
            "orientation: random, aligned or a family of the crystal ('{100}', '{111}', "
            f"'<110>'...), got {orientation!r}"
        ) from None


def lattice_sites(box, spacing: float, lattice: str) -> tuple[np.ndarray, np.ndarray]:
    """The sites of a lattice filling a periodic box (whole cells along each axis, their
    spacing adjusted to the box), and the sides of its cells."""
    box = np.asarray(box, dtype=float)
    if lattice == "hexagonal":  # triangular layers stacked along z, one site per a³ √3/2
        a = spacing
        nx = max(1, round(box[0] / a))
        ny = max(1, round(box[1] / (a * math.sqrt(3.0))))
        nz = max(1, round(box[2] / a))
        hx, hy, hz = box[0] / nx, box[1] / ny, box[2] / nz
        basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
        cells = np.stack(
            np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), axis=-1
        ).reshape(-1, 3)
        sites = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3)
        return sites * [hx, hy, hz], np.array([hx, hy, hz])
    basis = {
        "cubic": [[0, 0, 0]],
        "bcc": [[0, 0, 0], [0.5, 0.5, 0.5]],
        "fcc": [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    }[lattice]
    n = np.maximum(1, np.round(box / spacing)).astype(int)
    h = box / n
    cells = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), axis=-1).reshape(-1, 3)
    sites = (cells[:, None, :] + np.asarray(basis, dtype=float)[None, :, :]).reshape(-1, 3)
    return sites * h, h


@register
@dataclass(frozen=True)
class Precipitates(Model):
    """Precipitates of a shape in a matrix (see :mod:`morphogen.models.precipitates`): their
    equivalent diameters, proportions, orientations (random, aligned with the crystal of the
    matrix, on the variants of a family of its planes or directions, after a law of their
    axes) and placement (random without overlap and a gap between their surfaces, Boolean, on
    a lattice, in clusters, rows or bands), at a volume fraction, a number density or a
    number."""

    name = "precipitates"
    family = "Metallic alloys"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "precipitates"}
    count_label = "precipitates"
    oriented: ClassVar[bool] = True

    shape: str = param(
        "sphere",
        doc="The shape of the precipitates: "
        + ", ".join(PARTICLE_SHAPES)
        + " (plate: a disc; rod: a cylinder; needle: a capsule)",
        kind="str",
    )
    diameter: Distribution = param(
        Constant(0.1),
        doc="The equivalent diameter of the precipitates (that of the sphere of the same "
        "volume): a number or a law, e.g. {type: lsw, mean: 0.05}",
        kind="distribution",
        unit="length",
    )
    aspect_ratio: float | None = param(
        None,
        doc="The extent along the third axis over the extent across: a spheroid c/a, a plate "
        "or a lens its thickness over its diameter, a rod or a needle its length over its "
        "diameter (defaults: plate 0.1, rod 5, needle 8, lens 0.25)",
    )
    axes: tuple[float, ...] | None = param(
        None,
        doc="The relative semi-axes (a, b, c) of ellipsoids, cuboids and polyhedra",
        kind="floats",
    )
    exponent: float | None = param(
        None,
        doc="Cuboids: the exponent p >= 2 of a rounded cuboid |x/a|^p + |y/b|^p + |z/c|^p <= 1 "
        "(default: sharp edges)",
    )
    volume_fraction: float | None = param(
        None, doc="The volume fraction of the precipitates", kind="fraction"
    )
    number_density: float | None = param(
        None, doc="The number of precipitates per unit volume", unit="1/length^3"
    )
    number: int | None = param(None, doc="The number of precipitates in a periodic box", kind="int")
    orientation: str = param(
        "random",
        doc="random, aligned (with the crystal of the matrix or the box), or a family of the "
        "cubic crystal of the matrix, e.g. '{100}', '{111}', '<110>': the third axis of each "
        "precipitate along one of its variants",
        kind="str",
    )
    axis_law: OrientationDistribution | None = param(
        None,
        doc="A law of the third axes instead (e.g. {type: von_mises_fisher, kappa: 20, axis: "
        "[0, 0, 1]}), each precipitate turned at random about it",
        kind="orientation",
    )
    crystal: tuple[float, ...] | None = param(
        None,
        doc="The orientation of the crystal of the matrix (Bunge angles, degrees)",
        kind="floats",
    )
    spread: float = param(0.0, doc="The scatter of the orientations (degrees)")
    placement: str = param(
        "random",
        doc="random (without overlap, at least gap apart), boolean, lattice, clustered, rows "
        "or bands",
        kind="str",
    )
    gap: float = param(
        0.0,
        doc="The smallest distance between the surfaces of two precipitates (but boolean)",
        unit="length",
    )
    lattice: str = param("cubic", doc="lattice: cubic, bcc, fcc or hexagonal", kind="str")
    disorder: float = param(
        0.1,
        doc="lattice: the displacements of the sites along each axis, uniform within half this "
        "part of the side of the cells either way",
        kind="fraction",
    )
    cluster_radius: float | None = param(
        None, doc="clustered: the radius of the clusters", unit="length"
    )
    cluster_size: float = param(10.0, doc="clustered: the mean number of precipitates of a cluster")
    axis: int = param(2, doc="rows, bands: the axis of the rows, or across the bands", kind="int")
    spacing: float | None = param(
        None,
        doc="rows: the mean spacing of the precipitates along a row; bands: the period of the "
        "bands",
        unit="length",
    )
    band_width: float | None = param(None, doc="bands: the width of the bands", unit="length")
    max_attempts: int | None = param(
        None,
        doc="The largest number of trials of the placement (default 10000 per precipitate)",
        kind="int",
    )

    def _validate(self) -> None:
        given = [x is not None for x in (self.volume_fraction, self.number_density, self.number)]
        if sum(given) != 1:
            raise ValueError("give exactly one of volume_fraction, number_density and number")
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        if self.number_density is not None:
            check_positive(self.number_density, "number_density")
        if self.number is not None and self.number < 0:
            raise ValueError("number: non-negative")
        self.spec()
        check_orientation(self.orientation)
        if self.crystal is not None and len(self.crystal) != 3:
            raise ValueError("crystal: three Bunge angles")
        check_positive(self.spread, "spread", allow_zero=True)
        if self.placement not in PLACEMENTS:
            raise ValueError(f"placement: one of {', '.join(PLACEMENTS)}, got {self.placement!r}")
        check_positive(self.gap, "gap", allow_zero=True)
        if self.lattice not in LATTICES:
            raise ValueError(f"lattice: one of {', '.join(LATTICES)}, got {self.lattice!r}")
        if self.placement == "clustered" and self.cluster_radius is None:
            raise ValueError("clustered: give cluster_radius")
        if self.cluster_radius is not None:
            check_positive(self.cluster_radius, "cluster_radius")
        check_positive(self.cluster_size, "cluster_size")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if self.placement in ("rows", "bands") and self.spacing is None:
            raise ValueError(f"{self.placement}: give spacing")
        if self.spacing is not None:
            check_positive(self.spacing, "spacing")
        if self.placement == "bands":
            if self.band_width is None:
                raise ValueError("bands: give band_width")
            check_positive(self.band_width, "band_width")
            if not self.band_width < self.spacing:
                raise ValueError("bands: band_width below spacing")
        if self.max_attempts is not None and self.max_attempts < 1:
            raise ValueError("max_attempts: positive")

    # -- shapes and counts --------------------------------------------------------------

    def spec(self):
        return shape_spec(
            self.shape,
            aspect_ratio=self.aspect_ratio,
            axes=self.axes,
            exponent=math.inf if self.exponent is None else self.exponent,
        )

    def mean_volume(self) -> float:
        """The mean volume of a precipitate, ``π E[d³] / 6``."""
        return math.pi * self.diameter.moment(3) / 6.0

    def density(self, domain: Domain | None = None) -> float | None:
        """The number of precipitates per unit volume."""
        if self.number_density is not None:
            return self.number_density
        if self.volume_fraction is not None:
            return self.volume_fraction / self.mean_volume()
        return None if domain is None else self.number / domain.volume

    def expected_count(self, domain: Domain) -> float | None:
        n = self.density(domain)
        return None if n is None else n * domain.volume

    def _diameters(self, rng, volume: float, periodic: bool) -> np.ndarray:
        if self.number is not None:
            return self.diameter.sample(rng, self.number)
        if self.number_density is not None:
            n = self.number_density * volume
            return self.diameter.sample(rng, round(n) if periodic else int(rng.poisson(n)))
        target = self.volume_fraction * volume
        mean_v = self.mean_volume()
        d = np.empty(0)
        while True:
            d = np.concatenate([d, self.diameter.sample(rng, int(1.1 * target / mean_v) + 16)])
            cum = np.cumsum(math.pi * d**3 / 6.0)
            if cum[-1] >= target:
                break
        k = int(np.searchsorted(cum, target))
        n = k + 1 if k == 0 or cum[k] - target <= target - cum[k - 1] else k
        return d[:n]

    # -- realizations ------------------------------------------------------------------

    def _bodies(self, rng, diameters) -> Bodies:
        spec = self.spec()
        n = len(diameters)
        params = spec.params(diameters)
        axes = particle_axes(rng, n, self.orientation, self.axis_law, self.crystal, self.spread)
        if spec.polyhedron is not None:
            from morphogen.models.particles import POLYHEDRA

            table = PolyhedronTable.build([POLYHEDRA[spec.polyhedron]], [spec.polyhedron])
            return Bodies.single(np.zeros((n, 3)), axes, np.ones(n), spec.code, params, 0, table)
        return Bodies.single(np.zeros((n, 3)), axes, np.ones(n), spec.code, params)

    def _candidates(self, rng, box: np.ndarray, bodies: Bodies, diameters):
        """The generator of trial centres of each precipitate for the placement."""
        n = len(bodies)
        if self.placement == "clustered":
            per = float(self.cluster_size)
            parents = rng.random((max(1, round(n / per)), 3)) * box
            owner = rng.integers(0, len(parents), n)
            radius = float(self.cluster_radius)
            tried = np.zeros(n, dtype=np.int64)

            def clusters(rng, i, k):
                # a precipitate that finds no room in its cluster goes to another one
                tried[i] += k
                if tried[i] > 1000:
                    owner[i] = rng.integers(0, len(parents))
                    tried[i] = 0
                v = rng.normal(size=(k, 3))
                v /= np.linalg.norm(v, axis=1)[:, None]
                r = radius * np.cbrt(rng.random(k))[:, None]
                return parents[owner[i]] + r * v

            return clusters
        a = self.axis
        across = [k for k in range(3) if k != a]
        if self.placement == "rows":
            n_rows = max(1, round(n * float(self.spacing) / box[a]))
            lines = rng.random((n_rows, 2)) * box[across]
            owner = rng.permutation(np.arange(n) % n_rows)
            tried = np.zeros(n, dtype=np.int64)

            def rows(rng, i, k):
                tried[i] += k  # a precipitate that finds no room on its row goes to another
                if tried[i] > 1000:
                    owner[i] = rng.integers(0, n_rows)
                    tried[i] = 0
                out = np.empty((k, 3))
                out[:, across] = lines[owner[i]]
                out[:, a] = rng.random(k) * box[a]
                return out

            return rows
        if self.placement == "bands":
            period, width = float(self.spacing), float(self.band_width)
            n_bands = max(1, math.floor(box[a] / period))
            offset = rng.random() * period

            def bands(rng, i, k):
                out = rng.random((k, 3)) * box
                out[:, a] = offset + rng.integers(0, n_bands, k) * period + rng.random(k) * width
                return out

            return bands
        return None

    def generate(self, domain: Domain, seed: SeedLike = None) -> ParticleStructure:
        rng, seed_info = make_rng(seed)
        spec = self.spec()
        r_max = float(spec.bounding_radius(self.diameter.upper())[0])
        margin = 2.0 * r_max + self.gap
        box_domain = domain if domain.periodic else domain.dilated(margin)
        box = np.asarray(box_domain.lengths, dtype=float)
        diameters = np.sort(self._diameters(rng, box_domain.volume, True))[::-1]
        if self.placement == "lattice":
            density = len(diameters) / box_domain.volume if len(diameters) else 0.0
            if density > 0:
                spacing = (LATTICES[self.lattice] / density) ** (1.0 / 3.0)
                if self.lattice == "hexagonal":
                    spacing = (2.0 / (math.sqrt(3.0) * density)) ** (1.0 / 3.0)
                sites, cell = lattice_sites(box, spacing, self.lattice)
                diameters = self.diameter.sample(rng, len(sites))
                if self.volume_fraction is not None:  # the scale of the law, for the fraction
                    v = math.pi * np.sum(diameters**3) / 6.0
                    diameters = diameters * np.cbrt(self.volume_fraction * box_domain.volume / v)
                diameters = np.sort(diameters)[::-1]
        bodies = self._bodies(rng, diameters)
        attempts = self.max_attempts or 10_000 * max(len(bodies), 1)
        if self.placement == "boolean":
            centres = rng.random((len(bodies), 3)) * box
        elif self.placement == "lattice":
            jitter = float(self.disorder) * cell  # a part of the sides of the cells
            site_order = rng.permutation(len(sites))

            def near_sites(rng, i, k):
                return sites[site_order[i]] + jitter * (rng.random((k, 3)) - 0.5)

            centres = random_addition(
                bodies,
                box,
                periodic=True,
                gap=self.gap,
                rng=rng,
                max_attempts=attempts,
                order=np.arange(len(bodies)),
                candidates=near_sites,
            )
        else:
            centres = random_addition(
                bodies,
                box,
                periodic=True,
                gap=self.gap,
                rng=rng,
                max_attempts=attempts,
                candidates=self._candidates(rng, box, bodies, diameters),
            )
        bodies.centers = box_domain.lower + centres
        summary = {"placement": self.placement}
        if domain.periodic:  # (overlaps counted twice in a Boolean model: a volume density)
            key = "volume_density" if self.placement == "boolean" else "volume_fraction"
            summary[key] = float(bodies.volumes().sum() / domain.volume)
        else:  # the precipitates that meet the window
            bodies = bodies.subset(domain.distance_to_box(bodies.centers) <= bodies.body_radii())
        summary["n_precipitates"] = len(bodies)
        return ParticleStructure(
            domain,
            bodies,
            0,
            self.crystal,
            model=self,
            seed=seed_info,
            metadata={"summary": summary},
        )

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        spec = self.spec()
        n_v = self.density(domain)
        out: dict[str, float] = {
            "mean_volume": self.mean_volume(),
            "mean_diameter": self.diameter.mean(),
        }
        if n_v is None:
            return out
        f = n_v * self.mean_volume()
        out["number_density"] = n_v
        if self.placement != "boolean":
            out["volume_fraction"] = f
        else:  # overlapping grains: the fraction of the Boolean model
            out["volume_fraction"] = 1.0 - math.exp(-f)
        scale2 = (math.pi / (6.0 * spec.unit_volume())) ** (2.0 / 3.0)
        scale1 = (math.pi / (6.0 * spec.unit_volume())) ** (1.0 / 3.0)
        area = spec.unit_area()
        if math.isfinite(area):
            s_v = n_v * area * scale2 * self.diameter.moment(2)
            if self.placement == "boolean":
                s_v *= math.exp(-f)
            out["specific_surface"] = s_v
            out["mean_free_path"] = 4.0 * (1.0 - out["volume_fraction"]) / s_v
        width = spec.unit_width() * scale1 * self.diameter.mean()
        out["mean_width"] = width
        out["sections_per_area"] = n_v * width
        out["section_spacing"] = (n_v * width) ** -0.5
        out["poisson_nearest_distance"] = math.gamma(4.0 / 3.0) * (4.0 * math.pi * n_v / 3.0) ** (
            -1.0 / 3.0
        )
        return out
