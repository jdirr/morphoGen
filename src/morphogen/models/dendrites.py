"""Microstructures of solidification: columnar and equiaxed dendrites of their primary,
secondary and tertiary arm spacings, and the cells of cellular growth.

The arms of a dendrite grow along the ⟨100⟩ of its crystal (of cubic metals). A dendrite is a
clump of capsules (:mod:`morphogen.models.particles`): its trunk or primary arms, secondary arms
on four sides of them every ``λ2`` (``secondary_spacing``), tertiary arms on the secondary ones
every ``λ3`` (``tertiary_spacing``), each of a radius and a length; the solid of the dendrites is
the phase 1, the interdendritic space the phase 0 (the eutectic or the segregated liquid of the
last stages, the shrinkage porosity). Each dendrite is a label of the crystal of its grain.

* ``columnar``: trunks along the growth direction (``axis``) at a primary spacing ``λ1``
  (``primary_spacing``: their centres a random sequential addition of discs in the section,
  at the density of a hexagonal array of spacing ``λ1``), through the whole box, their
  secondary arms reaching ``arm_reach`` of half the primary spacing towards their neighbours;
  the trunks in columnar grains (``grain_size`` across the axis: the dendrites of a grain share
  its crystal, turned about the axis at random, its ⟨001⟩ along the axis, or scattered by
  ``misalignment`` degrees in a box that is not periodic);
* ``equiaxed``: dendrites grown from nuclei (a random sequential addition of spheres of the
  ``grain_size``), each with six primary arms along the ⟨100⟩ of its random crystal and their
  secondary and tertiary arms, every arm stopped short of the boundary of its grain (the
  Voronoi cell of its nucleus) by ``arm_gap`` along its direction: the grains of equiaxed
  solidification impinging on one another;
* ``cellular``: the cells of cellular growth, columnar prisms of a spacing ``λ1`` along the
  axis (the Voronoi cells of the discs of the columnar trunks, extruded), separated by walls of
  ``wall_thickness`` of segregated phase 0, in columnar grains (the cells of a grain share its
  crystal): the cellular structures of rapid solidification (additive manufacturing).

A ``solid_fraction`` scales the radii of all the arms together so that the dendrites fill that
fraction of the realization (a bisection on the voxels of a grid of 64 along the box; the
summary gives the fraction at 50 000 random points).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import cKDTree

from morphogen._utils import check_fraction, check_positive
from morphogen.domain import Domain
from morphogen.kernels import convex as K
from morphogen.models.base import Microstructure, Model, param, register
from morphogen.models.particles import Bodies, ParticleStructure, small_rotations
from morphogen.models.tessellation import Tessellation
from morphogen.orientations import euler_to_matrix, matrix_to_euler, random_orientations
from morphogen.seeding import SeedLike, make_rng

MORPHOLOGIES = ("columnar", "equiaxed", "cellular")
#: Random points of the bisection of the solid fraction
_SAMPLES = 50_000


def _disc_centres(rng, lengths2: np.ndarray, spacing: float) -> np.ndarray:
    """Centres of discs in a periodic rectangle, at the density of a hexagonal array of the
    spacing, none closer than 0.75 of it (random sequential addition)."""
    area = float(np.prod(lengths2))
    n = max(1, round(area / (spacing**2 * math.sqrt(3.0) / 2.0)))
    out = np.empty((0, 2))
    d_min = 0.75 * spacing
    tries = 0
    while len(out) < n and tries < 200 * n:
        cand = rng.random((256, 2)) * lengths2
        for c in cand:
            tries += 1
            if len(out):
                d = out - c
                d -= lengths2 * np.round(d / lengths2)
                if np.min(np.einsum("ij,ij->i", d, d)) < d_min**2:
                    continue
            out = np.vstack([out, c])
            if len(out) >= n:
                break
    return out


def _capsule(start, end, radius) -> dict | None:
    """A capsule between two points (a primitive of a clump, about the origin of its body)."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    v = end - start
    length = float(np.linalg.norm(v))
    if length <= 1e-12 or radius <= 0:
        return None
    u = v / length
    helper = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(helper, u)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return {
        "code": K.CAPSULE,
        "params": (radius, radius, 0.5 * length, 0.0),
        "offset": 0.5 * (start + end),
        "axes": np.stack([e1, e2, u], axis=1),
    }


def _clump(prims: list[dict]) -> tuple:
    """The arrays of the primitives of a clump."""
    prims = [p for p in prims if p is not None]
    codes = np.array([p["code"] for p in prims], dtype=np.int64)
    params = np.array([p["params"] for p in prims], dtype=float).reshape(-1, 4)
    offsets = np.array([p["offset"] for p in prims], dtype=float).reshape(-1, 3)
    axes = np.array([p["axes"] for p in prims], dtype=float).reshape(-1, 3, 3)
    return codes, params, offsets, axes


def _ray_to_cell(germs, i: int, origin, direction, lengths, periodic: bool) -> float:
    """The distance from a point of the Voronoi cell of germ ``i`` along a unit direction to
    the boundary of the cell (inf when the ray stays in it)."""
    g = germs - germs[i]
    if periodic:  # every image near the cell, its own germ's images too
        g -= lengths * np.round(g / lengths)
        shifts = (
            np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
            * lengths
        )
        g = (g[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        g = g[np.einsum("ij,ij->i", g, g) > 1e-18]
    else:
        g = np.delete(g, i, axis=0)
    o = np.asarray(origin, dtype=float)
    # on the plane of the bisector |x - a|² = |x|², 2 a.x = |a|², along x = o + t u
    den = 2.0 * (g @ np.asarray(direction, dtype=float))
    num = np.einsum("ij,ij->i", g, g) - 2.0 * (g @ o)
    ok = den > 1e-15
    t = num[ok] / den[ok]
    t = t[t >= 0.0]
    return float(t.min()) if len(t) else math.inf


@register
@dataclass(frozen=True)
class Dendrites(Model):
    """Microstructures of solidification (see :mod:`morphogen.models.dendrites`): columnar or
    equiaxed dendrites of their primary, secondary and tertiary arm spacings in their grains,
    or the cells of cellular growth."""

    name = "dendrites"
    family = "Metallic alloys"
    phases: ClassVar[dict[int, str]] = {0: "interdendritic", 1: "dendrites"}
    count_label = "dendrites"
    oriented: ClassVar[bool] = True

    morphology: str = param("columnar", doc="columnar, equiaxed or cellular", kind="str")
    primary_spacing: float = param(
        100.0,
        doc="The primary spacing λ1 (columnar: between the trunks; cellular: between the cells)",
        unit="length",
    )
    secondary_spacing: float = param(20.0, doc="The secondary arm spacing λ2", unit="length")
    tertiary_spacing: float = param(0.0, doc="The tertiary arm spacing λ3 (0: none)", unit="length")
    trunk_radius: float | None = param(
        None,
        doc="The radius of the trunks and primary arms (default 0.08 λ1; equiaxed: 0.35 λ2)",
        unit="length",
    )
    arm_radius: float | None = param(
        None, doc="The radius of the secondary arms (default 0.3 λ2)", unit="length"
    )
    tertiary_radius: float | None = param(
        None, doc="The radius of the tertiary arms (default 0.3 λ3)", unit="length"
    )
    arm_reach: float = param(
        0.9,
        doc="Columnar: the length of the secondary arms, a part of half the primary "
        "spacing; the tertiary arms, of half the secondary spacing",
        kind="fraction",
    )
    grain_size: float = param(
        400.0,
        doc="The size of the grains: across the axis (columnar, cellular), the "
        "distance of the nuclei (equiaxed)",
        unit="length",
    )
    axis: int = param(2, doc="The growth direction (columnar, cellular)", kind="int")
    misalignment: float = param(
        0.0,
        doc="Columnar, in a box that is not periodic: the scatter of the trunks about the "
        "axis (degrees)",
    )
    arm_gap: float = param(
        0.0, doc="Equiaxed: the gap between the arms and the boundary of their grain", unit="length"
    )
    wall_thickness: float = param(
        5.0, doc="Cellular: the thickness of the walls of the cells", unit="length"
    )
    solid_fraction: float | None = param(
        None,
        doc="The fraction of solid, by a common factor of the radii (dendrites)",
        kind="fraction",
    )

    def _validate(self) -> None:
        if self.morphology not in MORPHOLOGIES:
            raise ValueError(
                f"morphology: one of {', '.join(MORPHOLOGIES)}, got {self.morphology!r}"
            )
        for name in ("primary_spacing", "secondary_spacing", "grain_size"):
            check_positive(getattr(self, name), name)
        for name in ("tertiary_spacing", "misalignment", "arm_gap", "wall_thickness"):
            check_positive(getattr(self, name), name, allow_zero=True)
        for name in ("trunk_radius", "arm_radius", "tertiary_radius"):
            if getattr(self, name) is not None:
                check_positive(getattr(self, name), name)
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if self.solid_fraction is not None:
            check_fraction(self.solid_fraction, "solid_fraction")
        if self.morphology == "cellular" and not self.wall_thickness < self.primary_spacing:
            raise ValueError("wall_thickness: below the primary spacing")

    def _radii(self) -> tuple[float, float, float]:
        r1 = self.trunk_radius
        if r1 is None:
            r1 = (
                0.35 * self.secondary_spacing
                if self.morphology == "equiaxed"
                else 0.08 * self.primary_spacing
            )
        r2 = self.arm_radius if self.arm_radius is not None else 0.3 * self.secondary_spacing
        r3 = (
            self.tertiary_radius
            if self.tertiary_radius is not None
            else (0.3 * self.tertiary_spacing)
        )
        return r1, r2, r3

    def expected_count(self, domain: Domain) -> float:
        if self.morphology == "equiaxed":
            return domain.volume / (math.pi * self.grain_size**3 / 6.0)
        across = [k for k in range(3) if k != self.axis]
        area = float(np.prod(np.asarray(domain.lengths)[across]))
        return area / (self.primary_spacing**2 * math.sqrt(3.0) / 2.0)

    # -- realizations ---------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> Microstructure:
        rng, seed_info = make_rng(seed)
        if self.morphology == "cellular":
            return self._cells(domain, rng, seed_info)
        out = self._dendrites(domain, rng, 1.0)
        scale = 1.0
        if self.solid_fraction is not None:  # bisection on the common factor of the radii
            base = out.bodies.params.copy()
            lo, hi = 0.05, 5.0
            for _ in range(12):  # (the fraction of the voxels of a grid of 64 along the box)
                mid = math.sqrt(lo * hi)
                out = self._rescaled(out, base, mid)
                solid = float(np.mean(out.voxelize(shape=64).data == 1))
                if solid < self.solid_fraction:
                    lo = mid
                else:
                    hi = mid
            scale = math.sqrt(lo * hi)
            out = self._rescaled(out, base, scale)
        out.model, out.seed = self, seed_info
        summary = out.metadata.setdefault("summary", {})
        summary["radius_scale"] = scale
        pts = domain.lower + np.random.default_rng(1).random((_SAMPLES, 3)) * domain.lengths
        summary["solid_fraction"] = float(np.mean(out.contains(pts)))
        return out

    @staticmethod
    def _rescaled(structure: ParticleStructure, base: np.ndarray, scale: float):
        """The structure with the radii of its capsules scaled (their axes unchanged)."""
        b = structure.bodies
        params = base.copy()
        params[:, :2] *= scale
        bodies = Bodies(
            b.centers,
            b.rotations,
            b.phases,
            b.start,
            b.count,
            b.codes,
            params,
            b.offsets,
            b.axes_in_body,
            b.poly,
            b.table,
        )
        return ParticleStructure(
            structure.domain,
            bodies,
            structure.matrix_phase,
            None,
            structure.crystals,
            metadata=structure.metadata,
        )

    def _dendrites(self, domain: Domain, rng, scale: float) -> ParticleStructure:
        r1, r2, r3 = (scale * r for r in self._radii())
        if self.morphology == "columnar":
            centres, crystals, clumps = self._columnar(domain, rng, r1, r2, r3)
        else:
            centres, crystals, clumps = self._equiaxed(domain, rng, r1, r2, r3)
        n = len(clumps)
        counts = np.array([len(c[0]) for c in clumps], dtype=np.int64)
        start = np.concatenate([[0], np.cumsum(counts)[:-1]]) if n else np.zeros(0)
        codes = np.concatenate([c[0] for c in clumps]) if n else np.zeros(0, dtype=np.int64)
        params = np.concatenate([c[1] for c in clumps]) if n else np.zeros((0, 4))
        offsets = np.concatenate([c[2] for c in clumps]) if n else np.zeros((0, 3))
        axes = np.concatenate([c[3] for c in clumps]) if n else np.zeros((0, 3, 3))
        bodies = Bodies(
            centres,
            np.broadcast_to(np.eye(3), (n, 3, 3)),
            np.ones(n),
            start,
            counts,
            codes,
            params,
            offsets,
            axes,
            np.full(len(codes), -1),
        )
        summary = {"n_dendrites": n, "n_arms": len(codes)}
        return ParticleStructure(domain, bodies, 0, None, crystals, metadata={"summary": summary})

    def _columnar(self, domain: Domain, rng, r1, r2, r3):
        a = self.axis
        across = [k for k in range(3) if k != a]
        lengths = np.asarray(domain.lengths, dtype=float)
        lower = np.asarray(domain.lower, dtype=float)
        periodic = bool(domain.periodic)
        margin = 0.0 if periodic else self.primary_spacing
        span2 = lengths[across] + 2.0 * margin
        discs = _disc_centres(rng, span2, self.primary_spacing) - margin
        # the grains across the axis: Voronoi of germs of the grain size, a crystal each
        n_grains = max(1, round(float(np.prod(span2)) / (self.grain_size**2 * math.sqrt(3) / 2)))
        germs = rng.random((n_grains, 2)) * span2 - margin
        tree = cKDTree(
            np.mod(germs, lengths[across]) if periodic else germs,
            boxsize=lengths[across] if periodic else None,
        )
        grain = tree.query(np.mod(discs, lengths[across]) if periodic else discs)[1]
        spin = rng.uniform(0.0, 2.0 * math.pi, n_grains)
        tilt = small_rotations(rng, n_grains, self.misalignment if not periodic else 0.0)
        e = np.eye(3)
        axis_vec, u1, u2 = e[a], e[across[0]], e[across[1]]
        length_along = lengths[a] + (0.0 if periodic else 2.0 * margin)
        reach2 = self.arm_reach * 0.5 * self.primary_spacing
        reach3 = self.arm_reach * 0.5 * self.secondary_spacing
        centres, crystals, clumps = [], [], []
        for k, d in enumerate(discs):
            gi = grain[k]
            c, s = math.cos(spin[gi]), math.sin(spin[gi])
            d1 = c * u1 + s * u2  # the [100] of the crystal across the axis
            d2 = -s * u1 + c * u2
            frame = tilt[gi] @ np.stack([d1, d2, axis_vec], axis=1)  # columns: [100] [010] [001]
            t_axis, t1, t2 = frame[:, 2], frame[:, 0], frame[:, 1]
            centre = lower.copy()
            centre[across] += d
            centre[a] = lower[a] + 0.5 * lengths[a]
            half = 0.5 * length_along
            # the trunk in pieces of a secondary spacing (short primitives: quick queries)
            cuts = np.linspace(
                -half, half, max(2, math.ceil(length_along / self.secondary_spacing) + 1)
            )
            prims = [_capsule(z0 * t_axis, z1 * t_axis, r1) for z0, z1 in itertools.pairwise(cuts)]
            levels = (
                np.arange(-half, half, self.secondary_spacing)
                + rng.random() * self.secondary_spacing
            )
            for z in levels:
                base = z * t_axis
                for direction in (t1, -t1, t2, -t2):
                    tip = base + reach2 * direction
                    prims.append(_capsule(base, tip, r2))
                    if self.tertiary_spacing > 0:
                        side = t2 if abs(direction @ t1) > 0.5 else t1
                        for x in np.arange(self.tertiary_spacing, reach2, self.tertiary_spacing):
                            p0 = base + x * direction
                            for w in (side, -side, t_axis, -t_axis):
                                prims.append(_capsule(p0, p0 + reach3 * w, r3))
            centres.append(centre)
            g = frame.T  # crystal = g sample: the rows of g are the axes of the crystal
            crystals.append(matrix_to_euler(g)[0])
            clumps.append(_clump(prims))
        return np.asarray(centres).reshape(-1, 3), np.asarray(crystals).reshape(-1, 3), clumps

    def _equiaxed(self, domain: Domain, rng, r1, r2, r3):
        from morphogen.kernels.rsa import random_sequential_addition

        lengths = np.asarray(domain.lengths, dtype=float)
        lower = np.asarray(domain.lower, dtype=float)
        periodic = bool(domain.periodic)
        margin = 0.0 if periodic else self.grain_size
        box = lengths + 2.0 * margin
        n = max(1, round(float(np.prod(box)) / (math.pi * self.grain_size**3 / 6.0)))
        radius = 0.3 * self.grain_size  # nuclei apart: hard spheres at a fraction of ~0.14
        try:
            local = random_sequential_addition(np.full(n, radius), box, 0.0, rng, 10_000 * n)
        except (RuntimeError, ValueError):
            local = rng.random((n, 3)) * box
        nuclei = lower - margin + local
        euler = random_orientations(rng, n)
        g = euler_to_matrix(euler)
        centres, crystals, clumps = [], [], []
        gap = self.arm_gap
        for i in range(n):
            axes = g[i]  # rows: the axes of the crystal in the sample
            prims = []
            for k in range(3):
                for sign in (1.0, -1.0):
                    u = sign * axes[k]
                    length = _ray_to_cell(nuclei, i, np.zeros(3), u, box, periodic) - gap
                    length = max(0.0, min(length, 0.5 * float(box.min())))
                    cuts = np.linspace(
                        0.0, length, max(2, math.ceil(length / self.secondary_spacing) + 1)
                    )
                    prims += [_capsule(a0 * u, a1 * u, r1) for a0, a1 in itertools.pairwise(cuts)]
                    others = [axes[m] for m in range(3) if m != k]
                    for x in np.arange(self.secondary_spacing, length, self.secondary_spacing):
                        base = x * u
                        for v in others:
                            for s2 in (1.0, -1.0):
                                w = s2 * v
                                reach = _ray_to_cell(nuclei, i, base, w, box, periodic) - gap
                                reach = max(0.0, min(reach, 0.5 * float(box.min())))
                                prims.append(_capsule(base, base + reach * w, r2))
                                if self.tertiary_spacing > 0 and reach > 0:
                                    for y in np.arange(
                                        self.tertiary_spacing, reach, self.tertiary_spacing
                                    ):
                                        p0 = base + y * w
                                        for t in (u, -u):
                                            r = _ray_to_cell(nuclei, i, p0, t, box, periodic)
                                            r = max(0.0, min(r - gap, 0.5 * self.secondary_spacing))
                                            prims.append(_capsule(p0, p0 + r * t, r3))
            centres.append(nuclei[i])
            crystals.append(euler[i])
            clumps.append(_clump(prims))
        return np.asarray(centres).reshape(-1, 3), np.asarray(crystals).reshape(-1, 3), clumps

    def _cells(self, domain: Domain, rng, seed_info) -> Tessellation:
        a = self.axis
        across = [k for k in range(3) if k != a]
        lengths = np.asarray(domain.lengths, dtype=float)
        lower = np.asarray(domain.lower, dtype=float)
        periodic = bool(domain.periodic)
        margin = 0.0 if periodic else 2.0 * self.primary_spacing
        span2 = lengths[across] + 2.0 * margin
        discs = _disc_centres(rng, span2, self.primary_spacing) - margin
        germs = np.empty((len(discs), 3))
        germs[:, across] = lower[across] + discs
        germs[:, a] = lower[a] + 0.5 * lengths[a]  # coplanar germs: prisms along the axis
        n_grains = max(1, round(float(np.prod(span2)) / (self.grain_size**2 * math.sqrt(3) / 2)))
        grain_germs = rng.random((n_grains, 2)) * span2 - margin
        tree = cKDTree(
            np.mod(grain_germs, lengths[across]) if periodic else grain_germs,
            boxsize=lengths[across] if periodic else None,
        )
        grain = tree.query(np.mod(discs, lengths[across]) if periodic else discs)[1]
        spin = rng.uniform(0.0, 2.0 * math.pi, n_grains)
        e = np.eye(3)
        euler = np.empty((len(discs), 3))
        for k in range(len(discs)):
            c, s = math.cos(spin[grain[k]]), math.sin(spin[grain[k]])
            frame = np.stack(
                [c * e[across[0]] + s * e[across[1]], -s * e[across[0]] + c * e[across[1]], e[a]],
                axis=1,
            )
            euler[k] = matrix_to_euler(frame.T)[0]
        meta = {"dimension": 2} if a == 2 else {}
        if not periodic:
            meta["germ_margin"] = margin
        return Tessellation(
            domain,
            germs,
            None,
            np.ones(len(germs), dtype=np.uint8),
            euler,
            boundary_thickness=self.wall_thickness,
            boundary_phase=0,
            model=self,
            seed=seed_info,
            metadata=meta,
        )

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The spacings; for the cells, the fraction of their walls to first order in their
        thickness ``t``: half the perimeter of a cell of a hexagonal array of spacing ``λ1``,
        ``2√3 λ1 / 2``, times ``t`` over its area ``√3 λ1² / 2``, that is ``2 t / λ1``."""
        out = {"primary_spacing": self.primary_spacing, "secondary_spacing": self.secondary_spacing}
        if self.morphology == "cellular":
            out["wall_fraction_first_order"] = 2.0 * self.wall_thickness / self.primary_spacing
        return out
