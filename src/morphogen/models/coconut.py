"""The coconut endocarp (the shell): stone cells with thick walls, small lumens and pit canals,
crossed by the vascular bundles that run along the meridians.

The endocarp of *Cocos nucifera* is a dense matrix of sclereids (stone cells) crossed by the
remnants of the vascular bundles (Schmier et al. 2020; Gludovatz et al. 2017). In the young
shell the sclereids are hollow cells of elliptic sections about 37 x 17 um with walls 7 um thick,
fine channels about 1 um across run through the walls between the cells, and the total porosity
is about 1 %; in the old shell the lumens are mostly filled (Gludovatz et al. 2017). The vascular
bundles are hollow channels of elliptic sections 340 x 140 um, lined by hollow fibres of 20 x 13
um, half a millimetre to a millimetre apart (Gludovatz et al. 2017); their diameter is 0.22 +-
0.14 mm by tomography, and the sclereid fibres run mainly along them (Schmier et al. 2020). The
old shell is 1.74 GPa stiff along the meridians and 1.92 GPa along the latitudes in tension, its
strength 26.6 and 48.5 MPa, its peak toughness 3.2 MPa m^1/2 across the latitudes; the young one
0.56 to 0.71 GPa (Gludovatz et al. 2017, Table 1, rehydrated specimens). Palm endocarps of the
same structure grade their sclereids across the shell (Flores-Johnson et al. 2018).

**The model.** The sclereids are the Laguerre cells of germs placed by random sequential
addition, elongated by ``elongation`` along the ``axis`` of the bundles (the meridian), as in
:mod:`morphogen.models.fruit`; each cell is a lumen (phase 0) in a wall (phase 1) of half the
``wall_thickness`` on its side of each face. Pit canals (phase 0) of ``pit_diameter`` join the
lumens of neighbouring cells across their wall, along the segment between their germs, with the
probability ``pit_probability`` for each pair of neighbours. The vascular bundles are prisms
along the axis over ellipses of diameters ``bundle_size`` (along the first axis of the section)
and ``bundle_size / bundle_aspect`` (along the second), placed without overlap (random sequential
addition) at the area fraction ``bundle_fraction`` of the section: each a hollow channel (phase 3)
lined by a sheath of fibres of ``sheath_thickness`` (phase 2) that replaces the sclereids.

**Closed forms.** The fractions of the channels and sheaths are exact (the ellipses, homothetic:
``pi a b`` per bundle, ``(1 - s)^2`` of it in its channel with ``s`` the sheath over the semi-axis
along the section's first axis); a pit canal crossing a wall of thickness ``w`` has the volume
``pi d^2 w / 4``, so that the canals take ``n_p pi d^2 w / 4`` of the volume, ``n_p`` their number
per unit volume.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import cKDTree

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Distribution, LogNormal
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register, register_kind
from morphogen.models.fruit import (
    GERM_FILL,
    CellularStructure,
    _large,
    draw_sizes,
    hardcore_germs,
    stretches,
)
from morphogen.models.planar import plane_axes
from morphogen.seeding import SeedLike, make_rng

LUMEN, WALL, SHEATH, CHANNEL = 0, 1, 2, 3
#: The coverage at which the random sequential addition of discs jams (Feder 1980)
JAMMING = 0.547


def _segment_distance(p, a, b) -> np.ndarray:
    """The distance of points ``p`` to the segments ``[a, b]`` (rows)."""
    ab = b - a
    t = np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300)
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm(p - a - t[:, None] * ab, axis=1)


@register_kind
class CoconutStructure(CellularStructure):
    """A realization of :class:`CoconutEndocarp`: the sclereids (cells of germs in the preimage of
    the stretch), their walls of ``wall``, the ``pits`` (pairs of cells joined by a canal of
    ``pit_diameter``) and the vascular bundles: ``bundles`` (centres in the section of the
    ``axis``, diameters along its two axes), their channels inside a sheath of
    ``sheath``."""

    kind = "coconut_endocarp"
    pointwise = True

    def __init__(self, domain, germs, radii, kinds, stretch=(1.0, 1.0, 1.0), box=None, *,
                 wall=0.0, pits=(), pit_diameter=0.0, axis=2, bundles=(), sheath=0.0,
                 **kwargs):  # fmt: skip
        super().__init__(domain, germs, radii, kinds, stretch, box, **kwargs)
        self.wall = float(wall)
        self.pits = np.asarray(pits, dtype=np.int64).reshape(-1, 2)
        self.pit_diameter = float(pit_diameter)
        self.axis = int(axis)
        self.bundles = np.asarray(bundles, dtype=float).reshape(-1, 4)  # cu, cv, du, dv
        self.sheath = float(sheath)
        self._pits_of = None
        self._bundle_tree = None

    def implicit_phases(self) -> list[int]:
        out = [LUMEN, WALL]
        if len(self.bundles):
            out += [SHEATH, CHANNEL]
        return out

    # -- pits and bundles -------------------------------------------------------------------------

    def _pit_lists(self):
        """For each cell, its pits: the other cell of each (CSR)."""
        if self._pits_of is None:
            n = self.n_cells
            a = np.concatenate([self.pits[:, 0], self.pits[:, 1]])
            b = np.concatenate([self.pits[:, 1], self.pits[:, 0]])
            order = np.argsort(a, kind="stable")
            ptr = np.concatenate([[0], np.cumsum(np.bincount(a, minlength=n))])
            self._pits_of = (ptr, b[order])
        return self._pits_of

    def _pit_distance(self, points, cells) -> np.ndarray:
        """The distance of each point to the axes of the pit canals of its cell (in the space of
        the tissue; inf without a pit)."""
        out = np.full(len(points), np.inf)
        if not len(self.pits) or self.pit_diameter <= 0:
            return out
        ptr, other = self._pit_lists()
        counts = ptr[cells + 1] - ptr[cells]
        if not counts.any():
            return out
        y = self._preimage(points)
        rows = np.repeat(np.arange(len(points)), counts)
        start = np.repeat(ptr[cells], counts)
        local = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
        j = other[start + local]
        i = cells[rows]
        v_i = self._offset(y[rows], i)  # y - g_i
        g_j = y[rows] - self._offset(y[rows], j)  # the image of g_j nearest the point
        g_i = y[rows] - v_i
        d = _segment_distance(y[rows] * self.stretch, g_i * self.stretch, g_j * self.stretch)
        np.minimum.at(out, rows, d)
        return out

    def _bundle_functions(self, points):
        """The signed distances (about a distance) to the outer ellipses of the bundles and to
        their channels, the nearest bundles of each point (inf without bundles)."""
        n = len(points)
        if not len(self.bundles):
            return np.full(n, np.inf), np.full(n, np.inf)
        u, v = plane_axes(self.axis)
        q = np.asarray(points, dtype=float)[:, [u, v]]
        lo = np.asarray(self.domain.lower)[[u, v]]
        lengths = np.asarray(self.domain.lengths)[[u, v]]
        c = self.bundles[:, :2]
        if self._bundle_tree is None:
            box = lengths if self.periodic else None
            cc = np.mod(c - lo, lengths) if self.periodic else c - lo
            self._bundle_tree = cKDTree(cc, boxsize=box)
        k = min(len(self.bundles), 6)
        qq = np.mod(q - lo, lengths) if self.periodic else q - lo
        _, idx = self._bundle_tree.query(qq, k=k)
        idx = np.asarray(idx).reshape(n, k)
        outer = np.full(n, np.inf)
        inner = np.full(n, np.inf)
        for col in range(k):
            b = idx[:, col]
            off = q - c[b]
            if self.periodic:
                off -= lengths * np.round(off / lengths)
            a_u, a_v = 0.5 * self.bundles[b, 2], 0.5 * self.bundles[b, 3]
            # the radius of the point in units of the ellipse, and a distance about it
            r = np.hypot(off[:, 0] / a_u, off[:, 1] / a_v)
            scale = np.minimum(a_u, a_v)
            outer = np.minimum(outer, (r - 1.0) * scale)
            ratio = np.maximum(1.0 - self.sheath / a_u, 0.0)
            inner = np.minimum(inner, (r - ratio) * scale)
        return outer, inner

    # -- functions -----------------------------------------------------------------------------

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases: in the sclereids, the lumen inside the half
        wall of each face of its cell, or in a pit canal; the walls the rest; the sheaths and
        channels of the bundles over them (clipped to ``[-reach, reach]``)."""
        if not np.isfinite(reach):
            reach = float(2.0 * self.radii.max(initial=1.0) * self.stretch.max())
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        cells, d1, d2, _, _, _ = self.faces(pts)
        face = np.minimum(d1, d2)
        lumen = 0.5 * self.wall - face  # negative in the lumen
        if len(self.pits) and self.pit_diameter > 0:
            pit = self._pit_distance(pts, cells) - 0.5 * self.pit_diameter
            lumen = np.minimum(lumen, pit)
        wall = -lumen
        out = {LUMEN: lumen, WALL: wall}
        if len(self.bundles):
            outer, inner = self._bundle_functions(pts)
            out[LUMEN] = np.maximum(lumen, -outer)
            out[WALL] = np.maximum(wall, -outer)
            out[SHEATH] = np.maximum(outer, -inner)
            out[CHANNEL] = inner
        return {k: np.clip(v, -reach, reach) for k, v in out.items()}

    # -- measures ------------------------------------------------------------------------------

    def bundle_fractions(self) -> dict[int, float]:
        """The fractions of the sheaths and channels of the bundles in the section, exact
        (periodic box; the bundles whole)."""
        if not len(self.bundles):
            return {SHEATH: 0.0, CHANNEL: 0.0}
        u, v = plane_axes(self.axis)
        area = float(self.domain.lengths[u] * self.domain.lengths[v])
        a, b = 0.5 * self.bundles[:, 2], 0.5 * self.bundles[:, 3]
        whole = math.pi * a * b
        ratio = np.maximum(1.0 - self.sheath / a, 0.0)
        channel = whole * ratio**2
        return {SHEATH: float((whole - channel).sum() / area),
                CHANNEL: float(channel.sum() / area)}  # fmt: skip

    def pit_density(self) -> float:
        """The number of pit canals per unit volume of the box of the germs."""
        lo, hi = self.box
        return len(self.pits) / float(np.prod(hi - lo))

    def summary(self) -> dict:
        return {
            "n_cells": self.n_cells,
            "n_pits": len(self.pits),
            "n_bundles": len(self.bundles),
        }

    def _geometry(self) -> dict:
        out = self._common_geometry()
        out.update(wall=self.wall, pits=self.pits.tolist(), pit_diameter=self.pit_diameter,
                   axis=self.axis, bundles=self.bundles.tolist(), sheath=self.sheath)  # fmt: skip
        return out

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["germs"], g["radii"], g["kinds"], g.get("stretch", (1, 1, 1)),
                   g.get("box"), wall=g.get("wall", 0.0), pits=g.get("pits", ()),
                   pit_diameter=g.get("pit_diameter", 0.0), axis=g.get("axis", 2),
                   bundles=g.get("bundles", ()), sheath=g.get("sheath", 0.0),
                   **kwargs)  # fmt: skip


def _neighbours(structure: CellularStructure, k: int = 14) -> np.ndarray:
    """The pairs of cells that share a face (``i < j``): those whose power distances are equal
    at a point of the segment between their germs that lies in one of them."""
    n = structure.n_cells
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    structure._setup()
    k = min(n - 1, k)
    _, idx = structure._query(structure.germs, k + 1)
    pairs = []
    for col in range(1, k + 1):
        i = np.arange(n)
        j = np.asarray(idx)[:, col]
        v = structure._offset(structure.germs[i], j)  # g_i - g_j (nearest image)
        g_j = structure.germs[i] - v
        d2 = np.einsum("ij,ij->i", v, v)
        wi, wj = structure._weights[i], structure._weights[j]
        # the point of the segment where the power distances are equal
        t = 0.5 * (1.0 + (wi - wj) / np.maximum(d2, 1e-300))
        t = np.clip(t, 0.0, 1.0)
        point = structure.germs[i] + t[:, None] * (g_j - structure.germs[i])
        owner = structure._query(point, 1)[1]
        share = (owner == i) | (owner == j)
        pairs.append(np.column_stack([np.minimum(i, j), np.maximum(i, j)])[share])
    out = np.unique(np.concatenate(pairs), axis=0)
    return out[out[:, 0] != out[:, 1]]


@register
@dataclass(frozen=True)
class CoconutEndocarp(Model):
    """The coconut endocarp (the shell): stone cells (sclereids) elongated along the meridians,
    thick lignified walls, small lumens joined by pit canals, crossed by the vascular bundles
    that run along the meridians, hollow channels lined by a sheath of fibres (see
    :mod:`morphogen.models.coconut`)."""

    name = "coconut_endocarp"
    family = "Food microstructures"
    phases: ClassVar[dict[int, str]] = {
        LUMEN: "lumens and pits",
        WALL: "cell walls",
        SHEATH: "bundle fibres",
        CHANNEL: "bundle channels",
    }
    count_label = "sclereids"
    has_level_set: ClassVar[bool] = False

    cell_size: Distribution = param(
        LogNormal(23.0, 5.0),
        doc="The equivalent diameter of the sclereids",
        kind="distribution",
        unit="length",
    )
    elongation: float = param(2.2, doc="The elongation of the sclereids along the axis")
    wall_thickness: float = param(7.0, doc="The thickness of the walls between two lumens",
                                  unit="length")  # fmt: skip
    pit_diameter: float = param(1.0, doc="The diameter of the pit canals", unit="length")
    pit_probability: float = param(
        0.5,
        doc="The probability that two neighbouring cells are joined by a pit canal",
        kind="fraction",
    )
    bundle_size: float = param(340.0, doc="The diameter of the vascular bundles along the first "
                               "axis of the section", unit="length")  # fmt: skip
    bundle_aspect: float = param(
        2.4,
        doc="The diameter of the bundles along the first axis of the section over that "
        "along the second",
    )
    bundle_fraction: float = param(
        0.0, doc="The fraction of the section taken by the vascular bundles", kind="fraction"
    )
    sheath_thickness: float = param(20.0, doc="The thickness of the sheath of fibres of the "
                                    "bundles", unit="length")  # fmt: skip
    axis: int = param(2, doc="The axis of the bundles, the meridian (0: x, 1: y, 2: z)",
                      kind="int")  # fmt: skip

    def _validate(self) -> None:
        check_positive(self.elongation, "elongation")
        check_positive(self.wall_thickness, "wall_thickness")
        check_positive(self.pit_diameter, "pit_diameter", allow_zero=True)
        check_fraction(self.pit_probability, "pit_probability", open_interval=False)
        check_positive(self.bundle_size, "bundle_size")
        check_positive(self.bundle_aspect, "bundle_aspect")
        if not 0.0 <= self.bundle_fraction < JAMMING:
            raise ValueError(f"bundle_fraction: in [0, {JAMMING})")
        check_positive(self.sheath_thickness, "sheath_thickness", allow_zero=True)
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if 2.0 * self.sheath_thickness >= self.bundle_size / self.bundle_aspect:
            raise ValueError("sheath_thickness: below half the smaller diameter of the bundles")

    def active_phases(self) -> dict[int, str]:
        if self.bundle_fraction > 0:
            return dict(self.phases)
        return {k: self.phases[k] for k in (LUMEN, WALL)}

    def expected_count(self, domain: Domain) -> float:
        return domain.volume / (math.pi * self.cell_size.moment(3) / 6.0)

    def _bundles(self, rng, domain: Domain) -> np.ndarray:
        """Centres and diameters of the bundles in the section (random sequential addition of
        ellipses, scaled to discs)."""
        if not self.bundle_fraction > 0:
            return np.zeros((0, 4))
        u, v = plane_axes(self.axis)
        lengths = np.asarray(domain.lengths, dtype=float)[[u, v]]
        lower = np.asarray(domain.lower, dtype=float)[[u, v]]
        a = 0.5 * self.bundle_size
        b = a / self.bundle_aspect
        n = max(1, round(self.bundle_fraction * float(np.prod(lengths)) / (math.pi * a * b)))
        scale = np.array([1.0, self.bundle_aspect])
        box = lengths * scale
        if np.any(box < 4.0 * a):
            raise ValueError("coconut_endocarp: the section must span four diameters of bundles")
        from morphogen.models.planar import hardcore_germs as discs

        pts = discs(n, box, 2.0 * a, rng) / scale + lower
        return np.column_stack([pts, np.full(n, 2.0 * a), np.full(n, 2.0 * b)])

    def generate(self, domain: Domain, seed: SeedLike = None) -> CoconutStructure:
        rng, seed_info = make_rng(seed)
        t = stretches(self.elongation, self.axis)
        margin = 1.5 * _large(self.cell_size) * float(t.max())
        box_domain = domain if domain.periodic else domain.dilated(margin)
        lengths = np.asarray(box_domain.lengths, dtype=float) / t
        if np.any(lengths < 1.3 * _large(self.cell_size)):
            raise ValueError("coconut_endocarp: the box must span 1.3 times the largest cell")
        sizes = draw_sizes(self.cell_size, rng, float(np.prod(lengths)))
        radii = 0.5 * GERM_FILL ** (1.0 / 3.0) * sizes
        germs = hardcore_germs(radii, lengths, rng) + np.asarray(box_domain.lower) / t
        kinds = np.zeros(len(germs), dtype=np.int64)
        box = (box_domain.lower, box_domain.upper)
        structure = CoconutStructure(domain, germs, radii, kinds, t, box,
                                     wall=self.wall_thickness)  # fmt: skip
        pits = np.zeros((0, 2), dtype=np.int64)
        if self.pit_diameter > 0 and self.pit_probability > 0:
            pairs = _neighbours(structure)
            pits = pairs[rng.random(len(pairs)) < self.pit_probability]
        bundles = self._bundles(rng, domain)
        return CoconutStructure(domain, germs, radii, kinds, t, box, wall=self.wall_thickness,
                                pits=pits, pit_diameter=self.pit_diameter, axis=self.axis,
                                bundles=bundles, sheath=self.sheath_thickness, model=self,
                                seed=seed_info)  # fmt: skip

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The fractions of the channels and sheaths of the bundles in the section, the number of
        sclereids per unit volume and the stretch along the bundles."""
        a = 0.5 * self.bundle_size
        ratio = max(1.0 - self.sheath_thickness / a, 0.0)
        f = self.bundle_fraction
        t = stretches(self.elongation, self.axis)
        return {
            "bundle_fraction": f,
            "channel_fraction": f * ratio**2,
            "sheath_fraction": f * (1.0 - ratio**2),
            "cell_density": 1.0 / (math.pi * self.cell_size.moment(3) / 6.0),
            "axial_stretch": float(t[self.axis]),
            "pit_volume": math.pi * self.pit_diameter**2 * self.wall_thickness / 4.0,
        }
