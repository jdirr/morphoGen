"""Fracture of sections in bending: three- and four-point bending tests of the plane, broken by
the phase-field cohesive zone model, with the closed forms that bracket their breaking force.

**The specimen.** A section of ``nx x ny`` square pixels of side ``h``: ``x`` along the span,
``y`` across the depth (upwards), each pixel of a phase whose material is elastic (Young's
modulus, Poisson's ratio), breaks (with a tensile strength ``f_t`` and a toughness ``G_c``) or
is void (air, bubbles, the grooves of a chocolate bar: no element). The section rests on two
supports at ``x_c +- S/2`` under its lowest face and is pushed down by one loading nose at
``x_c`` (three-point bending) or two at ``x_c +- S_i/2`` (four-point bending) on its upper
face. Each support and nose is a pad of nodes of the face: the supports hold the vertical
displacement of their nodes (the left one also the horizontal displacement of its middle
node, the right one is a roller), the noses impose the deflection ``delta`` on theirs. The
force ``F`` is the sum of the reactions of the noses, per unit thickness of the section (in
plane strain or in plane stress). The material near the supports and noses does not break
(``guard``): the specimen breaks between them. A yoke (``gauge``) may measure the deflection
as the tests of RILEM do: the vertical displacement of the middle of the span at a height
(the neutral axis, half the depth) relative to that of the points above the supports at the
same height, free of the indentation of the noses and supports.

**The model.** The phase-field cohesive zone model of :mod:`morphogen.fracture.pfczm` (Wu
2017; Wu & Nguyen 2018), on bilinear elements with four Gauss points: the energy::

    Pi(u, d) = int (omega(d) + k) psi(eps(u)) dA + int G_c / pi ((2 d - d^2) / l + l |grad d|^2) dA,

    omega(d) = (1 - d)^2 / ((1 - d)^2 + a_1 d (1 - d / 2)),   a_1 = 4 E G_c / (pi l f_t^2),

opens the cracks by the linear softening law of a cohesive crack of strength ``f_t`` and
toughness ``G_c``, whatever the regularization length ``l`` (or by the exponential law, or
that of concrete of Cornelissen et al. 1986, through the generalized degradation of
:data:`morphogen.fracture.pfczm.SOFTENING`, Wu 2018): the peak force does not depend on
it (unlike the models AT1 and AT2 of :mod:`morphogen.fracture.phasefield`), provided ``l`` is
small against Irwin's length ``l_ch = E G_c / f_t^2`` and resolved by two pixels or more. The
damage is driven by the history of the Rankine measure ``Y = <sigma_1>_+^2 / (2 E)`` of the
undamaged stress and bound to ``d_n <= d <= 1`` (irreversibility). Each step of the
deflection is solved by alternate minimization until the damage moves less than
``staggered_tol``: the displacement at fixed damage (a sparse direct solver), the damage at
fixed history (projected Newton). A pixel partly filled (``fractions``, a partial volume) has
its modulus, strength and toughness scaled by its fraction, so that its stress and its
cracks are those of its solid.

**Closed forms** (:func:`beam_stiffness`, :func:`net_section_force`, :func:`edge_crack_factor`,
:func:`lefm_force`, :func:`notch_exponent`). The beam theory of Timoshenko gives the stiffness
of a sound beam; the net section of a notched beam (depth ``W``, notch ``a``) reaches the
strength when the bending moment is ``f_t (W - a)^2 / 6``; a notch that acts as a crack breaks
it when the stress intensity ``K_I = sigma sqrt(pi a) F(a / W)`` of an edge crack in bending
reaches the toughness ``K_c = sqrt(E' G_c)``. A V-notch of opening angle ``omega`` concentrates
the stress as ``r^(lambda - 1)``, ``lambda`` the root of Williams' equation ``sin(2 lambda
alpha) + lambda sin(2 alpha) = 0``, ``2 alpha = 2 pi - omega``: 1/2 for a crack (the toughness
governs), 1 for a flat face (the strength governs). The fracture energy of a notched beam
by RILEM (1985), :func:`rilem_fracture_energy`: ``G_F = (W_0 + m g delta_0) / A_lig``, the
work of the force over the whole path, that of the weight of the beam between the supports
at the final deflection, over the area of the ligament.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy import ndimage
from scipy.optimize import brentq

from morphogen import stopping
from morphogen._sparse import spd_lu
from morphogen._utils import as_number, check_keys
from morphogen.fracture.pfczm import SOFTENING, _bilinear, _omega, _pattern, _principal
from morphogen.fracture.phasefield import damage_accelerator, staggered_options

log = logging.getLogger("morphogen")

LOADS = ("three_point", "four_point")
PLANES = ("strain", "stress")


# -- materials ------------------------------------------------------------------------------


@dataclass(frozen=True)
class SectionSolid:
    """The material of a phase of a section: ``young`` and ``poisson``, and when it breaks its
    tensile ``strength`` ``f_t``, its ``toughness`` ``G_c`` (critical energy release rate, the
    area under its softening curve) and its ``softening`` law (one of
    :data:`morphogen.fracture.pfczm.SOFTENING`: ``"linear"``, ``"exponential"`` or
    ``"cornelissen"``, that of concrete); without them it stays elastic."""

    young: float
    poisson: float = 0.3
    strength: float | None = None
    toughness: float | None = None
    softening: str = "linear"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.young) and self.young > 0):
            raise ValueError("young: a positive modulus")
        if not -1.0 < self.poisson < 0.5:
            raise ValueError("poisson: in (-1, 0.5)")
        if (self.strength is None) != (self.toughness is None):
            raise ValueError("strength and toughness: both (a phase that breaks) or neither")
        for name in ("strength", "toughness"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name}: a positive value")
        if self.softening not in SOFTENING:
            raise ValueError(f"softening: one of {sorted(SOFTENING)}, got {self.softening!r}")

    @property
    def breaks(self) -> bool:
        return self.strength is not None

    @property
    def characteristic_length(self) -> float:
        """Irwin's length ``l_ch = E G_c / f_t^2`` (inf for a phase that does not break)."""
        if not self.breaks:
            return math.inf
        return self.young * self.toughness / self.strength**2

    @classmethod
    def from_config(cls, spec) -> SectionSolid | None:
        """A :class:`SectionSolid`, a mapping of its fields, or None / ``"void"`` (no material)."""
        if spec is None or spec == "void":
            return None
        if isinstance(spec, SectionSolid):
            return spec
        if hasattr(spec, "young") and hasattr(spec, "void"):  # a homogenization Material
            if spec.void:
                return None
            return cls(float(spec.young), float(spec.poisson))
        if not isinstance(spec, dict):
            raise ValueError("material: a mapping of young, poisson, strength, toughness")
        check_keys("material", spec, cls.__dataclass_fields__)
        return cls(**{k: v if k == "softening" or v is None else as_number(v, f"material.{k}")
                      for k, v in spec.items()})  # fmt: skip


def _elasticity(poisson: float, plane: str) -> np.ndarray:
    """The stiffness at unit Young's modulus (Voigt, engineering shear) in plane strain or
    plane stress."""
    nu = float(poisson)
    if plane == "strain":
        lam = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = 0.5 / (1.0 + nu)
        return np.array([[lam + 2 * mu, lam, 0.0], [lam, lam + 2 * mu, 0.0], [0.0, 0.0, mu]])
    c = 1.0 / (1.0 - nu * nu)
    return c * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])


# -- the result -----------------------------------------------------------------------------


@dataclass
class BendingFracture:
    """The response of a section broken in bending (:meth:`BendingSpecimen.run`): the
    ``deflection`` of the noses and the ``force`` they carry (per unit thickness) at each step
    from the origin, the ``damage`` (the mean of the pixels that may break), the energy of
    the cracks (``crack_energy``, per unit thickness: ``int G_c gamma dA``), the nodal damage
    at the end (``damage_field``, ``(nx + 1, ny + 1)``, NaN off the solid) and at the peak
    (``peak_damage_field``), the ``iterations`` of alternate minimization of each step, the
    ``pixel`` size and the middle of the span ``center``; the deflection of the yoke at each
    step (``gauge``, None without a yoke); ``control``: for each step, 0 under the control of
    the deflection, 1 under that of the energy of the cracks (:meth:`BendingSpecimen.run`)."""

    deflection: np.ndarray
    force: np.ndarray
    damage: np.ndarray
    crack_energy: np.ndarray
    damage_field: np.ndarray
    peak_damage_field: np.ndarray
    iterations: np.ndarray
    pixel: float
    center: float
    info: dict = field(default_factory=dict)
    gauge: np.ndarray | None = None
    control: np.ndarray | None = None

    @property
    def peak(self) -> float:
        """The breaking force: the largest force along the path (per unit thickness)."""
        return float(np.max(self.force))

    @property
    def peak_deflection(self) -> float:
        return float(self.deflection[int(np.argmax(self.force))])

    @property
    def stiffness(self) -> float:
        """The slope of the first step (the sound specimen)."""
        k = 1 if len(self.force) > 1 else 0
        return float(self.force[k] / self.deflection[k]) if self.deflection[k] else 0.0

    @property
    def gauge_stiffness(self) -> float:
        """The slope of the first step along the deflection of the yoke (NaN without one)."""
        if self.gauge is None:
            return math.nan
        k = 1 if len(self.force) > 1 else 0
        return float(self.force[k] / self.gauge[k]) if self.gauge[k] else 0.0

    @property
    def work(self) -> float:
        """The work done by the noses, ``int F d delta`` (trapezoids; the energy released at
        a snap back, at fixed deflection, is not in it: see ``crack_energy``)."""
        return float(np.sum(0.5 * (self.force[1:] + self.force[:-1]) * np.diff(self.deflection)))

    def crack_path(self, threshold: float = 0.5, field: str = "end") -> np.ndarray:
        """The crack as a line ``(x, y)``: in each row of nodes whose largest damage exceeds
        ``threshold``, the position of that largest damage (``field``: ``"end"`` or
        ``"peak"``), from the lowest row up."""
        d = self.damage_field if field == "end" else self.peak_damage_field
        d = np.where(np.isfinite(d), d, -1.0)
        rows = []
        for j in range(d.shape[1]):
            i = int(np.argmax(d[:, j]))
            if d[i, j] >= threshold:
                rows.append((i * self.pixel, j * self.pixel))
        return np.asarray(rows, dtype=float).reshape(-1, 2)

    def crack_statistics(self, threshold: float = 0.5) -> dict:
        """The deviation of the crack from the middle of the span (largest and mean distance
        of its points, in units of length), its tortuosity (its length over its height) and its
        height."""
        path = self.crack_path(threshold)
        if len(path) < 2:
            return {"deviation": 0.0, "mean_deviation": 0.0, "tortuosity": 1.0, "height": 0.0}
        dev = np.abs(path[:, 0] - self.center)
        length = float(np.sum(np.hypot(*np.diff(path, axis=0).T)))
        height = float(path[-1, 1] - path[0, 1])
        return {
            "deviation": float(dev.max()),
            "mean_deviation": float(dev.mean()),
            "tortuosity": length / height if height > 0 else 1.0,
            "height": height,
        }

    def summary(self) -> dict:
        out = {
            "peak_force": self.peak,
            "peak_deflection": self.peak_deflection,
            "stiffness": self.stiffness,
            "work": self.work,
            "crack_energy": float(self.crack_energy[-1]),
            "final_damage": float(self.damage[-1]),
        }
        if self.gauge is not None:
            out["peak_gauge"] = float(self.gauge[int(np.argmax(self.force))])
            out["gauge_stiffness"] = self.gauge_stiffness
        out.update(self.crack_statistics())
        return out


# -- the pixels and the kernels -----------------------------------------------------------------


class _PixelSection:
    """The pixels of a section, the materials of its elements and the kernels of the
    phase-field cohesive zone model: the stiffness at a damage, the history of the Rankine
    measure, the damage that minimizes the energy and the energy of the cracks. The sections
    in bending (:class:`BendingSpecimen`) and those driven by their edges
    (:class:`morphogen.fracture.section.SectionSpecimen`) share them: each sets its grid
    (:meth:`_grid`), reads its materials (:meth:`_materials`), chooses the pixels that may
    break and builds its elements (:meth:`_elements`)."""

    _name = "section"

    def _grid(self, phases, pixel: float, *, length: float, plane: str, residual: float,
              damage_tol: float, damage_iterations: int) -> np.ndarray:  # fmt: skip
        """The image of the phases checked, and the size, plane and tolerances kept."""
        ph = np.asarray(phases)
        if ph.ndim != 2 or min(ph.shape) < 2:
            raise ValueError("phases: an image (nx, ny) of the section, 2 x 2 pixels at least")
        if not (math.isfinite(pixel) and pixel > 0):
            raise ValueError("pixel: a positive size")
        if plane not in PLANES:
            raise ValueError(f"plane: one of {PLANES}, got {plane!r}")
        if not (math.isfinite(length) and length > 0):
            raise ValueError("length: a positive regularization length")
        self.shape = (int(ph.shape[0]), int(ph.shape[1]))
        self.h = float(pixel)
        self.plane = plane
        self.length = float(length)
        self.residual = float(residual)
        self.damage_tol = float(damage_tol)
        self.damage_iterations = int(damage_iterations)
        if self.length < 1.5 * self.h:
            log.warning("%s: the length %.3g is less than two pixels (%.3g): the cracks are "
                        "not resolved", self._name, self.length, self.h)  # fmt: skip
        return ph

    def _materials(self, ph: np.ndarray, materials: dict, fractions):
        """The solid pixels, the largest component of those that share sides (``solid``,
        ``elements``), and the modulus, Poisson's ratio, strength, toughness and softening law
        of each, scaled by its partial volume."""
        mats = {int(k): SectionSolid.from_config(v) for k, v in materials.items()}
        missing = sorted(set(np.unique(ph).tolist()) - set(mats))
        if missing:
            raise ValueError(f"materials: none for the phases {missing} (None for a void)")
        frac = np.ones(self.shape) if fractions is None else np.clip(np.asarray(fractions, float),
                                                                       0.0, 1.0)  # fmt: skip
        if frac.shape != self.shape:
            raise ValueError("fractions: the partial volumes of the pixels, of their shape")
        solid = np.zeros(self.shape, dtype=bool)
        for k, m in mats.items():
            if m is not None:
                solid |= ph == k
        solid &= frac > 1e-3
        # the solid held by the loads: the largest component of pixels sharing sides
        labels, n = ndimage.label(solid)
        if n == 0:
            raise ValueError(f"{self._name}: no solid in the section")
        sizes = np.bincount(labels.ravel())[1:]
        solid = labels == (1 + int(np.argmax(sizes)))
        self.solid = solid
        ii, jj = np.nonzero(solid)
        self.elements = np.column_stack([ii, jj])
        ne = len(ii)
        young = np.empty(ne)
        poisson = np.empty(ne)
        strength = np.zeros(ne)
        toughness = np.zeros(ne)
        law = np.zeros((ne, 3))
        law[:] = SOFTENING["linear"]
        phase_of = ph[ii, jj]
        f_e = frac[ii, jj]
        for k, m in mats.items():
            if m is None:
                continue
            sel = phase_of == k
            young[sel] = m.young * f_e[sel]
            poisson[sel] = m.poisson
            if m.breaks:
                strength[sel] = m.strength * f_e[sel]
                toughness[sel] = m.toughness * f_e[sel]
                law[sel] = SOFTENING[m.softening]
        return young, poisson, strength, toughness, law

    def _elements(self, young, poisson, strength, toughness, law, breakable) -> None:
        """The elements: the material of each, those that break (``breakable``), the nodes of
        the solid renumbered, the kernels of the bilinear element and the nodes of the
        damage."""
        nx, ny = self.shape
        ii, jj = self.elements[:, 0], self.elements[:, 1]
        self.breakable = breakable
        self.young, self.poisson = young, poisson
        self.strength, self.toughness = np.where(breakable, strength, 0.0), np.where(
            breakable, toughness, 0.0)  # fmt: skip
        # the law of the pixels that break: one for all (scalars), or one each (columns)
        law = law[breakable]
        if len(law) and np.all(law == law[0]):
            self._law = tuple(float(v) for v in law[0])
        else:
            self._law = tuple(law[:, k : k + 1] for k in range(3))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.a1 = np.where(breakable, 4.0 * young * self.toughness
                               / (math.pi * self.length * np.maximum(self.strength, 1e-300) ** 2),
                               0.0)  # fmt: skip
        # nodes: those of the solid pixels, renumbered
        corner = np.stack([ii * (ny + 1) + jj, (ii + 1) * (ny + 1) + jj,
                           (ii + 1) * (ny + 1) + jj + 1, ii * (ny + 1) + jj + 1], -1)  # fmt: skip
        used = np.unique(corner)
        self.node_ids = used
        index = np.full((nx + 1) * (ny + 1), -1, dtype=np.int64)
        index[used] = np.arange(len(used))
        self.node_index = index
        self.conn = index[corner]
        self.n_nodes = len(used)
        self.edof = np.stack([2 * self.conn, 2 * self.conn + 1], -1).reshape(-1, 8)
        self.N, self.G, self.B, self.w = _bilinear(self.h)
        self.nus = np.unique(poisson)
        self.nu_index = np.searchsorted(self.nus, poisson)
        self.D = np.stack([_elasticity(nu, self.plane) for nu in self.nus])
        self.Kq = np.einsum("qki,nkl,qlj->nqij", self.B, self.D, self.B) * self.w
        self.L = np.einsum("qia,qib->ab", self.G, self.G) * self.w
        self.NN = np.einsum("qa,qb->qab", self.N, self.N)
        self._k_pattern = _pattern(self.edof, 2 * self.n_nodes)
        # the damage: on the nodes of the pixels that break
        dnodes = np.unique(self.conn[breakable])
        dindex = np.full(self.n_nodes, -1, dtype=np.int64)
        dindex[dnodes] = np.arange(len(dnodes))
        self.d_nodes = dnodes
        self.d_conn = dindex[self.conn[breakable]]
        self.n_d = len(dnodes)
        self._d_pattern = _pattern(self.d_conn, max(self.n_d, 1)) if self.n_d else None
        if self.n_d:
            indptr = self._d_pattern[0]
            self._d_rows = np.repeat(np.arange(self.n_d), np.diff(indptr))

    # -- geometry -------------------------------------------------------------------------------

    def _column(self, x: float) -> int:
        return int(np.clip(round(x / self.h), 0, self.shape[0]))

    def _faces(self, solid) -> tuple[np.ndarray, np.ndarray]:
        """The lowest and highest node row of the solid in each column of nodes (-1: none)."""
        nx, ny = self.shape
        low = np.full(nx + 1, -1, dtype=np.int64)
        high = np.full(nx + 1, -1, dtype=np.int64)
        cols = np.zeros((nx + 1, ny), dtype=bool)
        cols[:-1] |= solid
        cols[1:] |= solid
        for i in range(nx + 1):
            rows = np.flatnonzero(cols[i])
            if rows.size:
                low[i], high[i] = rows[0], rows[-1] + 1
        return low, high

    def _block(self, rows: np.ndarray, cols: np.ndarray | None = None):
        """The positions in the data of the stiffness of the entries of its block ``rows`` x
        ``cols`` (all the columns if None), with the indices, pointers and shape of the block
        in CSR form."""
        indptr, indices, _, _ = self._k_pattern
        size = 2 * self.n_nodes
        template = sp.csr_matrix(
            (np.arange(1, len(indices) + 1, dtype=float), indices, indptr), shape=(size, size)
        )
        block = template[rows] if cols is None else template[rows][:, cols]
        return block.data.astype(np.int64) - 1, block.indices, block.indptr, block.shape

    # -- the displacement ----------------------------------------------------------------------

    def _degradation(self, d_nodes_val: np.ndarray) -> np.ndarray:
        """``(omega + k)`` at the Gauss points of every element (1 where nothing breaks)."""
        g = np.ones((len(self.elements), 4))
        if self.n_d:
            dq = d_nodes_val[self.d_conn] @ self.N.T
            g[self.breakable] = (
                _omega(dq, self.a1[self.breakable][:, None], *self._law)[0] + self.residual
            )
        return g

    def _stiffness(self, d: np.ndarray) -> np.ndarray:
        """The data of the stiffness at the damage ``d`` (of the damage nodes), in the CSR
        pattern of the elements."""
        g = self._degradation(d)
        ge = g * self.young[:, None]
        blocks = np.einsum("eq,eqij->eij", ge, self.Kq[self.nu_index])
        _, indices, inverse, diag = self._k_pattern
        data = np.bincount(inverse, weights=blocks.ravel(), minlength=len(indices))
        data[diag] += 1e-12 * float(np.mean(data[diag]))  # pixels joined at a corner only
        return data

    def _history(self, eps: np.ndarray) -> np.ndarray:
        """The Rankine measure ``<sigma_1>^2 / (2E)`` of the undamaged stress at the Gauss
        points of the elements that break."""
        out = np.zeros((int(self.breakable.sum()), 4))
        sel = np.flatnonzero(self.breakable)
        for k in range(len(self.nus)):
            group = self.nu_index[sel] == k
            if not group.any():
                continue
            s1, _ = _principal(eps[sel[group]], self.D[k])
            e = self.young[sel[group]][:, None]
            out[group] = 0.5 * e * np.maximum(s1, 0.0) ** 2
        return out

    # -- the damage ----------------------------------------------------------------------------

    def _damage_terms(self, d, hist, hessian: bool = True):
        ell = self.length
        sel = self.breakable
        gc, a1 = self.toughness[sel], self.a1[sel]
        de = d[self.d_conn]
        dq = de @ self.N.T
        _, om_d, om_dd, _, _ = _omega(dq, a1[:, None], *self._law)
        c = 2.0 / (math.pi * ell)
        loc = self.w * (om_d * hist + c * gc[:, None] * (1.0 - dq))
        ge = loc @ self.N + (2.0 * ell / math.pi) * gc[:, None] * (de @ self.L)
        grad = np.bincount(self.d_conn.ravel(), weights=ge.ravel(), minlength=self.n_d)
        if not hessian:
            return grad, None
        hloc = self.w * (om_dd * hist - c * gc[:, None])
        blocks = np.einsum("eq,qab->eab", hloc, self.NN)
        blocks += (2.0 * ell / math.pi) * gc[:, None, None] * self.L
        indptr, indices, inverse, _ = self._d_pattern
        data = np.bincount(inverse, weights=blocks.ravel(), minlength=len(indices))
        return grad, sp.csr_matrix((data, indices, indptr), shape=(self.n_d, self.n_d))

    def _damage_energy(self, d, hist) -> float:
        ell = self.length
        sel = self.breakable
        gc, a1 = self.toughness[sel], self.a1[sel]
        de = d[self.d_conn]
        dq = de @ self.N.T
        om = _omega(dq, a1[:, None], *self._law)[0]
        local = self.w * (om * hist + gc[:, None] / math.pi * (2.0 * dq - dq * dq) / ell)
        grad = (gc * ell / math.pi) * np.einsum("ea,ab,eb->e", de, self.L, de)
        return float(local.sum() + grad.sum())

    def _crack_energy(self, d) -> float:
        if not self.n_d:
            return 0.0
        ell = self.length
        gc = self.toughness[self.breakable]
        de = d[self.d_conn]
        dq = de @ self.N.T
        local = self.w * gc[:, None] / math.pi * (2.0 * dq - dq * dq) / ell
        grad = (gc * ell / math.pi) * np.einsum("ea,ab,eb->e", de, self.L, de)
        return float(local.sum() + grad.sum())

    def _minimize_damage(self, hist, lower):
        """The damage that minimizes the energy at the history ``hist`` under ``lower <= d <=
        1`` (projected Newton with a backtracking line search)."""
        d = lower.copy()
        g, _ = self._damage_terms(d, hist, hessian=False)
        if not np.any((g < 0.0) & (d < 1.0)):
            return d
        scale = 2.0 / (math.pi * self.length) * float(np.max(self.toughness)) * self.w
        tol = self.damage_tol * scale
        for _ in range(self.damage_iterations):
            g, hess = self._damage_terms(d, hist)
            at_lo = d <= lower + 1e-14
            at_hi = d >= 1.0 - 1e-14
            free = ~((at_lo & (g >= 0.0)) | (at_hi & (g <= 0.0)))
            if not free.any() or np.abs(g[free]).max() <= tol:
                break
            idx = np.flatnonzero(free)
            # the Hessian of the free nodes (its entries between free nodes, renumbered)
            keep = free[self._d_rows] & free[hess.indices]
            local = np.cumsum(free) - 1
            sub = sp.csc_matrix((hess.data[keep], (local[hess.indices[keep]],
                                                   local[self._d_rows[keep]])),
                                shape=(idx.size, idx.size))  # fmt: skip
            try:
                step = spd_lu(sub).solve(-g[idx])
                slope = float(g[idx] @ step)
            except RuntimeError:
                slope = math.inf
            if not (math.isfinite(slope) and slope < 0.0):
                step = -g[idx] / np.maximum(np.abs(hess.diagonal()[idx]), 1e-30)
            phi0 = self._damage_energy(d, hist)
            alpha = 1.0
            for _ in range(50):
                trial = d.copy()
                trial[idx] = np.clip(d[idx] + alpha * step, lower[idx], 1.0)
                change = trial[idx] - d[idx]
                drop = self._damage_energy(trial, hist) - phi0
                if drop <= 1e-4 * float(g[idx] @ change) + 1e-13 * abs(phi0):
                    break
                alpha *= 0.5
            d = trial
        return d

    def _alternate(self, d, hist, solve, step: int, staggered_tol: float, max_staggered: int,
                   acceleration: int = 0):  # fmt: skip
        """One step of the path by alternate minimization from the damage ``d`` and the
        history ``hist`` of the step before: the displacement at fixed damage (``solve(d)``,
        whose last item is the strain of the Gauss points), the damage at fixed history, until
        the damage moves less than ``staggered_tol`` (at most ``max_staggered`` times); then
        the displacement of the last damage and the history updated. The damage, the history,
        the last solution and the number of alternations. ``acceleration``: the depth of
        Anderson's acceleration of the alternations (0: none; :func:`~morphogen.fracture.
        phasefield.damage_accelerator`)."""
        committed = d
        acc = damage_accelerator(acceleration, committed) if self.n_d else None
        for it in range(1, max_staggered + 1):  # noqa: B007
            state = solve(d)
            if not self.n_d:
                break
            trial_hist = np.maximum(hist, self._history(state[-1]))
            new = self._minimize_damage(trial_hist, committed)
            change = float(np.abs(new - d).max()) if new.size else 0.0
            if change < staggered_tol or acc is None:
                d = new
            else:  # the next damage mixed from the last ones
                d = acc.step(d, new - d)
            if change < staggered_tol:
                break
        else:
            d = new  # (the last plain update)
            log.warning("%s: the alternate minimization of the step %d stopped at a "
                        "change of the damage of %.2e", self._name, step, change)  # fmt: skip
        state = solve(d)
        if self.n_d:
            hist = np.maximum(hist, self._history(state[-1]))
        return d, hist, state, it

    def _alternate_controlled(self, d, hist, solve, guess: float, target: float,
                              staggered_tol: float, max_staggered: int):  # fmt: skip
        """One step of the path under the control of the energy of the cracks
        (:mod:`morphogen.fracture.control`): alternate minimization in which the load is an
        unknown, the energy of the cracks reaching ``target``. At each alternation, the
        displacement of a unit load at the damage ``d`` (``solve(d, load)``, linear in the
        load: its strains, hence the history it adds, scale as the load and its square),
        then the load at which the damage that minimizes the energy at the history of that
        load has the energy ``target`` (the energy of the cracks grows with the load: a
        bracketed root), and that damage. The damage, the history, the last solution, the
        number of alternations and the load; None when no load reaches the target (nothing
        more breaks)."""
        committed = d
        load = float(guess)
        for it in range(1, max_staggered + 1):  # noqa: B007
            unit = self._history(solve(d, 1.0)[-1])

            def damage_at(value, unit=unit):
                return self._minimize_damage(np.maximum(hist, value * value * unit), committed)

            def gap(value):
                return self._crack_energy(damage_at(value)) - target

            high = max(abs(load), 1e-12) * 1.5
            for _ in range(60):  # a load beyond the target
                if gap(high) > 0.0:
                    break
                high *= 2.0
            else:
                return None
            load = brentq(gap, 0.0, high, xtol=1e-10 * high, rtol=1e-10)
            new = damage_at(load)
            change = float(np.abs(new - d).max()) if new.size else 0.0
            d = new
            if change < staggered_tol:
                break
        else:
            log.warning("%s: the alternate minimization of a step under the control of its "
                        "cracks stopped at a change of the damage of %.2e", self._name,
                        change)  # fmt: skip
        state = solve(d, load)
        hist = np.maximum(hist, self._history(state[-1]))
        return d, hist, state, it, load

    def _field(self, d: np.ndarray) -> np.ndarray:
        nx, ny = self.shape
        out = np.full((nx + 1) * (ny + 1), np.nan)
        out[self.node_ids] = 0.0
        if self.n_d:
            out[self.node_ids[self.d_nodes]] = d
        return out.reshape(nx + 1, ny + 1)


# -- the specimen ---------------------------------------------------------------------------


class BendingSpecimen(_PixelSection):
    """A section of pixels in bending (see the module): ``phases`` (``(nx, ny)``, ``x`` along the
    span, ``y`` up), the ``pixel`` size, the ``materials`` of the phases (phase ->
    :class:`SectionSolid`, a mapping of its fields, or None for a void), the regularization
    ``length`` ``l``, the ``span`` ``S`` between the supports, the ``inner_span`` between the
    two noses of a four-point test (None: three-point bending), the ``center`` of the span
    (the middle of the image by default), ``plane`` strain or stress, the partial volumes
    ``fractions`` of the pixels (optional), the half width ``pad`` of the supports and noses
    (one pixel by default), the radius ``guard`` about the supports in which nothing breaks (four
    lengths and two pads by default) and that about the noses, ``nose_guard`` (the pad and one
    pixel and a half: the pixels under it). ``gauge``: the height of a yoke that measures the
    deflection (the neutral axis of a beam: half its depth; None: none), the vertical
    displacement of the middle of the span at that height relative to the mean of those of the
    points above the supports (the solid nodes of the row nearest that height, either side of a
    notch that crosses it). ``damage_tol``: the projected gradient of the damage that ends its
    Newton iterations."""

    _name = "bending"

    def __init__(
        self,
        phases,
        pixel: float,
        materials: dict,
        *,
        length: float,
        span: float,
        inner_span: float | None = None,
        center: float | None = None,
        plane: str = "strain",
        fractions=None,
        pad: float | None = None,
        guard: float | None = None,
        nose_guard: float | None = None,
        gauge: float | None = None,
        residual: float = 1e-9,
        damage_tol: float = 1e-9,
        damage_iterations: int = 60,
    ):
        ph = self._grid(phases, pixel, length=length, plane=plane, residual=residual,
                        damage_tol=damage_tol, damage_iterations=damage_iterations)  # fmt: skip
        nx, ny = self.shape
        self.center = 0.5 * nx * self.h if center is None else float(center)
        self.span = float(span)
        self.inner_span = None if inner_span is None else float(inner_span)
        if not 0 < self.span < nx * self.h:
            raise ValueError("span: positive, within the length of the section")
        if self.inner_span is not None and not 0 < self.inner_span < self.span:
            raise ValueError("inner_span: positive, below the span")
        self.pad = 0.0 if pad is None else float(pad)
        young, poisson, strength, toughness, law = self._materials(ph, materials, fractions)
        # the nodes of the supports and noses, and the guard about them
        y_low, y_high = self._faces(self.solid)
        x_supports = (self.center - 0.5 * self.span, self.center + 0.5 * self.span)
        if self.inner_span is None:
            x_noses = (self.center,)
        else:
            x_noses = (self.center - 0.5 * self.inner_span, self.center + 0.5 * self.inner_span)
        self.points = {"supports": [], "noses": []}
        for x in x_supports:
            self.points["supports"].append((x, self.h * y_low[self._column(x)]))
        for x in x_noses:
            self.points["noses"].append((x, self.h * y_high[self._column(x)]))
        reach = (4.0 * self.length + 2.0 * self.pad) if guard is None else float(guard)
        nose = (self.pad + 2.0 * self.h) if nose_guard is None else float(nose_guard)
        xc = (self.elements[:, 0] + 0.5) * self.h
        yc = (self.elements[:, 1] + 0.5) * self.h
        near = np.zeros(len(self.elements), dtype=bool)
        for (x, y), r in [(q, reach) for q in self.points["supports"]] + [
            (q, nose) for q in self.points["noses"]
        ]:
            near |= np.hypot(xc - x, yc - y) < r
        breakable = toughness > 0
        breakable &= ~near
        self.guard = (reach, nose)
        self._elements(young, poisson, strength, toughness, law, breakable)
        self._boundary_conditions()
        self._blocks()
        self.gauge = None
        if gauge is not None:
            if not 0.0 <= float(gauge) <= ny * self.h:
                raise ValueError("gauge: a height within the section")
            self.gauge = (float(gauge), self._row_nodes(self.center, float(gauge)),
                          [self._row_nodes(x, float(gauge)) for x in x_supports])  # fmt: skip

    # -- geometry -------------------------------------------------------------------------------

    def _pad_nodes(self, x: float, upper: bool) -> np.ndarray:
        """The nodes of a pad: the lowest (or highest) solid node of each column within
        ``pad`` of ``x``."""
        nx, ny = self.shape
        low, high = self._faces(self.solid)
        i0 = self._column(x)
        half = max(0, round(self.pad / self.h))
        out = []
        for i in range(i0 - half, i0 + half + 1):
            if 0 <= i <= nx and low[i] >= 0:
                j = high[i] if upper else low[i]
                k = self.node_index[i * (ny + 1) + j]
                if k >= 0:
                    out.append(k)
        if not out:
            raise ValueError(f"bending: no solid under the pad at x = {x:g}")
        return np.asarray(out, dtype=np.int64)

    def _row_nodes(self, x: float, y: float) -> np.ndarray:
        """The solid node of the row of nodes nearest the height ``y`` at the column nearest
        ``x``, or, where none is there (a notch), the nearest solid node of the row on either
        side."""
        nx, ny = self.shape
        i0 = self._column(x)
        j = int(np.clip(round(y / self.h), 0, ny))
        row = self.node_index[np.arange(nx + 1) * (ny + 1) + j]
        if row[i0] >= 0:
            return np.array([row[i0]], dtype=np.int64)
        solid = np.flatnonzero(row >= 0)
        left, right = solid[solid < i0], solid[solid > i0]
        if not (left.size and right.size):
            raise ValueError(f"gauge: no solid node either side of x = {x:g} at the height {y:g}")
        return row[[left[-1], right[0]]]

    def _gauge(self, u: np.ndarray) -> float:
        """The deflection of the yoke under the displacement ``u``."""
        _, middle, supports = self.gauge
        uy = u[1::2]
        return -float(uy[middle].mean() - np.mean([uy[s].mean() for s in supports]))

    def _boundary_conditions(self) -> None:
        sup = [self._pad_nodes(x, False) for x, _ in self.points["supports"]]
        noses = [self._pad_nodes(x, True) for x, _ in self.points["noses"]]
        fixed = np.concatenate([2 * s + 1 for s in sup] + [[2 * sup[0][len(sup[0]) // 2]]])
        loaded = np.concatenate([2 * n + 1 for n in noses])
        if np.intersect1d(fixed, loaded).size:
            raise ValueError("bending: a support and a nose share a node (a section too thin)")
        self.fixed = np.unique(fixed)
        self.loaded = np.unique(loaded)
        ndof = 2 * self.n_nodes
        prescribed = np.zeros(ndof, dtype=bool)
        prescribed[self.fixed] = True
        prescribed[self.loaded] = True
        self.free = np.flatnonzero(~prescribed)
        self.prescribed = np.flatnonzero(prescribed)

    def _blocks(self) -> None:
        """The positions in the data of the stiffness of the entries of its blocks: free-free
        (a symmetric matrix: its CSR arrays are those of its CSC form), free-prescribed and the
        rows of the loaded degrees of freedom."""
        self._ff = self._block(self.free, self.free)
        self._fp = self._block(self.free, self.prescribed)
        self._lo = self._block(self.loaded)

    # -- the displacement ----------------------------------------------------------------------

    def _solve(self, d: np.ndarray, deflection: float):
        """The displacement under the deflection at the damage ``d`` (of the damage nodes), the
        force of the noses and the strains of the Gauss points per element."""
        data = self._stiffness(d)
        u = np.zeros(2 * self.n_nodes)
        u[self.loaded] = -float(deflection)
        idx, ind, ptr, shape = self._fp
        rhs = -(sp.csr_matrix((data[idx], ind, ptr), shape=shape) @ u[self.prescribed])
        if np.any(rhs):
            idx, ind, ptr, shape = self._ff
            kff = sp.csc_matrix((data[idx], ind, ptr), shape=shape)  # symmetric: CSR = CSC
            u[self.free] = spd_lu(kff).solve(rhs)
        idx, ind, ptr, shape = self._lo
        reaction = sp.csr_matrix((data[idx], ind, ptr), shape=shape) @ u
        force = -float(reaction.sum())
        eps = np.einsum("qij,ej->eqi", self.B, u[self.edof])
        return u, force, eps

    def crack_energy(self, d) -> float:
        """The energy of the cracks of the damage ``d``, ``int G_c / pi ((2 d - d^2) / l + l |grad
        d|^2) dA`` (per unit thickness)."""
        return self._crack_energy(d)

    # -- the path ------------------------------------------------------------------------------

    def run(
        self,
        deflection: float,
        steps: int = 50,
        *,
        staggered_tol: float = 1e-3,
        max_staggered: int = 300,
        stop: float | None = 0.05,
        acceleration: int = 0,
        control=None,
    ) -> BendingFracture:
        """Push the noses down to ``deflection`` in ``steps`` equal steps, each solved by
        alternate minimization (until the damage moves less than ``staggered_tol``, at most
        ``max_staggered`` times; ``acceleration``: the depth of Anderson's acceleration of its
        alternations, 0 for none); ``stop``: end the path once the force falls below this part
        of its peak after it (the specimen broken), None to follow it to the end.

        ``control``: a :class:`~morphogen.fracture.control.DissipationControl`, whose energies
        are those of the cracks (per unit thickness): once a step grows them by more than its
        ``switch``, each step grows them by a prescribed amount, the deflection an unknown
        of the step (:meth:`_alternate_controlled`; Singh, Verhoosel, de Borst & van
        Brummelen 2016, the energy of the cracks of this model in place of their length),
        which follows the snap-backs of brittle beams; the steps are scaled by the number
        of alternations about ``control.iterations``; back under the deflection when nothing
        more breaks. ``result.control``: 0 or 1 for each step, as in
        :class:`~morphogen.fracture.cohesive.CohesiveResult`."""
        if not (math.isfinite(deflection) and deflection > 0):
            raise ValueError("deflection: a positive value")
        if steps < 1:
            raise ValueError("steps: at least 1")
        staggered_tol, max_staggered, acceleration = staggered_options(
            staggered_tol, max_staggered, acceleration
        )
        if control is not None:
            from morphogen.fracture.control import DissipationControl

            if not isinstance(control, DissipationControl):
                raise ValueError("control: a DissipationControl")
        d = np.zeros(self.n_d)
        hist = np.zeros((int(self.breakable.sum()), 4))
        defl, force, damage, energy, its = [0.0], [0.0], [0.0], [0.0], []
        gauge = [0.0]
        controls = [0]
        peak, peak_field = 0.0, self._field(d)
        span = float(deflection) / steps
        delta, mode, tau, n = 0.0, 0, 0.0, 0
        while delta < float(deflection) * (1 - 1e-12):
            stopping.step(delta / deflection, f"deflection {delta:.3g} of {deflection:.3g}")
            n += 1
            if mode == 1:  # the energy of the cracks grows by tau
                if n > int(steps) + control.max_steps:
                    break
                out = self._alternate_controlled(
                    d, hist, self._solve, delta, energy[-1] + tau, staggered_tol, max_staggered
                )
                if out is None:  # nothing more breaks: back under the deflection
                    if not control.back:
                        break
                    mode = 0
                    n -= 1
                    continue
                d, hist, (u, f, _), it, delta = out
                tau = control.next(tau, it)
            else:
                delta = min(delta + span, float(deflection))
                d, hist, (u, f, _), it = self._alternate(
                    d, hist, lambda dn, delta=delta: self._solve(dn, delta), n, staggered_tol,
                    max_staggered, acceleration)  # fmt: skip
            controls.append(mode)
            if mode == 0 and control is not None and n > 1:
                grown = self.crack_energy(d) - energy[-1]
                if grown > control.switch:
                    mode, tau = 1, control.first(grown)
            if self.gauge is not None:
                gauge.append(self._gauge(u))
            defl.append(delta)
            force.append(f)
            dq = d[self.d_conn] @ self.N.T if self.n_d else np.zeros((0, 4))
            damage.append(float(dq.mean()) if dq.size else 0.0)
            energy.append(self.crack_energy(d))
            its.append(it)
            if f > peak:
                peak, peak_field = f, self._field(d)
            if stop is not None and peak > 0 and f < float(stop) * peak and n > 1:
                break
        return BendingFracture(
            deflection=np.array(defl),
            force=np.array(force),
            damage=np.array(damage),
            crack_energy=np.array(energy),
            damage_field=self._field(d),
            peak_damage_field=peak_field,
            iterations=np.array(its, dtype=int),
            pixel=self.h,
            center=self.center,
            info={
                "elements": len(self.elements),
                "breakable": int(self.breakable.sum()),
                "guard": self.guard,
                "supports": self.points["supports"],
                "noses": self.points["noses"],
            },
            gauge=None if self.gauge is None else np.array(gauge),
            control=np.array(controls, dtype=np.int8),
        )


def bending_fracture(phases, pixel: float, materials: dict, *, deflection: float, steps: int = 50,
                     staggered_tol: float = 1e-3, max_staggered: int = 300, stop=0.05,
                     **options) -> BendingFracture:  # fmt: skip
    """The fracture of a section in bending: a :class:`BendingSpecimen` (its ``options``:
    ``length``, ``span``, ``inner_span``, ``center``, ``plane``, ``fractions``, ``pad``,
    ``guard``...) pushed down to ``deflection`` (:meth:`BendingSpecimen.run`)."""
    specimen = BendingSpecimen(phases, pixel, materials, **options)
    return specimen.run(deflection, steps, staggered_tol=staggered_tol,
                        max_staggered=max_staggered, stop=stop)  # fmt: skip


# -- closed forms -----------------------------------------------------------------------------


def plane_modulus(young: float, poisson: float, plane: str = "strain") -> float:
    """The modulus of a beam of the plane: ``E / (1 - nu^2)`` in plane strain, ``E`` in plane
    stress."""
    if plane not in PLANES:
        raise ValueError(f"plane: one of {PLANES}")
    return float(young) / (1.0 - float(poisson) ** 2) if plane == "strain" else float(young)


def beam_stiffness(young: float, poisson: float, depth: float, span: float, *,
                   inner_span: float | None = None, plane: str = "strain",
                   shear: bool = True) -> float:  # fmt: skip
    """The stiffness ``F / delta`` per unit thickness of a sound beam of depth ``W`` in three-point
    (``inner_span`` None) or four-point bending, by Timoshenko's beam theory: ``delta = F S^3 /
    (48 E' I) + F S / (4 k G A)`` (three points; the shear correction ``k = 5/6`` of a
    rectangle) and ``delta = F a^2 (3 S - 4 a) / (12 E' I) + F a / (2 k G A)`` (four points,
    ``a = (S - S_i) / 2``, the deflection under the noses, ``F`` their total force)."""
    e = plane_modulus(young, poisson, plane)
    g = float(young) / (2.0 * (1.0 + float(poisson)))
    inertia = float(depth) ** 3 / 12.0
    area = float(depth)
    s = float(span)
    if inner_span is None:
        flex = s**3 / (48.0 * e * inertia)
        sh = s / (4.0 * (5.0 / 6.0) * g * area)
    else:
        a = 0.5 * (s - float(inner_span))
        flex = a * a * (3.0 * s - 4.0 * a) / (12.0 * e * inertia)
        sh = a / (2.0 * (5.0 / 6.0) * g * area)
    return 1.0 / (flex + (sh if shear else 0.0))


def bending_moment(force: float, span: float, inner_span: float | None = None) -> float:
    """The largest bending moment under the total force ``F`` of the noses: ``F S / 4`` (three
    points), ``F (S - S_i) / 4`` (four points)."""
    if inner_span is None:
        return float(force) * float(span) / 4.0
    return float(force) * (float(span) - float(inner_span)) / 4.0


def net_section_force(strength: float, depth: float, notch: float, span: float, *,
                      inner_span: float | None = None) -> float:  # fmt: skip
    """The force (per unit thickness) at which the elastic bending stress of the net section,
    ``6 M / (W - a)^2``, reaches the ``strength``: the breaking force of a ductile ligament, or
    of a notch that does not concentrate the stress."""
    moment = float(strength) * (float(depth) - float(notch)) ** 2 / 6.0
    lever = float(span) if inner_span is None else float(span) - float(inner_span)
    return 4.0 * moment / lever


def edge_crack_factor(ratio: float, load: str = "bending") -> float:
    """The factor ``F(a / W)`` of the stress intensity ``K_I = sigma sqrt(pi a) F(a / W)`` of an
    edge crack of depth ``a`` in a strip of depth ``W`` in pure bending (``sigma = 6 M / W^2``):
    ``1.122 - 1.40 r + 7.33 r^2 - 13.08 r^3 + 14.0 r^4`` (Tada, Paris & Irwin; within 0.2 % for
    ``r <= 0.6``); ``"three_point"``: the three-point bend specimen of span ``4 W`` (Srawley 1976;
    ASTM E399), ``K_I = F S / (W^(3/2)) f(r)``, returned as ``F(r) = f(r) / (1.5 sqrt(pi r))``
    so that the same formula holds with ``sigma = 6 M / W^2``."""
    r = float(ratio)
    if not 0.0 < r < 1.0:
        raise ValueError("ratio: the depth of the crack over that of the strip, in (0, 1)")
    if load == "bending":
        return 1.122 - 1.40 * r + 7.33 * r**2 - 13.08 * r**3 + 14.0 * r**4
    if load == "three_point":
        f = (3.0 * math.sqrt(r) * (1.99 - r * (1.0 - r) * (2.15 - 3.93 * r + 2.7 * r * r))
             / (2.0 * (1.0 + 2.0 * r) * (1.0 - r) ** 1.5))  # fmt: skip
        return f / (1.5 * math.sqrt(math.pi * r))
    raise ValueError("load: 'bending' or 'three_point'")


def lefm_force(toughness: float, young: float, poisson: float, depth: float, notch: float,
               span: float, *, inner_span: float | None = None, plane: str = "strain",
               load: str | None = None) -> float:  # fmt: skip
    """The force (per unit thickness) that breaks a beam whose notch of depth ``a`` acts as a
    crack: ``K_I = K_c``, ``K_c = sqrt(E' G_c)``, with ``K_I`` of :func:`edge_crack_factor` and
    ``sigma = 6 M / W^2`` (``load``: the factor of three-point bending of span 4 W, or of pure
    bending; by default three-point for a three-point test whose span is four depths, pure
    bending otherwise)."""
    kc = math.sqrt(plane_modulus(young, poisson, plane) * float(toughness))
    w, a = float(depth), float(notch)
    if load is None:
        load = "three_point" if inner_span is None and abs(span - 4.0 * w) < 1e-6 * w else "bending"
    stress = kc / (math.sqrt(math.pi * a) * edge_crack_factor(a / w, load))
    moment = stress * w * w / 6.0
    lever = float(span) if inner_span is None else float(span) - float(inner_span)
    return 4.0 * moment / lever


def rilem_fracture_energy(deflection, force, ligament: float, *, weight: float = 0.0) -> float:
    """The fracture energy of a notched beam broken in three-point bending by the
    recommendation of RILEM (1985): ``G_F = (W_0 + m g delta_0) / A_lig``, ``W_0`` the work of
    the ``force`` along the ``deflection`` (trapezoids, the whole path until the beam is
    broken), ``m g`` the ``weight`` of the beam between the supports (and of the parts of the
    loading that follow it), ``delta_0`` the last deflection and ``A_lig`` the area of the
    ``ligament`` (its depth times the thickness), in consistent units: N, mm and mm² give
    N/mm."""
    d = np.asarray(deflection, dtype=float)
    f = np.asarray(force, dtype=float)
    if d.ndim != 1 or d.shape != f.shape or d.size < 2:
        raise ValueError("deflection and force: two curves of one length, two points at least")
    if not (math.isfinite(ligament) and ligament > 0):
        raise ValueError("ligament: a positive area")
    if not (math.isfinite(weight) and weight >= 0):
        raise ValueError("weight: a positive or zero force")
    work = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(d)))
    return (work + float(weight) * float(d[-1])) / float(ligament)


def notch_exponent(opening: float) -> float:
    """The exponent ``lambda`` of the stress ``r^(lambda - 1)`` at the root of a sharp V-notch of
    opening angle ``opening`` (degrees) under mode I: the root in ``[1/2, 1]`` of ``sin(2 lambda
    alpha) + lambda sin(2 alpha) = 0``, ``2 alpha = 360 - opening`` the angle of the material
    (Williams 1952): 1/2 for a crack (0 degrees), 0.5445 at 90 degrees, 1 for a flat face (180
    degrees)."""
    w = float(opening)
    if not 0.0 <= w <= 180.0:
        raise ValueError("opening: an angle in [0, 180] degrees")
    if w == 0.0:
        return 0.5
    if w == 180.0:
        return 1.0
    two_alpha = math.radians(360.0 - w)

    def f(lam):
        return math.sin(lam * two_alpha) + lam * math.sin(two_alpha)

    return float(brentq(f, 0.5 - 1e-12, 1.0 - 1e-12)) if f(0.5) * f(1.0 - 1e-12) < 0 else 1.0
