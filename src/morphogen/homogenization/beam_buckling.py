"""The buckling of beams, columns and tubes whose structure is periodic along their axis, from
one cell: as a whole, sideways or twisting, and in their walls.

The resultants ``(N, M1, M2, M3)`` of a beam (:mod:`~morphogen.homogenization.beam_sections`:
the axial force, the torque, the two bending moments) load its cell. Its periodic linear
solution is the prestress ``σ⁰`` of its linear buckling, whose geometric stiffness is ``δ_ij ∫
∇N_a · σ⁰ ∇N_b dV`` (:func:`~morphogen.homogenization.bifurcation.initial_stress_matrix`). The
modes of an infinite beam are Bloch waves along its axis, ``u(x + n L) = u(x) exp(i k n L)``, its
other faces free. At each wave number ``k`` the load factors ``λ`` of ``(K + λ K_G) φ = 0`` are
the inverses of the largest eigenvalues of ``-K_G φ = μ K φ``.

**Half waves.** A mode is told by its half wave ``h = π / k``, at least the length of the cell (the
shorter waves are among the modes of the longer ones, ``k`` being known to ``2π / L``). A column of
height ``H`` bends or twists as a whole in the half wave ``c H`` set by its ends (:data:`ENDS`):
``H`` hinged at both, ``H / 2`` clamped at both, ``2 H`` free at its top. Its load
(:meth:`BeamBuckling.critical`) is the least of two: that of the modes as a whole of half waves
up to ``c H``, and that of its walls at any wave, for their folds are shorter than the column and
hardly feel its ends. The ends hold the walls beside them and the number of folds is whole: the
load of a column of few layers is somewhat above this one.

**What gives way.** Each mode is split into the motion of its sections as rigid plates (three
translations, three rotations) and the rest. Where the first holds more than half of the squared
displacement (:data:`RIGID_SHARE`), the beam gives way as a whole: it bends sideways
(``"bending"``), twists (``"torsion"``) or shortens (``"axial"``); otherwise its walls do
(``"local"``).

**Beside the closed forms.** The homogenized beam, with its bending and its transverse shear
stiffness, buckles in a half wave ``h`` under ``1 / P = 1 / P_E + 1 / S``, ``P_E = π² EI / h²``
(Engesser 1889; :meth:`BeamBuckling.homogenized`, with the couplings of the section). It is the
limit of the cell for long half waves. A lattice tube is soft in shear: Euler's load ``P_E`` is
then far too high for short columns, Engesser's too low (in waves of a few layers the parts of the
section along the axis bend by themselves, as the faces of a sandwich do), and the cell gives the
load between them. A tube soft in torsion twists under an axial force, at a load near ``GJ A / I_p``
at any height, before it bends when it is short.

**Tubes of equal sectors.** When the cell repeats ``symmetry`` times around its axis, its modes are
waves around it too, ``u(R x) = exp(2π i m / symmetry) R u(x)``, ``m`` from 0 to ``symmetry - 1``
(``R`` the turn of one sector): each is solved alone, with the unknowns of one sector, and the modes
of all are gathered. They are those of the whole cell, much sooner.

The analysis is linear: small strains before the beam gives way, an elastic solid, a perfect shape.
The load at which the cell yields is that of its limit analysis
(:mod:`~morphogen.homogenization.limit_analysis`, kind ``"beam"``, or for a wrapped tube that of the
cell of the plane); :meth:`BeamBuckling.crossing`
gives the height above which the beam buckles before it, and
:mod:`~morphogen.homogenization.column_collapse` what happens between the two and after.

References: F. Engesser, Z. Archit. Ing.-Ver. Hannover 35 (1889) 455 (not read); Z. P. Bažant, J.
Appl. Mech. 38 (1971) 919 (the strain measure behind the formulas of Engesser and Haringx; not
read); G. Geymonat, S. Müller, N. Triantafyllidis, Arch. Ration. Mech. Anal. 122 (1993) 231. Theory
notes: §519.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigs
from scipy.spatial import cKDTree

from morphogen._sparse import spd_lu
from morphogen.homogenization.beam_sections import GENERALIZED, BeamProblem
from morphogen.homogenization.bloch import (
    _bloch_map,
    _bloch_operator,
    _factor_bytes,
    _hermitian,
    _over_wavevectors,
    _start,
)
from morphogen.homogenization.fe import periodic_map
from morphogen.homogenization.materials import Material
from morphogen.homogenization.plate_buckling import SMALL_STRAIN
from morphogen.mesh.tetra import TetMesh

__all__ = ["ENDS", "KINDS", "RIGID_SHARE", "BeamBuckling", "beam_buckling", "end_factor"]

log = logging.getLogger(__name__)

#: The half wave of a column over its height, by its ends: hinged at both, clamped at both (the
#: sections at the ends neither move sideways nor turn), clamped at the foot and free at the top
ENDS = {"pinned": 1.0, "clamped": 0.5, "free": 2.0}
#: What gives way in a mode (see the module)
KINDS = ("bending", "torsion", "axial", "local")
#: The longest half waves of a cell over the size of its section: beyond, the energy of a bent beam,
#: in ``k^4``, is lost in the rounding of that of its section, and the homogenized beam is exact
LONGEST = 200.0
#: The relative accuracy asked of the load factors
TOLERANCE = 1e-7
#: The share of the squared displacement of a mode in the rigid motions of its sections from which
#: the beam gives way as a whole
RIGID_SHARE = 0.5


def end_factor(ends) -> float:
    """The half wave of a column over its height: a name of :data:`ENDS`, or a positive number
    (0.699 for a column clamped at one end and hinged at the other)."""
    if isinstance(ends, str):
        if ends not in ENDS:
            raise ValueError(f"ends: one of {list(ENDS)} or a positive number, got {ends!r}")
        return ENDS[ends]
    value = float(ends)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError("ends: a positive number, the half wave over the height")
    return value


@dataclass
class BeamBuckling:
    """The linear buckling of a beam from its cell (:func:`beam_buckling`; see the module): at
    each of the ``half_waves`` (increasing) the lowest load ``factors`` (half waves x modes,
    increasing; NaN where fewer modes buckle), what gives way (``kinds``, of :data:`KINDS`) and
    the ``shares`` of the rigid motions of the sections; the ``resultants`` ``(N, M1, M2, M3)`` of a
    factor of 1 and the generalized ``strains`` that they give; the ``stiffness`` of the
    homogenized beam (6 x 6, Timoshenko's), the ``length`` of the cell, the largest elastic
    ``strain`` of the cell under a factor of 1, and, for a cell of equal sectors, the numbers of
    waves ``around`` its axis of each mode."""

    half_waves: np.ndarray
    factors: np.ndarray
    kinds: np.ndarray
    shares: np.ndarray
    resultants: np.ndarray
    strains: np.ndarray
    stiffness: np.ndarray
    length: float
    strain: float = float("nan")
    around: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    def branch(self, kind: str) -> np.ndarray:
        """The lowest factor of each half wave among the modes of a ``kind`` (``"bending"``...),
        or of ``"global"`` ones (all but the local); NaN where none was computed: it is then
        above all those that were."""
        if kind != "global" and kind not in KINDS:
            raise ValueError(f"kind: 'global' or one of {list(KINDS)}")
        kept = self.kinds != "local" if kind == "global" else self.kinds == kind
        found = np.where(kept & np.isfinite(self.factors), self.factors, np.inf).min(axis=1)
        return np.where(np.isfinite(found), found, np.nan)

    def _envelope(self, h: float, values: np.ndarray) -> float:
        """The least of ``values`` over the half waves up to ``h``, that at ``h`` itself
        interpolated in the logarithms; infinite where none buckles."""
        if not h >= self.half_waves[0] * (1.0 - 1e-9):
            raise ValueError(
                f"a half wave of {h:.4g}: shorter than the shortest computed, "
                f"{self.half_waves[0]:.4g} (the cell is {self.length:.4g} long)"
            )
        if h > self.half_waves[-1] * (1.0 + 1e-9):
            raise ValueError(
                f"a half wave of {h:.4g}: longer than the longest computed, "
                f"{self.half_waves[-1]:.4g} (half_waves)"
            )
        known = np.isfinite(values)
        if not known.any():
            return math.inf
        x, y = np.log(self.half_waves[known]), np.log(values[known])
        below = y[x <= math.log(h) + 1e-12]
        at = float(np.interp(math.log(h), x, y)) if math.log(h) >= x[0] - 1e-12 else math.inf
        return math.exp(min(at, float(below.min()) if below.size else math.inf))

    def critical(self, height: float, ends="clamped", kind: str | None = None) -> float:
        """The load factor at which a column of ``height`` between its ``ends``
        (:func:`end_factor`) gives way, in any mode or in those of one ``kind`` (:meth:`branch`):
        the least over the half waves that it admits as a whole, over all of them for its walls."""
        if kind is None:
            return min(self.critical(height, ends, one) for one in ("global", "local"))
        values, h = self.branch(kind), end_factor(ends) * float(height)
        return self._envelope(h, values) if kind != "local" else self.walls()

    def walls(self) -> float:
        """The load factor at which the walls give way in a tall beam (infinite: in none of the
        modes computed)."""
        values = self.branch("local")
        known = np.isfinite(values)
        return float(values[known].min()) if known.any() else math.inf

    def gives_way(self, height: float, ends="clamped") -> str:
        """What gives way first in a column of ``height``: a name of :data:`KINDS`."""
        load = {kind: self.critical(height, ends, kind) for kind in KINDS}
        return min(load, key=load.get)

    def heights(self, ends="clamped") -> tuple[float, float]:
        """The shortest and the tallest columns that the half waves cover."""
        c = end_factor(ends)
        return float(self.half_waves[0] / c), float(self.half_waves[-1] / c)

    def crossing(self, factor: float, ends="clamped") -> float:
        """The height above which a column buckles at a load factor below ``factor``, such as the
        limit load of its cell: 0 when it does at every height (its walls give way, or the shortest
        column computed), infinite when it does at none of those computed."""
        factor = float(factor)
        if self.walls() < factor:
            return 0.0
        values = self.branch("global")
        known = np.isfinite(values)
        h, values = self.half_waves[known], values[known]
        under = np.flatnonzero(values < factor)
        if not under.size:
            return math.inf
        j = int(under[0])
        if j == 0:
            return 0.0
        x, y = np.log(h[j - 1 : j + 1]), np.log(values[j - 1 : j + 1])
        t = (y[0] - math.log(factor)) / (y[0] - y[1])
        return math.exp(float(x[0] + t * (x[1] - x[0]))) / end_factor(ends)

    # -- the homogenized beam -----------------------------------------------------------------

    def _axial(self) -> float:
        """The axial force of a factor of 1, positive in compression."""
        force = -float(self.resultants[0])
        if not force > 0.0 or np.any(self.resultants[1:]):
            raise ValueError("the closed forms: a beam under an axial compression alone")
        return force

    def homogenized(self, half_waves=None, *, shear: bool = True) -> np.ndarray:
        """The load factors at which the homogenized beam bends sideways in the ``half_waves``
        (those of the cell by default): Engesser's formula, with the couplings of the section;
        ``shear=False``: rigid in shear, Euler's load."""
        force = self._axial()
        h = self.half_waves if half_waves is None else np.atleast_1d(np.asarray(half_waves, float))
        compliance = np.linalg.inv(self.stiffness)
        # a wave of moments (M2, M3) under the forces (Q2, Q3): M2' = Q3, M3' = -Q2
        turn = np.array([[0.0, 1.0], [-1.0, 0.0]])
        bend = turn.T @ compliance[4:, 4:] @ turn
        slide = compliance[1:3, 1:3] if shear else np.zeros((2, 2))
        out = []
        for k in math.pi / h:
            # the deflection of a unit transverse load of wave number k: 1 / (k^2 P)
            soft = np.linalg.eigvalsh(bend / k**2 + slide)[-1]
            out.append(1.0 / (soft * force))
        return np.array(out)

    def summary(self, height: float | None = None, ends="clamped") -> dict:
        """The stiffness of the beam, its half waves and lowest factors, and for a ``height`` the
        load factor, what gives way, and the loads of Euler and of Engesser over it."""
        out = {
            "length of the cell": self.length,
            "resultants": dict(zip(GENERALIZED, self.resultants.tolist(), strict=True)),
            "half_waves": self.half_waves.tolist(),
            "factors": self.factors[:, 0].tolist(),
            "kinds": self.kinds[:, 0].tolist(),
        }
        if height is not None:
            load = self.critical(height, ends)
            out.update({"height": float(height), "ends": ends, "critical": load,
                        "gives_way": self.gives_way(height, ends)})  # fmt: skip
            if self.resultants[0] < 0.0 and not np.any(self.resultants[1:]):
                h = end_factor(ends) * float(height)
                out["euler"] = float(self.homogenized(h, shear=False)[0])
                out["engesser"] = float(self.homogenized(h)[0])
        return out

    def plot(self, ax=None, *, ends="clamped", scale: float = 1.0, limit: float | None = None,
             xlabel: str = "height", ylabel: str = "load"):  # fmt: skip
        """Draw the lowest factors (times ``scale``) against the height of the column: those of
        the cell, by what gives way, the loads of Euler and of Engesser under an axial force, and
        the ``limit`` load of the cell if given (matplotlib, without pyplot); returns the axes."""
        if ax is None:
            from morphogen.viz.figures import _figure

            ax = _figure(5.5, 4.0).subplots()
        x = self.half_waves / end_factor(ends)
        for kind, mark, label in (("global", "o", "as a whole"), ("local", "s", "its walls")):
            values = self.branch(kind)
            if np.isfinite(values).any():
                ax.loglog(x, scale * values, marker=mark, ms=3.5, lw=1.2, label=label)
        if self.resultants[0] < 0.0 and not np.any(self.resultants[1:]):
            ax.loglog(x, scale * self.homogenized(shear=False), "k:", lw=0.9, label="Euler")
            ax.loglog(x, scale * self.homogenized(), "k--", lw=0.9, label="Engesser")
        if limit is not None:
            ax.axhline(scale * limit, color="0.5", lw=0.9, label="limit load")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8)
        return ax


def _section_motions(mesh: TetMesh, solid: np.ndarray, axis: int):
    """At the centroids of the solid elements: the interpolation from the nodes (elements x
    nodes), their volumes, their positions along the axis, and the six motions of the sections
    as rigid plates (elements x 3 x 6), about the centre of the volume: the translations, the
    twist and the two tilts."""
    el = mesh.elements[solid]
    vol = np.abs(mesh.volumes())[solid]
    corners = mesh.nodes[el[:, :4]].mean(axis=1)
    weights = np.full(4, 0.25) if el.shape[1] == 4 else np.r_[np.full(4, -0.125), np.full(6, 0.25)]
    rows = np.repeat(np.arange(len(el)), el.shape[1])
    at = sp.csr_matrix((np.tile(weights, len(el)), (rows, el.ravel())),
                       shape=(len(el), mesh.n_nodes))  # fmt: skip
    a, b, c = axis, (axis + 1) % 3, (axis + 2) % 3
    y = corners[:, b] - vol @ corners[:, b] / vol.sum()
    z = corners[:, c] - vol @ corners[:, c] / vol.sum()
    fields = np.zeros((len(el), 3, 6))
    fields[:, a, 0] = fields[:, b, 1] = fields[:, c, 2] = 1.0
    fields[:, b, 3], fields[:, c, 3] = -z, y
    fields[:, a, 4], fields[:, a, 5] = z, -y
    return at, vol, corners[:, a], fields


#: The kind of each of the six rigid motions of the sections (:func:`_section_motions`)
_MOTIONS = ("axial", "bending", "bending", "torsion", "bending", "bending")


def _kind(u: np.ndarray, k: float, motions) -> tuple[str, float]:
    """What gives way in the mode ``u`` (n x 3, complex) of wave number ``k``, and the share of
    its squared displacement in the rigid motions of its sections."""
    at, vol, x, fields = motions
    values = (at @ u) * np.exp(-1j * k * x)[:, None]
    root = np.sqrt(vol)
    f = (root[:, None, None] * fields).reshape(-1, 6)
    v = (root[:, None] * values).ravel()
    total = float(np.vdot(v, v).real)
    lengths = np.linalg.norm(f, axis=0)
    f = f / np.where(lengths > 0.0, lengths, 1.0)
    c, *_ = np.linalg.lstsq(f.astype(complex), v, rcond=None)
    held = f @ c
    share = float(np.vdot(held, held).real) / total if total > 0.0 else 0.0
    if share < RIGID_SHARE:
        return "local", share
    parts = dict.fromkeys(("bending", "torsion", "axial"), 0.0)
    for j, name in enumerate(_MOTIONS):
        parts[name] += abs(c[j]) ** 2
    return max(parts, key=parts.get), share


def _sectors(nodes: np.ndarray, centre: np.ndarray, axis: int, count: int) -> np.ndarray:
    """The orbits of the nodes under the turns of ``1 / count`` of a circle about the axis through
    ``centre``: the images of a node of each orbit (count x orbits), or a ValueError."""
    b, c = (axis + 1) % 3, (axis + 2) % 3
    angle = 2.0 * math.pi / count
    p = nodes - centre
    size = float(np.ptp(nodes, axis=0).max())
    if np.hypot(p[:, b], p[:, c]).min() < 1e-6 * size:
        raise ValueError("symmetry: a hollow section, without nodes on its axis")
    turned = p.copy()
    turned[:, b] = math.cos(angle) * p[:, b] - math.sin(angle) * p[:, c]
    turned[:, c] = math.sin(angle) * p[:, b] + math.cos(angle) * p[:, c]
    far, image = cKDTree(p).query(turned)
    if far.max() > 1e-6 * size or np.unique(image).size != len(p):
        raise ValueError(f"symmetry: the nodes of the mesh do not repeat {count} times around the "
                         "axis of its box")  # fmt: skip
    chain = [np.arange(len(p))]
    for _ in range(count - 1):
        chain.append(image[chain[-1]])
    chain = np.array(chain)
    return chain[:, chain.min(axis=0) == np.arange(len(p))]


def _wave_around(orbits: np.ndarray, n: int, axis: int, m: int) -> sp.csr_matrix:
    """The displacements of ``n`` nodes (3 per node) from those of one node per orbit, in a wave of
    number ``m`` around the axis."""
    b, c = (axis + 1) % 3, (axis + 2) % 3
    count, size = orbits.shape
    rows, cols, vals = [], [], []
    for j, nodes in enumerate(orbits):
        angle = 2.0 * math.pi * j / count
        phase = np.exp(1j * m * angle)
        turn = {(axis, axis): 1.0, (b, b): math.cos(angle), (c, c): math.cos(angle),
                (b, c): -math.sin(angle), (c, b): math.sin(angle)}  # fmt: skip
        for (row, col), value in turn.items():
            rows.append(3 * nodes + row)
            cols.append(3 * np.arange(size) + col)
            vals.append(np.full(size, phase * value))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(3 * n, 3 * size))  # fmt: skip


def _check_sectors(stiffness, t, sectors) -> None:
    """The elements repeat around the axis as the nodes do: the forces of a wave that repeats (m =
    0) repeat, those of an equal one do not work in the next wave."""
    across = sp.kron(t, sp.identity(3), format="csr")
    first, second = sectors[0], sectors[1]
    wave = first @ np.random.default_rng(0).standard_normal(first.shape[1])
    forces = across.T @ (stiffness @ (across @ wave))
    other = second.getH() @ forces
    if np.linalg.norm(other) > 1e-6 * np.linalg.norm(first.getH() @ forces):
        raise ValueError("symmetry: the elements of the mesh do not repeat around its axis as its "
                         "nodes do")  # fmt: skip


def _modes_at(data: dict, kvec) -> tuple[tuple, float]:
    """The lowest load factors of the Bloch modes of the cell of a beam at a wave vector, what
    gives way in each, the shares of the rigid motions, the waves around the axis, and the bytes of
    a factorization."""
    bloch = _bloch_operator(data["t"], data["periods"], kvec, 3)
    modes, found, nbytes = data["modes"], [], 0.0
    for m, wave in enumerate(data["sectors"]):
        tn = bloch if wave is None else bloch @ wave
        kc = _hermitian(tn.getH() @ data["stiffness"] @ tn)
        gc = _hermitian(tn.getH() @ data["geometric"] @ tn)
        lu = spd_lu(kc)
        nbytes = max(nbytes, _factor_bytes(lu))
        inverse = LinearOperator(kc.shape, matvec=lu.solve, dtype=complex)
        count = min(modes + 2, kc.shape[0] - 2)
        ncv = min(kc.shape[0], max(4 * count + 1, 40))
        mu, x = eigs(-gc, count, M=kc, Minv=inverse, which="LR", ncv=ncv,
                     v0=_start(kc.shape[0]), tol=TOLERANCE)  # fmt: skip
        mu = mu.real
        floor = 1e-10 * max(float(np.abs(mu).max()), 1e-300)
        for i in np.argsort(-mu)[:modes]:
            if mu[i] > floor:
                found.append((1.0 / mu[i], min(m, len(data["sectors"]) - m), tn @ x[:, i]))
    found = sorted(found, key=lambda one: one[0])[:modes]
    factors, shares = np.full(modes, np.nan), np.full(modes, np.nan)
    kinds, around = np.full(modes, "", dtype="<U8"), np.full(modes, -1, dtype=np.int64)
    for j, (factor, m, u) in enumerate(found):
        factors[j], around[j] = factor, m
        kinds[j], shares[j] = _kind(np.asarray(u).reshape(-1, 3), float(kvec[data["axis"]]),
                                    data["motions"])  # fmt: skip
    return (factors, kinds, shares, around), nbytes


def _loading(resultants) -> np.ndarray:
    """The four resultants of a beam from one value (the axial force) or four."""
    values = np.asarray(resultants, dtype=float).reshape(-1)
    if values.size not in (1, 4) or not np.all(np.isfinite(values)) or not np.any(values):
        raise ValueError("resultants: the axial force N (compression: negative), or N, M1, M2, M3")
    return np.r_[values, np.zeros(4 - values.size)]


def _half_waves(half_waves, points: int, length: float, size: float) -> np.ndarray:
    """The half waves, increasing: those given, or ``points`` of them evenly spaced in their
    logarithms from the length of the cell to ten times the size of the section."""
    if half_waves is None:
        if int(points) < 2:
            raise ValueError("points: two half waves at least")
        return np.geomspace(length, max(10.0 * size, 10.0 * length), int(points))
    out = np.unique(np.atleast_1d(np.asarray(half_waves, dtype=float)))
    if not out.size or not np.all(np.isfinite(out)) or out[0] < length * (1.0 - 1e-9):
        raise ValueError(f"half_waves: of the length of the cell at least ({length:.4g}); the "
                         "modes of shorter waves are among those of the longer ones")  # fmt: skip
    if out[-1] > LONGEST * size:
        raise ValueError(f"half_waves: {LONGEST:g} times the size of the section at most "
                         f"({LONGEST * size:.4g}); the homogenized beam gives the longer ones "
                         "(BeamBuckling.homogenized)")  # fmt: skip
    return out


def beam_buckling(mesh: TetMesh, materials: dict[int, Material], resultants=-1.0, half_waves=None,
                  *, axis: int = 0, modes: int = 4, points: int = 16, order: int = 2,
                  symmetry: int = 1, reference=None, **options) -> BeamBuckling:  # fmt: skip
    """The linear buckling of a beam periodic along ``axis`` under load factors times the
    ``resultants``: the axial force ``N`` (negative in compression; ``-1`` by default: the factors
    are then the loads), or ``(N, M1, M2, M3)`` with the torque and the bending moments of
    :mod:`~morphogen.homogenization.beam_sections`. ``mesh``: the cell of the beam, its ends
    matching (a :class:`~morphogen.mesh.tetra.TetMesh` of its box; for a tube of wrapped cells,
    :meth:`~morphogen.models.tubes.TubeStructure.cell_mesh`). ``half_waves``: those of the modes,
    from the length of the cell on (None: ``points`` of them, up to ten times the size of the
    section); ``modes``: the lowest modes kept at each; ``order``: 1 or 2, that of the elements
    (4-node tetrahedra are far too stiff in bending: the factors are then too high);
    ``symmetry``: how many times the mesh repeats around the axis of its box (that of a tube of
    wrapped cells: the cells ``around`` it), for a hollow section, its waves solved one by one;
    ``reference``, ``options``: those of
    :class:`~morphogen.homogenization.beam_sections.BeamProblem`. See the module for the height of
    a column and what gives way."""
    from morphogen.homogenization.bifurcation import initial_stress_matrix, largest_strain

    loads = _loading(resultants)
    if not isinstance(mesh, TetMesh):
        raise TypeError("beam_buckling: the cell of a beam (a TetMesh)")
    if int(order) not in (1, 2):
        raise ValueError("order: 1 or 2")
    if int(modes) < 1:
        raise ValueError("beam_buckling: one mode at least")
    mesh = mesh.quadratic() if int(order) == 2 else mesh.linear()
    # one cell of a beam is short: its factorization costs less than iterations on thin walls
    problem = BeamProblem(mesh, materials, axis=axis, reference=reference,
                          **{"solver": "direct", **options})  # fmt: skip
    if problem.empty:
        raise ValueError("beam_buckling: no material in the cell")
    if not problem._connected():
        raise ValueError("beam_buckling: the material of the cell in one piece")
    a = problem.axis
    stiffness, sectors = problem._stiffness().tocsr(), [None]
    if int(symmetry) < 1:
        raise ValueError("symmetry: one sector at least")
    sides = np.delete(problem.upper - problem.lower, a)
    waves = _half_waves(half_waves, points, problem.length, float(sides.max()))
    strains = np.linalg.solve(problem.stiffness(), loads)
    # the displacements themselves, of degree 2 at most: those of the theory of beams are exact on
    # the straight elements of order 2, and the strain of an axial force on any
    u = problem.unit_displacements() @ strains
    geometric = initial_stress_matrix(problem, u).tocsr()
    solid = np.asarray(problem.mat) >= 0
    t, periods = _bloch_map(problem.mesh, (a,))
    if int(symmetry) > 1:
        masters = periodic_map(problem.mesh, (a,))[1]
        orbits = _sectors(problem.mesh.nodes[masters], 0.5 * (problem.lower + problem.upper), a,
                          int(symmetry))  # fmt: skip
        sectors = [_wave_around(orbits, len(masters), a, m) for m in range(int(symmetry))]
        _check_sectors(stiffness, t, sectors)
    data = {"stiffness": stiffness, "geometric": geometric, "t": t,
            "periods": periods, "modes": int(modes), "axis": a, "sectors": sectors,
            "motions": _section_motions(problem.mesh, solid, a)}  # fmt: skip
    ks = np.zeros((len(waves), 3))
    ks[:, a] = math.pi / waves
    rows = _over_wavevectors(_modes_at, data, ks)
    factors, kinds, shares, around = (np.array([row[j] for row in rows]) for j in range(4))
    strain = largest_strain(problem, u)
    lowest = float(np.nanmin(factors)) if np.any(np.isfinite(factors)) else math.nan
    if lowest * strain > SMALL_STRAIN:
        log.warning(
            "beam_buckling: its lowest load factor, %.4g, strains the cell by %.3g, beyond the "
            "small strains of the linear buckling (%g): the beam yields first",
            lowest, lowest * strain, SMALL_STRAIN)  # fmt: skip
    return BeamBuckling(waves, factors, kinds, shares, loads, strains, problem.timoshenko(),
                        problem.length, strain, around if int(symmetry) > 1 else None,
                        {"nodes": problem.mesh.n_nodes, "elements": problem.mesh.n_elements}
                        )  # fmt: skip
