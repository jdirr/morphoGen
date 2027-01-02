"""Geometrically nonlinear frames of struts: large rotations, buckling and what follows it,
along paths of prescribed displacements (theory.md §350).

**The beams** are those of :mod:`morphogen.lattices.buckling`: each strut cut into Timoshenko
beams of circular section after its stiffened ends at its joints (:func:`mesh_frame`).

**Kinematics** (corotational: Crisfield 1990; Battini and Pacoste 2002). Each node carries
its position ``x = X + u`` and a rotation ``R`` (from the initial configuration). A beam of
initial length ``L₀`` and axes ``E₀`` (along it, then two across) follows a frame ``Rr``:
its first axis along the chord of its ends, ``r₁ = (x₂ - x₁) / l``, its third normal to
``r₁`` and to the mean ``q`` of the second axes of its ends, ``R₁ e₂`` and ``R₂ e₂``. The
rotations of the ends from that frame, ``R̄ᵢ = Rrᵀ Rᵢ E₀``, are small when the strains are:
their vectors ``θ̄ᵢ`` (twist along the beam, bending about its two other axes) and the
stretch ``l - L₀`` are its natural deformations, whose energy is that of the linear beam,

    W = EA (l - L₀)² / 2L₀ + GJ (θ̄₂ₓ - θ̄₁ₓ)² / 2L₀
        + Σ_(y, z) EI ((4 + φ)(θ̄₁² + θ̄₂²) + 2 (2 - φ) θ̄₁ θ̄₂) / 2L₀ (1 + φ),

``φ = 12 EI / κGA L₀²`` (0 for Euler-Bernoulli beams). Rigid motions leave it unchanged,
however large; the large rotations are those of the frames.

**Forces and tangent.** The nodal forces and the tangent stiffness of a beam are the
gradient and the Hessian of its energy with respect to its twelve degrees of freedom: the
translations of its ends and the rotations of their frames, ``Rᵢ ← exp(δωᵢ) Rᵢ`` (spins in
the global axes). They are taken by central differences of the energy, steps of 10⁻⁴ of
the length of the beam and 10⁻⁴ rad: the energy is smooth, the errors are of the order of
10⁻⁸ of the stiffness, and the tangent is symmetric (the Hessian of the energy in the chart
of the spins at the current state, in which Newton's corrections are taken).

**Joints.** The struts meeting at a node share its rotation (rigid joints, their stiffened
ends as the joints of :func:`mesh_frame` say), or, at pinned nodes, each keeps its own:
the pins hold the translations only. A strut pinned at both ends would spin freely about its
axis: a spring of 10⁻³ of its torsional stiffness holds the spin of the frame of one of its
beams, measured from its initial second axis carried by the least rotation of its initial
axis onto its chord (no moment in bending, however large).

**Paths.** Some components of the displacements are held (``fixed``), others driven in
proportion to a factor ``λ`` (``driven``; :meth:`NonlinearFrame.components` reads them from
lattice conditions). Each step of ``λ`` starts from the linear response of the last tangent
to the increments of the driven components (a predictor), then takes Newton's corrections
that lower the energy (those of ``K + μ I`` for the least ``μ`` when ``K`` is not positive
definite) along a line search on it, so that the path stays on stable equilibria: started
from the last state with the driven nodes moved alone, plain Newton found the unstable
branches of an imperfect column. A step that does not converge is halved, and steps grow
back after easy ones; the reactions of the driven components are the forces of the path.
An imperfect frame starts from its nodes moved by buckling modes
(:meth:`NonlinearFrame.imperfect`, :meth:`NonlinearFrame.buckling_modes`): ``Σ β αⁱ φᵢ``.

**Rupture.** With a ``rupture`` strain, a beam whose surface reaches it in tension (its
stretch over its length and its curvature at its more bent end times its radius,
:meth:`NonlinearFrame.surface_strains`) breaks after a step: it keeps a ``residual`` of its
stiffnesses, and the frame finds its equilibrium again at the same displacements, until no
other beam breaks (a cascade); a strut cut by one broken beam unloads the others.

**Prestress.** :meth:`NonlinearFrame.prestrain` gives struts another length at rest: cables
shortened after the lattice is made, struts that grow or shrink (theory.md §503). A path then
starts from the equilibrium of the frame so stretched, its driven components held.

**In time.** :meth:`NonlinearFrame.march` drives the frame by a function of the time, its solid
relaxing (a Prony series): the forces of the beams follow their small natural deformations
with the memory of the solid, in the large rotations of the frame (theory.md §419).

The strains of its struts, the rotations of its nodes and the deflections of its struts are
measured as Latture et al. (2018) measure theirs (:func:`strut_strains`,
:func:`node_rotations`, :func:`deflection`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numba import njit, prange
from scipy.spatial.transform import Rotation

from morphogen._sparse import spd_lu
from morphogen.lattices.analysis import local_axes
from morphogen.lattices.buckling import StrutFrame, mesh_frame, section_stiffness
from morphogen.lattices.joints import END_FRACTION, PENALTY_FACTOR

#: The relative steps of the differences: of the length of a beam, and in radians
STEP = 1e-4
#: The springs against the spin of the struts pinned at both ends, a share of ``GJ / L``
PIN_SPRING = 1e-3
#: The round-off of the positions of the nodes, a share of the size of the frame: over a beam
#: it is a force (``EA / L`` times it) below which the residual does not fall, and an energy
#: (the forces times it) below which the line search sees nothing
NOISE = 1e-15
#: The joints of the nonlinear frames: those of :func:`mesh_frame`, and pins
JOINTS = ("penalized", "rigid", "none", "pinned")


def _rotations(vectors) -> np.ndarray:
    """The rotation matrices of rotation vectors (rows)."""
    return Rotation.from_rotvec(np.asarray(vectors, dtype=float).reshape(-1, 3)).as_matrix()


def _vectors(matrices) -> np.ndarray:
    """The rotation vectors of rotation matrices."""
    return Rotation.from_matrix(np.asarray(matrices, dtype=float).reshape(-1, 3, 3)).as_rotvec()


def natural(x1, x2, r1, r2, axes, length):
    """The natural deformations of beams (see the module): their stretches ``l - L₀`` and
    the rotation vectors of their ends from their frames (k x 3 each), from the positions
    of their ends, their rotations (k x 3 x 3) and their initial ``axes`` (k x 3 x 3, rows
    along, across, across) and lengths; and the spin of their frames about their axes, from
    their initial second axes carried by the least rotation of their initial axes onto
    their chords (zero in any bending)."""
    d = x2 - x1
    ln = np.linalg.norm(d, axis=1)
    e1 = d / ln[:, None]
    e2 = axes[:, 1]
    q = 0.5 * (np.einsum("kij,kj->ki", r1, e2) + np.einsum("kij,kj->ki", r2, e2))
    e3 = np.cross(e1, q)
    e3 /= np.linalg.norm(e3, axis=1)[:, None]
    frame = np.stack([e1, np.cross(e3, e1), e3], axis=1)  # rows: the axes of the frame
    start = np.einsum("kab,kbc,kdc->kad", frame, r1, axes)  # R̄ = Rrᵀ R E₀ (in its axes)
    end = np.einsum("kab,kbc,kdc->kad", frame, r2, axes)
    # the spin: the initial second axis carried by the least rotation from e₁⁰ to e₁
    e10 = axes[:, 0]
    c = np.einsum("ki,ki->k", e10, e1)
    k = np.cross(e10, e1)
    carried = (e2 * c[:, None] + np.cross(k, e2) + k * (np.einsum("ki,ki->k", k, e2)
               / (1.0 + c))[:, None])  # Rodrigues, the axis k unnormalized  # fmt: skip
    spin = np.arctan2(np.einsum("ki,ki->k", np.cross(carried, frame[:, 1]), e1),
                      np.einsum("ki,ki->k", carried, frame[:, 1]))  # fmt: skip
    return ln - length, _vectors(start), _vectors(end), spin


def energy(stretch, start, end, length, ea, ei, gj, phi, spin=None, hold=None):
    """The energy of beams of their natural deformations (see the module), and of the
    springs ``hold`` (per beam) against the ``spin`` of the frames of some of them."""
    w = 0.5 * ea / length * stretch**2 + 0.5 * gj / length * (end[:, 0] - start[:, 0]) ** 2
    if hold is not None:
        w = w + 0.5 * hold * spin**2
    scale = 0.5 * ei / (length * (1.0 + phi))
    for c in (1, 2):
        a, b = start[:, c], end[:, c]
        w = w + scale * ((4.0 + phi) * (a * a + b * b) + 2.0 * (2.0 - phi) * a * b)
    return w


@njit(cache=True, inline="always")
def _log(m00, m01, m02, m10, m11, m12, m20, m21, m22):  # pragma: no cover - compiled
    """The rotation vector of a rotation matrix, through its quaternion (the largest component
    first, as SciPy does)."""
    trace = m00 + m11 + m22
    if trace >= max(m00, m11, m22):
        w, x, y, z = 1.0 + trace, m21 - m12, m02 - m20, m10 - m01
    elif m00 >= m11 and m00 >= m22:
        w, x, y, z = m21 - m12, 1.0 - trace + 2.0 * m00, m10 + m01, m20 + m02
    elif m11 >= m22:
        w, x, y, z = m02 - m20, m10 + m01, 1.0 - trace + 2.0 * m11, m21 + m12
    else:
        w, x, y, z = m10 - m01, m20 + m02, m21 + m12, 1.0 - trace + 2.0 * m22
    size = np.sqrt(w * w + x * x + y * y + z * z)
    if w < 0.0:
        size = -size
    w, x, y, z = w / size, x / size, y / size, z / size
    s = np.sqrt(x * x + y * y + z * z)
    angle = 2.0 * np.arctan2(s, w)
    scale = 2.0 + angle * angle / 12.0 if angle < 1e-3 else angle / s
    return scale * x, scale * y, scale * z


@njit(cache=True, parallel=True)
def _energies(x1, x2, r1, r2, axes, length, ea, ei, gj, phi, hold, rest, h, patterns, turns,
              which, out):  # pragma: no cover - compiled  # fmt: skip
    """The energies ``out`` (beams x patterns) of the beams moved by each of the ``patterns``
    times their steps ``h`` (the rotations ``turns[which[k]]`` of the pattern ``k`` at the two
    ends): :func:`natural` and :func:`energy`, beam after beam, of their natural deformations
    from the ``rest`` ones (beams x 7: the stretch, the rotations of the two ends)."""
    for b in prange(len(length)):
        e = axes[b]
        d = np.empty(3)
        q = np.empty(3)
        f = np.empty((3, 3))
        g = np.empty((3, 3))
        theta = np.empty((2, 3))
        # the axes of the beam carried by each end, turned by each of the rotations
        carried = np.zeros((2, len(turns), 3, 3))
        for end in range(2):
            turned = r1[b] if end == 0 else r2[b]
            for i in range(3):
                for j in range(3):
                    g[i, j] = (
                        turned[i, 0] * e[j, 0] + turned[i, 1] * e[j, 1] + turned[i, 2] * e[j, 2]
                    )
            for n in range(len(turns)):
                for i in range(3):
                    for j in range(3):
                        carried[end, n, i, j] = (turns[n, i, 0] * g[0, j] + turns[n, i, 1] * g[1, j]
                                                 + turns[n, i, 2] * g[2, j])  # fmt: skip
        for k in range(len(patterns)):
            p = patterns[k]
            first, second = which[k, 0], which[k, 1]
            for i in range(3):
                d[i] = (x2[b, i] + p[6 + i] * h[b, 6 + i]) - (x1[b, i] + p[i] * h[b, i])
            ln = np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
            for i in range(3):
                f[0, i] = d[i] / ln
                q[i] = 0.5 * (carried[0, first, i, 1] + carried[1, second, i, 1])
            f[2, 0] = f[0, 1] * q[2] - f[0, 2] * q[1]
            f[2, 1] = f[0, 2] * q[0] - f[0, 0] * q[2]
            f[2, 2] = f[0, 0] * q[1] - f[0, 1] * q[0]
            size = np.sqrt(f[2, 0] ** 2 + f[2, 1] ** 2 + f[2, 2] ** 2)
            for i in range(3):
                f[2, i] /= size
            f[1, 0] = f[2, 1] * f[0, 2] - f[2, 2] * f[0, 1]
            f[1, 1] = f[2, 2] * f[0, 0] - f[2, 0] * f[0, 2]
            f[1, 2] = f[2, 0] * f[0, 1] - f[2, 1] * f[0, 0]
            for end in range(2):
                n = first if end == 0 else second
                for i in range(3):
                    for j in range(3):
                        g[i, j] = (f[i, 0] * carried[end, n, 0, j] + f[i, 1] * carried[end, n, 1, j]
                                   + f[i, 2] * carried[end, n, 2, j])  # fmt: skip
                theta[end] = _log(g[0, 0], g[0, 1], g[0, 2], g[1, 0], g[1, 1], g[1, 2],
                                  g[2, 0], g[2, 1], g[2, 2])  # fmt: skip
                for i in range(3):
                    theta[end, i] -= rest[b, 1 + 3 * end + i]
            stretch = ln - length[b] - rest[b, 0]
            w = 0.5 * ea[b] / length[b] * stretch**2
            w += 0.5 * gj[b] / length[b] * (theta[1, 0] - theta[0, 0]) ** 2
            scale = 0.5 * ei[b] / (length[b] * (1.0 + phi[b]))
            for i in (1, 2):
                s, o = theta[0, i], theta[1, i]
                w += scale * ((4.0 + phi[b]) * (s * s + o * o) + 2.0 * (2.0 - phi[b]) * s * o)
            if hold[b] != 0.0:
                # the spin: the initial second axis carried by the least rotation of the axis
                cos = e[0, 0] * f[0, 0] + e[0, 1] * f[0, 1] + e[0, 2] * f[0, 2]
                q[0] = e[0, 1] * f[0, 2] - e[0, 2] * f[0, 1]
                q[1] = e[0, 2] * f[0, 0] - e[0, 0] * f[0, 2]
                q[2] = e[0, 0] * f[0, 1] - e[0, 1] * f[0, 0]
                along = (q[0] * e[1, 0] + q[1] * e[1, 1] + q[2] * e[1, 2]) / (1.0 + cos)
                d[0] = e[1, 0] * cos + (q[1] * e[1, 2] - q[2] * e[1, 1]) + q[0] * along
                d[1] = e[1, 1] * cos + (q[2] * e[1, 0] - q[0] * e[1, 2]) + q[1] * along
                d[2] = e[1, 2] * cos + (q[0] * e[1, 1] - q[1] * e[1, 0]) + q[2] * along
                s = ((d[1] * f[1, 2] - d[2] * f[1, 1]) * f[0, 0]
                     + (d[2] * f[1, 0] - d[0] * f[1, 2]) * f[0, 1]
                     + (d[0] * f[1, 1] - d[1] * f[1, 0]) * f[0, 2])  # fmt: skip
                o = d[0] * f[1, 0] + d[1] * f[1, 1] + d[2] * f[1, 2]
                w += 0.5 * hold[b] * np.arctan2(s, o) ** 2
            out[b, k] = w


def _solved(matrix, rhs):
    """The solution of a symmetric sparse system, by its symmetric factors, or with partial pivoting
    where these lose digits (an indefinite matrix may); None if the matrix is singular."""
    try:
        x = spd_lu(matrix).solve(rhs)
        if np.linalg.norm(matrix @ x - rhs) <= 1e-8 * np.linalg.norm(rhs):
            return x
        return spla.spsolve(matrix, rhs)
    except Exception:  # a singular matrix
        return None


def _patterns():
    """The perturbations of the differences (rows of 12: ±1 on one or two degrees of
    freedom) and their roles: the base state, the ``±e_i`` and the ``±e_i ± e_j``."""
    rows = [np.zeros(12)]
    single = {}
    for i in range(12):
        for s in (1.0, -1.0):
            v = np.zeros(12)
            v[i] = s
            single[(i, s)] = len(rows)
            rows.append(v)
    double = {}
    for i in range(12):
        for j in range(i + 1, 12):
            for si in (1.0, -1.0):
                for sj in (1.0, -1.0):
                    v = np.zeros(12)
                    v[i], v[j] = si, sj
                    double[(i, j, si, sj)] = len(rows)
                    rows.append(v)
    return np.asarray(rows), single, double


PATTERNS, _SINGLE, _DOUBLE = _patterns()
#: The distinct rotations of an end among them, and those of the two ends in each
TURNS, WHICH = np.unique(np.concatenate([PATTERNS[:, 3:6], PATTERNS[:, 9:12]]), axis=0,
                         return_inverse=True)  # fmt: skip
WHICH = WHICH.reshape(2, -1).T.copy()


@dataclass
class FramePath:
    """A path of a nonlinear frame: the factors ``lam`` of its driven displacements, the
    reactions of the driven components (``force``: their sum along the driving), the
    translations (steps x nodes x 3) and the rotation vectors of the rotations (steps x
    owners x 3) of each converged step, its Newton ``iterations`` and ``info``; the
    ``times`` of a path followed in time (:meth:`NonlinearFrame.march`)."""

    lam: np.ndarray
    force: np.ndarray
    translations: np.ndarray
    rotations: np.ndarray
    iterations: np.ndarray
    info: dict = field(default_factory=dict)
    times: np.ndarray | None = None


class NonlinearFrame:
    """A frame of struts in large rotations (see the module): its beams (:func:`mesh_frame`,
    ``elements`` per strut, ``joints`` one of :data:`JOINTS` and their ``rule``, ``factor``
    and ``fraction``), ``shear`` deformations or not (``"cowper"``, ``"none"``)."""

    def __init__(self, frame: StrutFrame, elements: int = 8, *, joints: str = "rigid",
                 rule="angle", factor: float = PENALTY_FACTOR,
                 fraction: float = END_FRACTION, shear="cowper"):  # fmt: skip
        if joints not in JOINTS:
            raise ValueError(f"joints: one of {', '.join(JOINTS)}, got {joints!r}")
        if frame.links:
            raise ValueError("nonlinear frames: no rigid nodes (links)")
        self.frame = frame
        self.joints = joints
        self._elements, self._rule, self._factor, self._fraction = elements, rule, factor, fraction
        mesh = mesh_frame(frame, elements, joints="none" if joints == "pinned" else joints,
                          rule=rule, factor=factor, fraction=fraction)  # fmt: skip
        self.mesh = mesh
        ea, ei, gj, kga, _ = section_stiffness(mesh.radius, mesh.bore, mesh.young,
                                               mesh.poisson, shear)  # fmt: skip
        self.X = mesh.nodes.copy()
        self.elements = mesh.elements
        #: the natural deformations at which the beams are free of stress (beams x 7: their
        #: stretches and the rotations of their two ends), those that a relaxing solid keeps
        #: and the stretches of :meth:`prestrain`
        self.rest = np.zeros((len(mesh.elements), 7))
        self.EA, self.EI, self.GJ = ea, ei, gj
        self.kGA = kga
        self.radius = np.asarray(mesh.radius, dtype=float)
        #: the beams broken along the last path (see :meth:`path`)
        self.broken = np.zeros(len(mesh.elements), dtype=bool)
        self._sound = (ea.copy(), ei.copy(), gj.copy(), None if kga is None else kga.copy())
        self._geometry()
        # the rotations: one per node, or one per end of a beam at a pinned node
        n, m = mesh.n_nodes, len(mesh.elements)
        owner = mesh.elements.copy()
        pinned = np.zeros(n, dtype=bool)
        if joints == "pinned":
            pinned[: frame.n_nodes] = True
        ends = np.argwhere(pinned[mesh.elements])
        owner[ends[:, 0], ends[:, 1]] = n + np.arange(len(ends))
        self.owner = owner
        self.n_owners = n + len(ends)
        self.pinned_ends = len(ends)
        self.n_dofs = 3 * n + 3 * self.n_owners
        t = 3 * mesh.elements[:, :, None] + np.arange(3)
        r = 3 * n + 3 * owner[:, :, None] + np.arange(3)
        self.dofs = np.concatenate([t[:, 0], r[:, 0], t[:, 1], r[:, 1]], axis=1)  # m x 12
        used = np.zeros(self.n_owners, dtype=bool)
        used[owner.ravel()] = True
        self.unused = (3 * n + 3 * np.flatnonzero(~used)[:, None] + np.arange(3)).ravel()
        # the struts pinned at both ends spin freely about their axes: a spring on the spin of
        # the frame of one of their beams holds them
        self.hold = np.zeros(m)
        if joints == "pinned":
            first = np.array([np.flatnonzero(mesh.strut == k)[0] for k in range(frame.n_struts)])
            self.hold[first] = (
                PIN_SPRING
                * gj[first]
                / np.linalg.norm(
                    mesh.nodes[mesh.elements[first, 1]] - mesh.nodes[mesh.elements[first, 0]],
                    axis=1,
                )
            )
        self._rows = np.repeat(self.dofs, 12, axis=1).ravel()
        self._cols = np.tile(self.dofs, (1, 12)).ravel()

    def _geometry(self):
        """The initial axes and lengths of the beams, and their shear parameters."""
        vectors = self.X[self.elements[:, 1]] - self.X[self.elements[:, 0]]
        self.axes, self.L0 = local_axes(vectors)
        self.phi = (np.zeros(len(self.L0)) if self.kGA is None
                    else 12.0 * self.EI / (self.kGA * self.L0**2))  # fmt: skip

    @property
    def n_nodes(self) -> int:
        return len(self.X)

    def imperfect(self, modes, amplitude: float, ratio: float = 0.5) -> NonlinearFrame:
        """The frame from its nodes moved by modes (k x nodes x 3 or 6: their translations,
        each scaled to a largest translation of 1) weighted ``amplitude ratioⁱ``: the
        imperfect frame of Latture et al. (2018), in place."""
        modes = np.asarray(modes, dtype=float)
        shift = np.zeros_like(self.X)
        for i, mode in enumerate(modes):
            t = mode[:, :3]
            top = float(np.abs(t).max())
            if top > 0:
                shift += amplitude * ratio**i * t / top
        self.X = self.X + shift
        self._geometry()
        return self

    def prestrain(self, strains) -> NonlinearFrame:
        """The frame whose struts are free of stress at the lengths ``(1 + ε) L`` (``strains``:
        one value, or one per strut; negative: shortened, in tension where the others hold
        them), in place. Its paths start from its equilibrium in this state; a frame followed
        in time has none."""
        strains = np.broadcast_to(np.asarray(strains, dtype=float), (self.frame.n_struts,))
        if not np.all(np.isfinite(strains)) or np.any(strains <= -1.0):
            raise ValueError("prestrain: finite strains above -1")
        self.rest = np.zeros_like(self.rest)
        self.rest[:, 0] = strains[self.mesh.strut] * self.L0
        return self

    def axial_forces(self, u, rot) -> np.ndarray:
        """The axial force of each beam (tension positive) at the translations ``u`` and the
        rotations ``rot``."""
        return self.EA * (self.deformations(u, rot)[:, 0] - self.rest[:, 0]) / self.L0

    # -- the energy and its derivatives -----------------------------------------------------

    def _state(self, u, rot):
        """The positions of the ends of the beams and the rotations of their ends."""
        e = self.elements
        x = self.X + u
        return x[e[:, 0]], x[e[:, 1]], rot[self.owner[:, 0]], rot[self.owner[:, 1]]

    def element_energy(self, u, rot) -> np.ndarray:
        x1, x2, r1, r2 = self._state(u, rot)
        stretch, start, end, spin = natural(x1, x2, r1, r2, self.axes, self.L0)
        rest = self.rest
        return energy(stretch - rest[:, 0], start - rest[:, 1:4], end - rest[:, 4:], self.L0,
                      self.EA, self.EI, self.GJ, self.phi, spin, self.hold)  # fmt: skip

    def deformations(self, u, rot) -> np.ndarray:
        """The natural deformations of the beams (beams x 7: their stretches and the
        rotation vectors of their two ends from their frames)."""
        x1, x2, r1, r2 = self._state(u, rot)
        stretch, start, end, _ = natural(x1, x2, r1, r2, self.axes, self.L0)
        return np.column_stack([stretch, start, end])

    def derivatives(self, u, rot, tangent: bool = True):
        """The energy, the nodal forces (n_dofs) and the tangent (sparse, n_dofs²) of the
        frame at the translations ``u`` (nodes x 3) and rotations ``rot`` (owners x 3 x
        3), by the differences of the module."""
        x1, x2, r1, r2 = self._state(u, rot)
        m = len(self.L0)
        h = np.empty((m, 12))
        h[:, [0, 1, 2, 6, 7, 8]] = STEP * self.L0[:, None]
        h[:, [3, 4, 5, 9, 10, 11]] = STEP
        rows = PATTERNS if tangent else PATTERNS[: 1 + 24]
        values = np.empty((m, len(rows)))
        _energies(x1, x2, r1, r2, self.axes, self.L0, self.EA, self.EI, self.GJ, self.phi,
                  self.hold, self.rest, h, rows, _rotations(TURNS * STEP), WHICH[: len(rows)],
                  values)  # fmt: skip
        w0 = values[:, 0]
        grad = np.empty((m, 12))
        for i in range(12):
            grad[:, i] = (values[:, _SINGLE[(i, 1.0)]] - values[:, _SINGLE[(i, -1.0)]]) / (
                2 * h[:, i]
            )
        forces = np.zeros(self.n_dofs)
        np.add.at(forces, self.dofs.ravel(), grad.ravel())
        total = float(w0.sum())
        if not tangent:
            return total, forces, None
        hess = np.empty((m, 12, 12))
        for i in range(12):
            hess[:, i, i] = (values[:, _SINGLE[(i, 1.0)]] - 2 * w0
                             + values[:, _SINGLE[(i, -1.0)]]) / h[:, i] ** 2  # fmt: skip
            for j in range(i + 1, 12):
                pp, pm = values[:, _DOUBLE[(i, j, 1.0, 1.0)]], values[:, _DOUBLE[(i, j, 1.0, -1.0)]]
                mp, mm = (
                    values[:, _DOUBLE[(i, j, -1.0, 1.0)]],
                    values[:, _DOUBLE[(i, j, -1.0, -1.0)]],
                )
                v = (pp - pm - mp + mm) / (4 * h[:, i] * h[:, j])
                hess[:, i, j] = hess[:, j, i] = v
        k = sp.csr_matrix((hess.ravel(), (self._rows, self._cols)),
                          shape=(self.n_dofs, self.n_dofs))  # fmt: skip
        return total, forces, k.tocsr()

    def surface_strains(self, u, rot) -> np.ndarray:
        """The largest strain of the surface of each beam: its stretch over its length (from
        the one at which it is free of stress) and, at its more bent end, its curvature times
        its radius (the end moments of its rotations over its bending stiffness), positive in
        tension."""
        x1, x2, r1, r2 = self._state(u, rot)
        stretch, start, end, _ = natural(x1, x2, r1, r2, self.axes, self.L0)
        phi = self.phi[:, None]
        scale = 1.0 / (self.L0 * (1.0 + self.phi))[:, None]
        first = ((4.0 + phi) * start[:, 1:] + (2.0 - phi) * end[:, 1:]) * scale
        second = ((2.0 - phi) * start[:, 1:] + (4.0 + phi) * end[:, 1:]) * scale
        bent = np.maximum(np.linalg.norm(first, axis=1), np.linalg.norm(second, axis=1))
        return (stretch - self.rest[:, 0]) / self.L0 + self.radius * bent

    def _break(self, beams, residual: float) -> None:
        """The beams broken: they keep ``residual`` of their stiffnesses."""
        self.broken[beams] = True
        ea, ei, gj, kga = self._sound
        keep = np.where(self.broken, residual, 1.0)
        self.EA, self.EI, self.GJ = ea * keep, ei * keep, gj * keep
        self.kGA = None if kga is None else kga * keep

    @staticmethod
    def _descent(kff, residual):
        """Newton's correction ``-K⁻¹ r``, or, when it does not lower the energy (the
        tangent not positive definite), that of ``K + μ I`` for the least ``μ`` (by
        factors of 10) that does."""
        diag = float(np.abs(kff.diagonal()).max())
        eye = sp.identity(kff.shape[0], format="csc")
        mu = 0.0
        for _ in range(16):
            c = _solved((kff + mu * eye).tocsc(), -residual)
            if c is not None and np.all(np.isfinite(c)) and float(residual @ c) < 0.0:
                return c
            mu = 1e-8 * diag if mu == 0.0 else 10.0 * mu
        return None

    # -- conditions and imperfections ---------------------------------------------------------

    def components(self, conditions) -> tuple[dict, dict]:
        """The degrees of freedom held (``fixed`` conditions: at zero) and driven
        (``displacement`` conditions: their values for ``λ = 1``) by lattice conditions
        (:mod:`morphogen.lattices.conditions`; no forces)."""
        from morphogen.lattices.buckling import _select
        from morphogen.lattices.conditions import loads_of

        base = self.frame.base if self.frame.base is not None else self.frame
        fixed, driven = {}, {}
        for load in loads_of(conditions):
            if load.kind not in ("fixed", "displacement"):
                raise ValueError(f"{load.label}: paths of prescribed displacements only")
            nodes = _select(load.where, base, self.frame.n_nodes)
            if not len(nodes):
                raise ValueError(f"{load.label}: selects no node ({load.where.describe()})")
            for c, v in load.prescribed().items():
                if c >= 3 and self.joints == "pinned":
                    raise ValueError(f"{load.label}: the rotations of pinned nodes are theirs")
                for node in nodes:
                    d = self.dof(int(node), int(c))
                    if load.kind == "fixed" or float(v) == 0.0:
                        fixed[d] = 0.0
                    else:
                        driven[d] = float(v)
        return fixed, driven

    def buckling_modes(self, conditions, modes: int = 3, *, elements=None, rule="angle",
                       factor: float = PENALTY_FACTOR, fraction: float = END_FRACTION):  # fmt: skip
        """The lowest linear buckling modes of the frame under the conditions (``modes`` x
        nodes x 6, :func:`~morphogen.lattices.buckling.linear_buckling` on the same beams;
        pinned joints: those of rigid ones)."""
        from morphogen.lattices.buckling import linear_buckling

        joints = "none" if self.joints == "pinned" else self.joints
        k = self._elements if elements is None else int(elements)
        result = linear_buckling(self.frame, conditions, modes=modes, elements=k, joints=joints,
                                 rule=self._rule, factor=self._factor,
                                 fraction=self._fraction)  # fmt: skip
        if result.mesh.n_nodes != self.n_nodes:
            raise ValueError("buckling modes: the beams differ from those of the frame")
        return result.modes, result.factors

    # -- paths -------------------------------------------------------------------------------

    def dof(self, node: int, component: int) -> int:
        """The degree of freedom of a translation (``component`` 0 to 2) or a rotation (3 to
        5) of a node (its own rotation; at pinned nodes, none)."""
        if component < 3:
            return 3 * int(node) + int(component)
        return 3 * self.n_nodes + 3 * int(node) + int(component) - 3

    def _moved(self, u, rot, delta):
        """The state moved by the increments ``delta`` (n_dofs)."""
        n = self.n_nodes
        spins = delta[3 * n :].reshape(-1, 3)
        return (u + delta[: 3 * n].reshape(n, 3),
                np.einsum("kij,kjl->kil", _rotations(spins), rot))  # fmt: skip

    @staticmethod
    def _predict(delta, tangent, prescribed, free) -> None:
        """The free increments of ``delta`` by the linear response of the last tangent to
        its prescribed ones, in place."""
        rhs = -(tangent[free][:, prescribed] @ delta[prescribed])
        guess = _solved(tangent[free][:, free].tocsc(), rhs)
        if guess is not None and np.all(np.isfinite(guess)):
            delta[free] = guess

    def _extent(self) -> float:
        """The size of the frame, that of the coordinates of its nodes."""
        return float(np.ptp(self.X, axis=0).max())

    def _equilibrium(self, trial_u, trial_rot, free, tol: float, max_newton: int, size: float,
                     floor: float = 0.0):  # fmt: skip
        """Newton's iterations from a trial state (its prescribed components at their
        values) on the ``free`` degrees of freedom, until their forces fall below ``tol``
        times the largest one of the frame, or below ``floor``: whether they converged, the
        state, its forces and tangent, and their number."""
        n = self.n_nodes
        scale = None
        step_norm = np.inf
        # what the energy does not tell: the forces are its central differences, exact but for
        # a stretch of STEP^2 of the beams (and the round-off of the positions), which counts
        # in stiff ends hardly loaded
        ends = self.X[self.elements]
        length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        bias = 0.1 * STEP**4 * float((self.EA * length).sum())
        for it in range(1, max_newton + 1):
            w, forces, k = self.derivatives(trial_u, trial_rot)
            top = max(float(np.abs(forces).max()), 1e-300)
            scale = top if scale is None else max(scale, top)
            unbalanced = forces[free]
            small = max(tol * scale, floor)
            if it > 1 and np.abs(unbalanced).max() <= small and step_norm <= tol * size:
                return True, trial_u, trial_rot, forces, k, it
            correction = self._descent(k[free][:, free].tocsc(), unbalanced)
            if correction is None:
                break
            # the line search on the energy: a stable equilibrium, not a saddle
            alpha, slope = 1.0, float(unbalanced @ correction)
            full = np.zeros(self.n_dofs)
            full[free] = correction
            grain = bias + NOISE * self._extent() * float(np.abs(forces).sum())
            for _ in range(12):
                cand_u, cand_rot = self._moved(trial_u, trial_rot, alpha * full)
                wc = float(self.element_energy(cand_u, cand_rot).sum())
                if wc <= w + 1e-4 * alpha * slope + 1e-13 * abs(w) + grain:
                    break
                alpha *= 0.5
            trial_u, trial_rot = cand_u, cand_rot
            moved = full[: 3 * n] * alpha  # the translations: the rotations of soft
            step_norm = float(np.abs(moved).max())  # twists may wander within noise
        return False, trial_u, trial_rot, None, None, max_newton

    def _conditions(self, fixed: dict, driven: dict):
        """The prescribed degrees of freedom (a mask), the free ones, their held values and
        the unit values of the driven ones."""
        held = dict(fixed)
        for d in self.unused:
            held.setdefault(int(d), 0.0)
        drive = np.zeros(self.n_dofs)
        for d, v in driven.items():
            drive[int(d)] = float(v)
        prescribed = np.zeros(self.n_dofs, dtype=bool)
        prescribed[list(held)] = True
        prescribed[drive != 0] = True
        base = np.zeros(self.n_dofs)
        for d, v in held.items():
            base[d] = v
        return prescribed, np.flatnonzero(~prescribed), base, drive

    def path(self, fixed: dict, driven: dict, final: float, *, steps: int = 40,
             tol: float = 1e-8, max_newton: int = 20, max_cuts: int = 12,
             grow: float = 4.0, stop=None, monitor=None, rupture: float | None = None,
             residual: float = 1e-6) -> FramePath:  # fmt: skip
        """The path of the frame from rest to ``λ = final``: the degrees of freedom of
        ``fixed`` held at their values, those of ``driven`` at ``λ`` times theirs (a
        rotation prescribed so turns about its fixed axis by that total), in
        ``steps`` steps at first; Newton's method until the free forces fall below ``tol``
        times the largest force of the frame (and the corrections of the translations below
        ``tol`` of its size); the steps grow up to ``grow`` times the first; ``stop(λ,
        force)`` may end it early (the force: the sum of the reactions of the driven
        components times their unit values), and ``monitor(λ, force, iterations)`` hears of
        each step.

        ``rupture``: the strain at which the surface of a beam breaks (in tension,
        :meth:`surface_strains`). After a step, the beams that reach it keep ``residual``
        of their stiffnesses (:attr:`broken`) and the frame finds its equilibrium again at
        the same ``λ``, until no other breaks: the path then has the step twice, before and
        after its fractures (``info["fractures"]``: the ``λ`` and the beams of each), and
        ends when the broken frame finds no equilibrium (``info["collapsed"]``)."""
        t0 = time.perf_counter()
        self.broken[:] = False
        self._break(self.broken, residual)  # (a path starts sound)
        n_dofs = self.n_dofs
        prescribed, free, base, drive = self._conditions(fixed, driven)
        n = self.n_nodes
        u = np.zeros((n, 3))
        rot = np.repeat(np.eye(3)[None], self.n_owners, axis=0)
        size = float(np.linalg.norm(self.X.max(axis=0) - self.X.min(axis=0)))
        lam, dlam = 0.0, final / steps
        out_lam, out_force, out_u, out_it = [0.0], [0.0], [u.copy()], [0]
        out_rot = [np.zeros((self.n_owners, 3))]
        cuts, easy = 0, 0
        applied = np.zeros(n_dofs)  # the prescribed values reached (rotations: their totals)

        def record(forces, it) -> float:
            force = float(forces @ drive)
            out_lam.append(lam)
            out_force.append(force)
            out_u.append(u.copy())
            out_rot.append(_vectors(rot))
            out_it.append(it)
            return force

        fractures, collapsed = [], False
        tangent = None  # the tangent of the last converged state, for the predictor
        if self.rest.any():  # prestrained: its equilibrium at λ = 0 first
            converged, new_u, new_rot, forces, k, it = self._equilibrium(
                *self._moved(u, rot, base), free, tol, 5 * max_newton, size
            )
            if not converged:
                raise ValueError("path: no equilibrium of the prestrained frame (lower strains)")
            u, rot, tangent, applied = new_u, new_rot, k, base.copy()
            out_force[0], out_u[0] = float(forces @ drive), u.copy()
            out_rot[0], out_it[0] = _vectors(rot), it
        while lam < final - 1e-12 * abs(final):
            target = min(final, lam + dlam)
            want = base + target * drive
            delta = np.zeros(n_dofs)
            delta[prescribed] = want[prescribed] - applied[prescribed]
            if tangent is not None:  # the predictor: the linear response to the increments
                self._predict(delta, tangent, prescribed, free)
            converged, new_u, new_rot, forces, k, it = self._equilibrium(
                *self._moved(u, rot, delta), free, tol, max_newton, size
            )
            if not converged:
                cuts += 1
                if cuts > max_cuts:
                    break
                dlam *= 0.5
                easy = 0
                continue
            u, rot, lam = new_u, new_rot, target
            applied = want
            tangent = k
            force = record(forces, it)
            while rupture is not None:  # the beams that break, and the equilibrium after
                breaking = (self.surface_strains(u, rot) >= rupture) & ~self.broken
                if not breaking.any():
                    break
                self._break(breaking, residual)
                fractures.append({"lam": float(lam), "beams": np.flatnonzero(breaking).tolist()})
                converged, new_u, new_rot, forces, k, it = self._equilibrium(
                    u, rot, free, tol, max_newton, size
                )
                if not converged:
                    collapsed = True
                    break
                u, rot, tangent = new_u, new_rot, k
                force = record(forces, it)
            if collapsed:
                break
            easy += 1
            if easy >= 2 and it <= 5:
                dlam = min(dlam * 1.5, final / steps * grow)
                easy = 0
            if monitor is not None:
                monitor(lam, force, it)
            if stop is not None and stop(lam, force):
                break
        info = {"seconds": round(time.perf_counter() - t0, 2), "cuts": cuts, "dofs": n_dofs,
                "beams": len(self.L0)}  # fmt: skip
        if rupture is not None:
            info.update(fractures=fractures, collapsed=collapsed)
        return FramePath(np.asarray(out_lam), np.asarray(out_force), np.asarray(out_u),
                         np.asarray(out_rot), np.asarray(out_it), info)  # fmt: skip

    def march(self, fixed: dict, driven: dict, course, *, duration: float, steps: int = 100,
              relaxation=None, tol: float = 1e-8, max_newton: int = 20, max_cuts: int = 12,
              monitor=None) -> FramePath:  # fmt: skip
        """The frame followed in time, its solid relaxing: the degrees of freedom of
        ``driven`` at ``course(t)`` times their values, a function of the time from 0 to
        ``duration``, in ``steps`` steps (halved when Newton's method fails, ``max_cuts``
        times in a row at most). ``relaxation``: the terms ``(g_i, τ_i)`` of the modulus of
        the solid of all the struts relative to its instantaneous one (as
        :func:`~morphogen.homogenization.laws.relaxation_terms` reads them; None: elastic): the
        natural deformations of the beams are small, so that their forces relax as the
        solid does, ``f(t) = K ∫ (E(t - s) / E(0)) dδ(s)`` (theory.md §419), however large
        the rotations. ``monitor(t, value, force)`` hears of each step (the force: the
        reactions of the driven components times their unit values, summed) and ends the
        path by a true return; ``course`` may follow it. The path holds its ``times``; the
        ``lam`` are the values of the course."""
        from morphogen.homogenization.laws import relaxation_terms

        if not float(duration) > 0.0 or int(steps) < 1:
            raise ValueError("march: a duration > 0 and at least one step")
        if self.rest.any():
            raise ValueError("march: a frame without prestrains (its solid relaxes from rest)")
        t0 = time.perf_counter()
        g, tau = relaxation_terms(relaxation)
        self.broken[:] = False
        self._break(self.broken, 1.0)  # (a path starts sound)
        prescribed, free, base, drive = self._conditions(fixed, driven)
        n = self.n_nodes
        u, rot = np.zeros((n, 3)), np.repeat(np.eye(3)[None], self.n_owners, axis=0)
        size = float(np.linalg.norm(self.X.max(axis=0) - self.X.min(axis=0)))
        planned = float(duration) / int(steps)
        now, dt, cuts, level, ends = 0.0, planned, 0, 0, None
        applied = np.zeros(self.n_dofs)
        deformed = np.zeros_like(self.rest)  # the natural deformations of the last step
        carried = np.zeros((len(g), *self.rest.shape))  # those that the branches still carry
        out = {"t": [0.0], "lam": [0.0], "force": [0.0], "u": [u.copy()],
               "rot": [np.zeros((self.n_owners, 3))], "it": [0]}  # fmt: skip
        tangent = None
        sound, hold = (self.EA, self.EI, self.GJ), self.hold
        # (an unloaded frame keeps the tolerance of the largest forces that it has borne)
        # the round-off of the positions, over the stiffest beam (the rigid ends of joints)
        length = np.linalg.norm(self.X[self.elements[:, 1]] - self.X[self.elements[:, 0]], axis=1)
        noise = NOISE * self._extent() * float((self.EA / length).max())
        largest = 0.0
        try:
            while now < float(duration) * (1.0 - 1e-12):
                end = min(now + dt, float(duration))
                step = end - now
                # over a step, a branch keeps the share a of what it carried and takes b of
                # the increment: the beams are elastic of a modulus c, from a rest state
                a = np.exp(-step / tau)
                b = -np.expm1(-step / tau) * tau / step
                c = 1.0 - g.sum() + float(g @ b)
                kept = np.einsum("i,ikj->kj", g * a, carried) - float(g @ b) * deformed
                self.rest = -kept / c
                self.EA, self.EI, self.GJ = (c * k for k in sound)
                self.hold = c * hold
                value = float(course(end))
                want = base + value * drive
                delta = np.zeros(self.n_dofs)
                delta[prescribed] = want[prescribed] - applied[prescribed]
                if ends is not None:  # the free ones go on as in the last step
                    delta[free] = ends[1][free] * (step / ends[0])
                elif tangent is not None:
                    self._predict(delta, tangent, prescribed, free)
                converged, new_u, new_rot, forces, k, it = self._equilibrium(
                    *self._moved(u, rot, delta), free, tol, max_newton, size,
                    max(noise, tol * largest)
                )  # fmt: skip
                if not converged:
                    cuts, level, ends = cuts + 1, level + 1, None
                    if level > max_cuts:
                        break
                    dt *= 0.5
                    continue
                turned = _vectors(np.einsum("kij,klj->kil", new_rot, rot))
                ends = (step, np.concatenate([(new_u - u).ravel(), turned.ravel()]))
                u, rot, now, applied, tangent = new_u, new_rot, end, want, k
                reached = self.deformations(u, rot)
                carried = (a[:, None, None] * carried
                           + b[:, None, None] * (reached - deformed)[None])  # fmt: skip
                deformed = reached
                level, dt = 0, min(1.5 * dt, planned)
                force = float(forces @ drive)
                largest = max(largest, float(np.abs(forces).max()))
                reached = {"t": now, "lam": value, "force": force, "u": u.copy(),
                           "rot": _vectors(rot), "it": it}  # fmt: skip
                for name, item in reached.items():
                    out[name].append(item)
                if monitor is not None and monitor(now, value, force):
                    break
        finally:
            self.EA, self.EI, self.GJ = sound
            self.hold = hold
            self.rest = np.zeros_like(self.rest)
        info = {"seconds": round(time.perf_counter() - t0, 2), "cuts": cuts, "dofs": self.n_dofs,
                "beams": len(self.L0), "terms": len(g),
                "converged": level <= max_cuts}  # fmt: skip
        return FramePath(np.asarray(out["lam"]), np.asarray(out["force"]), np.asarray(out["u"]),
                         np.asarray(out["rot"]), np.asarray(out["it"]), info,
                         np.asarray(out["t"]))  # fmt: skip


# -- measures of the deformed struts ----------------------------------------------------------


def state(frame: NonlinearFrame, path: FramePath, step: int):
    """The translations (nodes x 3) and rotations (owners x 3 x 3) of a step of a path."""
    return path.translations[step], _rotations(path.rotations[step])


def strut_strains(frame: NonlinearFrame, path: FramePath, step: int, *, clear: float = 2.0,
                  middle: float = 0.1) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The axial and bending strains of each strut at a step, as Latture et al. (2018)
    measure them: the change of length of its axis away from its nodes (its parts within
    ``clear`` radii of them left out), and its mean curvature over its middle (``middle``
    of its length left out at each end) times its radius."""
    u, rot = state(frame, path, step)
    mesh = frame.mesh
    x1, x2, r1, r2 = frame._state(u, rot)
    _, start, end, _ = natural(x1, x2, r1, r2, frame.axes, frame.L0)
    curvature = np.linalg.norm(end[:, 1:] - start[:, 1:], axis=1) / frame.L0
    axial = np.zeros(frame.frame.n_struts)
    bending = np.zeros(frame.frame.n_struts)
    x = frame.X + u
    for k in range(frame.frame.n_struts):
        chain = mesh.chain(k)
        p0 = frame.X[chain]
        s = np.linalg.norm(p0 - p0[0], axis=1)
        length = s[-1]
        radius = float(frame.frame.radii[k])
        keep = (s >= clear * radius - 1e-9) & (s <= length - clear * radius + 1e-9)
        if keep.sum() >= 2:
            a, b = np.flatnonzero(keep)[[0, -1]]
            before = np.linalg.norm(np.diff(p0[a : b + 1], axis=0), axis=1).sum()
            after = np.linalg.norm(np.diff(x[chain][a : b + 1], axis=0), axis=1).sum()
            axial[k] = after / before - 1.0
        beams = np.flatnonzero(mesh.strut == k)
        mid = 0.5 * (frame.X[frame.elements[beams, 0]] + frame.X[frame.elements[beams, 1]])
        t = np.linalg.norm(mid - frame.X[chain[0]], axis=1) / length
        inner = beams[(t >= middle) & (t <= 1.0 - middle)]
        if len(inner):
            w = frame.L0[inner]
            bending[k] = radius * float((curvature[inner] * w).sum() / w.sum())
    return axial, bending


def node_rotations(frame: NonlinearFrame, path: FramePath, step: int) -> np.ndarray:
    """The rotation vectors of the nodes of the frame at a step (at pinned nodes, the mean
    of those of the ends of their struts)."""
    rv = path.rotations[step]
    n = frame.frame.n_nodes
    if frame.joints != "pinned":
        return rv[:n]
    out = np.zeros((n, 3))
    count = np.zeros(n)
    for end in (0, 1):
        nodes = frame.elements[:, end]
        own = frame.owner[:, end]
        sel = nodes < n
        np.add.at(out, nodes[sel], rv[own[sel]])
        np.add.at(count, nodes[sel], 1.0)
    return out / np.maximum(count, 1.0)[:, None]


def deflection(frame: NonlinearFrame, path: FramePath, step: int, strut: int):
    """The deflection of a strut at a step: the distances of its axis from the chord of its
    deformed ends (positions along the chord, and deviations, as vectors), its initial
    length."""
    u = path.translations[step]
    chain = frame.mesh.chain(strut)
    x = frame.X[chain] + u[chain]
    chord = x[-1] - x[0]
    length = float(np.linalg.norm(frame.X[chain[-1]] - frame.X[chain[0]]))
    e = chord / np.linalg.norm(chord)
    rel = x - x[0]
    along = rel @ e
    return along, rel - along[:, None] * e[None, :], length


__all__ = ["JOINTS", "FramePath", "NonlinearFrame", "deflection", "energy", "natural",
           "node_rotations", "state", "strut_strains"]  # fmt: skip
