"""A metamaterial beam whose resonators soften when they are compressed: Cai et al. (2022).

The beam of Cai et al. is made of two slender plates held apart, every 57 mm, by a frame in
which a mass hangs between two pairs of thin curved beams. Compressed by 4 mm each, these
beams oppose an almost constant force (a quasi-zero stiffness): the resonance of the mass, and
with it the band gap that it opens in the bending waves, falls from 152 to 51 Hz. The case sets
the Bloch waves of a cell under load (:mod:`morphogen.homogenization.loaded_waves`) and the
rows of cells (:mod:`morphogen.homogenization.rows`) against a design made and measured by
others, and against two independent solutions given here: the elastica of the curved beams
(:func:`guided_elastica`) and the transfer matrix of the beam with its masses and springs
(:func:`transfer_matrix`).

**The numbers of the article** are in ``CAI``, in mm, N, tonnes and seconds. Two of them do not
agree with the rest of the article, and are corrected here:

* the ordinates of the points that join the three segments of a curved beam (Table 2: 10.3 and
  11.7 mm): the slopes of the same table, with the abscissas of the points, put them at 6.3 and
  7.6 mm, where the article's Fig. 6(b) draws them, and end the beam at 16.1 mm (16 in the
  table);
* the width of the plates (Table 1: 0.7 m): the band gaps of the article (152 to 163 Hz and
  51 to 55 Hz) are those of plates 0.07 m wide; with 0.7 m they would be 2.5 and 0.8 Hz wide.

**The cell** (:func:`resonator_cell`, :func:`beam_cell`) is meshed as the beam is built: the
plates, the frame, the mass and the four curved beams, and a spacer under the top of the frame
that lengthens by the precompression (a phase that swells with the "temperature" of the loading
path): the article's lock, which holds the upper end of the resonator 8 mm lower.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

#: The beam of Cai et al. (2022): lengths in mm, moduli in MPa, densities in t/mm3, masses in t,
#: stiffnesses in N/mm, frequencies in Hz; the slopes ``c0 + c1 u + c2 u2`` (rad) of the three
#: segments of a curved beam and the abscissas of their ends
CAI = {
    "slopes": ((1.7383, 0.8358, -0.7877), (3.1698, -0.3476, 0.1631), (2.1116, -0.5234, 0.3016)),
    "abscissas": (20.0, 17.9, 3.4, 0.0),
    "thickness": 0.46, "depth": 20.0,  # of the curved beams (h and b_r)
    "young": 3642.0, "poisson": 0.34, "density": 1240e-12,  # polylactic acid, printed
    "plate_young": 2142.0, "plate_poisson": 0.41, "plate_density": 973.77e-12,  # polyethylene
    "plate_thickness": 4.0, "plate_width": 70.0,  # 700 in the article: see the module
    "height": 73.0, "period": 57.0,
    "mass": 7.64e-6, "frame_mass": 33.2e-6, "damping": 2e-5, "cells": 10,
    "precompression": 8.0,  # of the two halves together
    "stiffness": {0.0: 6.988, 8.0: 0.8045},
    "gaps": {0.0: (152.0, 163.0), 8.0: (51.0, 55.0)},
}  # fmt: skip


@dataclass(frozen=True)
class CurvedBeam:
    """The centre line of a multi-segment beam from its clamped end ``P`` to its guided end
    ``Q``: the slopes ``c0 + c1 u + c2 u2`` of its segments and their lengths."""

    slopes: tuple
    lengths: tuple

    @classmethod
    def published(cls) -> CurvedBeam:
        """That of the article: each length from the slopes and the abscissas of its ends."""
        x = CAI["abscissas"]
        lengths = tuple((x[i + 1] - x[i]) / _mean(np.cos, c) for i, c in enumerate(CAI["slopes"]))
        return cls(CAI["slopes"], lengths)

    @property
    def ends(self) -> np.ndarray:
        """The points that join the segments, from ``P`` at the origin (segments + 1, 2)."""
        steps = [(l * _mean(np.cos, c), l * _mean(np.sin, c))
                 for l, c in zip(self.lengths, self.slopes, strict=True)]  # fmt: skip
        return np.concatenate([np.zeros((1, 2)), np.cumsum(steps, axis=0)])

    def centre_line(self, spacing: float) -> tuple[np.ndarray, list[np.ndarray]]:
        """Points along the beam at most ``spacing`` apart, and the slopes at each: one, or
        two where the beam turns from a segment to the next."""
        points, slopes = [np.zeros((1, 2))], []
        corners = self.ends
        for i, (length, c) in enumerate(zip(self.lengths, self.slopes, strict=True)):
            n = max(1, int(np.ceil(length / spacing)))
            u = np.linspace(0.0, 1.0, n + 1)
            angle = np.polyval(c[::-1], u)
            step = np.array([[_mean(f, c, a, b) for f in (np.cos, np.sin)]
                             for a, b in pairwise(u)])  # fmt: skip
            points.append(corners[i] + length * np.cumsum(step, axis=0))
            if slopes:
                slopes[-1] = np.append(slopes[-1], angle[0])
            else:
                slopes.append(angle[:1])
            slopes += [np.array([a]) for a in angle[1:]]
        return np.concatenate(points), slopes


def _mean(function, coefficients, a: float = 0.0, b: float = 1.0) -> float:
    """``int_a^b f(eta(u)) du`` by Gauss's rule."""
    x, w = np.polynomial.legendre.leggauss(12)
    u = 0.5 * (a + b) + 0.5 * (b - a) * x
    return float(0.5 * (b - a) * w @ function(np.polyval(coefficients[::-1], u)))


def guided_elastica(beam: CurvedBeam, bending: float, displacements) -> np.ndarray:
    """The force (along ``-y``) that pushes the end ``Q`` of an inextensible beam of the bending
    stiffness ``bending`` by each of the increasing ``displacements`` along ``-y``, held along
    ``x`` and in rotation, its other end clamped: the elastica

        EI d(psi - eta)/ds = M0 - V x + H y,

    ``eta`` and ``psi`` the slopes before and after, by shooting on ``(H, V, M0)``."""
    size = float(sum(beam.lengths))
    unit = np.array([bending / size**2, bending / size**2, bending / size])
    target = beam.ends[-1]

    def miss(z, displacement):
        h, v, m0 = z * unit
        state = np.zeros(3)  # x, y and the rotation of the section
        for length, c in zip(beam.lengths, beam.slopes, strict=True):

            def slope(u, s, length=length, c=c):
                angle = np.polyval(c[::-1], u) + s[2]
                return length * np.array([np.cos(angle), np.sin(angle),
                                          (m0 - v * s[0] + h * s[1]) / bending])  # fmt: skip

            state = solve_ivp(slope, (0.0, 1.0), state, rtol=1e-10, atol=1e-12).y[:, -1]
        return np.array([(state[0] - target[0]) / size,
                         (state[1] - target[1] + displacement) / size, state[2]])  # fmt: skip

    forces, z, before = [], np.full(3, 1e-3), None
    for d in np.asarray(displacements, dtype=float).ravel():
        guess = z if before is None else 2.0 * z - before
        found = root(miss, guess, args=(d,), options={"eps": 1e-8, "xtol": 1e-11})
        if np.abs(miss(found.x, d)).max() > 1e-7:
            raise RuntimeError(f"guided_elastica: no solution at the displacement {d:g}")
        before, z = z, found.x
        forces.append(-z[1] * unit[1])
    return np.array(forces)


def resonator_stiffness(precompression, *, bending: float | None = None) -> np.ndarray:
    """The stiffness (N/mm) that holds the mass at its place under each ``precompression`` (mm)
    of the resonator, shared by its two halves: ``4 dF/d(delta)`` of a curved beam by the
    elastica. ``bending``: ``E I`` of a curved beam, by default that of the article, ``E b h3 /
    12``."""
    c = CAI
    if bending is None:
        bending = c["young"] * c["depth"] * c["thickness"] ** 3 / 12
    beam, step = CurvedBeam.published(), 0.02
    each = 0.5 * np.atleast_1d(np.asarray(precompression, dtype=float))
    out = []
    for d in each:
        path = np.append(np.arange(0.0, d - step, 0.5), [d - step, d + step])
        force = guided_elastica(beam, bending, path)
        out.append(4.0 * (force[-1] - force[-2]) / (2 * step))
    return np.array(out)


def _plates(omega: float, length: float, width: float) -> np.ndarray:
    """The matrix that carries the bending state ``(w, w', M, V)`` of the two plates (Euler and
    Bernoulli's beams) over a ``length`` at the angular frequency ``omega``."""
    c = CAI
    area = 2.0 * width * c["plate_thickness"]
    bending = c["plate_young"] * area * c["plate_thickness"] ** 2 / 12.0
    b = (c["plate_density"] * area * omega**2 / bending) ** 0.25
    x = b * length
    cos, sin, cosh, sinh = np.cos(x), np.sin(x), np.cosh(x), np.sinh(x)
    s, t, u, v = 0.5 * (cosh + cos), 0.5 * (sinh + sin), 0.5 * (cosh - cos), 0.5 * (sinh - sin)
    e = bending * b**2
    return np.array([[s, t / b, u / e, v / (e * b)],
                     [b * v, s, t * b / e, u / e],
                     [e * u, e * v / b, s, t / b],
                     [e * b * t, e * u, b * v, s]])  # fmt: skip


def transfer_matrix(omega: float, stiffness: float, *, mass=None, width=None) -> np.ndarray:
    """The matrix that carries the bending state ``(w, w', M, V)`` of the beam over one cell at
    the angular frequency ``omega``: half the free length of the plates, the frame, rigid, with its
    mass and that of the resonator hung by ``stiffness`` (N/mm), and the other half. Its eigenvalues
    are ``exp(i q L)``."""
    c = CAI
    mass = c["mass"] if mass is None else float(mass)
    width = c["plate_width"] if width is None else float(width)
    block = c["depth"]
    plates = _plates(omega, 0.5 * (c["period"] - block), width)
    held = mass / (1.0 - omega**2 * mass / stiffness)  # the mass that the frame feels
    inertia = omega**2 * (c["frame_mass"] + held)
    frame = np.eye(4)
    frame[0, 1] = block
    frame[3, :2] = [inertia, 0.5 * block * inertia]
    frame[2] = np.eye(4)[2] + 0.5 * block * (np.eye(4)[3] + frame[3])
    return plates @ frame @ plates


def lumped_gap(stiffness: float, *, mass=None, width=None, points: int = 4000) -> tuple:
    """The edges (Hz) of the band gap that the resonators open, by :func:`transfer_matrix`."""
    m = CAI["mass"] if mass is None else float(mass)
    near = np.sqrt(stiffness / m)
    omegas = near * (0.9 + 0.3 * (np.arange(points) + 0.5) / points)  # never the resonance
    stops = np.array([
        np.abs(np.abs(np.linalg.eigvals(transfer_matrix(w, stiffness, mass=mass, width=width)))
               - 1.0).min() > 1e-7
        for w in omegas
    ])  # fmt: skip
    inside = np.flatnonzero(stops)
    return tuple(float(omegas[i]) / (2 * np.pi) for i in (inside[0], inside[-1]))


#: The phases of the meshes: the plates, the frame, the curved beams, the mass and the spacer
#: that lengthens by the precompression
PLATE, FRAME, BEAM, MASS, SPACER = 1, 2, 3, 4, 5
#: The section of the cell (mm), a design of ours inside the published outlines: the abscissas
#: of the ends ``P`` and ``Q`` of the curved beams, the inner and outer half-widths of the
#: frame, the heights of its slabs, of the mass and of the crosshead that holds the upper beams
LAYOUT = {"clamped": 23.0, "guided": 3.0, "inner": 25.0, "outer": 35.0, "slab": 6.0,
          "mass": 8.0, "crosshead": 3.0}  # fmt: skip


def _ribbon(beam: CurvedBeam, thickness: float, spacing: float) -> np.ndarray:
    """The two sides of a curved beam along its centre line (points, 2, 2): cut horizontally at
    its ends, mitred where its segments meet."""
    points, slopes = beam.centre_line(spacing)
    sides = []
    for i, (x, angles) in enumerate(zip(points, slopes, strict=True)):
        if i in (0, len(points) - 1):
            offset = np.array([-0.5 * thickness / np.sin(angles[0]), 0.0])
        else:
            normals = np.array([[-np.sin(a), np.cos(a)] for a in angles])
            middle = normals.mean(axis=0)
            offset = 0.5 * thickness * middle / float(middle @ normals[0])
        sides.append([x + offset, x - offset])
    return np.array(sides)


def _section(frame: bool, spacing: float, thickness: float):
    """The section of the resonator (in its frame, under its plates, with ``frame``): nodes,
    triangles, their phases, and the corners of its outline."""
    c, beam, at = CAI, CurvedBeam.published(), LAYOUT
    ribbon = _ribbon(beam, thickness, spacing)
    rise = float(beam.ends[-1][1])
    plate, slab = (c["plate_thickness"], at["slab"]) if frame else (0.0, 2.0)
    bottom = plate + slab
    levels = {"mass": bottom + rise, "top": bottom + rise + at["mass"]}
    levels["head"] = levels["top"] + rise
    if frame:
        height, wide = c["height"], at["outer"]
        levels["spacer"] = levels["head"] + at["crosshead"]
        ys = [0.0, plate, bottom, levels["mass"], levels["top"], levels["head"],
              levels["spacer"], height - bottom, height - plate, height]  # fmt: skip
    else:
        height, wide = levels["head"] + slab, at["inner"]
        levels["spacer"] = height
        ys = [0.0, bottom, levels["mass"], levels["top"], levels["head"], height]
    half = 0.5 * np.abs(ribbon[:, 0, 0] - ribbon[:, 1, 0])
    xs = {at["clamped"] - half[0], at["clamped"] + half[0], at["guided"] - half[-1],
          at["guided"] + half[-1], at["guided"] + 1.0, at["inner"], 13.0}  # fmt: skip
    if frame:  # the crosshead slides between the walls of the frame, clear of them
        xs.add(at["inner"] - 1.0)
    xs = sorted(xs | ({at["outer"]} if frame else set()))
    xs = np.array([-x for x in reversed(xs)] + xs)

    def phase(x: float, y: float) -> int:
        """The phase of the block around a point (0: nothing)."""
        x = abs(x)
        if frame and (y < plate or y > height - plate):
            return PLATE
        if y < bottom or y > height - bottom or x > at["inner"]:
            return FRAME
        if levels["mass"] < y < levels["top"]:
            return MASS if x < at["guided"] + 1.0 else 0
        if y < levels["head"]:
            return 0
        if y < levels["spacer"]:
            return FRAME if x < at["inner"] - 1.0 else 0
        return SPACER if x < 13.0 else 0

    nodes = [np.array([[x, y] for y in ys for x in xs])]
    triangles, phases = [], []
    n = len(xs)
    for j in range(len(ys) - 1):
        for i in range(n - 1):
            p = phase(0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1]))
            if p:
                a = j * n + i
                cut = [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
                if i >= (n - 1) // 2:  # (the triangles of one half mirror those of the other)
                    cut = [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
                triangles += cut
                phases += [p, p]
    size = len(xs) * len(ys)
    for up in (True, False):
        for side in (1.0, -1.0):
            x = side * (at["clamped"] + ribbon[..., 0])
            y = bottom + ribbon[..., 1] if up else levels["head"] - ribbon[..., 1]
            nodes.append(np.stack([x, y], axis=-1).reshape(-1, 2))
            for i in range(len(ribbon) - 1):
                a = size + 2 * i
                triangles += [[a, a + 1, a + 3], [a, a + 3, a + 2]]
                phases += [BEAM, BEAM]
            size += 2 * len(ribbon)
    return np.concatenate(nodes), np.array(triangles), np.array(phases), (wide, height)


def _merged(nodes: np.ndarray, triangles: np.ndarray, tolerance: float = 1e-6):
    """The mesh with its coincident nodes made one and the others dropped."""
    from scipy.spatial import cKDTree

    first = np.arange(len(nodes))
    for a, b in sorted(cKDTree(nodes).query_pairs(tolerance)):
        first[b] = min(first[a], first[b])
    used, triangles = np.unique(first[triangles], return_inverse=True)
    return nodes[used], triangles.reshape(-1, 3)


def resonator_cell(*, spacing: float = 1.0, thickness: float | None = None):
    """The resonator alone between two stiff slabs, one layer of quadratic tetrahedra deep
    (:class:`~morphogen.mesh.tetra.TetMesh`, periodic): compressed along ``y`` by
    the macroscopic strain ``-precompression / height`` of its box. ``spacing``: the length of
    the elements along the curved beams (mm)."""
    from morphogen.mesh.triangles import TriMesh

    h = CAI["thickness"] if thickness is None else float(thickness)
    nodes, triangles, phases, (wide, height) = _section(False, spacing, h)
    nodes, triangles = _merged(nodes, triangles)
    mesh = TriMesh(nodes, triangles, phases, (-wide, 0.0), (wide, height), periodic=True)
    return mesh.extruded(1.0, 0.0).quadratic()


def resonances(precompressions, *, mass: float | None = None, poisson: float = 0.0,
               light: bool = True, spacing: float = 0.5, steps: int = 8) -> np.ndarray:  # fmt: skip
    """The frequency (Hz) of the mass between two walls under each of the increasing
    ``precompressions`` (mm) of the resonator, by the Bloch waves of :func:`resonator_cell` under
    load at zero wave vector: the lowest one that is not a translation, minus the rate of growth
    where the state is unstable. ``mass`` (t, that of the article by default) hangs between the
    curved beams, of the Poisson's ratio ``poisson`` in plane strain (0: the bending stiffness of
    the article), their own mass left out with ``light``. ``steps`` over the largest one."""
    from morphogen.homogenization.loaded_waves import loaded_band_structure
    from morphogen.homogenization.materials import Material

    c = CAI
    asked = np.asarray(precompressions, dtype=float).ravel()
    mesh = resonator_cell(spacing=spacing)
    volumes = np.bincount(mesh.phase, mesh.volumes(), minlength=MASS + 1)
    each = (c["mass"] if mass is None else float(mass)) / c["depth"]  # per unit of depth
    stiff = 1e5  # walls and mass that do not bend
    materials = {
        FRAME: Material(young=stiff, poisson=0.0, density=1e3 * each / volumes[FRAME]),
        MASS: Material(young=stiff, poisson=0.0, density=each / volumes[MASS]),
        BEAM: Material(young=c["young"], poisson=float(poisson),
                       density=c["density"] * (1e-3 if light else 1.0)),
    }  # fmt: skip
    times = np.unique(np.concatenate([[0.0], asked]))
    top = float(times[-1])
    if top == 0.0:
        times = np.array([0.0, 1.0])
    increments = [max(1, int(np.ceil(steps * d / times[-1]))) for d in np.diff(times)]
    height = float(mesh.size[1])
    strain = {name: 0.0 for name in ("11", "33", "23", "31", "12")}
    path = {"times": times.tolist(), "increments": increments,
            "strain": {**strain, "22": (-times / height).tolist()}}  # fmt: skip
    bands = loaded_band_structure(mesh, materials, path, np.zeros((1, 3)), bands=5, at=asked,
                                  solver="direct")  # fmt: skip
    out = []
    for squares in bands.squares[:, 0]:
        moving = np.sort(squares[np.argsort(np.abs(squares))[3:]])
        out.append(np.sign(moving[0]) * np.sqrt(abs(moving[0])) / (2.0 * np.pi))
    return np.array(out)[np.searchsorted(bands.times, asked)]


def beam_cell(*, spacing: float = 1.0, layers: int = 3, thickness: float | None = None):
    """The whole cell of the metamaterial beam, along ``z`` (quadratic tetrahedra,
    :class:`~morphogen.mesh.tetra.TetMesh`): the two plates over the period and, in its middle,
    the frame with its resonator, ``layers`` elements deep. Its box is wider and higher than it:
    the beam touches neither its images across nor below. The motion of its bending waves is
    along ``y``."""
    from morphogen.mesh.tetra import TetMesh
    from morphogen.mesh.triangles import TriMesh

    h = CAI["thickness"] if thickness is None else float(thickness)
    nodes, triangles, phases, (wide, height) = _section(True, spacing, h)
    nodes, triangles = _merged(nodes, triangles)
    around = 0.1 * height
    section = TriMesh(nodes, triangles, phases, (-wide - around, -around),
                      (wide + around, height + around), periodic=True)  # fmt: skip
    period, depth = CAI["period"], CAI["depth"]
    side = 0.5 * (period - depth)
    levels = np.concatenate([np.linspace(0.0, side, 3)[:-1],
                             np.linspace(side, side + depth, layers + 1),
                             np.linspace(side + depth, period, 3)[1:]])  # fmt: skip
    mesh = section.extruded(heights=levels)
    z = mesh.nodes[mesh.elements].mean(axis=1)[:, 2]
    mesh = mesh.select((mesh.phase == PLATE) | ((z > side) & (z < side + depth)))
    return TetMesh(mesh.nodes, mesh.elements, mesh.phase, mesh.lower, mesh.upper,
                   periodic=True).quadratic()  # fmt: skip


def beam_materials(mesh, *, poisson: float | None = None, light: bool = False) -> dict:
    """The materials of the phases of :func:`beam_cell`, their densities such that the mass that
    hangs and that of the frame (with the plates over it) are those of the article:
    ``poisson`` that of the curved beams, whose own mass is left out with ``light``."""
    from morphogen.homogenization.materials import Material

    c = CAI
    nu = c["poisson"] if poisson is None else float(poisson)
    volumes = np.bincount(mesh.phase, mesh.volumes(), minlength=SPACER + 1)
    over = 2.0 * c["plate_width"] * c["plate_thickness"] * c["depth"] * c["plate_density"]
    frame = (c["frame_mass"] - over) / (volumes[FRAME] + volumes[SPACER])
    swell = np.log1p(c["precompression"] / _spacer_height())
    return {
        PLATE: Material(young=c["plate_young"], poisson=c["plate_poisson"],
                        density=c["plate_density"]),
        FRAME: Material(young=c["young"], poisson=c["poisson"], density=frame),
        BEAM: Material(young=c["young"], poisson=nu,
                       density=c["density"] * (1e-3 if light else 1.0)),
        MASS: Material(young=c["young"], poisson=c["poisson"],
                       density=c["mass"] / volumes[MASS]),
        SPACER: Material(young=c["young"], poisson=0.0, density=frame,
                         expansion=(0.0, float(swell), 0.0)),
    }  # fmt: skip


def _spacer_height() -> float:
    at, rise = LAYOUT, float(CurvedBeam.published().ends[-1][1])
    inside = CAI["height"] - 2.0 * (CAI["plate_thickness"] + at["slab"])
    return inside - 2.0 * rise - at["mass"] - at["crosshead"]
