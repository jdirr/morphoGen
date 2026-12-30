"""The onset of a crack at a notch, a hole or a corner, by the coupled criterion of strength and
energy (morphogen.fracture.onset, onset_body, onset_search, theory.md §439).

Exact references: the cracks at a straight edge (Koiter) and in a cracked body, the hole of
Kirsch, the singular field of a notch (Williams); independent computations: the finite elements
of the exact field against the closed form of the notch, the homogenization of the cracked cell
against the energies of its path; and measurements: the critical intensities of notched
specimens gathered by Leguillon (2002) and Tanne et al. (2018), the failure loads of the notched
beams of Dunn et al. (1997) and of the plates with a hole of Sapora et al. (2018) and of Li &
Zhang (2006).
"""

import csv
import json
import math
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from morphogen import Domain
from morphogen.config import ConfigError, load_config
from morphogen.fracture import (
    CrackOnsetProblem,
    body_path,
    first_crack,
    hole_path,
    hot_spots,
    notch_exponent,
    notch_factor,
    notch_onset,
    notch_path,
)
from morphogen.fracture import onset as closed
from morphogen.fracture import onset_body as body
from morphogen.fracture import onset_lines as lines_module
from morphogen.fracture import onset_search as search
from morphogen.fracture.onset_lines import CrackLines, _BodyState
from morphogen.fracture.onset_search import crack_onset_options, onset_entry_names
from morphogen.homogenization import homogenize
from morphogen.homogenization.apparent import stiffness_tensor
from morphogen.homogenization.materials import Material
from morphogen.homogenization.plane import PlaneElasticProblem
from morphogen.mesh.conforming import mmg_executable
from morphogen.mesh.triangles import (
    TRI6_NODES,
    TRI_GAUSS,
    TriMesh,
    corner_gradients,
    jacobian_ratios,
    plane_mesh,
    rectangle_mesh,
)
from morphogen.models.union import PrimitiveUnion
from morphogen.pipeline import run
from morphogen.primitives import Segments

E, NU = 1000.0, 0.3
MODULUS = E / (1 - NU**2)
SOLID = Material(young=E, poisson=NU)
EDGE = 1.1215222552  # K / (sigma sqrt(pi l)) of a short crack at a straight edge (Koiter)
#: Strengths and toughnesses of materials (K_Ic in MPa m^1/2, the strength in MPa), and the
#: critical intensities measured at notches by their angles, MPa m^(1 - lambda), of the field
#: k (2 pi x)^(lambda - 1): Tanne et al. 2018 (tables of their appendix A)
NOTCHED = {
    "steel at -50 C": (52, 1170, {30: 60.97, 60: 65.81, 90: 88.62, 120: 142.74, 140: 243.73}),
    "PVC foam H100": (0.26, 4.02, {0: 0.26, 90: 0.36, 140: 0.89, 155: 1.42}),
    "PVC foam H130": (0.34, 5.70, {0: 0.34, 90: 0.49, 140: 1.22, 155: 1.90}),
    "PVC foam H200": (0.57, 9.38, {0: 0.57, 90: 0.81, 140: 2.02, 155: 3.24}),
    "duraluminium": (50.6, 705, {20: 53.55, 40: 57.1, 60: 60.5, 80: 66.34, 100: 80.15,
                                 120: 102.0, 140: 150.44, 160: 291.75, 180: 705.27}),
    "plexiglass": (1.86, 104.9, {20: 1.87, 40: 1.85, 60: 2.17, 80: 2.44, 100: 3.06, 120: 4.35,
                                 140: 8.86, 160: 28.62, 180: 104.85}),
    "PMMA": (1.03, 124, {60: 1.39, 90: 2.05, 120: 3.87}),
}  # fmt: skip
#: The notched beams of PMMA of Dunn et al. (1997) in three-point bending, by their depths (mm) and
#: openings: the nominal stress at failure (MPa) and the critical intensity, MPa m^(1 - lambda)
BENT = {
    1.78: {60: (17.29, 0.580), 90: (19.52, 0.882), 120: (25.05, 2.047)},
    3.56: {60: (12.95, 0.606), 90: (13.95, 0.857), 120: (18.67, 1.988)},
    5.33: {60: (8.78, 0.531), 90: (11.48, 0.900), 120: (14.41, 1.935)},
    7.11: {60: (7.35, 0.576), 90: (8.97, 0.907), 120: (9.55, 1.660)},
}
SPAN, HIGH = 76.2, 17.8  # of these beams


def _has_mmg2d() -> bool:
    try:
        mmg_executable(None, "mmg2d")
    except RuntimeError:
        return False
    return True


needs_mmg2d = pytest.mark.skipif(not _has_mmg2d(), reason="mmg2d (pymmg) is not installed")


def plate(radius=1.0, half=40.0, rings=17, n=48, periodic=False):
    """A square ``2 half`` wide with a circular hole at its centre, six-node triangles curved
    along the hole."""
    angle = np.linspace(0, 2 * math.pi, n + 1)[:-1]
    square = 1 / np.maximum(np.abs(np.cos(angle)), np.abs(np.sin(angle)))
    share = (np.arange(rings + 1) / rings) ** 2
    r = np.geomspace(radius, half, rings + 1)[:, None] * (1 - share[:, None] * (1 - square))
    nodes = np.stack([r * np.cos(angle), r * np.sin(angle)], axis=2).reshape(-1, 2)
    side = np.abs(np.abs(nodes) - half) < 1e-9 * half
    nodes[side] = np.sign(nodes[side]) * half
    i, j = np.meshgrid(np.arange(rings), np.arange(n), indexing="ij")
    a, b = (i * n + j).ravel(), ((i + 1) * n + j).ravel()
    c, d = ((i + 1) * n + (j + 1) % n).ravel(), (i * n + (j + 1) % n).ravel()
    tri = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    mesh = TriMesh(nodes, tri, np.zeros(len(tri), int), (-half, -half), (half, half), periodic)
    mesh = mesh.quadratic()
    out = np.linalg.norm(mesh.nodes, axis=1)
    near = (out < 1.0001 * radius) & (out > 0.9 * radius)
    mesh.nodes[near] *= radius / out[near][:, None]
    return mesh


def holes(centres, radii, side=1.0, size=0.12):
    """The periodic mesh of a square cell with circular holes (the phase 1), anywhere in it."""
    centres = np.asarray(centres, dtype=float).reshape(-1, 2)
    ends = [np.column_stack([centres, np.full(len(centres), z)]) for z in (0.0, side)]
    rods = Segments(*ends, np.asarray(radii, dtype=float), round_caps=True)
    box = Domain((side, side, side), periodic=True)
    return plane_mesh(PrimitiveUnion(box, segments=rods), size=size, order=2)


def notched(lower, upper, cells, void, scale=1.0):
    """A specimen, the six-node mesh of a rectangle without its triangles whose centres are in the
    ``void``, a function of their coordinates; ``scale`` times as large."""
    mesh = rectangle_mesh(lower, upper, cells, periodic=False)
    x, y = mesh.nodes[mesh.elements[:, :3]].mean(axis=1).T
    used, corners = np.unique(mesh.elements[~void(x, y)], return_inverse=True)
    corners, box = corners.reshape(-1, 3), (scale * mesh.lower, scale * mesh.upper)
    phase = np.zeros(len(corners), dtype=int)
    return TriMesh(scale * mesh.nodes[used], corners, phase, *box, False).quadratic()


def beam(depth, opening, radius=0.0, turn=15.0, growth=1.5, half=42.0):
    """A beam of :data:`BENT` with a V-notch in the middle of its lower side: six-node triangles
    along rays from the root of the notch, or from the circle of the ``radius`` that rounds it, to
    the sides, ``turn`` degrees apart; nodes at the root, the supports and the load."""
    slope, tip, centre = math.radians(opening) / 2, 1j * depth, 1j * (depth - radius)
    mouth = (depth + radius * (1 / math.sin(slope) - 1)) * math.tan(slope)
    sides, ends = [mouth, SPAN / 2, half, half + 1j * HIGH, 1j * HIGH], [complex(mouth)]
    for a, b in pairwise(sides):
        first, last = np.angle(a - tip), np.angle(b - tip)
        count = 1 + math.ceil(math.degrees(last - first) / turn)
        way, normal = np.exp(1j * np.linspace(first, last, count)[1:]), np.conj(b - a)
        ends += list(tip + way * (normal * (a - tip)).imag / (normal * way).imag)
    ends = np.array(ends + [-np.conj(p) for p in ends[-2::-1]])
    seen = np.unwrap(np.angle(ends - tip))
    seen = slope + (seen - seen[0]) / (seen[-1] - seen[0]) * (math.pi - 2 * slope)
    root = centre + radius * np.exp(1j * seen)
    far, start = np.abs(ends - root), 0.35 * (radius or 1e-3)
    rings, m = 1 + math.ceil(math.log(far.max() / start) / math.log(growth)), len(ends)
    share = np.concatenate([[0 * far], np.geomspace(start + 0 * far, far, rings)]) / far
    points = (root + share * (ends - root)).ravel()
    a = (np.arange(rings)[:, None] * m + np.arange(m - 1)).ravel()
    b, c, d = a + m, a + m + 1, a + 1
    short = np.abs(points[a] - points[c]) < np.abs(points[b] - points[d])  # (the diagonals)
    tri = np.concatenate([np.where(short, [a, b, c], [a, b, d]).T,
                          np.where(short, [a, c, d], [b, c, d]).T])  # fmt: skip
    if radius == 0:
        tri[tri < m] = 0
        tri = tri[[len(set(t)) == 3 for t in tri.tolist()]]
    used, tri = np.unique(tri, return_inverse=True)
    nodes, tri = np.column_stack([points[used].real, points[used].imag]), tri.reshape(-1, 3)
    phase = np.zeros(len(tri), dtype=int)
    mesh = TriMesh(nodes, tri, phase, (-half, 0.0), (half, HIGH), False).quadratic()
    if radius:  # (the middles of the edges of the circle)
        off = mesh.nodes - [0.0, centre.imag]
        out = np.hypot(*off.T)
        near = np.abs(out - radius) < 0.06 * radius
        near &= off[:, 1] > radius * math.sin(slope) * (1 - 1e-9)
        mesh.nodes[near] += off[near] * (radius / out[near] - 1)[:, None]
    return mesh


def pierced(cells, void, band=None):
    """The periodic mesh of a unit cell cut in squares, whose triangles are in the phase 1 (the
    pores) in the ``void``, and in the phase 2 in the ``band``, functions of their centres."""
    mesh = rectangle_mesh((0, 0), (1, 1), (cells, cells), order=2)
    x, y = mesh.nodes[mesh.elements[:, :3]].mean(axis=1).T
    if band is not None:
        mesh.phase[band(x, y)] = 2
    mesh.phase[void(x, y)] = 1
    return mesh


def energies(path, exact):
    """The energies of a path over those of an exact one, at its lengths."""
    logs = np.interp(np.log(path.length), np.log(exact.length), np.log(exact.released))
    return path.released / np.exp(logs)


# --- the sharp notch ----------------------------------------------------------------------


def test_the_factor_of_a_notch_ends_at_a_crack_and_at_an_edge():
    """``K = psi k l^(lambda - 1/2)``: the continuation of a crack, where ``k`` is ``K / sqrt(2
    pi)``, and the crack at a straight edge (Koiter); it decreases in between."""
    assert notch_factor(0.0) == pytest.approx(math.sqrt(2 * math.pi), rel=1e-9)
    assert notch_factor(180.0) == pytest.approx(EDGE * math.sqrt(math.pi), rel=1e-9)
    factors = [notch_factor(a) for a in range(0, 181, 15)]
    assert np.all(np.diff(factors) < 0)


def test_the_onset_at_a_crack_and_at_an_edge():
    """The toughness alone breaks a cracked body, the strength alone a smooth one."""
    crack = notch_onset(0.0, 10.0, 0.05, MODULUS)
    assert crack.load == pytest.approx(math.sqrt(MODULUS * 0.05 / (2 * math.pi)), rel=1e-9)
    assert crack.excess == pytest.approx(1.0)
    assert crack.energy_load == crack.load and crack.ruled_by == "energy"
    path = notch_path(0.0, MODULUS).onset(10.0, 0.05)
    assert path.energy_load == pytest.approx(crack.load, rel=1e-6) and path.ruled_by == "energy"
    edge = notch_onset(180.0, 10.0, 0.05, MODULUS)
    assert edge.load == pytest.approx(10.0)
    assert edge.strength_load == 10.0 and edge.ruled_by == "strength"
    assert edge.length == pytest.approx(2 * MODULUS * 0.05 / (EDGE**2 * math.pi * 100), rel=1e-8)
    assert edge.excess == pytest.approx(2.0)
    with pytest.raises(ValueError, match="stress: one of"):
        notch_onset(90.0, 1.0, 1.0, 1.0, stress="far")


@pytest.mark.parametrize("stress", ["point", "mean"])
@pytest.mark.parametrize("opening", [0.0, 45.0, 90.0, 130.0, 165.0, 180.0])
def test_the_path_of_a_notch_gives_its_closed_form(opening, stress):
    """The criterion applied to the sampled path finds the exact load and length."""
    exact = notch_onset(opening, 3.0, 2e-5, MODULUS, stress=stress)
    found = notch_path(opening, MODULUS, reach=100 * exact.length).onset(3.0, 2e-5, stress=stress)
    assert found.load == pytest.approx(exact.load, rel=1e-5)
    assert found.length == pytest.approx(exact.length, rel=1e-3)
    assert found.excess == pytest.approx(exact.excess, rel=2e-3)
    assert found.resolved and found.arrest == math.inf


def test_the_table_of_leguillon():
    """The critical intensities of PMMA computed by Leguillon (2002, table 2) with the matched
    asymptotics and finite elements, those that Dunn et al. (1997) measured."""
    modulus, toughness, strength = 2300.0 / (1 - 0.36**2), 0.394, 124.0  # MPa, N/mm
    opening = [0, 30, 45, 60, 90, 120, 150, 165, 180]
    published = [0.40, 0.41, 0.43, 0.47, 0.72, 1.72, 8.48, 27.42, 124.0]  # MPa m^(1 - lambda)
    lengths = [10.3, 10.5, 10.6, 10.8, 12.1, 14.6, 20.0, 26.1, 32.4]  # micrometres
    found = [notch_onset(a, strength, toughness, modulus) for a in opening]
    loads = [f.load * 1e-3 ** (1 - notch_exponent(a)) for f, a in zip(found, opening, strict=True)]
    np.testing.assert_allclose(loads, published, rtol=0.025)
    np.testing.assert_allclose([1e3 * f.length for f in found], lengths, rtol=0.06)
    for angle, value in {0: 0.41, 45: 0.44, 60: 0.57, 90: 0.89, 120: 1.91}.items():
        assert loads[opening.index(angle)] == pytest.approx(value, rel=0.2)


def test_the_intensities_measured_at_notches():
    """38 measurements on seven materials (Tanne et al. 2018), from the strength and the
    toughness alone: 7 % away on average. The other statement of the condition on the stress, by
    its mean, is farther here."""
    errors = {"point": [], "mean": []}
    for toughness, strength, measured in NOTCHED.values():
        for angle, value in measured.items():
            for stress, out in errors.items():
                k = notch_onset(angle, strength, toughness**2, 1.0, stress=stress).load
                out.append(k * (2 * math.pi) ** (1 - notch_exponent(angle)) / value - 1)
    assert len(errors["point"]) == 38
    assert np.abs(errors["point"]).mean() < 0.075
    assert np.abs(errors["point"]).max() < 0.25
    assert np.abs(errors["mean"]).mean() > np.abs(errors["point"]).mean()


def test_a_notch_whatever_the_size():
    """The load of a notched body falls with its size as ``size^(lambda - 1)``: not at all for a
    straight edge, as the square root for a crack."""
    for opening in (0.0, 90.0, 150.0, 180.0):
        power = notch_exponent(opening) - 1
        path = notch_path(opening, MODULUS)  # under k = 1 in the body of size 1
        loads = [o.load for o in path.size_effect([1.0, 10.0], 1.0, 1e-6)]
        # the same nominal stress makes a k that grows as size^(1 - lambda): that of the
        # scaled path stays the stress at the same place of the body
        assert loads[1] / loads[0] == pytest.approx(10.0**power, rel=1e-4)


# --- the circular hole --------------------------------------------------------------------


def test_the_cracks_of_a_hole():
    """Short cracks see the peak of the stress at a straight edge; long ones are those of a
    cracked plate, the hole a part of the crack."""
    for cracks, limit in ((1, lambda s: math.sqrt((s + 2) / (2 * s))),
                          (2, lambda s: math.sqrt((s + 1) / s))):  # fmt: skip
        lengths, factors = closed._hole_factors(cracks, 1000.0)
        assert factors[0].sum() == pytest.approx(3 * EDGE, rel=2e-4)
        assert 2 * factors[0, 0] == pytest.approx(2 * EDGE, rel=2e-4)  # under a uniform tension
        long = lengths > 100
        np.testing.assert_allclose(factors[long].sum(axis=1), [limit(s) for s in lengths[long]],
                                   rtol=0.006)  # fmt: skip
    # two cracks hold each other a little less than one crack alone, at the second order
    one, two = (closed._hole_factors(c, 1000.0)[1].sum(axis=1) for c in (1, 2))
    assert np.all(two >= one * (1 - 1e-6))


@pytest.mark.parametrize(("lateral", "peak"), [(0.0, 3.0), (1.0, 2.0), (-1.0, 4.0)])
def test_the_size_of_a_hole(lateral, peak):
    """A large hole weakens the plate by the peak of its stress, a small one not at all; the
    strength of the plate grows as the hole shrinks, whichever the criterion."""
    path = hole_path(1.0, MODULUS, lateral=lateral)
    for stress in ("point", "mean"):
        found = path.size_effect([1e4, 100, 10, 1, 0.1, 0.01], 1.0, 1 / MODULUS, stress=stress)
        loads = np.array([o.load for o in found])
        assert loads[0] == pytest.approx(1 / peak, rel=0.002)
        assert np.all(np.diff(loads) > 0) and loads[-1] == pytest.approx(1.0, abs=0.02)
        assert found[0].ruled_by == "strength" and all(o.resolved for o in found[:-1])
    with pytest.raises(ValueError, match="lateral"):
        hole_path(1.0, MODULUS, lateral=3.5)
    with pytest.raises(ValueError, match="cracks: 1 or 2"):
        hole_path(1.0, MODULUS, cracks=3)


@pytest.mark.parametrize("lateral", [1.0, 1.5, 2.0, 2.5, 2.9])
def test_a_hole_whose_stress_peaks_away_from_its_edge(lateral):
    """Under a large lateral tension the stress grows from the edge of the hole on: at every point
    of the crack, it is that of the edge that counts (it was once that of the tip); on average, the
    crack that has it the highest."""
    path = hole_path(1.0, MODULUS, lateral=lateral).scaled(1e5)
    edge = path.onset(1.0, 1 / MODULUS)
    assert edge.load == pytest.approx(1 / (3 - lateral), rel=1e-3)
    mean = path.onset(1.0, 1 / MODULUS, stress="mean")
    want = min(1 / (3 - lateral), 1 / (path.pull[:, 0] / path.length).max())
    assert mean.load == pytest.approx(want, rel=1e-3)
    for found in (edge, mean):
        assert found.ruled_by == "strength"
        assert found.load >= max(found.strength_load, found.energy_load) * (1 - 1e-9)


def test_the_plates_with_a_hole_that_broke():
    """The gross stress at which plates 40 mm wide with a central hole of 0.5 to 4 mm broke
    (Sapora et al. 2018, means of three), PMMA and polystyrene: the coupled criterion, by the mean
    of the stress, is 5 % away on average; the peak of the stress alone foresees half of it, the
    strength of the plate without hole up to twice."""
    plates = {  # the thickness (mm), K_Ic (MPa m^1/2), the strength (MPa), the loads (kN)
        "PMMA": (10.0, 1.96, 70.5, {0.5: 22.2, 1.0: 17.25, 2.0: 14.6, 4.0: 12.2}),
        "GPPS": (8.0, 1.40, 30.0, {0.5: 8.73, 1.0: 6.95, 2.0: 5.80, 4.0: 5.05}),
    }
    errors, peaks = [], []
    for thick, toughness, strength, loads in plates.values():
        for diameter, load in loads.items():
            width = math.sqrt(1 / math.cos(math.pi * diameter / 80))  # (of a finite plate)
            path = hole_path(diameter / 2, 1.0)
            found = path.onset(strength, 1e3 * toughness**2, stress="mean")
            measured = 1e3 * load / (thick * 40.0)
            errors.append(found.load / width / measured - 1)
            peaks.append(strength / 3 / measured - 1)
    assert np.abs(errors).mean() < 0.07 and np.abs(errors).max() < 0.13
    assert np.mean(peaks) < -0.3


def test_the_plates_of_li_and_zhang():
    """Plates of PMMA with a hole of 0.6 to 3 mm (Li & Zhang 2006): the loads of their table 1, by
    the stress and by ``K`` at the distance that makes the two criteria of a straight edge agree;
    and a limit of the coupled criterion, 21 to 37 % too low with the toughness that they measured
    on a crack in growth (1 MPa m^1/2), 1 to 12 % with that of the plates above (1.96)."""
    modulus, energy, strength = 3000.0 / (1 - 0.36**2), 0.29, 72.0  # MPa, N/mm
    toughness = math.sqrt(modulus * energy)
    at = modulus * energy / (math.pi * (EDGE * strength) ** 2)
    assert at == pytest.approx(0.04875, rel=0.002)
    table = {0.05: (0.91, 0.93), 0.1: (0.75, 0.82), 0.6: (0.44, 0.46), 1.2: (0.39, 0.40),
             2.0: (0.37, 0.37), 3.0: (0.36, 0.36)}  # fmt: skip
    measured = {0.6: 55.1, 1.2: 50.0, 2.0: 42.5, 3.0: 34.7}  # the means of their tests, MPa
    low = {1.0: [], 1.96: []}
    for diameter, (by_k, by_stress) in table.items():
        path = hole_path(diameter / 2, modulus)
        k = np.interp(at, path.length, np.sqrt(modulus * np.gradient(path.released, path.length)))
        assert toughness / k / strength == pytest.approx(by_k, abs=0.015)
        assert 1 / np.interp(at, path.x, path.stress) == pytest.approx(by_stress, abs=0.015)
        if diameter in measured:
            for k_ic, errors in low.items():
                load = path.onset(strength, 1e3 * k_ic**2 / modulus).load
                errors.append(load / measured[diameter] - 1)
    assert -0.38 < min(low[1.0]) and max(low[1.0]) < -0.2
    assert -0.13 < min(low[1.96]) and max(low[1.96]) < 0


# --- the finite elements ------------------------------------------------------------------


def test_the_beams_of_dunn():
    """Twelve kinds of notched beams of PMMA in bending. The energies of their short cracks give the
    intensities that Dunn et al. (1997) computed at their loads; the coupled criterion, without any
    fit, the loads: too low by a seventh for a sharp notch, by 4 % once its tip has the radius that
    they give as the largest (25.4 micrometres, more than the length of the first crack)."""
    modulus, strength, toughness = 2300.0 / (1 - 0.36**2), 124.0, 1.02 * math.sqrt(1000)
    solid, nominal = Material(young=2300.0, poisson=0.36), 1.5 * SPAN / HIGH**2
    ratios = {0.0: [], 0.0254: []}
    for depth, tests in BENT.items():
        for opening, (measured, critical) in tests.items():
            for radius, out in ratios.items():
                path = body_path(beam(depth, opening, radius), solid, (0.0, depth), (0.0, 1.0),
                                 forces=[((0.0, HIGH), (0.0, -1.0))], length=1.0, smallest=1e-3,
                                 supports=[((-SPAN / 2, 0.0), "xy"),
                                           ((SPAN / 2, 0.0), "y")])  # fmt: skip
                crack = path.onset(strength, toughness**2 / modulus)
                out.append(crack.load * nominal / measured)
                assert crack.resolved and 0.008 < crack.length < 0.022
                if radius == 0:
                    power = notch_exponent(opening)
                    near = (path.length > 3e-3) & (path.length < 0.03)
                    length = path.length[near]
                    k = np.sqrt(2 * power * modulus * path.released[near])
                    k /= notch_factor(opening) * length**power
                    k = np.polyfit(length, k, 1)[1] * measured / nominal  # (to no length)
                    assert k == pytest.approx(critical * 1000 ** (1 - power), rel=0.01)
    sharp, rounded = np.array(ratios[0.0]), np.array(ratios[0.0254])
    assert np.all(rounded > sharp)
    assert sharp.mean() == pytest.approx(0.86, abs=0.02)
    assert rounded.mean() == pytest.approx(0.96, abs=0.02)
    assert np.abs(rounded - 1).mean() < 0.08 and np.abs(rounded - 1).max() < 0.13


def test_the_crack_at_a_straight_edge():
    """The energy released by a short crack at the edge of a wide body, exact (Koiter), under a
    uniform stress; the relative sizes of the elements do not matter."""
    mesh = rectangle_mesh((0, 0), (1, 2), (5, 10), order=2, periodic=False)
    for growth, error in ((0.1, 0.006), (0.3, 0.013)):
        path = body_path(mesh, SOLID, (0.0, 1.0), (1.0, 0.0), stress=(0.0, 1.0, 0.0),
                         length=0.02, smallest=2e-5, growth=growth)  # fmt: skip
        ratio = path.released / (EDGE**2 * math.pi / MODULUS * path.length**2 / 2)
        assert ratio[path.length < 0.012].mean() == pytest.approx(1.0, abs=error)
        np.testing.assert_allclose(path.stress, 1.0, atol=1e-6)
    assert path.modulus == pytest.approx(MODULUS)
    # the coupled criterion: the strength (the load at which the energy allows it too)
    assert path.onset(1.0, 1e-3 / MODULUS).load == pytest.approx(1.0, rel=1e-6)


def test_the_cracks_of_a_hole_by_finite_elements():
    """One and two cracks at the edge of a hole in a wide plate, against the integral equation of
    their dislocations: two independent computations of the energies."""
    mesh = plate()
    for cracks in (1, 2):
        starts, ways = [(1.0, 0.0), (-1.0, 0.0)][:cracks], [(1.0, 0.0), (-1.0, 0.0)][:cracks]
        path = body_path(mesh, SOLID, starts, ways, stress=(0.0, 1.0, 0.0), length=8.0,
                         smallest=4e-4)  # fmt: skip
        exact = hole_path(1.0, MODULUS, cracks=cracks)
        ratio = energies(path, exact) / cracks
        some = (path.length > 0.02) & (path.length < 4)
        assert ratio[some].mean() == pytest.approx(1.0, abs=0.01)
        assert np.abs(ratio[some] - 1).max() < 0.02
        assert path.root == pytest.approx(3.0, rel=0.01)
        stress = np.interp(path.x, np.append(0, exact.x), np.append(3.0, exact.stress))
        np.testing.assert_allclose(path.stress, stress, rtol=0.006)
        for size in (100.0, 10.0, 1.0, 0.3):
            for by in ("point", "mean"):
                found, want = (p.scaled(size).onset(1.0, 1 / MODULUS, stress=by)
                               for p in (path, exact))  # fmt: skip
                assert found.load == pytest.approx(want.load, rel=0.01)


def williams(opening, angle):
    """The stresses (rr, tt, rt) at 1 from the root of a V-notch, in the symmetric singular field
    whose normal stress ahead of the root is 1 (Williams 1952)."""
    s, a = notch_exponent(opening), math.pi - math.radians(opening) / 2
    p, m = s + 1, s - 1
    c = -math.cos(m * a) / math.cos(p * a)

    def f(t, order):
        turn = order * math.pi / 2
        return c * p**order * np.cos(p * t + turn) + m**order * np.cos(m * t + turn)

    unit = s * p * f(0.0, 0)
    return ((f(angle, 2) + p * f(angle, 0)) / unit, s * p * f(angle, 0) / unit,
            -s * f(angle, 1) / unit)  # fmt: skip


@pytest.mark.parametrize("opening", [60.0, 90.0, 120.0])
def test_the_closed_form_of_a_notch_by_finite_elements(opening):
    """A sector of a disc about the root of a notch, under the tractions of its exact field on
    its arc: the finite elements of the crack that appears give the energy of the closed form."""
    s, a = notch_exponent(opening), math.pi - math.radians(opening) / 2
    angles = np.linspace(-a, a, 2 * round(8 * a / math.pi) + 1)
    r = np.geomspace(0.1, 1.0, 8)
    around = np.column_stack([np.cos(angles), np.sin(angles)])
    nodes = np.concatenate([[[0.0, 0.0]], (r[:, None, None] * around).reshape(-1, 2)])
    n, tri = len(angles), []
    for j in range(n - 1):
        tri.append((0, 1 + j, 2 + j))
        for i in range(len(r) - 1):
            p, q = 1 + i * n + j, 1 + (i + 1) * n + j
            tri += [(p, q, q + 1), (p, q + 1, p + 1)]
    mesh = TriMesh(nodes, np.array(tri), np.zeros(len(tri), int), nodes.min(axis=0),
                   nodes.max(axis=0), False).quadratic()  # fmt: skip
    force = np.zeros((mesh.n_nodes, 2))
    points, weights = np.polynomial.legendre.leggauss(4)
    e = mesh.elements
    arc = np.concatenate([e[:, [0, 1, 3]], e[:, [1, 2, 4]], e[:, [2, 0, 5]]])
    out = np.linalg.norm(mesh.nodes, axis=1) > 0.999
    for i, j, k in arc[out[arc[:, :2]].all(axis=1)]:
        side = mesh.nodes[j] - mesh.nodes[i]
        for t, w in zip((1 + points) / 2, weights / 2, strict=True):
            x = mesh.nodes[i] + t * side
            turn, size = math.atan2(x[1], x[0]), np.linalg.norm(x) ** (s - 1)
            rr, tt, rt = (size * v for v in williams(opening, turn))
            axes = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
            pull = axes @ np.array([[rr, rt], [rt, tt]]) @ axes.T @ [side[1], -side[0]]
            for node, shape in ((i, (1 - t) * (1 - 2 * t)), (k, 4 * t * (1 - t)),
                                (j, t * (2 * t - 1))):  # fmt: skip
                force[node] += w * shape * pull
    loaded = np.flatnonzero(np.abs(force).any(axis=1))
    path = body_path(mesh, SOLID, (0.0, 0.0), (1.0, 0.0), length=0.01, smallest=1e-5,
                     forces=[(mesh.nodes[k], force[k]) for k in loaded],
                     supports=[((1.0, 0.0), "xy"), ((0.1, 0.0), "y")])  # fmt: skip
    ratio = energies(path, notch_path(opening, MODULUS))
    some = (path.length > 2e-4) & (path.length < 1e-3)  # (small before the sector)
    assert ratio[some].mean() == pytest.approx(1.0, abs=0.006)
    x = path.x > 3e-4
    np.testing.assert_allclose(path.stress[x], path.x[x] ** (s - 1), rtol=0.005)


CUBIC = Material(stiffness=np.array([[1684.0, 1214, 1214, 0, 0, 0], [1214, 1684, 1214, 0, 0, 0],
                                     [1214, 1214, 1684, 0, 0, 0], [0, 0, 0, 754, 0, 0],
                                     [0, 0, 0, 0, 754, 0], [0, 0, 0, 0, 0, 754]]))  # fmt: skip


def side_by_side(mesh):
    """Two copies of a periodic mesh along x, one cell."""
    step = np.array([mesh.size[0], 0.0])
    nodes, place = np.unique(np.concatenate([mesh.nodes, mesh.nodes + step]).round(9), axis=0,
                             return_inverse=True)  # fmt: skip
    elements = place.ravel()[np.concatenate([mesh.elements, mesh.elements + mesh.n_nodes])]
    return TriMesh(nodes, elements, np.tile(mesh.phase, 2), mesh.lower, mesh.upper + step, True)


@pytest.mark.parametrize("solid", ["one phase", "two phases", "grains", "two pores"])
def test_the_energies_are_those_of_the_cracked_cell(solid, monkeypatch):
    """The energies of all the lengths come from one factorization: they are those that the
    homogenization of the package gives for the cell meshed with the crack, at a given
    macroscopic stress and at a given strain, for the longest crack and for others, beyond a
    pore too."""
    monkeypatch.setattr(body, "TIP", 0.0)
    mesh = plate(0.25, 0.5, rings=6, n=24, periodic=True)
    reach = 0.15
    if solid == "two pores":  # the crack breaks a ligament and goes on in the next one
        mesh, reach = side_by_side(mesh), 1.1
    materials, middle = {0: SOLID}, mesh.nodes[mesh.elements[:, :3]].mean(axis=1)
    beyond = np.abs(middle[:, 0]) > 0.36
    if solid == "two phases":
        mesh.phase[beyond], materials[1] = 1, Material(young=3 * E, poisson=0.2)
    if solid == "grains":
        mesh.cell, mesh.orientations = beyond.astype(int), np.array([[0.3, 0, 0], [1.1, 0, 0]])
        materials = {0: CUBIC}
    way, start = np.array([1.0, 0.0]), np.array([0.25, 0.0])

    def size(at):
        t = np.clip((at - start) @ way, 0, reach)
        off = np.linalg.norm(at - start - t[:, None] * way, axis=1)
        return 0.005 + 0.4 * off + (0.1 * t if solid == "two pores" else 0.0)

    work = body._Mesh(mesh)
    work.refine(size)
    first = int(np.argmin(np.linalg.norm(work.points - start, axis=1)))
    chains, ended = work.cut(first, way, reach)
    assert not ended and len(chains) == (2 if solid == "two pores" else 1)
    cracks = [[*chains[:c], chain[:k]] for c, chain in enumerate(chains)
              for k in (len(chain) // 2, len(chain))]  # fmt: skip

    def stiffness(chains):
        opened, *_ = work.opened(chains)
        opened.periodic = True
        c = stiffness_tensor(PlaneElasticProblem(opened, materials, plane="strain"))[0]
        return c[np.ix_([0, 1, 5], [0, 1, 5])]

    opened, master, lips = work.opened(chains)
    whole = stiffness([])
    broken = [stiffness(crack) for crack in cracks]
    for load in ((0.0, 1.0, 0.0), (0.3, 1.0, 0.5)):
        strain = np.linalg.solve(whole, load)
        for unit in ({"stress": load}, {"strain": strain}):
            loads = body._loads(mesh, *(unit.get(k) for k in ("stress", "strain")), None, None)
            path = body._path(body._Body(opened, master, materials, "strain", loads), lips,
                              chains, np.zeros(len(chains), dtype=int), work, [way])  # fmt: skip
            for crack, soft in zip(cracks, broken, strict=True):
                if "stress" in unit:
                    want = 0.5 * np.dot(load, np.linalg.solve(soft, load) - strain)
                else:
                    want = 0.5 * strain @ (whole - soft) @ strain
                length = (work.points[crack[-1][-1]] - start) @ way
                at = int(np.argmin(np.abs(path.length - length)))
                assert path.released[at] == pytest.approx(want * mesh.box_area(), rel=2e-6)
    assert path.phases == ((0, 1) if solid == "two phases" else (0,))
    if solid == "two pores":
        assert path.pores == pytest.approx((0.5,), abs=1e-6)
        assert path.length[-1] - path.crossed[-1].sum() == pytest.approx(0.5, abs=1e-3)
    else:
        np.testing.assert_allclose(path.crossed.sum(axis=(1, 2)), path.length)


def test_the_lips_that_would_press():
    """Under a compression the crack at the pole of a hole opens where the plate is stretched, and
    would close where it is not: the onset says so."""
    path = body_path(plate(), SOLID, (0.0, 1.0), (0.0, 1.0), stress=(-0.1, -1.0, 0.0), length=10.0)
    assert path.root == pytest.approx(1 - 3 * 0.1, rel=0.02)
    assert path.stress[-1] == pytest.approx(-0.1, abs=0.01)
    short = path.onset(1.0, 0.1 / MODULUS)
    assert short.resolved and not short.closed
    assert short.arrest < 0.5  # (it stops where the plate is no longer stretched)
    assert not path._presses(0.1) and path._presses(5.0)


def test_the_plane_stress_and_a_specimen():
    """A plate in plane stress is one in plane strain with other constants; the uniform tractions
    on the sides of a specimen are its stress; the supports and the forces of a beam."""
    mesh = plate(1.0, 5.0, rings=8, n=32)
    other = Material(young=E * (1 + 2 * NU) / (1 + NU) ** 2, poisson=NU / (1 + NU))
    way = {"stress": (0.2, 1.0, 0.3), "length": 2.0}
    thin = body_path(mesh, SOLID, (1.0, 0.0), (1.0, 0.0), plane="stress", **way)
    thick = body_path(mesh, other, (1.0, 0.0), (1.0, 0.0), **way)
    np.testing.assert_allclose(thin.released, thick.released, rtol=1e-9)
    assert thin.modulus == pytest.approx(E) and thick.modulus == pytest.approx(E)
    # a beam 1 deep under three points: the stress 1.5 F S / (b h^2) of the opposite face
    beam = rectangle_mesh((0, 0), (12, 1), (48, 4), order=2, periodic=False)
    path = body_path(beam, SOLID, (6.0, 0.0), (0.0, 1.0), length=0.8, plane="stress",
                     forces=[((6.0, 1.0), (0.0, -1.0))],
                     supports=[((1.0, 0.0), "xy"), ((11.0, 0.0), "y")])  # fmt: skip
    assert path.root == pytest.approx(1.5 * 10, rel=0.03)
    assert path.stress[-1] < 0 < path.stress[0]  # (compressed beyond its middle)
    found = path.onset(1.0, 0.1 / E)
    assert found.length < 0.4 and found.load > 1.0 / path.root


def test_the_first_crack_whatever_the_units():
    """The same cell and solid in other units of length: the same load (the trace of stiffness
    that holds the loose parts of a body once grew with the square of its size)."""
    mesh, loads = plate(0.25, 0.5, rings=6, n=24, periodic=True), []
    for unit in (1.0, 1e-6, 1e5):
        same = TriMesh(mesh.nodes * unit, mesh.elements, mesh.phase, mesh.lower * unit,
                       mesh.upper * unit, True)  # fmt: skip
        found = first_crack(same, SOLID, 1.0, 0.1 * unit / MODULUS, stress=(0.0, 1.0, 0.0),
                            lines=1, turn=0.0)  # fmt: skip
        assert found.onset.length / unit == pytest.approx(found.path.length[0] / unit, abs=0.25)
        loads.append(found.load)
    np.testing.assert_allclose(loads, loads[0], rtol=1e-5)


def test_a_specimen_on_a_mesh_marked_periodic():
    """Under forces a body is a specimen, whatever its mesh says (its opposite sides were once
    held together)."""
    bend = {"forces": [((0.0, 5.0), (0.0, -1.0))],
            "supports": [((-4.0, -5.0), "xy"), ((4.0, -5.0), "y")]}  # fmt: skip
    found = [first_crack(plate(1.0, 5.0, rings=8, n=32, periodic=periodic), SOLID, 1.0,
                         0.1 / MODULUS, lines=1, turn=0.0, **bend)
             for periodic in (True, False)]  # fmt: skip
    assert found[0].load == pytest.approx(found[1].load, rel=1e-9)
    assert found[0].path.start == pytest.approx(found[1].path.start, abs=1e-9)
    paths = [body_path(plate(1.0, 5.0, rings=8, n=32, periodic=periodic), SOLID, (0.0, -1.0),
                       (0.0, -1.0), length=2.0, **bend) for periodic in (True, False)]  # fmt: skip
    np.testing.assert_allclose(paths[0].released, paths[1].released, rtol=1e-9)
    # supports that let it go
    with pytest.raises(ValueError, match="the supports do not hold"):
        first_crack(plate(1.0, 5.0, rings=8, n=32), SOLID, 1.0, 1.0, forces=bend["forces"],
                    supports=[((-4.0, -5.0), "x")])  # fmt: skip


def test_forces_on_a_body_of_another_size():
    """A body five times as large under the same forces bears a stress five times smaller. Its
    first crack is that of the body meshed five times as large, as it is under a stress."""

    def pore(x, y):
        return (abs(x - 0.5) < 0.1) & (abs(y) < 0.1)

    for forced in (True, False):
        found = []
        for scale in (1.0, 5.0):
            unit = {"stress": (0.0, 1.0, 0.0)}
            if forced:
                unit = {"forces": [((0.5 * scale, scale), (0.0, 1.0))],
                        "supports": [("bottom", "xy")]}  # fmt: skip
            mesh = notched((0, -1), (1, 1), (10, 20), pore, scale)
            problem = CrackOnsetProblem(mesh, SOLID, lines=1, turn=0.0, **unit)
            found.append(problem.first(1.0, 0.01 / MODULUS, size=5.0 / scale))
        assert found[0].load == pytest.approx(found[1].load, rel=1e-3)
        about = [np.abs(np.subtract(f.path.start, (2.5, 0.0))) for f in found]  # (four corners)
        np.testing.assert_allclose(about[0], about[1], atol=1e-6)
        assert found[0].path.by_force == found[1].path.by_force == forced
        path, small = found[1].path, found[1].path.scaled(0.2)
        np.testing.assert_allclose(small.length, 0.2 * path.length, rtol=1e-12)
        np.testing.assert_allclose(small.pull, (1.0 if forced else 0.2) * path.pull, rtol=1e-12)
        np.testing.assert_allclose(small.stress, (5.0 if forced else 1.0) * path.stress, rtol=1e-12)
        np.testing.assert_allclose(small.released, (1.0 if forced else 0.04) * path.released,
                                   rtol=1e-12)  # fmt: skip


def test_a_slender_beam_with_a_notch():
    """The moment that breaks a slender cantilever at its notch does not depend on its length: the
    trace of stiffness that holds the loose parts of a body once held the long ones back."""
    moments = []
    for long in (30, 200):
        at = 0.25 * long
        beam = notched((0, 0), (long, 1), (4 * long, 4),
                       lambda x, y, at=at: (x > at) & (x < at + 0.25) & (y > 0.75))  # fmt: skip
        path = body_path(beam, SOLID, (at, 0.75), (0.0, -1.0), length=0.5, smallest=5e-3,
                         forces=[((long, 0.5), (0.0, -1.0))],
                         supports=[("left", "xy")])  # fmt: skip
        moments.append(path.onset(1.0, 0.1 / MODULUS, stress="mean").load * (long - at))
    assert moments[1] == pytest.approx(moments[0], rel=0.01)


def test_a_body_away_from_its_rectangle():
    """A uniform stress acts on the sides of a rectangle: refused where the body does not reach
    them, as are the forces and the supports too far from its nodes to be on it."""

    def beside(x, y):
        away = np.maximum(abs(x - 0.5), abs(y - 0.5))
        return (away > 0.45) | (away < 0.2)

    ring = notched((0, 0), (1, 1), (20, 20), beside)
    with pytest.raises(ValueError, match="does not reach the sides"):
        first_crack(ring, SOLID, 1.0, 0.01 / MODULUS, stress=(0.0, 1.0, 0.0))
    held = {"forces": [((0.5, 0.95), (0.0, 1.0))],
            "supports": [((0.1, 0.05), "xy"), ((0.9, 0.05), "y")]}  # fmt: skip
    path = body_path(ring, SOLID, (0.7, 0.5), (1.0, 0.0), length=0.2, smallest=2e-3, **held)
    assert path.pull[-1] > 0 and np.all(np.diff(path.released) > 0)
    for change in ({"forces": [((0.5, 0.5), (0.0, 1.0))]},
                   {"supports": [((0.1, 0.05), "xy"), ((0.5, 0.5), "y")]}):  # fmt: skip
        with pytest.raises(ValueError, match="is not on the body"):
            body_path(ring, SOLID, (0.7, 0.5), (1.0, 0.0), length=0.2, **{**held, **change})


def test_the_tractions_that_pores_leave_out_of_balance():
    """A uniform stress on a specimen whose pores open on a loaded side pulls it off: refused,
    unless what is left on both sides is in balance."""
    mesh = rectangle_mesh((0, 0), (1, 1), (10, 10), order=2, periodic=False)
    x, y = mesh.nodes[mesh.elements[:, :3]].mean(axis=1).T
    materials = {0: SOLID, 1: Material(void=True)}
    mesh.phase[:] = (x > 0.7) & (y > 0.5) & (y < 0.8)
    with pytest.raises(ValueError, match="not in balance"):
        hot_spots(mesh, materials, stress=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="not in balance"):
        body_path(mesh, materials, (0.7, 0.5), (0.0, -1.0), stress=(1.0, 0.0, 0.0))
    assert len(hot_spots(mesh, materials, stress=(0.0, 1.0, 0.0))[0])  # (nothing pulls there)
    mesh.phase[:] = np.abs(x - 0.5) > 0.2
    mesh.phase[np.abs(y - 0.5) > 0.2] = 0  # a notch at each side, facing each other
    points, *_ = hot_spots(mesh, materials, stress=(1.0, 0.0, 0.0))
    assert len(points)


def test_a_cell_that_its_pores_cut_in_two():
    """A band of void across a cell: it bears nothing that pulls across, and the search says so
    (it once found the load of the numerical trace of stiffness that holds the pieces); along the
    band the strips bear what they can."""
    mesh = rectangle_mesh((0, 0), (1, 1), (10, 10), order=2)
    y = mesh.nodes[mesh.elements[:, :3]].mean(axis=1)[:, 1]
    mesh.phase[:] = np.abs(y - 0.5) < 0.2
    materials, tough = {0: SOLID, 1: Material(void=True)}, 0.05 / MODULUS
    for stress in ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0)):
        found = first_crack(mesh, materials, 1.0, tough, stress=stress)
        assert found.load == 0.0 and found.path is None and math.isnan(found.angle)
        with pytest.raises(ValueError, match="cut it in two"):
            hot_spots(mesh, materials, stress=stress)
        with pytest.raises(ValueError, match="cut it in two"):
            body_path(mesh, materials, (0.5, 0.7), (0.0, 1.0), stress=stress)
    along = first_crack(mesh, materials, 1.0, tough, stress=(1.0, 0.0, 0.0), lines=1, turn=0.0)
    assert along.load == pytest.approx(0.6, rel=1e-3) and along.onset.resolved
    # the macroscopic strain that opens the band stretches nothing
    free = first_crack(mesh, materials, 1.0, tough, strain=(0.0, 1e-3, 0.0))
    assert free.load == math.inf and free.path is None
    out = homogenize(mesh, materials, properties=["crack_onset"], bcs=["periodic"], crack_onset={
        "strength": 1.0, "toughness": tough, "lines": 1, "turn": 0})  # fmt: skip
    assert out["crack_onset.periodic"]["load_y"] == out["crack_onset.periodic"]["length_y"] == 0.0
    assert out["crack_onset.periodic"]["load_x"] == pytest.approx(0.6, rel=1e-3)


def test_a_body_without_an_edge_to_start_from():
    """A cell without pores, of one phase or of two, a specimen without notches: where the first
    crack starts is not known, and is asked for."""
    mesh = rectangle_mesh((0, 0), (1, 1), (6, 6), order=2)
    mesh.phase[mesh.nodes[mesh.elements[:, :3]].mean(axis=1)[:, 0] < 0.5] = 1
    solids, pull = {0: SOLID, 1: Material(young=3 * E, poisson=NU)}, {"stress": (0.0, 1.0, 0.0)}
    with pytest.raises(ValueError, match="the body has none"):
        first_crack(mesh, solids, 1.0, 1.0, **pull)
    with pytest.raises(ValueError, match="the body has none"):
        first_crack(mesh, solids, 1.0, 1.0, starts=[((0.5, 0.5), (1.0, 0.0))], **pull)
    with pytest.raises(ValueError, match="the body has none"):
        homogenize(mesh, solids, properties=["crack_onset"], bcs=["periodic"],
                   crack_onset={"strength": 1.0, "toughness": 1.0})  # fmt: skip
    bar = rectangle_mesh((0, 0), (1, 1), (6, 6), order=2, periodic=False)
    with pytest.raises(ValueError, match="the body has none"):
        first_crack(bar, SOLID, 1.0, 1.0, **pull)
    side = first_crack(bar, SOLID, 1.0, 1e-3 / MODULUS, starts=[((0.0, 0.5), (1.0, 0.0))], lines=1,
                       turn=0.0, **pull)  # fmt: skip
    assert side.load == pytest.approx(1.0, rel=1e-3)


@needs_mmg2d
def test_a_cell_under_pressure():
    """Where nothing pulls on the edges of the pores no crack appears, under any load: what the
    finite elements leave across the free edges is not a tension (it once stopped the run of all
    the stresses)."""
    mesh = holes([(0.2, 0.25), (0.62, 0.3), (0.35, 0.68), (0.8, 0.75)], [0.16, 0.1, 0.12, 0.15],
                 size=0.08)  # fmt: skip
    materials = {0: SOLID, 1: Material(void=True)}
    press = CrackOnsetProblem(mesh, materials, stress=(-1.0, -1.0, 0.0))
    assert not press.starts
    for found in press.size_effect([1.0, 100.0], 1.0, 1 / MODULUS):
        row = found.to_dict()
        assert found.load == math.inf and found.path is None and not found.onset.resolved
        assert math.isnan(row["x"]) and math.isnan(row["angle"]) and math.isnan(row["length"])
    stresses = {"p": [-1, -1, 0], "y": [0, 1, 0], "c": [0, -1, 0]}
    out = homogenize(mesh, materials, properties=["crack_onset"], bcs=["periodic"], crack_onset={
        "strength": 1.0, "toughness": 0.1 / MODULUS, "lines": 1, "turn": 0, "stresses": stresses,
    })["crack_onset.periodic"]  # fmt: skip
    assert out["load_p"] == math.inf and 0 < out["load_y"] < out["load_c"] < math.inf


def test_the_first_cracks_from_the_tips_of_a_slit():
    """The tips of a slit without width: the cracks go on ahead of it."""
    work = body._Mesh(rectangle_mesh((0, 0), (1, 1), (10, 10), order=2, periodic=False))
    chain = [int(np.argmin(np.linalg.norm(work.points - (x, 0.5), axis=1)))
             for x in (0.3, 0.4, 0.5, 0.6, 0.7)]  # fmt: skip
    mesh, *_ = work.opened([np.array(chain)])
    points, ways, _ = hot_spots(mesh, SOLID, stress=(0.0, 1.0, 0.0), count=2)
    order = np.argsort(points[:, 0])
    np.testing.assert_allclose(points[order], [[0.3, 0.5], [0.7, 0.5]], atol=1e-9)
    np.testing.assert_allclose(ways[order], [[-1.0, 0.0], [1.0, 0.0]], atol=0.35)


@needs_mmg2d
def test_a_periodic_cell_wherever_it_is_cut():
    """The same array of holes in two cells, one with the hole in its middle, one with the hole
    across its sides: the same crack, up to the next hole."""
    paths = [body_path(holes([centre], [0.25]), {0: SOLID, 1: Material(void=True)},
                       (centre[0] + 0.25, centre[1]), (1.0, 0.0), length=0.6, smallest=1e-3,
                       stress=(0.3, 1.0, 0.5)) for centre in ((0.5, 0.5), (0.1, 0.93))]  # fmt: skip
    for path in paths:
        assert path.pores == pytest.approx((0.5,), abs=1e-4) and path.length[-1] == path.pores[0]
    for tough in (0.03, 0.3, 3.0):
        one, two = (path.onset(1.0, tough / MODULUS) for path in paths)
        assert one.load == pytest.approx(two.load, rel=0.004)


def test_a_ligament_broken_through():
    """At a given macroscopic strain the crack from hole to hole frees all the energy of the cell
    but that of the free strips between its rows."""
    mesh = plate(0.25, 0.5, rings=6, n=24, periodic=True)
    stiffness = stiffness_tensor(PlaneElasticProblem(mesh, {0: SOLID}, plane="strain"))[0]
    strain = np.linalg.solve(stiffness[np.ix_([0, 1, 5], [0, 1, 5])], [0.0, 1.0, 0.0])
    path = body_path(mesh, SOLID, (0.25, 0.0), (1.0, 0.0), length=0.6, smallest=2e-3,
                     strain=strain)  # fmt: skip
    assert path.pores == pytest.approx((0.5,), abs=1e-6) and path.length[-1] == path.pores[0]
    assert np.all(np.diff(path.released) > 0)
    # the strips, stretched along their length only: their modulus from the same cell under a
    # strain along x and no stress across, the crack leaving it free
    whole = 0.5 * strain[1]
    along = body_path(mesh, SOLID, (0.25, 0.0), (1.0, 0.0), length=0.6, smallest=2e-3,
                      strain=(strain[0], 0.0, 0.0))  # fmt: skip
    held = 0.5 * strain[0] ** 2 * stiffness[0, 0] - along.released[-1]
    assert path.released[-1] == pytest.approx(whole - held, rel=0.01)
    # under a given stress nothing holds the broken cell: the strength of the ligament rules
    # what the energy leaves free
    under = body_path(mesh, SOLID, (0.25, 0.0), (1.0, 0.0), length=0.6, smallest=2e-3,
                      stress=(0.0, 1.0, 0.0))  # fmt: skip
    assert under.released[-1] == math.inf and np.all(np.isfinite(under.released[:-1]))
    tough = under.onset(1.0, 100.0 / MODULUS)
    assert tough.load == pytest.approx(1 / under.stress.min(), rel=0.03)
    assert tough.arrest == pytest.approx(0.5, abs=1e-6) and tough.resolved
    assert tough.energy_load == 0.0 and tough.excess == math.inf and not tough.closed
    # by the mean of the stress: the strength of the section that is left
    assert under.onset(1.0, 1e4 / MODULUS, stress="mean").load == pytest.approx(0.5, rel=1e-3)


def test_the_lips_of_a_path_that_bends():
    """A path that bends to the vertices that the mesh holds: each of its lips has the nodes of
    the triangles on its own side of every edge, whatever the side of the line from its start to
    its tip where they lie (they were once told apart by that line, and mixed)."""
    work = body._Mesh(rectangle_mesh((0, 0), (1, 1), (8, 8), order=2, periodic=False))
    steps = [(0, 4), (1, 4), (1, 5), (1, 6), (2, 6), (3, 6), (3, 5), (3, 4), (3, 3), (4, 3), (5, 3)]
    chain = [int(np.argmin(np.linalg.norm(work.points - np.array(s) / 8, axis=1))) for s in steps]
    mesh, _, ((left, right),) = work.opened([np.array(chain)])
    np.testing.assert_allclose(mesh.nodes[left], mesh.nodes[right], atol=1e-15)
    np.testing.assert_allclose(mesh.nodes[left[::2]], np.array(steps) / 8, atol=1e-15)
    assert np.all(left[:-1] != right[:-1]) and left[-1] == right[-1]
    for lip, side in ((left, 1.0), (right, -1.0)):
        for a, middle, b in zip(lip[:-2:2], lip[1::2], lip[2::2], strict=True):
            (element,) = np.flatnonzero((mesh.elements == middle).any(axis=1))
            assert {a, b} <= set(mesh.elements[element].tolist())
            along = mesh.nodes[b] - mesh.nodes[a]
            away = mesh.nodes[mesh.elements[element, :3]].mean(axis=0) - mesh.nodes[a]
            assert side * (along[0] * away[1] - along[1] * away[0]) > 0


@needs_mmg2d
def test_a_line_that_grazes_a_pore(monkeypatch):
    """A thin triangle is left between a line and the curved edge of a pore that it grazes: it is
    not turned over, and the energies are the same whether the line cuts the pore or passes beside
    it."""
    radius, found, seen, opened = 0.12, [], [], body._Mesh.opened
    monkeypatch.setattr(body._Mesh, "opened", lambda *a: seen.append(opened(*a)) or seen[-1])
    materials = {0: SOLID, 1: Material(void=True)}
    for gap in (-1e-3, -1e-4, 1e-4, 1e-3):
        pores = [(0.2, 0.3), (0.6, 0.3 + radius + gap), (0.4, 0.75)]
        path = body_path(holes(pores, [radius] * 3, size=0.08), materials, (0.2 + radius, 0.3),
                         (1.0, 0.0), stress=(0.0, 1.0, 0.0), smallest=2e-3)  # fmt: skip
        found.append(np.interp([0.1, 0.2, 0.3, 0.6, 0.7], path.length, path.released))
        mesh = seen[-1][0]
        corners = mesh.elements[:, :3]
        straight = mesh.nodes[corners[:, [[0, 1], [1, 2], [2, 0]]]].mean(axis=2)
        bend = mesh.nodes[mesh.elements[:, 3:]] - straight
        gradients = corner_gradients(mesh.nodes, corners)
        points = np.vstack([TRI6_NODES, TRI_GAUSS])
        assert jacobian_ratios(gradients, bend, points).min() > 0.2
    for energy in found[1:]:
        np.testing.assert_allclose(energy, found[0], rtol=0.03)


def test_two_phases_on_the_way():
    """Strengths and toughnesses by phase, on a path of two phases of the same elasticity: each
    counts over its part of the crack."""
    mesh = plate(1.0, 8.0, rings=10, n=32)
    mesh.phase[np.linalg.norm(mesh.nodes[mesh.elements[:, :3]].mean(axis=1), axis=1) > 1.3] = 1
    path = body_path(mesh, SOLID, (1.0, 0.0), (1.0, 0.0), stress=(0.0, 1.0, 0.0), length=4.0)
    assert path.phases == (0, 1)
    same = path.onset(1.0, 1.0 / MODULUS)
    split = path.onset({0: 1.0, 1: 1.0}, {0: 1.0 / MODULUS, 1: 1.0 / MODULUS})
    assert split.load == pytest.approx(same.load, rel=1e-12)
    # a phase that holds: the crack stays before it
    held = path.onset({0: 1.0, 1: 1e3}, 1.0 / MODULUS)
    edge = path.crossed[path.crossed[:, 0, 1] == 0, 0, 0].max()
    assert held.length <= 1.05 * edge and held.load > same.load
    costly = path.onset(1.0, {0: 1.0 / MODULUS, 1: 10.0 / MODULUS})
    assert costly.load > same.load
    with pytest.raises(ValueError, match="none for phase"):
        path.onset({0: 1.0}, 1.0)
    with pytest.raises(ValueError, match="positive"):
        path.onset(1.0, -1.0)
    # the strength where the path starts, whatever the numbers of the phases
    turned = plate(1.0, 8.0, rings=10, n=32)
    turned.phase[:] = 1 - mesh.phase
    other = body_path(turned, SOLID, (1.0, 0.0), (1.0, 0.0), stress=(0.0, 1.0, 0.0), length=4.0)
    assert (path.first, other.first) == (0, 1)
    for near, far in ((1.0, 100.0), (100.0, 1.0)):
        one = path.onset({0: near, 1: far}, 1e-3 / MODULUS)
        two = other.onset({1: near, 0: far}, 1e-3 / MODULUS)
        assert one.strength_load == pytest.approx(near / path.root, rel=1e-9)
        assert one.load == pytest.approx(two.load, rel=1e-9)
        assert one.ruled_by == two.ruled_by == "strength"


def test_a_path_along_an_interface():
    """Between two phases a path takes the least strength and the least toughness of the two, the
    same for a body and its mirror image, unless the interface has its own."""
    mesh, paths = plate(0.25, 0.5, rings=6, n=24, periodic=True), []
    y = mesh.nodes[mesh.elements[:, :3]].mean(axis=1)[:, 1]
    for above in (0, 2):
        mesh.phase[:] = np.where(y > 0, above, 2 - above)
        paths.append(body_path(mesh, SOLID, (0.25, 0.0), (1.0, 0.0), stress=(0.0, 1.0, 0.0),
                               length=0.2))  # fmt: skip
        assert paths[-1].phases == ((0, 2),)
    tough = 0.05 / MODULUS
    want = paths[0].onset(0.2, tough).load
    for path in paths:
        assert path.onset({0: 1.0, 2: 0.2}, tough).load == pytest.approx(want, rel=1e-9)
        assert path.onset({0: 0.2, 2: 1.0}, tough).load == pytest.approx(want, rel=1e-9)
        own = path.onset({0: 1.0, 2: 1.0, (0, 2): 0.2}, tough)
        assert own.load == pytest.approx(want, rel=1e-9)
    with pytest.raises(ValueError, match=r"none for phase\(s\) \[2\]"):
        paths[0].onset({0: 1.0}, 1.0)


def test_the_names_of_the_interfaces():
    """An interface has the same strength and toughness whatever the order of its phases, by a pair
    or by its name; given twice it is refused."""
    mesh = plate(0.25, 0.5, rings=6, n=24, periodic=True)
    y = mesh.nodes[mesh.elements[:, :3]].mean(axis=1)[:, 1]
    mesh.phase[:] = np.where(y > 0, 2, 0)
    path = body_path(mesh, SOLID, (0.25, 0.0), (1.0, 0.0), stress=(0.0, 1.0, 0.0), length=0.2)
    tough, loads = 0.05 / MODULUS, []
    for name in ((0, 2), (2, 0), "0-2", "2-0", " 0 - 2 "):
        own = {0: 1.0, 2: 1.0, name: 0.2}, {0: tough, 2: tough, name: 0.2 * tough}
        loads.append(path.onset(*own).load)
        options = {"strength": own[0], "toughness": own[1]}
        assert crack_onset_options(options)["strength"] == {0: 1.0, 2: 1.0, (0, 2): 0.2}
    np.testing.assert_allclose(loads, loads[0], rtol=1e-12)
    assert loads[0] < 0.5 * path.onset(1.0, tough).load
    for wrong in ({0: 1.0, 2: 1.0, "0-2": 0.2, (2, 0): 0.3}, {0: 1.0, "0": 2.0, 2: 1.0}):
        with pytest.raises(ValueError, match="given twice"):
            path.onset(wrong, tough)
    with pytest.raises(ValueError, match="strength"):
        path.onset({0: 1.0, 2: 1.0, "matrix": 1.0}, tough)


def test_the_paths_of_similar_bodies():
    """A body twice as large made of a material twice as tough breaks at the same load, by a crack
    twice as long."""
    path = hole_path(1.0, MODULUS)
    one, two = path.onset(1.0, 1e-3), path.scaled(2.0).onset(1.0, 2e-3)
    assert two.load == pytest.approx(one.load, rel=1e-9)
    assert two.length == pytest.approx(2 * one.length, rel=1e-9)
    with pytest.raises(ValueError, match="factor"):
        path.scaled(0.0)


def test_the_errors_of_the_paths():
    mesh = rectangle_mesh((0, 0), (1, 1), (4, 4), order=2, periodic=False)
    pull = {"stress": (0.0, 1.0, 0.0)}
    for match, call in (
        ("not on the boundary", lambda: body_path(mesh, SOLID, (0.5, 0.5), (1, 0), **pull)),
        ("no path in the body", lambda: body_path(mesh, SOLID, (0.0, 0.5), (-1, 0), **pull)),
        ("one of them", lambda: body_path(mesh, SOLID, (0.0, 0.5), (1, 0))),
        ("a periodic cell", lambda: body_path(mesh, SOLID, (0.0, 0.5), (1, 0),
                                              strain=(0.0, 1.0, 0.0))),
        ("three components", lambda: body_path(mesh, SOLID, (0.0, 0.5), (1, 0), stress=(1, 0))),
        ("they need supports", lambda: body_path(mesh, SOLID, (0.0, 0.5), (1, 0),
                                                 forces=[((1, 1), (0, 1))])),
        ("smallest", lambda: body_path(mesh, SOLID, (0.0, 0.5), (1, 0), length=0.1,
                                       smallest=0.05, **pull)),
        ("a vector for each crack", lambda: body_path(mesh, SOLID, (0.0, 0.5), (0, 0), **pull)),
        ("no material for phase", lambda: body_path(mesh, {1: SOLID}, (0, 0.5), (1, 0), **pull)),
        ("no solid", lambda: body_path(mesh, {0: Material(void=True)}, (0, 0.5), (1, 0), **pull)),
        ("no boundary", lambda: body_path(rectangle_mesh((0, 0), (1, 1), (4, 4), order=2), SOLID,
                                          (0.0, 0.5), (1, 0), **pull)),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            call()


# --- the lines ----------------------------------------------------------------------------


def test_the_line_from_a_hole_before_any_crack():
    """The line across the tension from the edge of a hole: the traction is that of Kirsch, and
    the estimates of the energy and of the load are near those of the exact path."""
    mesh = plate(1.0, 40.0)
    loads = body._loads(mesh, (0.0, 1.0, 0.0), None, None, None)
    state = _BodyState(mesh, {0: SOLID}, "strain", loads)
    lines = CrackLines(state, [((1.0, 0.0), (1.0, 0.0))], [0.0], 8.0)
    line, exact = lines.lines[0, 0.0], hole_path(1.0, MODULUS, cracks=1)
    np.testing.assert_allclose(line.crossed[:, 0], line.length, rtol=1e-12)
    x = 1 + line.length
    np.testing.assert_allclose(line.pull, x - 0.5 / x - 0.5 / x**3, rtol=0.03)
    energy = np.interp(line.length, exact.length, exact.released)
    assert np.all(np.abs(np.log(line.energy / energy)) < math.log(1.5))
    for size in (100.0, 1.0, 0.1):
        want = exact.scaled(size).onset(1.0, 1 / MODULUS, stress="mean").load
        ((key, load),) = lines.loads(1.0, 1 / MODULUS, size).items()
        assert key == (0, 0.0) and load == pytest.approx(want, rel=0.15)
        point = lines.loads(1.0, 1 / MODULUS, size, stress="point")[key]
        assert load <= point * (1 + 1e-9)


@needs_mmg2d
def test_the_lines_of_a_cell_through_its_pores_and_its_cut():
    """The solid that a line crosses and the force on it, from the triangles of the cell and of
    their images: those of the path that the finite elements open there. A line that comes back to
    its own pore cuts the cell through: only the strength of its section holds it."""
    centres = [(0.2, 0.25), (0.62, 0.3), (0.35, 0.68), (0.8, 0.75)]
    mesh = holes(centres, [0.16, 0.1, 0.12, 0.15], size=0.08)
    materials = {0: SOLID, 1: Material(void=True)}
    pull = (0.0, 1.0, 0.0)
    problem = CrackOnsetProblem(mesh, materials, stress=pull, lines=1, turn=30.0)
    lines = problem.ranked.lines
    assert len(problem.starts) == 6 and len(lines) == 6 * 13  # (no sharp corner, no interface)
    for start, degrees in ((0, 0.0), (0, 25.0), (1, -15.0), (1, 5.0), (2, 30.0), (2, -10.0)):
        path, line = problem.path(start, degrees), lines[start, degrees]
        at = path.length > 0.02
        crossed = np.interp(path.length, line.length, line.crossed[:, 0])
        np.testing.assert_allclose(crossed[at], path.crossed[at, 0, 0], atol=0.025)
        force = np.interp(path.length, line.length, line.pull)
        np.testing.assert_allclose(force[at], path.pull[at, 0], atol=0.04)
    # from the first pore to its own image, along the axis
    at = CrackLines(problem.ranked.state, [((0.36, 0.25), (1.0, 0.0))], [0.0])
    line = at.lines[0, 0.0]
    whole = line.crossed[-1, 0]
    assert at.loads(1.0, 1 / MODULUS, 1e-6)[0, 0.0] == pytest.approx(whole / line.pull[-1])
    assert line.pull[-1] == pytest.approx(1.0, abs=0.02)
    assert whole == pytest.approx(0.68 - 2 * math.sqrt(0.1**2 - 0.05**2), abs=0.01)


def test_the_energy_of_a_crack_across_a_ligament():
    """Between two pores that face each other a crack feels the next one long before it: the
    estimate is that of a strip as wide as the ligament under its force and its moment."""
    # a unit stress on a strip that may not turn, and a unit bending stress (against the usual
    # polynomial, which holds to 0.6 of the width; the formula, which holds to the end, is up to
    # 2.3 % below it)
    x = np.linspace(0.0, 1.0, 2001)[1:]
    pulled, bent = lines_module._strip(x, x, 1.0), lines_module._strip(x, x - x**2, 1.0)
    for at in (1e-3, 0.1, 0.3, 0.5):
        k = int(np.searchsorted(x, at))
        b, turned = math.pi * x[k] / 2, 1.122 + x[k] * (-1.40 + x[k] * (7.33 + x[k] * (
            -13.08 + x[k] * 14.0)))  # fmt: skip
        assert pulled[k] == pytest.approx(EDGE**2 * 2 * math.tan(b), rel=1e-3)
        assert math.sqrt(bent[k] / math.pi / x[k]) == pytest.approx(turned, rel=0.025)
    # the last of the ligament: K = 3.975 M / c^(3/2), whatever the width
    assert math.sqrt(bent[-21]) == pytest.approx(3.975 / 6 / x[19] ** 1.5, rel=0.02)
    mesh = pierced(20, lambda x, y: (abs(y - 0.5) < 0.2) & (abs(abs(x - 0.5) - 0.25) < 0.15))
    materials = {0: SOLID, 1: Material(void=True)}
    for shear in (0.0, 0.3):
        problem = CrackOnsetProblem(mesh, materials, stress=(0.0, 1.0, shear), lines=1, turn=0.0,
                                    starts=[((0.4, 0.5), (1.0, 0.0))])  # fmt: skip
        path, line = problem.path(0, 0.0, 1e-3), problem.ranked.lines[0, 0.0]
        assert path.pores[0] == pytest.approx(0.2, abs=1e-9)
        at = np.linspace(0.01, 0.14, 14)
        ratio = np.interp(at, line.length, line.energy) / np.interp(at, path.length, path.released)
        assert np.all(np.abs(np.log(ratio)) < math.log(1.25))
        pull = np.interp(at, path.length, path.pull[:, 0])
        np.testing.assert_allclose(np.interp(at, line.length, line.pull), pull, rtol=0.01)


def test_the_runner_up_of_the_first_round():
    """The line that breaks first once it is turned is not always the best one of the first round;
    those whose loads are far above the least one are left as they are."""
    valleys = [lambda a: 1 + 0.002 * a**2, lambda a: 0.9 + 0.0036 * (a - 6) ** 2,
               lambda a: 0.5 + 0.02 * (a - 6) ** 2]  # fmt: skip

    class Search(search._Search):
        def add(self, start, degrees):
            key = (start, round(float(degrees), 1))
            new = key not in self.found
            self.found[key] = SimpleNamespace(load=valleys[start](key[1])), None
            return new

    problem = SimpleNamespace(ranked=SimpleNamespace(places=[0, 1, 2]), paths={}, _slides=False)
    lines = Search(problem, 1.0, 1.0, 1.0, "mean", 1.0)
    for start, load in enumerate((1.0, 1.0296, 1.22)):
        lines.add(start, 0.0)
        assert lines.load((start, 0.0)) == pytest.approx(load)
    lines.refine()
    assert lines.best == (1, 6.0) and lines.load(lines.best) == pytest.approx(0.9)
    assert [a for start, a in lines.found if start == 2] == [0.0]


@needs_mmg2d
def test_the_walk_along_the_edge_of_a_pore():
    """The vertices on the edge of a pore that the sides of the cell cut in four: in one piece and
    in their order (they were once listed on both sides of the first one by turns), so that those
    kept to measure the ligaments are all around it; and the starts beside another one."""
    mesh, radius = holes([(0.02, 0.97), (0.5, 0.45)], [0.2, 0.15], size=0.05), (0.2, 0.15)
    problem = CrackOnsetProblem(mesh, {0: SOLID, 1: Material(void=True)}, stress=(0.0, 1.0, 0.0),
                                lines=1)  # fmt: skip
    _, place, walks = problem.ranked.state.pores
    assert len(walks) == 2
    for walk, kept in zip(walks, problem.ranked.rounds, strict=True):
        x = place[walk]
        middle = 0.5 * (x.min(axis=0) + x.max(axis=0))
        out = np.linalg.norm(x - middle, axis=1)
        assert np.ptp(out) < 0.01 and min(abs(out.mean() - r) for r in radius) < 0.005
        angle = np.unwrap(np.arctan2(*(x - middle).T[::-1]))
        step = np.diff(angle) * np.sign(angle[-1] - angle[0])
        assert np.all(step > 0) and 1.9 * math.pi < step.sum() < 2 * math.pi
        around = np.sort(np.arctan2(*(kept - middle).T[::-1]))
        assert len(kept) <= 20 and np.diff(around, append=around[0] + 2 * math.pi).max() < 0.8
    # beside a start, on both sides, and back to it
    (at, way), count = problem.starts[0], len(problem.starts)
    for gap in (0.03, -0.03):
        other, moved = problem.ranked.aside(0, gap)
        there, same = problem.starts[other]
        assert np.linalg.norm(there - at) == pytest.approx(abs(moved), rel=0.01)
        assert moved == pytest.approx(gap, rel=0.7) and np.array_equal(same, way)
        assert problem.ranked.aside(other, -moved) == (0, pytest.approx(-moved))
        assert problem.ranked.aside(0, gap) == (other, moved)
        assert problem.ranked.places[other] == 0 and problem._most(other) == problem.turns[0]
    assert len(problem.starts) == count + 2


def test_a_line_along_the_edge_of_a_pore():
    """A line that runs along the side of a square pore is in the pore, whichever of its corners
    it comes to; from the pore itself it goes nowhere."""
    mesh = pierced(20, lambda x, y: (abs(y - 0.5) < 0.1) & ((abs(x - 0.25) < 0.15)
                                                           | (abs(x - 0.7) < 0.2)))  # fmt: skip
    problem = CrackOnsetProblem(mesh, {0: SOLID, 1: Material(void=True)}, lines=1,
                                stress=(0.0, 1.0, 0.0))  # fmt: skip
    # twice as far from their directions at the corners as at the other places
    x, y = np.array([at for at, _ in problem.starts]).T
    corners = np.isclose(abs(y - 0.5), 0.1) & np.isclose(x[:, None], [0.1, 0.4, 0.5, 0.9]).any(
        axis=1
    )
    assert 0 < corners.sum() < len(corners)
    np.testing.assert_allclose(problem.turns, np.where(corners, 60.0, 30.0))
    at = [0.05, 0.1, 0.3, 0.5, 0.55, 0.6]
    for start in ((0.4, 0.4), (0.4, 0.5), (0.4, 0.6)):
        line = CrackLines(problem.ranked.state, [(start, (1.0, 0.0))], [0.0]).lines[0, 0.0]
        crossed = np.interp(at, line.length, line.crossed[:, 0])
        np.testing.assert_allclose(crossed, [0.05, 0.1, 0.1, 0.1, 0.15, 0.2], atol=1e-6)
    assert not CrackLines(problem.ranked.state, [((0.4, 0.4), (-1.0, 0.0))], [0.0]).lines


@needs_mmg2d
@pytest.mark.slow
def test_the_search_finds_the_weakest_of_all_the_lines():
    """In a cell whose pores are large, or finer than the length of the material, the few lines
    that the search computes hold the weakest of those from 24 places in every direction."""
    centres = [(0.14, 0.2), (0.55, 0.12), (0.85, 0.42), (0.36, 0.55), (0.7, 0.8), (0.2, 0.85)]
    mesh = holes(centres, [0.11, 0.08, 0.12, 0.13, 0.1, 0.09], size=0.1)
    materials = {0: SOLID, 1: Material(void=True)}
    pull, tough = (0.0, 1.0, 0.0), 1 / MODULUS
    sizes = (1000.0, 10.0, 0.1, 1e-3)
    problem = CrackOnsetProblem(mesh, materials, stress=pull)
    cracks = problem.size_effect(sizes, 1.0, tough)
    found = [f.load for f in cracks]
    assert len(problem.turns) > 40 and len(problem.paths) < 130
    assert np.all(np.diff(found) > -1e-9)  # the smaller, the stronger, up to the section left:
    solid = np.asarray(cracks[-1].path.crossed)[-1].sum() / sizes[-1]
    assert found[-2:] == pytest.approx([solid] * 2, rel=1e-3)  # (of a cell of side 1, cut through)
    every = CrackOnsetProblem(mesh, materials, stress=pull, starts=problem.starts[:24])
    paths = [every.path(k, a, 0.01) for k in range(len(every.starts)) for a in every.angles[::2]]
    assert len(paths) > 100 and None not in paths
    for size, load in zip(sizes, found, strict=True):
        onsets = [p.scaled(size).onset(1.0, tough, stress="mean").load for p in paths]
        assert load < 1.02 * min(onsets)


# --- the first crack ----------------------------------------------------------------------


def test_the_first_crack_of_a_plate_with_a_hole():
    """The search finds the edge of the hole where the stress peaks, the direction across the
    tension, and the load of the exact path over four decades of the size, from the same paths."""
    mesh = plate(1.0, 40.0)
    pull = (0.0, 1.0, 0.0)
    points, ways, peaks = hot_spots(mesh, SOLID, stress=pull, count=2, apart=0.5)
    assert sorted(points[:, 0].round(3).tolist()) == [-1.0, 1.0]
    np.testing.assert_allclose(ways, points, atol=0.02)
    np.testing.assert_allclose(peaks, 3.0, rtol=0.01)
    problem = CrackOnsetProblem(mesh, SOLID, stress=pull, lines=1, length=12.0)
    exact = hole_path(1.0, MODULUS, cracks=1)
    for size in (100.0, 10.0, 1.0, 0.1):
        point = problem.first(1.0, 1 / MODULUS, size=size, stress="point")
        want = exact.scaled(size).onset(1.0, 1 / MODULUS)
        assert point.load == pytest.approx(want.load, rel=0.01)
        found = problem.first(1.0, 1 / MODULUS, size=size)
        want = exact.scaled(size).onset(1.0, 1 / MODULUS, stress="mean")
        assert found.load == pytest.approx(want.load, rel=0.01) and found.load < point.load
        assert abs(math.sin(math.radians(found.angle))) < 0.05
        assert found.size == size and abs(found.path.start[0]) == pytest.approx(size, rel=1e-3)
    # normal to the tension on both sides, which ask for the same load, and turned about it
    assert len(problem.paths) <= 10
    row = found.to_dict()
    assert row["load"] == found.load and row["ruled_by"] == found.onset.ruled_by


@pytest.mark.slow
@needs_mmg2d
def test_the_strength_of_a_porous_cell_grows_as_its_pores_shrink():
    """A cell with pores of several sizes: its first crack appears at the peak of the stress when
    the pores are large, at a load that the energy asks for when they are small; never below the
    peak, never above the strength of the solid over the section that is left, which the load
    tends to when the pores are fine. The search, whose crack is turned to the least load, is as
    good as a finer one."""
    centres = [(0.2, 0.25), (0.62, 0.3), (0.35, 0.68), (0.8, 0.75)]
    mesh = holes(centres, [0.16, 0.1, 0.12, 0.15], size=0.08)
    materials = {0: SOLID, 1: Material(void=True)}
    problem = CrackOnsetProblem(mesh, materials, stress=(0.0, 1.0, 0.0), lines=3)
    peak = hot_spots(mesh, materials, stress=(0.0, 1.0, 0.0), count=1)[2][0]
    found = problem.size_effect([1000.0, 100.0, 10.0, 1.0, 0.1], 1.0, 1 / MODULUS)
    finest = problem.size_effect([1e-3, 1e-5], 1.0, 1 / MODULUS)
    left = finest[-1].path.crossed[-1].sum() / 1e-5  # (of the period, from pore to pore)
    assert [f.load for f in finest] == pytest.approx([left, left], rel=0.01)
    loads = [f.load for f in found]
    assert np.all(np.diff(loads) > 0)
    assert loads[0] == pytest.approx(1 / peak, rel=0.05) and loads[0] > 0.97 / peak
    assert loads[-1] < 1.01 * left < 0.8
    assert found[0].onset.ruled_by == "strength" and all(f.onset.resolved for f in found[1:])
    assert not any(f.onset.closed for f in found)
    assert all(found[2].load <= other.load for other in found[2].others)
    turned = [problem.path(0, a) for a in range(-15, 16, 5)]
    turned = [p.scaled(10.0).onset(1.0, 1 / MODULUS, stress="mean") for p in turned if p]
    assert found[2].load <= min(t.load for t in turned) * 1.005


@needs_mmg2d
def test_a_thin_ligament_between_two_pores():
    """A crack that starts in the ligament between two pores that nearly touch: its first elements
    are made small enough to hold there, however long the crack that the criterion looks for (the
    path was once left out). For fine pores its load is the strength over the rest of the
    section."""
    radius, gap = 0.083, 0.0175
    mesh = holes([(0.4, 0.3), (0.4 + 2 * radius + gap, 0.3), (0.5, 0.75)], [radius] * 3, size=0.05)
    materials = {0: SOLID, 1: Material(void=True)}
    problem = CrackOnsetProblem(mesh, materials, stress=(0.0, 1.0, 0.0), turn=0.0,
                                starts=[((0.4 + radius, 0.3), (1.0, 0.0))])  # fmt: skip
    fine, coarse = problem.size_effect([1e-5, 1e3], 1.0, 1 / MODULUS)
    assert fine.load == pytest.approx(1 - 4 * radius, rel=0.02)
    assert fine.path.pores[0] / 1e-5 == pytest.approx(gap, rel=0.05)
    assert coarse.load < 0.2 and coarse.onset.length < gap * 1e3


@needs_mmg2d
def test_the_thinnest_section_of_a_ligament():
    """Two pores that nearly touch, under an oblique tension: the stress peaks beside the thinnest
    section of the ligament between them. The crack of a brittle cell starts at that peak, that of
    a less brittle one crosses the ligament where it is thin: the search slides its line to there,
    along the edge of the pore (from the peak it would ask for 15 % more, however turned)."""
    radius, gap = 0.2, 0.04
    mesh = holes([(0.3, 0.5), (0.3 + 2 * radius + gap, 0.5)], [radius] * 2, size=0.06)
    materials, pull = {0: SOLID, 1: Material(void=True)}, (0.0, 1.0, 1.0)
    problem = CrackOnsetProblem(mesh, materials, stress=pull, lines=1)
    peaks = np.array([at for at, _ in problem.starts[:2]])
    brittle, other = (problem.first(1.0, 1 / MODULUS, size=c) for c in (100.0, 3.0))
    assert np.linalg.norm(peaks - np.array(brittle.path.start) / 100, axis=1).min() < 0.01
    assert np.linalg.norm(peaks - np.array(other.path.start) / 3, axis=1).min() > 0.02
    neck = [((0.3 + radius, 0.5), (1.0, 0.0))]
    neck = CrackOnsetProblem(mesh, materials, stress=pull, lines=1, starts=neck)
    assert other.load < 1.01 * neck.first(1.0, 1 / MODULUS, size=3.0).load


def test_the_first_crack_at_a_small_sharp_notch(monkeypatch):
    """A notch as large as one element of the mesh given, beside a pore whose stress looks higher
    on it: a brittle body breaks at the notch, where the crack goes straight on."""

    def cut(x, y):
        return ((y > 0) & (y < 0.1) & (x < y)) | ((abs(x - 0.5) < 0.1) & (abs(y - 0.6) < 0.1))

    mesh, tough = notched((0, -1), (1, 1), (10, 20), cut), 0.002 / MODULUS
    pull = {"stress": (0.0, 1.0, 0.0)}
    found = first_crack(mesh, SOLID, 1.0, tough, lines=1, **pull)
    root = body_path(mesh, SOLID, (0.1, 0.1), (1.0, 0.0), length=0.2, smallest=1e-4, **pull)
    want = root.onset(1.0, tough, stress="mean").load
    assert found.path.start == pytest.approx((0.1, 0.1), abs=1e-6)
    assert found.load == pytest.approx(want, rel=0.005) and abs(found.angle) < 10
    # turned to there from a line of the root that another search had computed
    starts = [((0.4, 0.6), (-1.0, 0.0)), ((0.1, 0.1), (1.0, 0.0))]
    problem = CrackOnsetProblem(mesh, SOLID, lines=1, starts=starts, **pull)
    problem.path(1, 25.0, 1e-4)
    monkeypatch.setattr(search._Search, "ranking", lambda self: {})
    assert problem.first(1.0, tough).load == pytest.approx(found.load, rel=0.002)


def test_the_first_crack_of_thin_walls():
    """The joints of a square lattice of thin walls under a shear, one element across: the load is
    that of a mesh twice as fine, and of the weakest of the lines from the corner of a joint. It
    grows as the square of the thickness, that of the moment that the walls bear."""
    materials, loads = {0: SOLID, 1: Material(void=True)}, []
    for wall, across in ((0.02, 1), (0.02, 2), (0.01, 1)):
        ends = np.array([0.0, 0.5 - wall / 2, 0.5 + wall / 2, 1.0])
        grid = np.unique(np.concatenate([np.linspace(ends[k], ends[k + 1], n + 1)
                                         for k, n in enumerate((10, across, 10))]))  # fmt: skip
        n = len(grid) - 1
        mesh = rectangle_mesh((0, 0), (1, 1), (n, n), order=2)
        nodes = np.interp(mesh.nodes * n, np.arange(n + 1), grid)
        mesh = TriMesh(nodes, mesh.elements, mesh.phase, mesh.lower, mesh.upper, True)
        x, y = np.abs(mesh.nodes[mesh.elements[:, :3]].mean(axis=1) - 0.5).T
        mesh.phase[:] = np.minimum(x, y) > wall / 2
        problem = CrackOnsetProblem(mesh, materials, stress=(0.0, 0.0, 1.0), lines=1)
        tough = 0.03 * wall / MODULUS
        found = problem.first(1.0, tough)
        # over that of the strength in the walls bent like beams, clamped in their joints
        loads.append(found.load * 3 * (1 - wall) / wall**2)
        corner = np.abs(np.subtract(found.path.start, 0.5))
        np.testing.assert_allclose(corner, wall / 2, atol=1e-6)
    assert loads == pytest.approx([loads[0]] * 3, rel=0.01)
    k = int(np.argmin([np.linalg.norm(at - found.path.start) for at, _ in problem.starts]))
    others = [problem.path(k, a, 0.01 * wall) for a in (-40, -20, 20, 40)]
    assert found.load < min(q.onset(1.0, tough, stress="mean").load for q in others)


def test_the_first_crack_along_a_weak_interface(caplog):
    """A weak interface that ends at a pore is followed from there, though the stress peaks
    elsewhere; one that no pore meets is not, and the search says so, once."""

    def pores(x, y):
        large = (abs(y - 0.75) < 0.15) & (abs(abs(x - 0.5) - 0.25) < 0.15)
        return large | ((abs(x - 0.5) < 0.05) & (abs(y - 0.15) < 0.05))

    materials, tough = {0: SOLID, 1: Material(void=True), 2: SOLID}, 0.02 / MODULUS
    pull = {"stress": (0.0, 1.0, 0.0)}
    own = {0: 1.0, 2: 1.0, (0, 2): 0.2}, {0: tough, 2: tough, (0, 2): 0.2 * tough}
    mesh = pierced(20, pores, lambda x, y: (y > 0.2) & (y < 0.5))
    path = body_path(mesh, materials, (0.55, 0.2), (1.0, 0.0), **pull)
    want = path.onset(*own, stress="mean").load
    problem = CrackOnsetProblem(mesh, materials, lines=1, turn=5.0, **pull)
    found = problem.first(*own)
    assert found.load == pytest.approx(want, rel=2e-3) and not caplog.records
    assert abs(found.path.start[0] - 0.5) == pytest.approx(0.05, abs=1e-6)
    assert found.path.start[1] == pytest.approx(0.2, abs=1e-6) and found.path.phases == ((0, 2),)
    plain = problem.first(1.0, tough)
    assert plain.load > 1.5 * want and plain.path.start[1] > 0.5
    away = pierced(20, pores, lambda x, y: (y > 0.3) & (y < 0.5))
    problem = CrackOnsetProblem(away, materials, lines=1, turn=0.0, **pull)
    for _ in range(2):
        assert problem.first(*own).load == problem.first(1.0, tough).load
    (told,) = caplog.records
    assert "no line follows the interface 0-2" in told.getMessage()


def test_a_pore_against_the_side_of_its_cell():
    """A periodic cell may be cut along the side of a pore: the sides of its solid do not match,
    and it is the same body (it was once refused)."""
    loads = []
    for low in (0.0, 0.1):
        mesh = pierced(
            20, lambda x, y, low=low: (abs(x - 0.5) < 0.2) & (abs(y - low - 0.05) < 0.05)
        )
        found = first_crack(mesh, {0: SOLID, 1: Material(void=True)}, 1.0, 0.1 / MODULUS, lines=1,
                            stress=(0.0, 1.0, 0.0))  # fmt: skip
        loads.append(found.load)
    assert loads[0] == pytest.approx(loads[1], rel=0.015)


def test_a_plate_of_its_own_starts():
    """The starts given, one direction each; under a pressure no crack appears."""
    mesh = plate(1.0, 5.0, rings=8, n=32)
    one = first_crack(mesh, SOLID, 1.0, 1 / MODULUS, stress=(0.0, 1.0, 0.0), turn=0,
                      starts=[((1.0, 0.0), (1.0, 0.0)), ((0.0, 1.0), (0.0, 1.0))])  # fmt: skip
    assert one.path.start == pytest.approx((1.0, 0.0), abs=1e-9) and len(one.others) == 1
    # at the poles the plate is pressed: no crack there, whatever the load
    assert one.others[0].load == math.inf
    press = first_crack(mesh, SOLID, 1.0, 1 / MODULUS, stress=(-1.0, -1.0, 0.0))
    assert press.load == math.inf and press.path is None
    with pytest.raises(ValueError, match="strength: none for phase"):
        first_crack(mesh, SOLID, {3: 1.0}, 1.0, stress=(0.0, 1.0, 0.0))


# --- the property -------------------------------------------------------------------------


def test_the_property_of_the_homogenization():
    mesh = plate(0.25, 0.5, rings=6, n=24, periodic=True)
    options = {"strength": 1.0, "toughness": 0.05 / MODULUS, "sizes": [1, 0.1], "lines": 1,
               "turn": 0}  # fmt: skip
    out = homogenize(mesh, {0: SOLID}, properties=["crack_onset"], bcs=["periodic"],
                     crack_onset=options)["crack_onset.periodic"]  # fmt: skip
    assert set(out) == {"load_x", "length_x", "load_y", "length_y", "cracks"}
    assert out["load_x"] == pytest.approx(out["load_y"], rel=0.02)  # (a square array)
    big, small = out["cracks"]["y"]
    assert big.load == out["load_y"] and small.load > big.load
    want = first_crack(mesh, SOLID, 1.0, 0.05 / MODULUS, stress=(0.0, 1.0, 0.0), lines=1, turn=0)
    assert want.load == pytest.approx(out["load_y"], rel=1e-9)
    assert onset_entry_names(options) == ("load_x", "length_x", "load_y", "length_y")
    with pytest.raises(ValueError, match="periodic conditions"):
        homogenize(mesh, {0: SOLID}, properties=["crack_onset"], bcs=["kubc"], crack_onset=options)


@pytest.mark.parametrize(("change", "match"), [
    ({"strength": None}, "strength"), ({"toughness": -1.0}, "toughness: positive"),
    ({"stresses": {"x": [1, 0]}}, "three components"), ({"stresses": [1, 0, 0]}, "a map"),
    ({"sizes": [0.0]}, "sizes"), ({"criterion": "far"}, "criterion: one of"),
    ({"plane": "generalized"}, "plane: one of"), ({"lines": 0}, "lines"),
    ({"turn": 90}, "turn"), ({"length": -1}, "length"), ({"speed": 1}, "unknown options"),
])  # fmt: skip
def test_the_options_of_the_property(change, match):
    options = {"strength": 1.0, "toughness": {0: 1e-3, 2: 2e-3}, **change}
    with pytest.raises(ValueError, match=match):
        crack_onset_options(options)


@needs_mmg2d
def test_the_first_cracks_from_a_configuration(tmp_path):
    """The run of a configuration writes the first cracks of each stress and size, none under a
    pressure, and refuses the property where it does not apply."""
    config = {
        "model": {"type": "long_fibers", "radius": 1.0, "volume_fraction": 0.2,
                  "arrangement": "random", "min_gap": 0.3},
        "domain": {"size": [7.0, 7.0, 3.0], "periodic": True},
        "seed": 3,
        "mesh": {"plane": True, "size": 0.8, "order": 2},
        "homogenization": {
            "materials": {0: {"young": 7.0e4, "poisson": 0.2}, 1: "void"},
            "properties": ["crack_onset"],
            "crack_onset": {"strength": {0: 60.0}, "toughness": 0.01, "sizes": [1, 10],
                            "stresses": {"y": [0, 1, 0], "shear": [0, 0, 1], "p": [-1, -1, 0]},
                            "lines": 1, "turn": 0},
        },
        "outputs": {"directory": str(tmp_path / "out"), "name": "cell"},
    }  # fmt: skip
    cfg = load_config(config)
    assert cfg.homogenization.method == "fe"
    run(cfg)
    with open(tmp_path / "out" / "cell_0000_crack_onset_periodic.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(r["stress"], float(r["size"])) for r in rows] == [
        (name, size) for name in ("y", "shear", "p") for size in (1.0, 10.0)
    ]
    loads = [float(r["load"]) for r in rows]
    assert 0 < loads[1] < loads[0] < 60 and 0 < loads[3] < loads[2] < 60
    assert loads[4:] == [math.inf] * 2 and math.isnan(float(rows[4]["length"]))
    record = json.loads((tmp_path / "out" / "records" / "cell_0000.json").read_text())
    kept = json.dumps(record, allow_nan=False)  # (a strict JSON, where infinity has no number)
    assert '"crack_onset.periodic.load_p": "inf"' in kept
    changes = (
        ({"properties": ["bulk_modulus"]}, None, "the options of the property 'crack_onset'"),
        ({"crack_onset": None}, None, "crack_onset: a mapping"),
        ({"crack_onset": {"strength": {1: 60.0}, "toughness": 0.01}}, None, "none for phase"),
        ({"method": "fft"}, None, "meshes of the plane"),
        ({"boundary_conditions": ["kubc"]}, None, "periodic conditions"),
        ({}, {"plane": False, "size": 0.8}, "meshes of the plane"),
    )
    for change, mesh, match in changes:
        wrong = {**config, "homogenization": {**config["homogenization"], **change}}
        if mesh is not None:
            wrong["mesh"] = mesh
        if change.get("method") == "fft":
            wrong["voxels"] = {"shape": [32, 32, 8]}
        with pytest.raises(ConfigError, match=match):
            load_config(wrong)
