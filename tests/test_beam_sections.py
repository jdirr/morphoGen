"""The homogenization of beams (morphogen.homogenization.beam_sections): the stiffness of
Euler and Bernoulli with Saint-Venant's torsion, the centres, Timoshenko's shear from the
gradient of the moments, heat and mass, and the local fields; against the closed forms of
the rectangle, the disc, the thin tube, the channel and the bimetallic strip, a cell in space
against its cross-section, and the resultants against the energies."""

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.homogenization import Material
from morphogen.homogenization.beam_sections import (
    GENERALIZED,
    TIMOSHENKO,
    BeamProblem,
    beam_displacements,
    beam_stiffness,
    section_stiffness,
)
from morphogen.homogenization.plates import PlateProblem, write_cell_fields
from morphogen.mesh.triangles import TriMesh

E = 200.0


def _triangles(points, triangles, phase=None, quadratic=True):
    """A TriMesh of points and triangles, made counterclockwise, of six nodes."""
    nodes = np.asarray(points, dtype=float)
    tri = np.asarray(triangles, dtype=np.int64).copy()
    d1, d2 = nodes[tri[:, 1]] - nodes[tri[:, 0]], nodes[tri[:, 2]] - nodes[tri[:, 0]]
    flip = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    phase = np.zeros(len(tri), dtype=np.int64) if phase is None else np.asarray(phase)
    mesh = TriMesh(nodes, tri, phase, nodes.min(axis=0), nodes.max(axis=0))
    return mesh.quadratic() if quadratic else mesh


def _rectangles(boxes, n):
    """Structured triangles of rectangles ``(x0, x1, y0, y1, phase)``, ``n`` cells per unit
    length, their shared nodes merged."""
    points, tris, phases = [], [], []
    for x0, x1, y0, y1, ph in boxes:
        nx, ny = max(1, round((x1 - x0) * n)), max(1, round((y1 - y0) * n))
        xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
        base = len(points)
        points += [[x, y] for y in ys for x in xs]
        for j in range(ny):
            for i in range(nx):
                a = base + j * (nx + 1) + i
                b, c, d = a + 1, a + nx + 1, a + nx + 2
                tris += [[a, b, d], [a, d, c]]
                phases += [ph, ph]
    points = np.round(np.array(points), 12)
    unique, inverse = np.unique(points, axis=0, return_inverse=True)
    return _triangles(unique, inverse.ravel()[np.array(tris)], phases)


def _disc(radius, rings, inner=0.0, sectors=6):
    """A disc (or an annulus from ``inner``) of rings of nodes, ``sectors`` more on each."""
    radii = np.linspace(inner, radius, rings + 1)
    points, layers = [], []
    for k, r in enumerate(radii):
        count = 1 if r == 0.0 else (sectors * k if inner == 0.0 else sectors * rings * 4)
        angles = 2 * np.pi * np.arange(count) / count
        layers.append(list(range(len(points), len(points) + count)))
        points += [[r * np.cos(a), r * np.sin(a)] for a in angles]
    points = np.array(points)
    from scipy.spatial import Delaunay

    tri = Delaunay(points).simplices
    centres = points[tri].mean(axis=1)
    keep = np.hypot(*centres.T) > inner
    return _triangles(points, tri[keep])


def _area_moments(mesh):
    """The area and the second moments about the origin of the straight triangles."""
    v = mesh.nodes[mesh.elements[:, :3]]
    out = np.zeros(4)
    for (x1, y1), (x2, y2), (x3, y3) in v:
        a = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        ixx = a / 6 * (x1 * x1 + x2 * x2 + x3 * x3 + x1 * x2 + x2 * x3 + x3 * x1)
        iyy = a / 6 * (y1 * y1 + y2 * y2 + y3 * y3 + y1 * y2 + y2 * y3 + y3 * y1)
        out += [a, (x1 + x2 + x3) * a / 3, ixx, iyy]
    return out


def _rectangle_torsion(a, c):
    """Saint-Venant's torsion constant of an ``a`` x ``c`` rectangle (``a >= c``)."""
    k = np.arange(1, 400, 2)
    return (
        a
        * c**3
        / 3
        * (1 - 192 / np.pi**5 * c / a * np.sum(np.tanh(k * np.pi * a / (2 * c)) / k**5))
    )


def test_the_rectangle_of_euler_bernoulli_and_timoshenko():
    """A homogeneous rectangular cell (Poisson's ratio zero): EA and the two EI exact, GJ
    within 0.05 % of Saint-Venant's series, no coupling, both centres at its middle, the
    shear coefficient 5/6 of the parabola of Zhuravskii; the stiffness from the energies is
    the stiffness from the resultants; the mass and inertia per unit length exact."""
    b, h, length = 1.0, 2.0, 0.5
    mesh = box_mesh((2, 6, 12), upper=(length, b, h), order=2)
    steel = Material(young=E, poisson=0.0, density=7.8)
    out = beam_stiffness(mesh, {0: steel}, axis=0, shear=True)
    s = out["stiffness"]
    g = E / 2.0
    assert out["names"] == GENERALIZED and out["timoshenko_names"] == TIMOSHENKO
    assert s[0, 0] == pytest.approx(E * b * h, rel=1e-12)
    assert s[2, 2] == pytest.approx(E * b * h**3 / 12, rel=1e-12)  # about y, z the height
    assert s[3, 3] == pytest.approx(E * h * b**3 / 12, rel=1e-12)
    assert s[1, 1] == pytest.approx(g * _rectangle_torsion(h, b), rel=5e-4)
    assert np.abs(s - np.diag(np.diag(s))).max() < 1e-10 * s.max()
    assert np.allclose(out["tension_centre"], [0.5, 1.0]) and np.allclose(
        out["shear_centre"], [0.5, 1.0]
    )
    k = 1.0 / (np.diag(out["shear_compliance"]) * g * b * h)
    assert k == pytest.approx([5 / 6, 5 / 6], rel=2e-4)
    assert out["timoshenko"][1, 1] == pytest.approx(5 / 6 * g * b * h, rel=2e-4)
    assert np.allclose(out["timoshenko"][3:, 3:], s[1:, 1:], rtol=1e-6, atol=1e-9 * s.max())
    problem = BeamProblem(mesh, {0: steel}, axis=0)
    from_resultants = problem.resultants(problem.fluctuations(), np.eye(4))[:, :4].T
    assert np.allclose(from_resultants, s, rtol=1e-9, atol=1e-9 * s.max())
    mass = out["mass"]
    rho = 7.8
    assert mass[0, 0] == pytest.approx(rho * b * h) and mass[4, 4] == pytest.approx(
        rho * b * h**3 / 12
    )
    assert mass[3, 3] == pytest.approx(rho * b * h * (b * b + h * h) / 12)
    with pytest.raises(ValueError, match="axis"):
        BeamProblem(mesh, {0: steel}, axis=3)
    with pytest.raises(TypeError):
        beam_stiffness(_rectangles([(0, 1, 0, 1, 0)], 2), {0: steel})


def test_the_cell_and_its_section():
    """The cell of a prismatic beam and its cross-section (one layer across its plane)
    give the same beam, Poisson's ratio 0.3: the shear of the wide side lower than the
    narrow one's (the anticlastic bending of Saint-Venant's flexure)."""
    b, h = 1.0, 2.0
    mat = {0: Material(young=E, poisson=0.3)}
    cell = beam_stiffness(box_mesh((2, 6, 12), upper=(0.5, b, h), order=2), mat, axis=0,
                          shear=True)  # fmt: skip
    section = section_stiffness(_rectangles([(0, b, 0, h, 0)], 6), mat, shear=True)
    assert np.allclose(section["stiffness"], cell["stiffness"], rtol=2e-3, atol=1e-9)
    compliance = cell["shear_compliance"]
    assert np.allclose(section["shear_compliance"], compliance, rtol=2e-3,
                       atol=1e-5 * compliance.max())  # fmt: skip
    g = E / 2.6
    k = 1.0 / (np.diag(section["shear_compliance"]) * g * b * h)
    assert k[0] < k[1] < 5 / 6 + 1e-3  # Q2 across the wider side 2: the more anticlastic
    assert cell["stiffness"][2, 2] == pytest.approx(E * b * h**3 / 12, rel=1e-12)


@pytest.mark.parametrize("nu", [0.0, 0.3, 0.45])
def test_the_disc_against_saint_venants_flexure(nu):
    """A disc: EA and EI those of its polygon exactly, GJ that of the polygon nearly, the
    shear coefficient over the polygon's area the energy of Saint-Venant's flexure of the
    circle, 6 (1 + nu)^2 / (7 + 14 nu + 8 nu^2) (Timoshenko & Goodier, sec. 122)."""
    mesh = _disc(1.0, 12)
    area, _, ixx, _ = _area_moments(mesh)
    out = section_stiffness(mesh, {0: Material(young=E, poisson=nu)}, shear=True)
    s = out["stiffness"]
    assert s[0, 0] == pytest.approx(E * area, rel=1e-10)
    assert s[2, 2] == pytest.approx(E * ixx, rel=1e-9)  # (about x: y the lever)
    g = E / (2 * (1 + nu))
    assert s[1, 1] == pytest.approx(g * 2 * ixx, rel=2e-3)
    exact = 6 * (1 + nu) ** 2 / (7 + 14 * nu + 8 * nu**2)
    k = 1.0 / (np.diag(out["shear_compliance"]) * g * area)
    assert k == pytest.approx([exact, exact], rel=1e-4)
    assert np.abs(out["shear_centre"]).max() < 1e-5  # (a Delaunay disc, nearly symmetric)


def test_the_thin_tube_and_the_channel():
    """A thin circular tube (t = R / 20): the shear coefficient 1/2 of thin tubes and the
    torsion of Bredt; a channel of thin walls: its tension centre at its centroid, its shear
    centre at 3 b^2 / (6 b + h) from the middle of its web, outside it (thin walls)."""
    tube = _disc(1.025, 2, inner=0.975, sectors=40)
    area, _, ixx, _ = _area_moments(tube)
    out = section_stiffness(tube, {0: Material(young=E, poisson=0.3)}, shear=True)
    g = E / 2.6
    k = 1.0 / (np.diag(out["shear_compliance"]) * g * area)
    assert k == pytest.approx([0.5, 0.5], abs=3e-3)
    assert out["stiffness"][1, 1] == pytest.approx(g * 2 * ixx, rel=3e-3)
    # the channel: the web along y at x = 0 (height h), the flanges along x (width b)
    t, h, b = 0.04, 2.0, 1.0
    channel = _rectangles([(-t / 2, t / 2, -h / 2 - t / 2, h / 2 + t / 2, 0),
                           (t / 2, b, h / 2 - t / 2, h / 2 + t / 2, 0),
                           (t / 2, b, -h / 2 - t / 2, -h / 2 + t / 2, 0)], 50)  # fmt: skip
    area, first, _, _ = _area_moments(channel)
    out = section_stiffness(channel, {0: Material(young=E, poisson=0.3)}, shear=True,
                            reference=(0.0, 0.0))  # fmt: skip
    assert out["tension_centre"][0] == pytest.approx(first / area, rel=1e-6)
    assert abs(out["tension_centre"][1]) < 1e-9
    thin = 3 * b * b / (6 * b + h)
    assert out["shear_centre"][0] == pytest.approx(-thin, rel=0.03)
    assert abs(out["shear_centre"][1]) < 1e-6


def test_a_bimetallic_strip():
    """Two layers of different moduli and expansions (Poisson's ratio zero): EA and the
    tension centre of the weighted section exactly, EI about it, and the curvature of the
    free strip heated, that of Timoshenko's bimetal (1925)."""
    b, t1, t2 = 1.0, 0.4, 0.6
    e1, e2, a1, a2 = 100.0, 300.0, 2e-5, 1e-5
    mesh = box_mesh((2, 4, 10), upper=(0.25, b, t1 + t2), order=2,
                    phase=lambda c: (c[:, 2] > t1).astype(int))  # fmt: skip
    mats = {0: Material(young=e1, poisson=0.0, expansion=a1),
            1: Material(young=e2, poisson=0.0, expansion=a2)}  # fmt: skip
    out = beam_stiffness(mesh, mats, axis=0, reference=(0.5, 0.0))
    s = out["stiffness"]
    ea = b * (e1 * t1 + e2 * t2)
    zc = b * (e1 * t1 * t1 / 2 + e2 * t2 * (t1 + t2 / 2)) / ea
    assert s[0, 0] == pytest.approx(ea, rel=1e-12)
    assert out["tension_centre"][1] == pytest.approx(zc, rel=1e-10)
    ei = b * (e1 * (t1**3 / 3) + e2 * ((t1 + t2) ** 3 - t1**3) / 3) - ea * zc * zc
    about = BeamProblem(mesh, mats, axis=0, reference=out["tension_centre"]).stiffness()
    assert about[2, 2] == pytest.approx(ei, rel=1e-10) and abs(about[0, 2]) < 1e-9 * ea
    m, n = t1 / t2, e1 / e2
    h = t1 + t2
    kappa = (
        6
        * (a2 - a1)
        * (1 + m) ** 2
        / (h * (3 * (1 + m) ** 2 + (1 + m * n) * (m * m + 1 / (m * n))))
    )
    # (the layer 2 on top expands less: the strip bends toward it, z up: k2 = -u_z'')
    assert -out["thermal_strains"][2] == pytest.approx(-kappa, rel=1e-8)


def test_the_local_fields():
    """The fields of the rectangular cell under the resultants of a beam: the axial
    stress N / A, M2 z / I2 at the centroids of the elements, the shear stress of a shear
    force whose mean is Q / A (Poisson's ratio zero: the parabola, 3/2 Q / A at the middle);
    those of a homogeneous plate under its resultants; the cell's fields in a .vtu file."""
    b, h = 1.0, 2.0
    mesh = box_mesh((2, 6, 12), upper=(0.5, b, h), order=2)
    problem = BeamProblem(mesh, {0: Material(young=E, poisson=0.0)}, axis=0)
    centroids = mesh.nodes[mesh.elements[:, :4]].mean(axis=1)
    z = centroids[:, 2] - h / 2
    pulled = problem.fields(resultants=(10.0, 0.0, 0.0, 0.0))
    assert np.allclose(pulled["stress"][:, 0], 10.0 / (b * h), rtol=1e-9)
    bent = problem.fields(resultants=(0.0, 0.0, 3.0, 0.0))
    assert np.allclose(bent["stress"][:, 0], 3.0 * z / (b * h**3 / 12), atol=1e-9)
    sheared = problem.fields(strains=np.zeros(4), shear=(0.0, 1.0))
    tau = sheared["stress"][:, 4]  # s13: along x on the faces normal to z
    volumes = np.abs(np.linalg.det(np.diff(mesh.nodes[mesh.elements[:, :4]], axis=1)) / 6)
    assert np.sum(tau * volumes) / volumes.sum() == pytest.approx(1.0 / (b * h), rel=1e-6)
    middle = np.abs(z) < 0.1
    assert tau[middle].mean() == pytest.approx(1.5 / (b * h), rel=0.03)
    with pytest.raises(ValueError, match="one of them"):
        problem.fields()
    plate = PlateProblem(box_mesh((3, 3, 6), upper=(1.0, 1.0, 0.5), order=2),
                         {0: Material(young=E, poisson=0.3)})  # fmt: skip
    fields = plate.fields(resultants=(0.0, 0.0, 0.0, 1.0, 0.0, 0.0))
    zc = plate.mesh.nodes[plate.mesh.elements[:, :4]].mean(axis=1)[:, 2] - 0.25
    assert np.allclose(fields["stress"][:, 0], 12 * zc / 0.5**3, atol=1e-8)
    assert np.allclose(fields["stress"][:, 2], 0.0, atol=1e-8)
    import morphogen.io.vtk as vtk

    path = write_cell_fields(_tmp() / "beam.vtu", mesh, sheared)
    data = vtk.read_vtu(path)
    assert "stress_13" in data["cell_data"] and "displacement" in data["point_data"]


def _tmp():
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp())


def test_the_lifts_of_the_unit_strains():
    """The displacements of the unit strains: an extension, Saint-Venant's twist and the
    curvatures, about any axis (cyclic order of the section)."""
    nodes = np.array([[2.0, 3.0, 5.0]])
    u = beam_displacements(nodes, 2, along=1.0, reference=(0.5, 1.0))  # x along z, (y, z) = (x, y)
    x, y, z = 4.0, 1.5, 2.0
    assert np.allclose(u[0, 0], [0, 0, x])
    assert np.allclose(u[1, 0], [-z * x, y * x, 0])
    assert np.allclose(u[2, 0], [0, -0.5 * x * x, z * x])
    assert np.allclose(u[3, 0], [0.5 * x * x, 0, -y * x])


def test_linear_elements_take_the_strains_of_the_beam_exactly():
    """On 3-node triangles (a layer of 4-node tetrahedra) the strains of the theory of
    beams are taken at the points of integration, not interpolated: a coarse rectangle of
    Poisson's ratio zero has EA and EI exact, and no section's stiffness depends on the
    thickness of its layer, nor on 6-node triangles (the nodes of a line along the axis
    tied: the fluctuations those of the triangles)."""
    from morphogen.mesh.triangles import rectangle_mesh

    plane = rectangle_mesh((-0.5, -1.0), (0.5, 1.0), (2, 3), phase=0, order=1)
    s = section_stiffness(plane, {0: Material(young=E, poisson=0.0)}, reference=(0.0, 0.0))
    s = s["stiffness"]
    assert s[0, 0] == pytest.approx(E * 2.0, rel=1e-12)
    assert s[2, 2] == pytest.approx(E * 2.0**3 / 12, rel=1e-12)  # about x, the height along y
    assert s[3, 3] == pytest.approx(E * 2.0 / 12, rel=1e-12)
    mats = {0: Material(young=E, poisson=0.3)}
    for order in (1, 2):
        lin = rectangle_mesh((-0.5, -1.0), (0.5, 1.0), (2, 3), phase=0, order=1)
        laws = []
        for t in (0.05, 0.8):
            layer = lin.extruded(thickness=t, z0=-0.5 * t)
            layer = layer if order == 1 else layer.quadratic()
            problem = BeamProblem(layer, mats, axis=2, reference=(0.0, 0.0), prismatic=True,
                                  solver="direct")  # fmt: skip
            laws.append(problem.timoshenko())
            w = problem.fluctuations().reshape(-1, 3, 4)
            line = np.flatnonzero(np.all(np.abs(layer.nodes[:, :2] - layer.nodes[0, :2]) < 1e-12,
                                         axis=1))  # fmt: skip
            assert line.size >= 2 and np.allclose(w[line], w[line[0]], atol=1e-14)
        np.testing.assert_allclose(laws[0], laws[1], rtol=1e-9, atol=1e-12 * laws[0].max())


#: OpenSG 2.4.0's stiffness of Timoshenko's beam (``refined: 1``) of the section of
#: :func:`morphogen.validation.opensg_cases.cross_check_section` of 3- and 6-node triangles
#: (as :func:`morphogen.io.opensg.write_opensg` writes it, the reference axis through its
#: middle; the entries below 1e-12 of its diagonal, zero), and its axial thermal force
OPENSG_TIMOSHENKO = {
    1: np.array([
        [5.74833660e03, -1.00144810e01, 4.73631390e00, 0.0, 0.0, 0.0],
        [-1.00144810e01, 2.26042660e03, 2.02961680e02, 0.0, 0.0, 0.0],
        [4.73631390e00, 2.02961680e02, 1.98967510e03, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 2.44660690e02, 8.64149020e-01, 1.85924860e-02],
        [0.0, 0.0, 0.0, 8.64149020e-01, 3.64378110e02, -3.75011690e-01],
        [0.0, 0.0, 0.0, 1.85924860e-02, -3.75011690e-01, 3.63436890e02],
    ]),
    2: np.array([
        [5.72908430e03, -4.72275740e00, 6.44152900e00, 0.0, 0.0, 0.0],
        [-4.72275740e00, 2.13143480e03, 1.71087410e02, 0.0, 0.0, 0.0],
        [6.44152900e00, 1.71087410e02, 1.89630990e03, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 2.32345610e02, 8.05612050e-01, 9.57804810e-02],
        [0.0, 0.0, 0.0, 8.05612050e-01, 3.55725790e02, 9.65214320e-01],
        [0.0, 0.0, 0.0, 9.57804810e-02, 9.65214320e-01, 3.54104880e02],
    ]),
}  # fmt: skip
OPENSG_THERMAL = {1: 2.54555960e-01, 2: 2.49769300e-01}


@pytest.mark.parametrize("order", [1, 2])
def test_an_anisotropic_section_as_opensg(order):
    """A fibre of an orthotropic ply whose crystal is turned out of the plane, in a matrix:
    the shear forces coupled with the extension and with each other, the twist with the
    bending (the energy that the states of Euler and Bernoulli share with those of the
    gradients of the moments, and the resultants of these); Timoshenko's stiffness and the
    thermal force those of OpenSG on the same triangles, to its printed digits."""
    from morphogen.validation.opensg_cases import cross_check_section, differences

    mesh, mats = cross_check_section(order)
    out = section_stiffness(mesh, mats, shear=True, reference=(0.5, 0.5), tol=1e-12)
    scaled, _ = differences(out["timoshenko"], OPENSG_TIMOSHENKO[order])
    assert scaled < 1e-7
    assert -out["thermal_resultants"][0] == pytest.approx(OPENSG_THERMAL[order], rel=1e-7)
    # the energy shared by the states, zero for a section symmetric about its two axes
    problem = BeamProblem(mesh.layer(), mats, axis=2, reference=(0.5, 0.5), prismatic=True,
                          solver="direct")  # fmt: skip
    cross = problem.cross_compliance()
    assert np.abs(cross).max() > 1e-3 * np.abs(problem.gradient_compliance()).max()
    square = section_stiffness(_rectangles([(0, 1, 0, 1, 0)], 4),
                               {0: Material(young=E, poisson=0.3)}, shear=True)  # fmt: skip
    assert np.abs(square["timoshenko"][0, 1:3]).max() < 1e-9 * square["timoshenko"][0, 0]
    # the fields of a shear force alone: no axial force, the shear force (the gradients
    # carry an axial force of their own here, given to the states of Euler and Bernoulli)
    assert abs(problem.gradient_resultants()[0, 0]) > 1e-6
    fields = problem.fields(resultants=np.zeros(4), shear=(1.0, 0.0))
    m = problem.mesh
    volumes = np.abs(np.linalg.det(np.diff(m.nodes[m.elements[:, :4]], axis=1))) / 6
    n, q2, q3 = volumes @ fields["stress"][:, [2, 4, 3]] / problem.length  # zz, zx, zy
    assert abs(n) < 1e-9 and q2 == pytest.approx(1.0, rel=1e-9) and abs(q3) < 1e-9
