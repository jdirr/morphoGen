"""Plate lattices (models.plate_lattice): the families of plates on the closest-packed planes
of the cubic lattices, their exact relative density and specific surface against the
closed forms of single families and against the voxels of mixtures, the convex pieces that
partition the box, the signed distance to the plates, the stiffness of the membranes at low
density (the closed forms of each family, the Hashin–Shtrikman bounds of the bulk modulus
and of isotropic mixtures, the ratio of thickness of Berger et al. 2017), rotated, shifted,
graded and anisotropic lattices, the exact meshes and the finite elements."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization.bounds import hashin_shtrikman_bulk, hashin_shtrikman_shear
from morphogen.homogenization.postprocess import anisotropy, engineering_constants
from morphogen.mesh.conforming import has_mmg
from morphogen.models.plate_lattice import (
    FAMILIES,
    ISOTROPY_DEFECT,
    MIDPLANE_DENSITY,
    PlateLattice,
    PlateLatticeStructure,
    cell_measures,
    family_planes,
    isotropic_ratio,
    membrane_stiffness,
    parse_cell,
    plane_stress_stiffness,
    solved_thickness,
)
from morphogen.models.scale_rich_3d import polyhedron_volume

S2, S3 = math.sqrt(2.0), math.sqrt(3.0)


def closed_form(name: str, t: float) -> tuple[float, float]:
    """The relative density and specific surface of the plates of one family, ``t`` thick
    (unit cell): the void cells are tangential polyhedra (cubes, the disphenoids of the
    Delaunay tessellation of the bcc lattice, the tetrahedra and octahedra of the octet
    truss), shrunk about their incentres by the ratio ``1 - t / 2 r`` of their inradii."""
    if name == "cubic":  # cubes, r = 1/2
        u = 1.0 - t
        return 1.0 - u**3, 6.0 * u**2
    if name == "bcc":  # 12 disphenoids of volume 1/12, r = 1 / (4 sqrt 2)
        u = max(0.0, 1.0 - 2.0 * S2 * t)
        return 1.0 - u**3, 12.0 * S2 * u**2
    # 8 tetrahedra (1/3 of the cell, r = 1 / (4 sqrt 3)), 4 octahedra (2/3, r = 1 / (2 sqrt 3))
    a, b = max(0.0, 1.0 - 2.0 * S3 * t), max(0.0, 1.0 - S3 * t)
    return 1.0 - a**3 / 3.0 - 2.0 * b**3 / 3.0, 4.0 * S3 * (a**2 + b**2)


def piece_volumes(pieces) -> np.ndarray:
    return np.array([polyhedron_volume(v, o, n, c) for v, o, _, n, c in pieces])


# -- the families ----------------------------------------------------------------------------


def test_families_of_closest_packed_planes():
    for name, (planes, spacing) in FAMILIES.items():
        normals, d = family_planes(name)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
        assert d == spacing
        # every node of the cubic lattice lies on a plane of every family of parallel planes
        corners = np.array(np.meshgrid(*[np.arange(3)] * 3, indexing="ij")).reshape(3, -1).T
        steps = corners @ normals.T / d
        np.testing.assert_allclose(steps, np.rint(steps), atol=1e-12)
        # the spacing is the interplanar distance: no plane between two consecutive ones
        hkl = np.asarray(planes)
        assert np.allclose(d, 1.0 / np.linalg.norm(hkl, axis=1))
    assert MIDPLANE_DENSITY == pytest.approx({"cubic": 3.0, "bcc": 6.0 * S2, "fcc": 4.0 * S3})
    assert parse_cell(" cubic + fcc ") == ("cubic", "fcc")
    assert parse_cell("fcc+cubic") == ("fcc", "cubic")
    for bad in ("octet", "cubic+cubic", "", "cubic+"):
        with pytest.raises(ValueError, match="cell"):
            parse_cell(bad)


@pytest.mark.parametrize("name", list(FAMILIES))
@pytest.mark.parametrize("t", [1e-3, 0.02, 0.1, 0.2, 0.3, 0.34])
def test_exact_density_and_surface_of_one_family(name, t):
    """Against the closed forms, to round-off; past the vanishing of the tetrahedra of the
    fcc plates (t > 1 / (2 sqrt 3)) and up to the filling of the bcc cells (1 / (2 sqrt 2))."""
    fraction, surface = cell_measures((name,), (t,))
    expected, area = closed_form(name, t)
    assert fraction == pytest.approx(expected, abs=1e-13)
    assert surface == pytest.approx(area, rel=1e-12, abs=1e-12)
    # the first order: the mid-planes times the thickness, twice their area of faces
    if t == 1e-3:
        assert fraction == pytest.approx(MIDPLANE_DENSITY[name] * t, rel=0.02)
        assert surface == pytest.approx(2.0 * MIDPLANE_DENSITY[name], rel=0.02)


@pytest.mark.parametrize(
    "cell, thickness",
    [
        ("cubic+fcc", (0.06, 0.04)),
        ("cubic+bcc", (0.03, 0.06)),
        ("bcc+fcc", (0.05, 0.02)),
        ("cubic+bcc+fcc", (0.04, 0.03, 0.035)),
        ("fcc+cubic", (0.2, 0.01)),  # thick fcc plates: their tetrahedra filled
    ],
)
def test_density_of_mixtures_against_the_points(cell, thickness):
    """The exact density of the void cells against the fraction of the points of a fine grid
    in the plates, by the implicit function alone (independent of the pieces)."""
    families = parse_cell(cell)
    fraction, _ = cell_measures(families, thickness)
    model = PlateLattice(cell=cell, plate_thickness=list(thickness))
    assert model.theory()["volume_fraction"] == fraction
    micro = model.generate(mg.Domain.cube(1.0, periodic=True))
    # uniform points (a regular grid would sample the plates in layers, those of its
    # projections on their normals): a standard error of 3.5e-4
    pts = np.random.default_rng(7).uniform(0.0, 1.0, (2**21, 3))
    assert micro.contains(pts).mean() == pytest.approx(fraction, abs=2e-3)
    # the first-order density counts the junctions in every plate that crosses them
    first = sum(MIDPLANE_DENSITY[f] * t for f, t in zip(families, thickness, strict=True))
    assert model.theory()["volume_fraction_first_order"] == pytest.approx(first)
    assert first > fraction


def test_solved_thickness_and_isotropic_ratios():
    # Berger, Wadley & McMeeking (2017): the cubic and octet foam isotropic at low density
    # for walls t_c / t_o = 8 sqrt 3 / 9 (fcc plates 3 sqrt 3 / 8 as thick as the cubic)
    assert 1.0 / isotropic_ratio("fcc") == pytest.approx(8.0 * S3 / 9.0, rel=1e-14)
    assert isotropic_ratio("bcc") == pytest.approx(S2, rel=1e-14)
    with pytest.raises(ValueError, match="isotropic"):
        isotropic_ratio("cubic")
    for cell, iso in (("cubic", False), ("bcc", False), ("fcc", False),
                      ("cubic+fcc", True), ("cubic+bcc", True), ("fcc+cubic", True),
                      ("cubic+bcc+fcc", False)):  # fmt: skip
        for target in (0.01, 0.1, 0.4):
            model = PlateLattice(cell=cell, cell_size=2.5, volume_fraction=target, isotropic=iso)
            t = model.thicknesses
            fraction = cell_measures(model.families, tuple(v / 2.5 for v in t))[0]
            assert fraction == pytest.approx(target, abs=1e-12)
            if iso:  # the cubic plates the thickest of fcc, the thinnest of bcc
                k = model.families.index("cubic")
                other = model.families[1 - k]
                assert t[1 - k] / t[k] == pytest.approx(isotropic_ratio(other))
    # the ratios of a list kept, the scale solved
    model = PlateLattice(cell="cubic+bcc", plate_thickness=[2.0, 1.0], volume_fraction=0.2)
    t = model.thicknesses
    assert t[0] / t[1] == pytest.approx(2.0)
    assert solved_thickness(("cubic", "bcc"), (1.0, 0.5), 0.2) == pytest.approx(t[0])
    # a thickness of the cubic plates with isotropic, whatever the order of the families
    a = PlateLattice(cell="cubic+fcc", plate_thickness=0.05, isotropic=True).thicknesses
    b = PlateLattice(cell="fcc+cubic", plate_thickness=0.05, isotropic=True).thicknesses
    assert a[0] == b[1] == pytest.approx(0.05) and a[1] == pytest.approx(b[0])


def test_validation():
    with pytest.raises(ValueError, match="neither"):
        PlateLattice(cell="cubic")
    with pytest.raises(ValueError, match="not both"):
        PlateLattice(cell="cubic", plate_thickness=0.1, volume_fraction=0.2)
    with pytest.raises(ValueError, match="one per family"):
        PlateLattice(cell="cubic+fcc", plate_thickness=[0.1, 0.1, 0.1])
    with pytest.raises(ValueError, match="isotropic"):
        PlateLattice(cell="bcc+fcc", volume_fraction=0.1, isotropic=True)
    with pytest.raises(ValueError, match="isotropic"):
        PlateLattice(cell="cubic+fcc", plate_thickness=[0.1, 0.05], isotropic=True)
    with pytest.raises(ValueError, match="fill the cell"):
        PlateLattice(cell="bcc", plate_thickness=0.36)  # the cells fill at 1 / (2 sqrt 2)
    with pytest.raises(ValueError, match="fill the cell"):
        PlateLattice(cell="cubic", thickness_gradient=[0.1, 1.2])
    with pytest.raises(ValueError, match="thickness_gradient"):
        PlateLattice(cell="cubic", thickness_gradient=[0.1, 0.2], volume_fraction=0.2)
    with pytest.raises(ValueError, match="offset"):
        PlateLattice(cell="cubic", plate_thickness=0.1, offset=[0.5, 0.5])
    with pytest.raises(ValueError, match="cell"):
        PlateLattice(cell="kelvin", plate_thickness=0.1)
    model = PlateLattice(cell="cubic", cell_size=2.0, plate_thickness=0.1)
    with pytest.raises(ValueError, match="whole number of cells"):
        model.generate(mg.Domain.cube(5.0, periodic=True))
    for other in (
        {"rotation": [10.0, 20.0, 30.0], "plate_thickness": 0.1},
        {"thickness_gradient": [0.1, 0.2]},
    ):
        lattice = PlateLattice(cell="cubic", cell_size=2.0, **other)
        with pytest.raises(ValueError, match="non-periodic"):
            lattice.generate(mg.Domain.cube(4.0, periodic=True))


# -- the pieces and the implicit function ----------------------------------------------------

CASES = [
    ("cubic", {"plate_thickness": 0.12}, {}),
    ("bcc", {"volume_fraction": 0.25}, {"offset": [0.3, 0.1, 0.7]}),
    ("fcc", {"plate_thickness": 0.05}, {"rotation": [30.0, 40.0, 10.0]}),
    ("cubic+fcc", {"volume_fraction": 0.2, "isotropic": True}, {}),
    ("cubic+bcc+fcc", {"plate_thickness": [0.05, 0.03, 0.04]}, {"offset": [0.5, 0.5, 0.5]}),
    ("cubic+fcc", {}, {"thickness_gradient": [0.02, 0.12], "gradient_axis": 1}),
]


@pytest.mark.parametrize("cell, size, other", CASES)
@pytest.mark.parametrize("periodic", [True, False])
def test_convex_pieces_partition_the_box(cell, size, other, periodic):
    if periodic and ("rotation" in other or "thickness_gradient" in other):
        pytest.skip("rotated and graded lattices are not periodic")
    model = PlateLattice(cell=cell, cell_size=1.0, **size, **other)
    domain = mg.Domain((2.0, 1.0, 2.0), periodic=periodic) if periodic else mg.Domain(
        (1.7, 1.3, 2.1), origin=(-0.2, 0.3, 0.1), periodic=False)  # fmt: skip
    micro = model.generate(domain, seed=1)
    pieces, phase, cell_of = micro.convex_pieces()
    volumes = piece_volumes(pieces)
    assert np.all(volumes > 0)
    assert volumes.sum() == pytest.approx(domain.volume, rel=1e-12)
    assert set(np.unique(phase)) == {0, 1}
    assert np.all((cell_of == 0) == (phase == 0))
    fraction = volumes[phase == 1].sum() / domain.volume
    assert micro.volume_fraction == pytest.approx(fraction, rel=1e-12)
    for (v, o, _, n, c), p in zip(pieces, phase, strict=True):
        # convex: every vertex within the planes of its faces, which bear their own
        assert np.all(v @ n.T - c <= 1e-9)
        for f in range(len(o) - 1):
            np.testing.assert_allclose(v[o[f] : o[f + 1]] @ n[f], c[f], atol=1e-9)
        # the phase of the implicit function at a point inside (the mean of the vertices)
        assert micro.contains(v.mean(axis=0, keepdims=True))[0] == bool(p)
    # the points of the box in the plates (a standard error of 5e-4), and its voxels (plates
    # of a few voxels, sampled in layers: within 2 %)
    pts = domain.lower + np.random.default_rng(4).uniform(0, 1, (10**6, 3)) * domain.lengths
    assert micro.contains(pts).mean() == pytest.approx(fraction, abs=2.5e-3)
    image = micro.voxelize(voxel_size=0.01, supersampling=2)
    assert float(image.data.mean()) == pytest.approx(fraction, abs=0.02)
    if periodic and not other:
        assert fraction == pytest.approx(model.theory()["volume_fraction"], rel=1e-12)


def test_signed_distance_outside_the_plates():
    """Outside the plates the implicit function is the distance to them: the point it gives
    by a step along its gradient is on their surface, and the ball of that radius holds none
    of them; it is 1-Lipschitz, negative inside, and periodic in a periodic box."""
    model = PlateLattice(cell="cubic+fcc", cell_size=2.0, volume_fraction=0.15, isotropic=True)
    micro = model.generate(mg.Domain.cube(4.0, periodic=True))
    rng = np.random.default_rng(3)
    pts = rng.uniform(0.0, 4.0, (4000, 3))
    phi = micro.field(pts)
    assert micro.lipschitz == 1.0
    eps = 1e-6
    grad = np.stack([(micro.field(pts + eps * e) - micro.field(pts - eps * e)) / (2 * eps)
                     for e in np.eye(3)], axis=1)  # fmt: skip
    void = phi > 1e-3
    np.testing.assert_allclose(np.linalg.norm(grad[void], axis=1), 1.0, atol=1e-6)
    feet = pts[void] - phi[void, None] * grad[void]
    np.testing.assert_allclose(micro.field(feet), 0.0, atol=1e-9)
    for x, r in zip(pts[void][:200], phi[void][:200], strict=True):
        u = rng.normal(size=(200, 3))
        ball = x + 0.999 * r * rng.uniform(0, 1, (200, 1)) ** (1 / 3) * u / np.linalg.norm(
            u, axis=1, keepdims=True)  # fmt: skip
        assert not micro.contains(ball).any()
    # 1-Lipschitz, the signs of the plates, periodic
    other = rng.uniform(0.0, 4.0, (4000, 3))
    assert np.all(np.abs(phi - micro.field(other)) <= np.linalg.norm(pts - other, axis=1) + 1e-12)
    assert np.array_equal(micro.contains(pts), phi < 0)
    for e in np.eye(3):
        np.testing.assert_allclose(micro.field(pts + 4.0 * e), phi, atol=1e-12)
    assert np.array_equal(micro.level_set_at(pts), phi)
    level = micro.level_set(shape=24)
    centres = level.grid().center_points()
    np.testing.assert_allclose(level.data.ravel(), micro.field(centres), atol=1e-6)


# -- the stiffness at low density ------------------------------------------------------------


def test_plane_stress_of_a_membrane():
    """A membrane carries the strains of its plane as a sheet in plane stress, and nothing of
    the others."""
    rng = np.random.default_rng(0)
    e, nu = 2.0, 0.27
    for n in rng.normal(size=(5, 3)):
        n /= np.linalg.norm(n)
        c = plane_stress_stiffness(n, e, nu)
        assert np.allclose(c, c.T)
        p = np.eye(3) - np.outer(n, n)
        strain = rng.normal(size=(3, 3))
        strain = 0.5 * (strain + strain.T)
        voigt = np.array([strain[0, 0], strain[1, 1], strain[2, 2], 2 * strain[1, 2],
                          2 * strain[2, 0], 2 * strain[0, 1]])  # fmt: skip
        s = c @ voigt
        stress = np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])
        inplane = p @ strain @ p
        expected = e / (1 - nu**2) * ((1 - nu) * inplane + nu * np.trace(inplane) * p)
        np.testing.assert_allclose(stress, expected, atol=1e-12)
        np.testing.assert_allclose(stress @ n, 0.0, atol=1e-12)  # no traction on its faces
        # a strain across the membrane (out of its plane) costs nothing
        across = np.outer(n, n) + 0.5 * (np.outer(n, p[0]) + np.outer(p[0], n))
        v = np.array([across[0, 0], across[1, 1], across[2, 2], 2 * across[1, 2],
                      2 * across[2, 0], 2 * across[0, 1]])  # fmt: skip
        assert v @ c @ v == pytest.approx(0.0, abs=1e-12)


#: The membrane stiffness of each family per unit volume fraction, over E / (1 - nu^2):
#: C_11, C_12 and C_44 (docs/theory.md, §125)
PER_FAMILY = {
    "cubic": lambda nu: (2 / 3, nu / 3, (1 - nu) / 6),
    "bcc": lambda nu: (1 / 2, (1 + 4 * nu) / 12, (3 - 2 * nu) / 12),
    "fcc": lambda nu: (4 / 9, (1 + 3 * nu) / 9, (5 - 3 * nu) / 18),
}


@pytest.mark.parametrize("nu", [0.0, 0.25, 1 / 3, 0.45])
def test_membrane_stiffness_of_the_families(nu):
    for name, constants in PER_FAMILY.items():
        normals, _ = family_planes(name)
        c = membrane_stiffness(normals, 1.0 / len(normals), 1.0, nu) * (1 - nu**2)
        c11, c12, c44 = constants(nu)
        np.testing.assert_allclose(np.diag(c)[:3], c11, atol=1e-14)
        np.testing.assert_allclose(np.diag(c)[3:], c44, atol=1e-14)
        np.testing.assert_allclose(c[[0, 0, 1], [1, 2, 2]], c12, atol=1e-14)
        assert np.abs(c[:3, 3:]).max() < 1e-14 and np.abs(c[3:, 3:] - c44 * np.eye(3)).max() < 1e-14
        # the defect of isotropy, whatever Poisson's ratio
        assert 2 * c44 - c11 + c12 == pytest.approx(ISOTROPY_DEFECT[name], abs=1e-14)
    # Zener ratios: the cubic plates stiffest along their axes, bcc and fcc along <111>
    zener = {n: 2 * k(nu)[2] / (k(nu)[0] - k(nu)[1]) for n, k in PER_FAMILY.items()}
    assert zener["cubic"] == pytest.approx((1 - nu) / (2 - nu))
    assert zener["bcc"] == pytest.approx((6 - 4 * nu) / (5 - 4 * nu))
    assert zener["fcc"] == pytest.approx((5 - 3 * nu) / (3 - 3 * nu))
    # Berger et al. (2017): the cubic foam carries a shear by a third of its walls, S_G = 1/3
    model = PlateLattice(cell="cubic", plate_thickness=1e-3)
    c = model.membrane_stiffness(1.0, nu)
    shear = 1.0 / (2 * (1 + nu))
    assert c[3, 3] / (shear * sum(model.plate_fractions)) == pytest.approx(1 / 3)


def test_bounds_of_hashin_and_shtrikman():
    """The bulk modulus of every plate lattice at low density is the upper bound of Hashin and
    Shtrikman to first order, ``2 E f / (9 (1 - nu))``; the isotropic mixtures (the ratios of
    the model, any mixture of the design map ``12 f_c = 3 f_b + 8 f_f``) reach the bound of
    the shear modulus, hence of Young's modulus (``E f / 2`` for nu = 1/3)."""
    rng = np.random.default_rng(5)
    for nu in (0.2, 0.3, 1 / 3):
        e = 1.0
        k_s, g_s = e / (3 * (1 - 2 * nu)), e / (2 * (1 + nu))
        rho = 1e-7  # the slopes of the bounds at zero density
        k_hs = hashin_shtrikman_bulk([1 - rho, rho], [0.0, k_s], [0.0, g_s])[1] / rho
        g_hs = hashin_shtrikman_shear([1 - rho, rho], [0.0, k_s], [0.0, g_s])[1] / rho
        assert k_hs == pytest.approx(2 * e / (9 * (1 - nu)), rel=1e-5)
        for cell in ("cubic", "bcc", "fcc", "cubic+bcc+fcc"):
            model = PlateLattice(cell=cell, plate_thickness=1e-3, rotation=rng.uniform(0, 90, 3))
            c = model.membrane_stiffness(e, nu)
            f = sum(model.plate_fractions)
            bulk = np.trace(c[:3, :3]) + 2 * (c[0, 1] + c[0, 2] + c[1, 2])
            assert bulk / 9 / f == pytest.approx(k_hs, rel=1e-5)
        for cell in ("cubic+fcc", "cubic+bcc", "fcc+cubic"):
            model = PlateLattice(cell=cell, volume_fraction=0.05, isotropic=True)
            c = model.membrane_stiffness(e, nu) / sum(model.plate_fractions)
            a = anisotropy(c)
            assert a["zener_ratio"] == pytest.approx(1.0, abs=1e-12)
            assert a["isotropy_distance"] < 1e-12
            assert a["shear_voigt"] == pytest.approx(g_hs, rel=1e-5)
            young = engineering_constants(c)["E1"]
            assert young == pytest.approx(9 * k_hs * g_hs / (3 * k_hs + g_hs), rel=1e-5)
            if nu == 1 / 3:
                assert young == pytest.approx(0.5, rel=1e-5)
        # the design map: random mixtures of the three families on it are isotropic
        for _ in range(5):
            fb, ff = rng.uniform(0.1, 1.0, 2)
            shares = {"cubic": (3 * fb + 8 * ff) / 12, "bcc": fb, "fcc": ff}
            normals, fractions = [], []
            for name, share in shares.items():
                n, _ = family_planes(name)
                normals.append(n)
                fractions += [share / len(n)] * len(n)
            c = membrane_stiffness(np.vstack(normals), fractions, e, nu)
            assert anisotropy(c)["zener_ratio"] == pytest.approx(1.0, abs=1e-12)


# -- rotated, shifted, graded and anisotropic lattices ---------------------------------------


def test_rotated_and_shifted_lattices():
    base = PlateLattice(cell="cubic+fcc", cell_size=1.0, plate_thickness=[0.08, 0.05])
    box = mg.Domain.cube(3.0, periodic=False)
    # a shift by the offset is a translation of the lattice
    shifted = PlateLattice(cell="cubic+fcc", plate_thickness=[0.08, 0.05], offset=[0.25, 0.5, 0])
    moved = mg.Domain.cube(3.0, periodic=False, origin=(0.25, 0.5, 0.0))
    pts = np.random.default_rng(1).uniform(0.0, 3.0, (2000, 3))
    a = base.generate(box).field(pts)
    b = shifted.generate(moved).field(pts + np.array([0.25, 0.5, 0.0]))
    np.testing.assert_allclose(a, b, atol=1e-12)
    # a rotation turns the lattice about the centre of the domain: the field of the turned
    # points is that of the lattice
    angles = [35.0, 50.0, 20.0]
    turned = PlateLattice(cell="cubic+fcc", plate_thickness=[0.08, 0.05], rotation=angles)
    centred = PlateLattice(cell="cubic+fcc", plate_thickness=[0.08, 0.05],
                           offset=[1.5, 1.5, 1.5])  # fmt: skip
    from morphogen.orientations import euler_to_matrix

    g = euler_to_matrix(np.asarray(angles))[0]  # lattice = g sample
    x = turned.generate(box).field(pts)
    y = centred.generate(box).field(1.5 + (pts - 1.5) @ g.T)
    np.testing.assert_allclose(x, y, atol=1e-12)
    # the density of a turned sample: that of the lattice, within the sampling of the box
    micro = turned.generate(mg.Domain.cube(6.0, periodic=False))
    assert micro.volume_fraction == pytest.approx(base.theory()["volume_fraction"], abs=5e-3)
    assert not micro.whole_cells and "volume_fraction" not in micro.summary()  # 216 cells
    small = turned.generate(mg.Domain.cube(3.0, periodic=False))
    assert small.summary()["volume_fraction"] == small.volume_fraction
    # a box of whole cells, shifted or not, has the density of a cell, at once
    big = shifted.generate(mg.Domain.cube(20.0, periodic=True))
    assert big.whole_cells and big.summary()["volume_fraction"] == pytest.approx(
        base.theory()["volume_fraction"], rel=1e-14
    )


def test_graded_lattice():
    model = PlateLattice(cell="cubic+fcc", cell_size=1.0, isotropic=True,
                         thickness_gradient=[0.02, 0.1], gradient_axis=2)  # fmt: skip
    theory = model.theory()
    ratio = isotropic_ratio("fcc")
    lower = cell_measures(("cubic", "fcc"), (0.02, 0.02 * ratio))[0]
    upper = cell_measures(("cubic", "fcc"), (0.1, 0.1 * ratio))[0]
    assert theory["volume_fraction_lower"] == pytest.approx(lower)
    assert theory["volume_fraction_upper"] == pytest.approx(upper)
    assert lower < theory["volume_fraction"] < upper
    domain = mg.Domain((2.0, 2.0, 12.0), periodic=False)
    micro = model.generate(domain)
    assert micro.graded and micro.lipschitz > 1.0
    # the exact density of the sample: that of the local lattices along the gradient
    assert micro.volume_fraction == pytest.approx(theory["volume_fraction"], rel=0.01)
    # thicker plates along z: the density of the cells at the bottom and at the top of the
    # sample, those of the local lattices of their mean thickness (points in their slabs)
    rng = np.random.default_rng(6)
    for z0, local in ((0.0, 0.02 + 0.08 * 0.5 / 12), (11.0, 0.02 + 0.08 * 11.5 / 12)):
        pts = rng.uniform(0, 1, (400_000, 3)) * [2.0, 2.0, 1.0] + [0.0, 0.0, z0]
        expected = cell_measures(("cubic", "fcc"), (local, local * ratio))[0]
        assert micro.contains(pts).mean() == pytest.approx(expected, abs=4e-3)
    np.testing.assert_allclose(micro.thicknesses, [0.06, 0.06 * ratio])


def test_anisotropic_lattice():
    model = PlateLattice(
        cell="cubic+fcc", volume_fraction=0.2, isotropic=True, anisotropy=[1, 1, 2]
    )
    # stretches 2^(-1/3), 2^(-1/3), 2^(2/3): the periodic cube of edge 2^(2/3), the image of a
    # box of 2 x 2 x 1 cells
    micro = model.generate(mg.Domain.cube(2.0 ** (2 / 3), periodic=True))
    assert isinstance(micro.inner, PlateLatticeStructure)
    np.testing.assert_allclose(micro.inner.domain.lengths, [2.0, 2.0, 1.0])
    theory = model.theory()
    assert theory["volume_fraction"] == pytest.approx(0.2)
    assert not any("thickness" in k or "surface" in k for k in theory)
    pts = np.random.default_rng(2).uniform(0.0, 2.0 ** (2 / 3), (100_000, 3))
    assert micro.contains(pts).mean() == pytest.approx(0.2, abs=0.006)
    # the membranes turned by the stretch: no longer isotropic, the same bulk modulus
    iso = PlateLattice(cell="cubic+fcc", volume_fraction=0.2, isotropic=True)
    a, b = model.membrane_stiffness(), iso.membrane_stiffness()
    assert anisotropy(a)["isotropy_distance"] > 0.05 and anisotropy(b)["isotropy_distance"] < 1e-12
    assert a[:3, :3].sum() == pytest.approx(b[:3, :3].sum())


def test_summary_and_round_trip():
    model = PlateLattice(cell="cubic+fcc", cell_size=2.0, volume_fraction=0.15, isotropic=True)
    micro = model.generate(mg.Domain.cube(4.0, periodic=True), seed=2)
    out = micro.summary()
    assert out["families"] == "cubic+fcc" and out["cells"] == "2x2x2"
    assert out["volume_fraction"] == pytest.approx(0.15, abs=1e-12)
    assert out["plate_thickness_cubic"] == pytest.approx(model.thicknesses[0])
    back = mg.models.Microstructure.from_dict(micro.to_dict())
    pts = np.random.default_rng(0).uniform(0, 4, (500, 3))
    assert np.array_equal(back.field(pts), micro.field(pts))
    assert model.expected_count(mg.Domain.cube(4.0)) == 8.0


# -- exact meshes and finite elements --------------------------------------------------------

needs_mmg = pytest.mark.skipif(not has_mmg(), reason="the mesher MMG is not installed")


@needs_mmg
def test_exact_mesh_of_a_periodic_cell():
    from morphogen.mesh.conforming import conforming_mesh
    from morphogen.mesh.tetra import tet_volumes

    model = PlateLattice(cell="cubic+fcc", volume_fraction=0.15, isotropic=True)
    micro = model.generate(mg.Domain.cube(1.0, periodic=True))
    mesh = conforming_mesh(micro, size=0.25, phases="solid")
    assert mesh.metadata["mesher"].startswith("exact convex pieces")
    assert mesh.matching_faces()
    volume = tet_volumes(mesh.nodes, mesh.elements[:, :4]).sum()
    assert volume == pytest.approx(0.15, rel=1e-6)  # the facets of the pieces, kept


@needs_mmg
@pytest.mark.slow
def test_stiffness_by_finite_elements():
    """The isotropic cubic and fcc plates at 10 %: quadratic tetrahedra on the exact mesh of
    the periodic cell, isotropic within 2 %, within 10 % of the membranes and near the upper
    bounds of Hashin and Shtrikman (above them by the stiffness of the flat elements, one
    through the thickness of the plates)."""
    from morphogen.homogenization import VOID, Material, homogenize
    from morphogen.mesh.conforming import conforming_mesh

    model = PlateLattice(cell="cubic+fcc", volume_fraction=0.1, isotropic=True)
    micro = model.generate(mg.Domain.cube(1.0, periodic=True))
    mesh = conforming_mesh(micro, size=0.2, phases="solid", order=2)
    out = homogenize(mesh, {0: VOID, 1: Material(young=1.0, poisson=0.3)}, properties=["stiffness"])
    c = out["stiffness.periodic"]["tensor"]
    m = model.membrane_stiffness(1.0, 0.3)
    assert anisotropy(c)["zener_ratio"] == pytest.approx(1.0, abs=0.02)
    np.testing.assert_allclose(np.diag(c), np.diag(m), rtol=0.1)
    k_s, g_s = 1.0 / 1.2, 1.0 / 2.6
    k_hs = hashin_shtrikman_bulk([0.9, 0.1], [0.0, k_s], [0.0, g_s])[1]
    assert (c[0, 0] + 2 * c[0, 1]) / 3 == pytest.approx(k_hs, rel=0.1)
