"""NIST's printed polycarbonate AMB2018-03 (:mod:`morphogen.validation.printed_polycarbonate`):
the constants of a sheet found again from its three tension tests, the checks of the
published tests on themselves, the cell of beads against finite elements on its exact section
and against the pores that the scans show, and the comparison of a cell with the tests, whose
modulus along prismatic pores is exact."""

from __future__ import annotations

import math

import numpy as np
import pytest

from morphogen.homogenization import VOID, Material, homogenize
from morphogen.homogenization.gaps import gap_sample
from morphogen.homogenization.postprocess import compliance, spatial_modulus
from morphogen.image import VoxelImage
from morphogen.mesh.triangles import TriMesh
from morphogen.validation import printed_polycarbonate as pp


def orthotropic(e1, e2, e3, nu12, nu13, nu23, g23, g31, g12) -> np.ndarray:
    """The stiffness (Voigt 11 22 33 23 31 12) of these engineering constants."""
    s = np.diag([1 / e1, 1 / e2, 1 / e3, 1 / g23, 1 / g31, 1 / g12])
    s[0, 1] = s[1, 0] = -nu12 / e1
    s[0, 2] = s[2, 0] = -nu13 / e1
    s[1, 2] = s[2, 1] = -nu23 / e2
    return np.linalg.inv(s)


def strained(stiffness, angle: float) -> tuple[float, float]:
    """Young's modulus and Poisson's ratio in the plane 1-2 under a uniaxial stress at
    ``angle`` degrees, by rotating the stress and the strain as tensors."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    along, across = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    t = np.outer(along, along)
    voigt = np.array([t[0, 0], t[1, 1], t[2, 2], t[1, 2], t[2, 0], t[0, 1]])
    e = compliance(stiffness) @ voigt
    strain = np.array([[e[0], e[5] / 2, e[4] / 2], [e[5] / 2, e[1], e[3] / 2],
                       [e[4] / 2, e[3] / 2, e[2]]])  # fmt: skip
    first = along @ strain @ along
    return 1.0 / first, -(across @ strain @ across) / first


def test_constants_of_a_sheet_from_its_three_tests():
    """The tests computed for an orthotropic sheet give its constants back, the shear
    modulus by both ways, distinct from the other two shear moduli."""
    stiffness = orthotropic(2.0, 1.4, 1.7, 0.36, 0.33, 0.30, 0.41, 0.63, 0.52)
    tests = {}
    for angle in (0, 45, 90):
        young, poisson = strained(stiffness, angle)
        tests[angle] = pp.TensileTests(angle, (young, 0.0), (1.0, 0.0), (poisson, 0.0), (1.0, 0.0))
    found = pp.orthotropic_constants(tests)
    for name, value in {"E1": 2.0, "E2": 1.4, "nu12": 0.36, "nu21": 0.36 * 1.4 / 2.0,
                        "G12_moduli": 0.52, "G12_strains": 0.52, "S12_along": 0.18,
                        "S12_across": 0.18}.items():  # fmt: skip
        assert found[name][0] == pytest.approx(value, rel=1e-9), name
        assert found[name][1] == 0.0


def test_propagated_scatter_is_that_of_draws():
    """The first-order deviations against the spread of drawn tests (small scatters)."""
    rng = np.random.default_rng(3)
    young, poisson = (1.44, 0.03), (0.29, 0.02)
    tests = dict(pp.TENSION)
    tests[45] = pp.TensileTests(45, young, (1.0, 0.0), poisson, (1.0, 0.0))
    e, nu = (rng.normal(*pair, 200_000) for pair in (young, poisson))
    assert pp.orthotropic_constants(tests)["G12_strains"][1] == pytest.approx(
        np.std(e / (2 * (1 + nu))), rel=0.01
    )


def test_published_tests_agree_with_themselves():
    """The two shear moduli and the two off-diagonal compliances of the paper's table agree
    within their scatter, as those of an elastic sheet must."""
    found = pp.orthotropic_constants()
    for one, other in (("G12_moduli", "G12_strains"), ("S12_along", "S12_across")):
        (a, u), (b, v) = found[one], found[other]
        assert abs(a - b) < math.hypot(u, v)
    # stiffer along the beads than across; the shear below that of an isotropic sheet
    assert found["E1"][0] > found["E2"][0]
    assert found["G12_moduli"][0] < found["E1"][0] / (2 * (1 + found["nu12"][0]))


def test_pores_of_the_figures_hold_the_porosity_of_the_scans():
    """The median pore measured on the figures, an ellipse to a triangle of its width and
    height, brackets the fraction of pores that the paper gives for the whole scans."""
    for angle, pore in pp.PORES.items():
        cell = pore["pitch"] * pp.PRINTED_POLYCARBONATE["layer"]
        box = pore["width"] * pore["height"] / cell
        measured, _ = pp.PRINTED_POLYCARBONATE["porosity"][angle]
        assert 0.5 * box < measured < math.pi / 4 * box


def test_isotropic_cell_and_the_polymer_of_the_test_along_the_beads():
    solid = orthotropic(3.0, 3.0, 3.0, 0.4, 0.4, 0.4, *[3.0 / 2.8] * 3)
    moulded = pp.compare_moduli(solid, 3.0)
    assert sorted(moulded) == [0, 45, 90]
    for angle, item in moulded.items():
        assert item.simulated == pytest.approx(2.73)
        assert item.inputs == pytest.approx(0.13)
        assert (item.measured, item.data) == pp.TENSION[angle].young
    printed = pp.compare_moduli(solid, 3.0, polymer="printed", numerical=0.01)
    assert sorted(printed) == [45, 90]
    for item in printed.values():
        assert item.simulated == pytest.approx(2.04)
        assert (item.inputs, item.numerical) == pytest.approx((0.07, 0.0204))


def test_cell_of_prismatic_pores():
    """A cell of rectangular channels along the beads: its modulus along them is exactly
    ``(1 - p)`` that of the polymer, whatever their section; the comparison is that of the
    polymer's own modulus, in any unit."""
    solid = np.ones((2, 16, 10), dtype=np.uint8)
    solid[:, 6:10, 3:5] = 0
    image = VoxelImage(solid, (0.0135, 0.0135, 0.0127))
    porosity = 1.0 - solid.mean()
    found = {}
    for young in (1.0, 2730.0):
        polymer = Material(young=young, poisson=0.40)
        out = homogenize(image, {0: VOID, 1: polymer}, properties=["stiffness"], tol=1e-7)
        stiffness = np.asarray(out["stiffness.periodic"]["tensor"])
        along, across = spatial_modulus(stiffness, [[1, 0, 0], [0, 1, 0]]) / young
        assert along == pytest.approx(1.0 - porosity, rel=1e-4)
        assert across < along
        found[young] = pp.compare_moduli(stiffness, young)
    for angle in (0, 45, 90):
        assert found[1.0][angle].simulated == pytest.approx(
            found[2730.0][angle].simulated, rel=1e-5
        )
    assert found[1.0][0].simulated == pytest.approx(2.73 * (1.0 - porosity), rel=1e-4)


def section_mesh(section, n: int) -> TriMesh:
    """The exact section of beads side by side, a pore in the middle of the cell: a quarter
    of quadratic triangles, a fan about the centre of the rounded corner and rectangles around
    it, graded to the arc and to its two cusps, then mirrored."""
    s, h, r = section.pitch, section.layer, section.pore
    t = np.linspace(0.0, 1.0, 2 * n + 1)
    a = np.pi + 0.5 * np.pi * np.where(t < 0.5, 2 * t**2, 1 - 2 * (1 - t) ** 2)
    v = np.linspace(0.0, 1.0, n + 1) ** 2  # from the arc to the centre, and beyond the corner
    fan = [np.outer(1 - v, np.cos(a)) * r + r, np.outer(1 - v, np.sin(a)) * r + r]
    y, z = r + (0.5 * s - r) * v, r + (0.5 * h - r) * v
    patches = [fan] + [np.meshgrid(p, q) for p, q in ((r * v, z), (y, r * v), (y, z))]
    nodes, elements = [], []
    for py, pz in patches:
        k = np.arange(py.size).reshape(py.shape) + sum(map(len, nodes))
        a0, b0, c0, d0 = (q.ravel() for q in (k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]))
        nodes.append(np.column_stack([py.ravel(), pz.ravel()]))
        elements += [np.column_stack([a0, b0, c0]), np.column_stack([a0, c0, d0])]
    quarter, tri = np.concatenate(nodes), np.concatenate(elements)
    mirrored = [quarter * [i, j] + [0.5 * s, 0.5 * h] for i in (1, -1) for j in (1, -1)]
    points = np.concatenate(mirrored)
    tri = np.concatenate([tri + i * len(quarter) for i in range(4)])
    _, first, back = np.unique(np.round(points / 1e-9).astype(np.int64), axis=0,
                               return_index=True, return_inverse=True)  # fmt: skip
    points, tri = points[first], back.ravel()[tri]
    e, f = points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]]
    area = 0.5 * (e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])
    tri[area < 0] = tri[area < 0][:, ::-1]
    tri = tri[np.abs(area) > 1e-12 * s * h]  # the fan closes on its centre
    return TriMesh(points, tri, np.ones(len(tri), np.uint8), (0.0, 0.0), (s, h),
                   periodic=True).quadratic()  # fmt: skip


def on_the_section(section, n: int = 10) -> np.ndarray:
    """The stiffness of the beads by finite elements in generalized plane strain, the axes of
    the mesh (across, height, along) turned into those of the sheet."""
    out = homogenize(section_mesh(section, n), {1: Material(young=1.0, poisson=0.40)},
                     properties=["stiffness"], bcs=("periodic",))  # fmt: skip
    turn = [2, 0, 1, 5, 3, 4]
    return np.asarray(out["stiffness.periodic"]["tensor"])[np.ix_(turn, turn)]


def test_cell_of_beads_against_finite_elements():
    """The moduli and the shear modulus of the image with its cusps open are within 1.5 % of
    those of a conforming mesh of the exact section, whatever the size of the voxels; the
    image as sampled is too stiff across the beads by a quarter, less with smaller voxels."""
    exact = on_the_section(pp.bead_section())
    moduli = pp.sheet_moduli(exact)
    assert moduli[0] == pytest.approx(1.0 - 0.069, rel=1e-3)
    assert [moduli[45], moduli[90]] == pytest.approx([0.7024, 0.6107], rel=2e-3)
    for voxels in (64, 128):
        found = pp.bead_stiffness(voxels=voxels)
        assert found[5, 5] == pytest.approx(exact[5, 5], rel=0.03)
        for angle, value in pp.sheet_moduli(found).items():
            assert value == pytest.approx(moduli[angle], rel=0.022 if voxels == 64 else 0.012)
    closed = [pp.sheet_moduli(pp.bead_stiffness(voxels=n, cusps=False))[90] / moduli[90]
              for n in (64, 128)]  # fmt: skip
    assert closed[0] == pytest.approx(1.25, abs=0.02)
    assert 1.1 < closed[1] < closed[0]
    # the other way to keep the cusps, that of any beads: sheets cut along the thin gaps
    section = pp.bead_section()
    beads = section.model().generate(section.model().cell())
    polymer = {0: VOID, 1: Material(young=1.0, poisson=pp.INPUTS["poisson"][0])}
    sample = gap_sample(beads, polymer, shape=pp.bead_image(section, 128).shape)
    kept = homogenize(**sample, properties=["stiffness"], tol=1e-5)["stiffness.periodic"]
    for angle, value in pp.sheet_moduli(kept["tensor"]).items():
        assert value == pytest.approx(moduli[angle], rel=0.025)


@pytest.mark.parametrize("bonded", [None, 0.1, 0.3, 0.45])
def test_section_of_the_beads(bonded):
    """The porosity asked for is that of the model of beads in closed form, whatever the
    height bonded, and that height is the one along the joint."""
    section = pp.bead_section(bonded=bonded)
    model = section.model()
    assert 1.0 - model.theory()["volume_fraction"] == pytest.approx(0.069, abs=1e-9)
    beads = model.generate(model.cell())
    z = (np.arange(4000) + 0.5) / 4000 * section.layer
    joint = beads.contains(np.column_stack([np.full_like(z, 0.1), np.zeros_like(z), z])).mean()
    assert joint == pytest.approx(section.touching, abs=1e-3)
    assert section.bonded == pytest.approx(section.touching if bonded is None else bonded)
    assert section.touching == pytest.approx(max(1.0 - 0.7395, bonded or 0.0), abs=1e-4)
    image = pp.bead_image(section, 128)
    assert image.data[0, 0].mean() == pytest.approx(section.bonded, abs=0.02)
    assert 1.0 - image.data.mean() == pytest.approx(0.069, abs=0.004)


def test_stiffer_across_with_more_bonds():
    found = [pp.sheet_moduli(pp.bead_stiffness(bonded=b, voxels=64)) for b in (0.1, 0.2, 0.3, 0.45)]
    for angle in (45, 90):
        assert np.all(np.diff([m[angle] for m in found]) > 0.03)
    assert np.ptp([m[0] for m in found]) < 0.005  # that along the beads knows the porosity only


def test_pores_seen_by_the_scanner():
    """The pores of the beads, 0.094 mm wide, imaged with the voxels of the scans and cut by a
    single threshold, look as small as those of the paper's figures."""
    from morphogen import Domain

    section = pp.bead_section()
    voxel = pp.PRINTED_POLYCARBONATE["voxel"]
    box = Domain(size=(2 * voxel, 180 * voxel, 120 * voxel), periodic=False)
    scan = section.model().generate(box).voxelize(voxel_size=voxel, supersampling=6)
    pores = np.asarray(scan.data)[0] < 0.5
    assert 0.060 < pores.mean() < 0.069  # the cusps are lost
    from scipy import ndimage

    labels, _ = ndimage.label(pores, np.ones((3, 3)))
    sizes = np.array(
        [[(b.stop - b.start) * voxel for b in s] for s in ndimage.find_objects(labels)]
    )
    width, height = np.median(sizes, axis=0)
    assert 2 * section.pore == pytest.approx(0.094, abs=1e-3)
    for pore in pp.PORES.values():
        assert width == pytest.approx(pore["width"], abs=voxel)
        assert height == pytest.approx(pore["height"], abs=voxel)


def test_beads_predict_the_tests_across_them():
    """With the polymer that the test along the beads demands, 45 and 90 degrees come within
    the validation uncertainty; with the moulded polymer, 0 degrees does not."""
    stiffness = pp.bead_stiffness()
    inputs = pp.cell_uncertainties(polymer="printed")
    assert inputs[0] == pytest.approx(0.0, abs=1e-12)
    printed = pp.compare_moduli(stiffness, polymer="printed", numerical=0.01, inputs=inputs)
    for item in printed.values():
        assert abs(item.error) < item.uncertainty
    inputs = pp.cell_uncertainties()
    assert inputs[0] == pytest.approx(math.hypot(0.0046, 0.006) / (1 - 0.069), rel=0.15)
    moulded = pp.compare_moduli(stiffness, numerical=0.01, inputs=inputs)
    assert moulded[0].error > 3 * moulded[0].uncertainty


def test_refusals():
    solid = orthotropic(3.0, 3.0, 3.0, 0.4, 0.4, 0.4, *[3.0 / 2.8] * 3)
    with pytest.raises(ValueError, match="'moulded' or 'printed'"):
        pp.compare_moduli(solid, 3.0, polymer="filament")
    with pytest.raises(ValueError, match="young"):
        pp.compare_moduli(solid, 0.0)
    with pytest.raises(ValueError, match="numerical"):
        pp.compare_moduli(solid, 3.0, numerical=-1.0)
    with pytest.raises(ValueError, match="'moulded' or 'printed'"):
        pp.cell_uncertainties(polymer="filament")
    with pytest.raises(ValueError, match="at most"):
        pp.bead_section(bonded=0.8)
    with pytest.raises(ValueError, match="above 0"):
        pp.bead_section(bonded=0.0)
    with pytest.raises(ValueError, match="voxels"):
        pp.bead_image(pp.bead_section(), 4)
