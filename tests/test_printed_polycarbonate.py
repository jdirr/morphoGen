"""NIST's printed polycarbonate AMB2018-03 (:mod:`morphogen.validation.printed_polycarbonate`):
the constants of a sheet found again from its three tension tests, the checks of the
published tests on themselves, and the comparison of a cell with them, whose modulus along
prismatic pores is exact."""

from __future__ import annotations

import math

import numpy as np
import pytest

from morphogen.homogenization import VOID, Material, homogenize
from morphogen.homogenization.postprocess import compliance, spatial_modulus
from morphogen.image import VoxelImage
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


def test_refusals():
    solid = orthotropic(3.0, 3.0, 3.0, 0.4, 0.4, 0.4, *[3.0 / 2.8] * 3)
    with pytest.raises(ValueError, match="'moulded' or 'printed'"):
        pp.compare_moduli(solid, 3.0, polymer="filament")
    with pytest.raises(ValueError, match="young"):
        pp.compare_moduli(solid, 0.0)
    with pytest.raises(ValueError, match="numerical"):
        pp.compare_moduli(solid, 3.0, numerical=-1.0)
