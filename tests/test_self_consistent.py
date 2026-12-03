"""The self-consistent polycrystals of morphogen.homogenization.polycrystal: Hill's
polarization tensors of spheroids against their closed forms, Hershey's polycrystal, the
fibre textures, and the textured polycrystals of copper and niobium of Gu et al. (2017)."""

import math

import numpy as np
import pytest

from morphogen.homogenization.materials import Material
from morphogen.homogenization.polycrystal import (
    eshelby_tensor,
    fibre_texture,
    from_mandel,
    polarization_tensor,
    self_consistent,
    texture_stiffnesses,
    to_mandel,
    transversely_isotropic,
)
from morphogen.orientations import euler_to_matrix

#: the single crystals of Gu et al. (2017, Table 3; GPa)
COPPER = np.asarray(Material.cubic(167.20, 120.68, 75.65).stiffness)
NIOBIUM = np.asarray(Material.cubic(245.60, 138.70, 29.30).stiffness)


def isotropic(bulk, shear):
    lam = bulk - 2.0 * shear / 3.0
    c = np.full((3, 3), lam) + 2.0 * shear * np.eye(3)
    out = np.zeros((6, 6))
    out[:3, :3] = c
    out[3:, 3:] = shear * np.eye(3)
    return out


def gu_constants(stiffness):
    """E1, nu12, K23, mu12, mu23 of a stiffness transversely isotropic about the axis 3."""
    c = np.asarray(stiffness)
    s = np.linalg.inv(c)
    return np.array([1.0 / s[2, 2], -s[0, 2] / s[2, 2], 0.5 * (c[0, 0] + c[0, 1]), c[3, 3],
                     c[5, 5]])  # fmt: skip


def young_along(stiffness, direction):
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    sigma = np.array([d[0] ** 2, d[1] ** 2, d[2] ** 2, d[1] * d[2], d[2] * d[0], d[0] * d[1]])
    return 1.0 / (sigma @ np.linalg.inv(stiffness) @ sigma)


def test_mandel_round_trip():
    c = transversely_isotropic(COPPER)
    assert np.allclose(from_mandel(to_mandel(c)), c, rtol=0, atol=1e-12)
    m = to_mandel(COPPER)
    assert np.allclose(m, m.T) and m[3, 3] == pytest.approx(2.0 * COPPER[3, 3])


def test_eshelby_tensors_of_the_sphere_and_of_the_cylinder():
    """Eshelby's tensors of a sphere and of a circular cylinder (aspect inf, along z) in
    an isotropic medium, and the polarization of the sphere, in closed form."""
    bulk, shear = 160.0, 60.0
    nu = (3 * bulk - 2 * shear) / (2 * (3 * bulk + shear))
    c = isotropic(bulk, shear)
    alpha = 3 * bulk / (3 * bulk + 4 * shear)
    beta = 6 * (bulk + 2 * shear) / (5 * (3 * bulk + 4 * shear))
    s = eshelby_tensor(c)
    expected = np.zeros((6, 6))
    expected[:3, :3] = alpha / 3 + beta * (np.eye(3) - 1 / 3)
    expected[3:, 3:] = beta * np.eye(3)
    assert np.allclose(s, expected, rtol=0, atol=1e-12)
    p = polarization_tensor(c)
    assert np.allclose(p @ c, expected, rtol=0, atol=1e-12)
    assert np.allclose(p, p.T, rtol=0, atol=1e-15)
    cyl = eshelby_tensor(c, math.inf)
    q = 8 * (1 - nu)
    assert cyl[0, 0] == pytest.approx((5 - 4 * nu) / q, abs=1e-12)
    assert cyl[1, 1] == pytest.approx((5 - 4 * nu) / q, abs=1e-12)
    assert cyl[0, 1] == pytest.approx((4 * nu - 1) / q, abs=1e-12)
    assert cyl[0, 2] == pytest.approx(nu / (2 * (1 - nu)), abs=1e-12)
    assert cyl[5, 5] == pytest.approx((3 - 4 * nu) / (4 * (1 - nu)), abs=1e-12)  # 2 S_1212
    assert cyl[3, 3] == pytest.approx(0.5, abs=1e-12) and cyl[4, 4] == pytest.approx(0.5)
    assert np.allclose(cyl[2], 0.0, atol=1e-12)  # nothing strains along the cylinder
    # a long spheroid tends to the cylinder, a flat one to the layer (S_33xx: the normal)
    assert np.allclose(eshelby_tensor(c, 1e4), cyl, atol=1e-6)
    flat = eshelby_tensor(c, 1e-5)
    assert flat[2, 2] == pytest.approx(1.0, abs=1e-4)
    assert flat[2, 0] == pytest.approx(nu / (1 - nu), abs=1e-4)
    # the axis: the spheroid along x is the one along z turned
    along_x = eshelby_tensor(c, 3.0, axis=0)
    turned = eshelby_tensor(c, 3.0)[np.ix_([2, 1, 0, 5, 4, 3], [2, 1, 0, 5, 4, 3])]
    assert np.allclose(along_x, turned, atol=1e-12)


def test_polarization_of_spheroids_converges():
    """The graded quadrature of the polarization of slender and flat spheroids, in a
    cubic crystal: the default rule agrees with a finer one."""
    for aspect in (0.01, 0.3, 3.0, 100.0):
        p = polarization_tensor(NIOBIUM, aspect)
        fine = polarization_tensor(NIOBIUM, aspect, nodes=(32, 128))
        assert np.allclose(p, fine, rtol=0, atol=1e-10 * np.abs(fine).max())
        assert np.allclose(p, p.T, atol=1e-14)


def hershey(c11, c12, c44):
    """The shear modulus of the self-consistent cubic polycrystal: the root of Hershey's
    cubic 8 G^3 + (5 C11 + 4 C12) G^2 - C44 (7 C11 - 4 C12) G - C44 (C11 - C12)(C11 +
    2 C12) = 0."""
    roots = np.roots([8.0, 5 * c11 + 4 * c12, -c44 * (7 * c11 - 4 * c12),
                      -c44 * (c11 - c12) * (c11 + 2 * c12)])  # fmt: skip
    return float(max(r.real for r in roots if abs(r.imag) < 1e-9))


def test_random_polycrystals_are_hersheys():
    for crystal, (c11, c12, c44) in ((COPPER, (167.20, 120.68, 75.65)),
                                     (NIOBIUM, (245.60, 138.70, 29.30))):  # fmt: skip
        stiff, weights = texture_stiffnesses(crystal, [(1.0, None, 0.0)])
        result = self_consistent(stiff, weights)
        c = result.stiffness
        assert c[3, 3] == pytest.approx(hershey(c11, c12, c44), rel=1e-10)
        assert c[0, 1] + 2 * c[3, 3] == pytest.approx(c[0, 0], rel=1e-10)  # isotropic
        assert (c[0, 0] + 2 * c[0, 1]) / 3 == pytest.approx((c11 + 2 * c12) / 3, rel=1e-10)
        # the concentrations average to the identity
        mean = np.einsum("n,nij->ij", weights, result.concentrations)
        assert np.allclose(mean, np.eye(6), atol=1e-10)


def test_fibre_textures():
    """The orientations of a fibre texture carry the direction of the crystal along the
    axis 3 of the sample; a perfect fibre of <100> or <111> has the Young's modulus of the
    crystal along it, whatever the shape of the grains (its grains all strain alike)."""
    euler, weights = fibre_texture((1, 1, 1))
    g = euler_to_matrix(euler)
    axis = g @ np.array([0.0, 0.0, 1.0])  # the sample axis 3 in the axes of the crystals
    assert np.allclose(axis, np.ones(3) / math.sqrt(3), atol=1e-12)
    assert weights.sum() == pytest.approx(1.0)
    euler, weights = fibre_texture((1, 1, 0), spread=10.0)
    along = euler_to_matrix(euler) @ np.array([0.0, 0.0, 1.0])
    tilt = np.degrees(np.arccos(np.clip(along @ (np.array([1, 1, 0]) / math.sqrt(2)), -1, 1)))
    mean = float(weights @ tilt)
    assert 2.0 < mean < 10.0  # a spread of 10 degrees (FWHM) about the fibre
    for direction in ((1, 0, 0), (1, 1, 1)):
        for crystal in (COPPER, NIOBIUM):
            stiff, w = texture_stiffnesses(crystal, [(1.0, direction, 0.0)])
            for aspect in (1.0, math.inf):
                c = self_consistent(stiff, w, aspect=aspect).stiffness
                assert gu_constants(c)[0] == pytest.approx(young_along(crystal, direction),
                                                           rel=1e-12)  # fmt: skip
    with pytest.raises(ValueError, match="spread"):
        fibre_texture((1, 0, 0), spread=-1.0)


def test_textured_polycrystals_of_gu():
    """The polycrystals of copper (<100> and <111> fibres) and niobium (<110>) of the wires
    of Gu et al. (2017, Table 4), equiaxed and elongated grains (aspect 100): their five
    constants within 0.3 %."""
    textures = {
        "Cu": (COPPER, [(0.37, (1, 0, 0), 10.8), (0.58, (1, 1, 1), 9.25), (0.05, None, 0.0)]),
        "Nb": (NIOBIUM, [(0.99, (1, 1, 0), 6.5), (0.01, None, 0.0)]),
    }
    reference = {
        ("Cu", 1.0): [130.68, 0.340, 152.37, 47.65, 48.20],
        ("Nb", 1.0): [96.66, 0.408, 185.75, 39.60, 36.88],
        ("Cu", 100.0): [141.45, 0.327, 153.88, 46.43, 46.86],
        ("Nb", 100.0): [95.85, 0.408, 185.65, 39.48, 37.04],
    }
    for (name, aspect), values in reference.items():
        crystal, components = textures[name]
        stiff, weights = texture_stiffnesses(crystal, components)
        c = transversely_isotropic(self_consistent(stiff, weights, aspect=aspect).stiffness)
        assert np.allclose(gu_constants(c), values, rtol=3e-3), (name, aspect)


def test_errors():
    with pytest.raises(ValueError):
        polarization_tensor(COPPER, -1.0)
    with pytest.raises(ValueError):
        self_consistent([COPPER, NIOBIUM], [0.5])
    with pytest.raises(ValueError):
        texture_stiffnesses(COPPER, [])
