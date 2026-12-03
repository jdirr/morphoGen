"""Tubular composites (:mod:`morphogen.models.tubules`)."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.unidirectional import composite_cylinders
from morphogen.models.tubules import (
    JAMMING,
    LUMEN,
    MATRIX,
    WALL,
    Tubules,
    short_fibre_modulus,
    tubule_cylinders,
)

HOOF = {"tubule_size": 220.0, "aspect_ratio": 220.0 / 140.0, "tubule_fraction": 0.5,
        "lumen_ratio": 0.25, "lamellae": 5,
        "lamella_angles": (50.0, -50.0, 6.0, 6.0, 6.0)}  # fmt: skip


def moduli(c):
    return 1.0 / np.diag(np.linalg.inv(c))


def test_the_short_fibres_of_kitchener_and_vincent():
    """Wang et al. 2016, Eqs. 10 to 13, with the wet oryx horn: 1.9 GPa (1.8 measured)."""
    e = short_fibre_modulus(6.1, 0.3, 0.5, 0.53, 3.65, 20.0)
    assert e == pytest.approx(1.9, abs=0.05) and e == pytest.approx(1.9187, abs=1e-4)
    long = short_fibre_modulus(6.1, 0.3, 0.5, 0.53, 3.65, 1e6)  # long fibres: the mixture
    assert long == pytest.approx(6.1 * 0.53 + 0.9 * 0.47, rel=1e-4)
    with pytest.raises(ValueError, match="fraction"):
        short_fibre_modulus(6.1, 0.3, 0.5, 1.2, 3.65, 20.0)


def test_the_hoof_wall():
    """Elliptical tubules taking half of the section, none overlapping, their lumens and
    lamellae homothetic."""
    micro = Tubules(**HOOF).generate(mg.Domain((1000.0, 1000.0, 5.0)), seed=1)
    stats = micro.statistics()
    assert stats["n_tubules"] == 21 and stats["min_gap"] >= 0.0
    area = math.pi * 110.0 * 70.0
    assert stats["tubule_fraction"] == pytest.approx(21 * area / 1e6)
    fractions = micro.phase_fractions()
    assert fractions[LUMEN] == pytest.approx(stats["tubule_fraction"] * 0.25**2)
    assert micro.n_labels == 1 + 21 * (1 + 5 * 8)
    # the filaments: the matrix along x, each lamella at its helical angle, right-handed
    z = np.array([0.0, 0.0, 1.0])
    f = micro.filament_directions
    assert np.allclose(f[0], [1.0, 0.0, 0.0])
    for k, angle in enumerate(HOOF["lamella_angles"]):
        sectors = f[2 + 8 * k : 2 + 8 * (k + 1)]
        assert np.allclose(sectors @ z, math.cos(math.radians(angle)))
    # right-handed: the filament of the sector at +x turns towards +y as it rises
    first = f[2]  # lamella 0 (50 degrees), sector 0 (at the angle 22.5 degrees)
    assert first[2] > 0 and np.cross([math.cos(math.pi / 8), math.sin(math.pi / 8), 0.0],
                                     first)[2] > 0  # fmt: skip
    assert Tubules(**HOOF).theory()["lumen_fraction"] == pytest.approx(0.5 / 16)


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("gradient", [0.0, 0.5])
def test_the_fractions_are_exact(periodic, gradient):
    m = Tubules(tubule_size={"type": "lognormal", "mean": 1.0, "std": 0.3}, aspect_ratio=1.6,
                tubule_fraction=0.35, lumen_ratio=0.3, lamellae=3, gradient=gradient)  # fmt: skip
    domain = mg.Domain((10.0, 8.0, 2.0), periodic=periodic)
    micro = m.generate(domain, seed=4)
    exact = micro.phase_fractions()
    assert set(exact) == {MATRIX, WALL, LUMEN} and math.isclose(sum(exact.values()), 1.0)
    rng = np.random.default_rng(0)
    n = 500_000
    phases = micro.phases_at(domain.lower + rng.random((n, 3)) * domain.lengths)
    for k, f in exact.items():
        assert abs(np.mean(phases == k) - f) < 4.5 * math.sqrt(f * (1 - f) / n)
    assert micro.statistics()["min_gap"] >= 0.0


def test_voxels_labels_and_functions_agree_with_the_points():
    m = Tubules(tubule_size=1.0, aspect_ratio=0.7, tubule_fraction=0.4, lumen_ratio=0.4,
                lamellae=2, lamella_angles=(30.0, -30.0), sectors=6)  # fmt: skip
    micro = m.generate(mg.Domain((6.0, 5.0, 1.0)), seed=2)
    image = micro.voxelize(shape=(60, 50, 3))
    points = image.grid().center_points()
    assert np.array_equal(micro.phases_at(points).reshape(image.shape), image.data)
    labels = micro.labels(grid=image.grid()).data
    assert np.array_equal(micro.labels_at(points).reshape(image.shape), labels)
    assert np.all((labels == 0) == (image.data == MATRIX))
    stride = 1 + 2 * 6
    lumen = (labels - 1) % stride == 0
    assert np.all((image.data == LUMEN) == (lumen & (labels > 0)))
    functions = micro.phase_level_sets_at(points)
    phases = micro.phases_at(points)
    for k, f in functions.items():
        tie = np.abs(f) < 1e-9
        assert np.all(((f < 0) == (phases == k)) | tie)
    # signed distances to the ellipses: their slope is 1
    line = np.column_stack([np.linspace(0.0, 6.0, 2001), np.full(2001, 2.5), np.zeros(2001)])
    phi = micro.phase_level_sets_at(line)[MATRIX]
    assert np.max(np.abs(np.diff(phi))) <= 6.0 / 2000 * (1 + 1e-6)


def test_periodic_boxes_have_no_seams():
    eps = 1e-9
    rng = np.random.default_rng(3)
    domain = mg.Domain((6.0, 5.0, 1.0))
    micro = Tubules(tubule_size=1.0, aspect_ratio=1.4, tubule_fraction=0.45, lumen_ratio=0.3,
                    lamellae=2, sectors=4).generate(domain, seed=1)  # fmt: skip
    for axis in range(3):
        p = domain.lower + rng.random((5000, 3)) * domain.lengths
        a, b = p.copy(), p.copy()
        a[:, axis] = domain.upper[axis] - eps
        b[:, axis] = domain.lower[axis] + eps
        assert np.array_equal(micro.labels_at(a), micro.labels_at(b))


def test_the_gradient_of_the_fraction():
    """Bands receive the tubules they lack: the fraction follows f (1 + g (2t - 1))."""
    m = Tubules(tubule_size=1.0, tubule_fraction=0.25, lumen_ratio=0.0, gradient=0.8)
    domain = mg.Domain((12.0, 10.0, 1.0), periodic=False)
    rng = np.random.default_rng(1)
    lower, upper = [], []
    for seed in range(8):
        micro = m.generate(domain, seed=seed)
        p = domain.lower + rng.random((100_000, 3)) * domain.lengths
        tubule = micro.phases_at(p) != MATRIX
        lower.append(np.mean(tubule[p[:, 1] < 5.0]))
        upper.append(np.mean(tubule[p[:, 1] >= 5.0]))
    assert np.mean(upper) / np.mean(lower) == pytest.approx(1.4 / 0.6, rel=0.12)
    assert np.mean(lower + upper) == pytest.approx(0.25, rel=0.05)


def test_the_axial_modulus_is_the_mixture_and_the_cylinders_hold_across():
    """Isotropic phases of one Poisson's ratio: the FFT solver along the tubules is the rule
    of mixtures of the voxels; across circular tubules, near the nested composite cylinders."""
    wall, matrix = Material(young=45.0, poisson=0.3), Material(young=20.0, poisson=0.3)
    materials = {MATRIX: matrix, WALL: wall, LUMEN: Material(void=True)}
    m = Tubules(tubule_size=1.0, tubule_fraction=0.3, lumen_ratio=0.4, sectors=1)
    micro = m.generate(mg.Domain((6.0, 6.0, 0.125)), seed=1)
    image = micro.voxelize(voxel_size=1.0 / 24)
    res = homogenize(image, materials, properties=["stiffness"])
    fft = np.asarray(res["stiffness.periodic"]["tensor"])
    voxels = 20.0 * np.mean(image.data == MATRIX) + 45.0 * np.mean(image.data == WALL)
    assert moduli(fft)[2] == pytest.approx(voxels, rel=1e-6)
    assert micro.axial_modulus(materials) == pytest.approx(voxels, rel=5e-3)
    cylinders = micro.cylinder_stiffness(materials)
    assert moduli(cylinders)[2] == pytest.approx(micro.axial_modulus(materials), rel=1e-3)
    for k in (0, 1, 3, 4, 5):
        assert moduli(fft)[k] == pytest.approx(moduli(cylinders)[k], rel=0.02)


def test_the_nested_cylinders():
    wall, matrix = Material(young=45.0, poisson=0.3), Material(young=20.0, poisson=0.3)
    solid = tubule_cylinders(None, wall, matrix, 0.0, 0.3)
    direct = composite_cylinders(wall, matrix, 0.3).moduli.stiffness
    assert np.allclose(solid, direct)
    assert np.allclose(tubule_cylinders(None, wall, matrix, 0.2, 0.0),
                       np.asarray(matrix.matrix("elastic")), rtol=1e-9)  # fmt: skip
    pores = tubule_cylinders(None, wall, matrix, 1.0, 0.3)  # bare pores
    assert moduli(pores)[2] == pytest.approx(0.7 * 20.0, rel=1e-6)
    hollow = tubule_cylinders(Material(void=True), wall, matrix, 0.16, 0.3)
    assert moduli(hollow)[2] == pytest.approx(0.7 * 20.0 + 0.3 * 0.84 * 45.0, rel=1e-6)


def test_oriented_keratin_makes_the_hoof_anisotropic():
    """The keratin of the walls along the tubules, of the matrix across them: the hoof wall
    is less stiff across the minor axes of its tubules than along them."""
    h = composite_cylinders(Material(young=6.1, poisson=0.3), Material(young=0.9, poisson=0.49),
                            0.53).moduli  # fmt: skip
    keratin = Material.hexagonal(h.k + h.m, h.k - h.m, h.l, h.n, h.p)
    micro = Tubules(**HOOF).generate(mg.Domain((1000.0, 1000.0, 5.0)), seed=1)
    image = micro.voxelize(voxel_size=10.0)
    res = homogenize(image, {0: keratin, 1: keratin, 2: Material(void=True)},
                     properties=["stiffness"], grains=micro.labels(grid=image.grid()),
                     orientations=micro.orientations)  # fmt: skip
    e = moduli(np.asarray(res["stiffness.periodic"]["tensor"]))[:3]
    assert 2.0 < e.min() and e.max() < 3.2
    assert 0.75 < e[1] / e[2] < 0.9 and e[1] < e[0]


def test_invalid_parameters():
    with pytest.raises(ValueError, match="jamming"):
        Tubules(tubule_size=1.0, tubule_fraction=0.6)
    with pytest.raises(ValueError, match="densest"):
        Tubules(tubule_size=1.0, tubule_fraction=0.4, gradient=0.5)
    with pytest.raises(ValueError, match="lumen_ratio"):
        Tubules(tubule_size=1.0, lumen_ratio=1.5)
    with pytest.raises(ValueError, match="lamella_angles"):
        Tubules(tubule_size=1.0, lamella_angles=(120.0,))
    with pytest.raises(ValueError, match="gradient"):
        Tubules(tubule_size=1.0, gradient=2.0)
    assert JAMMING == pytest.approx(0.547)
    bare = Tubules(tubule_size=1.0, lumen_ratio=1.0).generate(mg.Domain((4.0, 4.0, 1.0)), seed=0)
    assert bare.implicit_phases() == [MATRIX, LUMEN]
    solid = Tubules(tubule_size=1.0, lumen_ratio=0.0).generate(mg.Domain((4.0, 4.0, 1.0)), seed=0)
    assert solid.implicit_phases() == [MATRIX, WALL]
