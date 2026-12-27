"""The stress of each grain of a polycrystal without a full-field computation
(morphogen.homogenization.localization): the medium of a uniform texture against Hershey's
equation, the interaction of two balls against its integral, the thermal strains against
Levin's formula, and the grains of periodic polycrystals against their full fields."""

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from morphogen.homogenization import localization as loc
from morphogen.homogenization.localization import (
    Polycrystal,
    sphere_interaction,
    sphere_polarization,
)
from morphogen.homogenization.materials import Material, isotropic_matrix
from morphogen.homogenization.polycrystal import polarization_tensor, self_consistent
from morphogen.orientations import random_orientations
from morphogen.structures.material import von_mises

#: The nickel alloy of Bovet, Chiaruttini & Vattré (2026, Table 3; GPa), at room temperature
ALLOY = Material.cubic(259.6, 179.0, 109.6)
#: Titanium, a hexagonal crystal (Simmons & Wang 1971; GPa), its expansion along a and c
_TI = np.zeros((6, 6))
_TI[:3, :3] = [[162.4, 92.0, 69.0], [92.0, 162.4, 69.0], [69.0, 69.0, 180.7]]
_TI[3, 3] = _TI[4, 4] = 46.7
_TI[5, 5] = 0.5 * (162.4 - 92.0)
TITANIUM = Material(stiffness=_TI, expansion=np.diag([9.5e-6, 9.5e-6, 5.6e-6]))


def hershey(c11, c12, c44):
    """The shear modulus of Hershey's (1954) self-consistent polycrystal of a cubic crystal:
    the positive root of its cubic equation (Kröner 1958)."""
    bulk = (c11 + 2 * c12) / 3
    soft = (c11 - c12) / 2
    roots = np.roots(
        [8.0, 9 * bulk + 4 * soft, -3 * c44 * (bulk + 4 * soft), -6 * bulk * soft * c44]
    )
    (shear,) = [r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0]
    return bulk, shear


def test_medium_of_a_uniform_texture():
    """Hershey's cubic equation, and the limit of many orientations."""
    p = Polycrystal(ALLOY)
    bulk, shear = hershey(259.6, 179.0, 109.6)
    assert p.bulk == pytest.approx(bulk, rel=1e-12)
    assert p.shear == pytest.approx(shear, rel=1e-10)
    sampled = self_consistent(p.stiffnesses(random_orientations(np.random.default_rng(1), 4000)))
    assert np.allclose(sampled.stiffness, p.stiffness, rtol=0, atol=0.01 * p.stiffness[0, 0])


def test_ball_in_an_isotropic_medium():
    c = isotropic_matrix(160.0 - 40.0, 60.0)
    assert np.allclose(sphere_polarization(160.0, 60.0), polarization_tensor(c), rtol=0, atol=1e-15)


def test_interaction_of_two_balls():
    """The closed form against the double integral of the point operator over the two balls
    (Gauss-Legendre), the reciprocity ``T_gh / V_h = (T_hg / V_g)ᵀ``, and no volume change
    under a pressure (the Green operator of a dilatation is without trace outside)."""
    bulk, shear = 205.0, 74.0
    a, b = 0.3, 0.5
    d = np.array([0.7, 0.9, 0.5])
    t = sphere_interaction(d, (a, b), bulk, shear)
    x, w = np.polynomial.legendre.leggauss(6)

    def ball(r):
        radius, share = 0.5 * r * (x + 1), 0.5 * r * w
        angle = 2 * np.pi * (np.arange(12) + 0.5) / 12
        q, c, f = np.meshgrid(radius, x, angle, indexing="ij")
        s = np.sqrt(1 - c**2)
        weights = np.einsum("i,j,k->ijk", share * radius**2, w, np.full(12, 2 * np.pi / 12))
        points = np.stack([q * s * np.cos(f), q * s * np.sin(f), q * c], axis=-1)
        return points.reshape(-1, 3), weights.ravel()

    (xa, wa), (xb, wb) = ball(a), ball(b)
    assert wa.sum() == pytest.approx(4 / 3 * np.pi * a**3, rel=1e-12)
    tiny = 1e-3  # (a ball so small that its operator is that of its centre)
    total = np.zeros((6, 6))
    for y, v in zip(xb[::1], wb, strict=True):
        if v < 1e-6 * wb.max():
            continue
        for z, u in zip(xa[::7], wa[::7], strict=True):
            point = sphere_interaction(d + z - y, (tiny, tiny), bulk, shear)
            total += v * u * point / (4 / 3 * np.pi * tiny**3)
    assert np.allclose(total / wa[::7].sum(), t, rtol=0, atol=0.02 * np.abs(t).max())
    back = sphere_interaction(-d, (b, a), bulk, shear)
    assert np.allclose(t / b**3, back.T / a**3, rtol=0, atol=1e-12)
    pressure = t @ np.array([1.0, 1.0, 1.0, 0, 0, 0])
    assert abs(pressure[:3].sum()) < 1e-15
    with pytest.raises(ValueError, match="overlap"):
        sphere_interaction([0.1, 0, 0], (a, b), bulk, shear)


def test_two_balls_by_the_kernel():
    """Two grains far from the others: the system of twelve equations written out."""
    p = Polycrystal(ALLOY)
    angles = random_orientations(np.random.default_rng(3), 2)
    centres, volumes = np.array([[0.0, 0, 0], [0.9, 0.5, 0.2]]), np.array([0.2, 0.4])
    radii = np.cbrt(0.75 * volumes / np.pi)
    e = np.array([1e-3, -3e-4, -2e-4, 1e-4, 0.0, 5e-4])
    c = p.stiffnesses(angles) - p.stiffness
    t01 = sphere_interaction(centres[0] - centres[1], radii, p.bulk, p.shear)
    t10 = sphere_interaction(centres[1] - centres[0], radii[::-1], p.bulk, p.shear)
    k = np.block(
        [
            [np.eye(6) + p.polarization @ c[0], t01 @ c[1]],
            [t10 @ c[0], np.eye(6) + p.polarization @ c[1]],
        ]
    )
    expected = np.linalg.solve(k, np.tile(e, 2)).reshape(2, 6)
    solved = p.localize(e, angles, centres=centres, volumes=volumes, tolerance=1e-12)
    assert np.allclose(solved.strain, expected, rtol=0, atol=1e-13)


def test_the_grains_make_up_the_aggregate():
    """The mean strain of the grains is the macroscopic one and their mean stress ``C_0 E``:
    over the quadrature of a texture, exactly; and a homogeneous material has no
    fluctuation."""
    rng = np.random.default_rng(2)
    angles, weights = random_orientations(rng, 60), rng.random(60)
    p = Polycrystal(ALLOY, angles, weights)
    e = np.array([1.0, -0.3, 0.2, 0.4, -0.1, 0.5])
    f = p.localize(e, angles)
    assert np.allclose(p.weights @ f.strain, e, rtol=0, atol=1e-8)
    assert np.allclose(p.weights @ f.stress, p.stiffness @ e, rtol=0, atol=1e-6)
    iso = Polycrystal(Material(young=200.0, poisson=0.3))
    centres = rng.random((30, 3)) * 10
    f = iso.localize(e, random_orientations(rng, 30), centres=centres, volumes=np.full(30, 0.1))
    assert np.allclose(f.strain, e, rtol=0, atol=1e-12)


def test_thermal_strains():
    """A hexagonal polycrystal heated freely: its expansion is that of Levin's formula for
    the concentrations, its grains are in equilibrium (no mean stress) and stressed; a cubic
    one expands as its crystal, without stresses."""
    angles = random_orientations(np.random.default_rng(5), 200)
    p = Polycrystal(TITANIUM, angles)
    a = p.concentrations(angles)
    grains, free = p.stiffnesses(angles), p.expansions(angles)
    levin = np.linalg.solve(p.stiffness, np.einsum("nji,njk,nk->i", a, grains, free) / len(a))
    alpha = p.expansion
    voigt = np.array(
        [alpha[0, 0], alpha[1, 1], alpha[2, 2], 2 * alpha[1, 2], 2 * alpha[2, 0], 2 * alpha[0, 1]]
    )
    assert np.allclose(voigt, levin, rtol=1e-9)
    f = p.localize(voigt * 100.0, angles, 100.0)
    assert np.abs(f.stress.mean(axis=0)).max() < 1e-6 * von_mises(f.stress).max()
    assert von_mises(f.stress).max() > 0.01  # (tens of MPa for 100 K)
    uniform = Polycrystal(TITANIUM)
    assert np.allclose(uniform.expansion, uniform.expansion[0, 0] * np.eye(3), atol=1e-18)
    assert 5.6e-6 < uniform.expansion[0, 0] < 9.5e-6
    f = uniform.localize(uniform.thermal_stress * 0.0, angles, 0.0)
    assert np.abs(f.stress).max() == 0.0
    cubic = Polycrystal(Material(stiffness=ALLOY.stiffness, expansion=13e-6))
    assert np.allclose(cubic.expansion, 13e-6 * np.eye(3), rtol=1e-12, atol=1e-20)
    f = cubic.localize([1.3e-3] * 3 + [0.0] * 3, angles, 100.0)
    assert np.abs(f.stress).max() < 1e-10


def test_arguments():
    p = Polycrystal(ALLOY)
    with pytest.raises(ValueError, match="balls"):
        Polycrystal(ALLOY, aspect=2.0)
    with pytest.raises(ValueError, match="with their volumes"):
        p.localize(np.zeros(6), np.zeros((2, 3)), centres=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="positive volume"):
        p.localize(np.zeros(6), np.zeros((2, 3)), centres=np.zeros((2, 3)), volumes=[1.0, 0.0])
    long = Polycrystal(ALLOY, random_orientations(np.random.default_rng(0), 20), aspect=3.0)
    with pytest.raises(ValueError, match="aspect 1"):
        long.localize(np.ones(6), np.zeros((2, 3)), centres=np.eye(3)[:2], volumes=[0.1, 0.1])


def test_effective_material_and_its_local_stresses():
    """The material of a part: the stiffness and the expansion of the polycrystal, and the
    peaks of its grains, those of :meth:`Polycrystal.localize`."""
    p = Polycrystal(Material(stiffness=ALLOY.stiffness, expansion=13e-6, density=8.2))
    m = p.effective()
    assert m is p.effective() and m.density == 8.2
    e = np.array([1e-3, 2e-4, 0, 0, 3e-4, 0])
    peaks = m.local(e[None])
    vm = von_mises(p.localize(e, p.orientations).stress)
    assert peaks["peak"][0] == pytest.approx(vm.max(), rel=1e-10)
    assert peaks["mean"][0] == pytest.approx(vm.mean(), rel=1e-10)
    hot = m.local((e + 100 * m.thermal_strain)[None], [100.0])
    assert hot["peak"][0] == pytest.approx(vm.max(), rel=1e-8)


def _periodic_volume(n_grains, voxels, rng):
    """A periodic hard-core Voronoi volume: its labels, the centroids and the volumes."""
    from morphogen.structures.grains import hard_core_points

    seeds = hard_core_points(n_grains, seed=rng)
    x = (np.arange(voxels) + 0.5) / voxels
    points = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)
    labels = cKDTree(seeds, boxsize=1.0).query(points)[1]
    count = np.bincount(labels, minlength=n_grains)
    offset = (points - seeds[labels] + 0.5) % 1.0 - 0.5
    shift = [np.bincount(labels, offset[:, k], n_grains) / count for k in range(3)]
    return labels, seeds + np.stack(shift, axis=1), count / len(points)


def test_against_full_fields():
    """The mean stress of the 120 grains of a periodic polycrystal under tension against
    the FFT solution: the von Mises stresses within 8 % (root mean square) by the
    self-consistent strains and 6 % with the neighbours, which also give the spread of the
    grains of a same orientation."""
    from morphogen.homogenization.core import Loading
    from morphogen.homogenization.fft import FFTElasticProblem
    from morphogen.image import VoxelImage

    rng = np.random.default_rng(11)
    n, voxels = 120, 30
    p = Polycrystal(ALLOY)
    e = np.linalg.solve(p.stiffness, [0, 0, 1.0, 0, 0, 0])
    errors = {"macroscopic": [], "alone": [], "neighbours": []}
    for _ in range(2):
        labels, centres, volumes = _periodic_volume(n, voxels, rng)
        angles = random_orientations(rng, n)
        image = VoxelImage(np.zeros((voxels,) * 3, np.uint8), spacing=(1 / voxels,) * 3)
        problem = FFTElasticProblem(
            image, {0: ALLOY}, grains=labels.reshape((voxels,) * 3), orientations=angles, tol=1e-5
        )
        field = problem.solve(Loading("strain", tuple(e)), fields=True).fields["stress"]
        field = field.reshape(-1, 6)
        count = np.bincount(labels, minlength=n)
        exact = np.stack([np.bincount(labels, field[:, k], n) / count for k in range(6)], axis=1)
        near = p.localize(e, angles, centres=centres, volumes=volumes, period=1.0)
        assert 0 < near.iterations < 25
        for name, stress in (
            ("macroscopic", np.tile(p.stiffness @ e, (n, 1))),
            ("alone", p.localize(e, angles).stress),
            ("neighbours", near.stress),
        ):
            errors[name].append(np.log(von_mises(stress) / von_mises(exact)))
    rms = {k: math.sqrt(np.mean(np.concatenate(v) ** 2)) for k, v in errors.items()}
    assert rms["macroscopic"] > 0.12
    assert rms["alone"] < 0.08
    assert rms["neighbours"] < 0.8 * rms["alone"] and rms["neighbours"] < 0.06


def test_neighbour_lists():
    """The pairs within reach, across the faces of a periodic box and not otherwise."""
    x = np.array([[0.05, 0.5, 0.5], [0.95, 0.5, 0.5], [0.5, 0.5, 0.5]])
    d = np.full(3, 0.1)
    starts, others = loc._neighbours(x, d, 2.0, np.array([1.0, 0.0, 0.0]))
    assert starts.tolist() == [0, 1, 2, 2] and others.tolist() == [1, 0]
    starts, others = loc._neighbours(x, d, 2.0, np.zeros(3))
    assert len(others) == 0
