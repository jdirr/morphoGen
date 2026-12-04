"""Thermoelasticity of generalized continua (morphogen.continua.thermal): the isotropic
thermal eigen-measures of every theory are compatible (a free body under a linear
temperature stays free of stress), the chiral Cosserat layer and cylinder that heating
twists, the film of second grade thermoelasticity and the plate of the gradient of entropy
against their closed forms, the effective thermal expansion of cells against Levin's exact
relation and the thermal stresses of generalized cells against their laws."""

import numpy as np
import pytest

from morphogen.continua import (
    CauchyElasticity,
    CosseratElasticity,
    GeneralizedProblem,
    MicromorphicElasticity,
    MicrostrainElasticity,
    MicrostretchElasticity,
    SecondGradientElasticity,
)
from morphogen.continua.thermal import (
    HemitropicCosseratElasticity,
    HypertemperatureElasticity,
    ThermalExpansion,
    chiral_layer,
    chiral_twist,
    effective_thermal_expansion,
    generalized_thermal_cell,
    hypertemperature_plate,
    hypertemperature_rates,
    second_gradient_film,
    thermal_eigen,
)
from morphogen.homogenization.bloch import voxel_tet_mesh
from morphogen.image import VoxelImage
from morphogen.mesh.triangles import rectangle_mesh

MINDLIN = dict(lam=1.0, mu=1.0, b1=0.5, b2=2.0, b3=0.3, g1=0.1, g2=0.2, A1=0.001, A2=0.002,
               A3=0.003, A4=0.002, A5=0.001, A8=0.002, A10=0.02, A11=0.001, A13=0.002,
               A14=0.001, A15=0.001)  # fmt: skip
LAWS = {
    "cauchy": CauchyElasticity.isotropic(1.0, 1.0),
    "cosserat": CosseratElasticity(1.0, 1.0, 0.5, 0.3, 0.02, 0.01),
    "microstretch": MicrostretchElasticity(1.0, 1.0, 0.5, 0.3, 0.02, 0.01, 0.2, 2.0, 0.03),
    "microstrain": MicrostrainElasticity(1.0, 1.0, 1.5, 2.0, 0.004, 0.003, 0.002, 0.01, 0.002),
    "micromorphic": MicromorphicElasticity(**MINDLIN),
    "second_gradient": SecondGradientElasticity(1.0, 1.0, 0.002, 0.003, 0.001, 0.01, 0.002),
}


@pytest.mark.parametrize("name", sorted(LAWS))
def test_a_free_body_under_a_linear_temperature_has_no_stress(name):
    """The isotropic eigen-measures (the strain, its gradient and the gradient of its
    rotation) are those of a compatible field: in space the elements give no stress, couple
    stress or double stress at all (in plane strain the constraint ``ε₃₃ = 0`` stresses
    generalized media, whose free in-plane strain ``(1 + ν) α T`` does not have the
    eigen-gradient)."""
    law = LAWS[name]
    mesh = voxel_tet_mesh(VoxelImage(np.zeros((2, 2, 2), np.uint8), spacing=(0.5,) * 3))
    p = GeneralizedProblem(mesh, law)
    x = p.mesh.nodes
    a, b, c = (int(np.argmin(np.linalg.norm(x - e, axis=1))) for e in np.eye(4, 3, -1)[:3])
    grad = np.array([2.0, -3.0, 1.5])
    eigen = thermal_eigen(p, ThermalExpansion.isotropic(name, 1e-3), lambda y: 1.0 + y @ grad,
                          lambda y: np.broadcast_to(grad, y.shape))  # fmt: skip
    s = p.solve([([a], [0, 1, 2], 0.0), ([b], [1, 2], 0.0), ([c], [2], 0.0)], eigen=eigen)
    scale = np.abs(np.einsum("mab,mqb->mqa", p._d[p._mat], eigen)).max()
    assert np.abs(s.stresses()).max() < 1e-9 * scale
    assert abs(s.energy()) < 1e-12 * scale * 1e-3


def test_heating_twists_a_chiral_cosserat_layer():
    """A free layer of a medium with an eigen-curvature ``a ΔT 1``: its microstructure turns
    about the normal of the layer in boundary layers, opposite at its two faces."""
    law = CosseratElasticity(1.0, 1.0, 0.5, 0.2, 0.02, 0.01)
    chiral, h, n = 0.1, 1.0, 16
    size = h / n
    mesh = voxel_tet_mesh(VoxelImage(np.zeros((2, n, 2), np.uint8), spacing=(size,) * 3,
                                     periodic=True))  # fmt: skip
    p = GeneralizedProblem(mesh, law)
    expansion = ThermalExpansion.isotropic("cosserat", 1e-3, chiral=chiral)
    s = p.solve(periodic=(0, 2), eigen=thermal_eigen(p, expansion, 1.0))
    corners = p.space.corners
    y = p.mesh.nodes[corners, 1]
    phi2 = s.generalized()[corners, 1]
    exact = chiral_layer(law, chiral, h, 1.0, y)
    assert np.abs(phi2 - exact).max() < 5e-3 * np.abs(exact).max()
    assert np.isclose(exact.max(), chiral_layer(law, chiral, h, 1.0), rtol=1e-12)
    assert np.abs(s.generalized()[corners][:, [0, 2]]).max() < 1e-10  # Φ₁ = Φ₃ = 0


def test_heating_twists_a_chiral_cosserat_cylinder():
    """A slice of a cylinder periodic along its axis: the twist of the free heated cylinder
    (the minimum of the energy over the twist, by Levin's mutual energy) against the closed
    form, and the closed form's limits (the free eigen-curvature for thin cylinders, ``R⁻³``
    for thick ones)."""
    from morphogen.continua.meshes import disk_mesh

    law = CosseratElasticity(1.3, 1.2, 0.2, 0.07, 0.035, 0.015)
    radius, length, chiral = 0.3, 0.05, 0.5
    p = GeneralizedProblem(disk_mesh(radius, 10).extruded(thickness=length, z0=0.0), law)
    x = p.mesh.nodes
    u = x[:, 2:3] * np.column_stack([-x[:, 1], x[:, 0], np.zeros(len(x))])
    phi = np.zeros((len(x), 3))
    phi[:, 2] = x[:, 2]
    twist = p.space.vector(displacement=u, generalized=phi)
    a = int(np.argmin(np.linalg.norm(x, axis=1)))
    b = int(np.argmin(np.linalg.norm(x - [radius, 0, 0], axis=1)))
    unit = p.solve([([a], [0, 1, 2], u[a]), ([b], [1], u[b, 1])], periodic=(2,), macro=twist)
    eigen = thermal_eigen(p, ThermalExpansion.isotropic("cosserat", 0.0, chiral=chiral), 1.0)
    k = p.stiffness()
    theta = unit.values @ p.eigen_load(eigen) / (unit.values @ (k @ unit.values))
    assert np.isclose(theta, chiral_twist(law, chiral, radius, 1.0), rtol=5e-3)
    assert np.isclose(chiral_twist(law, chiral, 1e-4, 1.0), chiral, rtol=1e-3)
    big = 200.0
    p_ = np.sqrt(4 * law.mu_c / (law.alpha + 2 * law.beta))
    psi = 2 * law.beta / (law.alpha + 2 * law.beta)
    thick = 2 * (3 * law.alpha + 2 * law.beta) * chiral * psi / (p_ * law.mu * big**3)
    assert np.isclose(chiral_twist(law, chiral, big, 1.0), thick, rtol=2e-2)


def test_second_grade_thermoelastic_film():
    """A film whose displacement and strain the walls hold, under a temperature gradient:
    the strain profile of second grade thermoelasticity (Cardona, Forest & Sievert)."""
    law = SecondGradientElasticity.simplified(1.0, 1.0, 0.1)
    alpha, h, g = 1e-3, 1.0, 2.0
    errors = []
    for n in (16, 32):
        size = h / n
        p = GeneralizedProblem(rectangle_mesh((0, 0), (2 * size, h), (2, n), order=2), law)
        y = p.mesh.nodes[:, 1]
        held = []
        for wall in (np.flatnonzero(np.isclose(y, 0.0)), np.flatnonzero(np.isclose(y, h))):
            held += [(wall, [0, 1], 0.0), (wall[p.space.corner[wall]], [2, 3, 4], 0.0)]
        eigen = thermal_eigen(p, ThermalExpansion.isotropic("second_gradient", alpha),
                              lambda x: g * (x[..., 1] - h / 2),
                              lambda x: np.broadcast_to([0.0, g], x.shape))  # fmt: skip
        s = p.solve(held, periodic=(0,), eigen=eigen)
        corners = p.space.corners
        _, exact = second_gradient_film(law, alpha, h, g, y[corners])
        errors.append(np.abs(s.generalized()[corners, 1] - exact).max() / np.abs(exact).max())
    assert errors[1] < 1e-2 and errors[0] / errors[1] > 3.3  # second order
    # the classical limit: the strain of the classical film far from the walls
    wall, profile = second_gradient_film(law, alpha, 20.0, g, [10.0, 15.0])
    assert np.isclose(profile[1], 5.0 * 5.0 * alpha * g / 3.0, rtol=1e-9)


def _strip(law, h, n):
    size = h / n
    return GeneralizedProblem(rectangle_mesh((0, -h / 2), (2 * size, h / 2), (2, n), order=2),
                              law)  # fmt: skip


def _bending(p, e0, kappa):
    x = p.mesh.nodes
    u = np.column_stack([(e0 - kappa * x[:, 1]) * x[:, 0], 0.5 * kappa * x[:, 0] ** 2])
    return p.space.vector(displacement=u)


def test_the_gradient_of_entropy_stiffens_thin_plates_against_thermal_bending():
    """A free plate under a linear temperature across it (cylindrical bending, the elements
    periodic along it): its curvature by the elements, minimizing the energy over the
    stretching and the curvature, against the closed form of the hypertemperature plate;
    classical for thick plates, small for thin ones."""
    law = HypertemperatureElasticity(1.0, 1.0, 0.1, 1.0, 1.0, 0.0369)
    h, g = 1.0, 0.5
    ref = hypertemperature_plate(law, h)
    assert 0.6 < ref["ratio"] < 0.8
    curvatures = []
    for n in (16, 32):
        p = _strip(law, h, n)
        k = p.stiffness()
        units = [p.solve(periodic=(0,), macro=_bending(p, *c)).values for c in ((1, 0), (0, 1))]
        load = p.body_load(lambda x: np.stack([0 * x[..., 0], 0 * x[..., 0], g * x[..., 1]], -1))
        q = np.array([[a @ k @ b for b in units] for a in units])
        xi = np.linalg.solve(q, [a @ load for a in units])
        curvatures.append(xi[1])
    exact = ref["ratio"] * ref["classical"] * g
    assert abs(curvatures[1] / exact - 1) < 2e-3
    assert abs(curvatures[1] / exact - 1) < abs(curvatures[0] / exact - 1)
    thick = hypertemperature_plate(law, 100.0)["ratio"]
    thin = hypertemperature_plate(law, 0.01)
    assert thick > 0.99 and thin["ratio"] < 1e-3
    limit = 0.01**2 / (10 * thin["length"] ** 2 * (1 + thin["zeta"]))
    assert np.isclose(thin["ratio"], limit, rtol=1e-2)


def test_heat_equation_of_the_gradient_of_entropy():
    """The damping rates of Forest & Amestoy (2008): their eq. 26 damps every mode, faster
    than the classical equation; its truncation (their eq. 30) has growing modes beyond the
    wave number ``1 / l_η``."""
    law = HypertemperatureElasticity(1.0, 1.0, 0.1, 2.0, 300.0, 15.0)
    q = np.array([0.1, 0.5, 0.9, 1.1, 3.0]) / law.length
    entropy, temperature = hypertemperature_rates(law, 4.0, q)
    assert np.all(entropy > 4.0 / 2.0 * q**2)
    assert np.all(temperature[:3] > 0) and np.all(temperature[3:] < 0)
    assert np.isclose(law.length, np.sqrt(15.0 * 2.0 / 300.0))


def _inclusion(n, radius=0.3):
    mesh = rectangle_mesh((0, 0), (1, 1), (n, n), order=2, periodic=True)
    c = mesh.nodes[mesh.elements[:, :3]].mean(axis=1)
    mesh.phase[:] = (np.linalg.norm(c - 0.5, axis=1) < radius).astype(mesh.phase.dtype)
    return mesh


def _plane(lam, mu):
    return np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])


@pytest.mark.parametrize("kind", ["cauchy", "cosserat", "second_gradient"])
def test_effective_thermal_expansion_obeys_levins_relation(kind):
    """Two phases: ``β* = β₁ + (C* - C₁)(C₂ - C₁)⁻¹(β₂ - β₁)`` exactly, whatever the lengths
    of the generalized phases (a uniform strain equalizes their thermal stresses), and a
    homogeneous cell gives back its expansion."""
    moduli = {0: (1.0, 0.5), 1: (10.0, 5.0)}
    alphas = {0: 3e-5, 1: 1e-5}
    if kind == "cauchy":
        laws = {p: CauchyElasticity.isotropic(*m) for p, m in moduli.items()}
    elif kind == "cosserat":
        laws = {0: CosseratElasticity(1.0, 0.5, 0.5, 0.0, 0.01, 0.01),
                1: CosseratElasticity(10.0, 5.0, 5.0, 0.0, 0.1, 0.1)}  # fmt: skip
    else:
        laws = {0: SecondGradientElasticity(1.0, 0.5, a4=0.01),
                1: SecondGradientElasticity(10.0, 5.0, a4=0.1)}  # fmt: skip
    expansions = {p: ThermalExpansion.isotropic(kind, a) for p, a in alphas.items()}
    cell = effective_thermal_expansion(_inclusion(8), laws, expansions)
    c1, c2 = _plane(*moduli[0]), _plane(*moduli[1])
    b1, b2 = (np.array([1.0, 1.0, 0.0]) * (3 * m[0] + 2 * m[1]) * alphas[p]
              for p, m in moduli.items())  # fmt: skip
    levin = b1 + (cell.stiffness - c1) @ np.linalg.solve(c2 - c1, b2 - b1)
    assert np.allclose(cell.stress, levin, rtol=1e-9, atol=1e-14)
    assert abs(cell.expansion[2]) < 1e-12 and np.isclose(cell.expansion[0], cell.expansion[1])
    one = effective_thermal_expansion(_inclusion(4), laws[0], expansions[0])
    nu = moduli[0][0] / (2 * sum(moduli[0]))  # plane strain: the free strain (1 + ν) α
    assert np.allclose(one.expansion, np.array([1, 1, 0]) * (1 + nu) * alphas[0], atol=1e-15)


@pytest.mark.parametrize("method", ["periodic", "asymptotic"])
def test_thermal_couple_stresses_of_a_chiral_cell(method):
    """A homogeneous cell of a chiral Cosserat medium in space gives back the thermal
    stress and couple stress of its law (the couplings of the deformation and the curvature
    for the periodic scheme, which keeps them)."""
    couplings = (0.01, 0.02, 0.005) if method == "periodic" else (0.0, 0.0, 0.0)
    law = HemitropicCosseratElasticity(1.0, 0.7, 0.3, 0.1, 0.02, 0.01, *couplings)
    assert law.is_positive(3)
    expansion = ThermalExpansion.isotropic("cosserat", 1e-3, chiral=0.2)
    mesh = voxel_tet_mesh(VoxelImage(np.zeros((2, 2, 2), np.uint8), spacing=(0.25,) * 3,
                                     periodic=True))  # fmt: skip
    cell = generalized_thermal_cell(mesh, law, expansion, method=method)
    t = law.theory.operator(3)
    own = t.T @ law.matrix @ expansion.values
    assert np.allclose(cell.thermal, own, atol=1e-10 * np.abs(own).max())
    couple = own[12:]  # at zero curvature the couple stress -couple ΔT: -(3α + 2β) a ΔT δ
    assert np.allclose(couple.reshape(3, 3), couple[0] * np.eye(3), atol=1e-12)
    if method == "asymptotic":  # no coupling: the thermal couple of the law alone
        assert np.isclose(couple[0], (3 * law.alpha + 2 * law.beta) * 0.2, rtol=1e-12)
