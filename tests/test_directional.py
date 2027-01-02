"""Properties in every direction (morphogen.homogenization.directional, theory note §194):
the elastic moduli of isotropic, cubic and transversely isotropic solids against their closed
forms (Nye 1957; Baughman et al. 1998 for the Poisson's ratio of cubic crystals along
[110]), the plane waves of the Christoffel equation against the speeds of isotropic and
cubic solids and the group velocities against the gradient of the frequency, the quadrics
of second-order tensors, the piezoelectric coefficients of the classes 32 and 6mm, the
extremes found by the optimizer against a dense sampling of the sphere, the files of the
surfaces read back and the figures."""

import json
import math

import numpy as np
import pytest

from morphogen import cli
from morphogen.homogenization.directional import (
    DIMENSIONS,
    ELASTIC,
    FAMILIES,
    LABELS,
    WAVES,
    ElasticTensor,
    SecondOrderTensor,
    ThirdOrderTensor,
    direction_label,
    directional_tensor,
    sphere_mesh,
)
from morphogen.homogenization.materials import Material, isotropic_matrix, lame, rotate_stiffness
from morphogen.homogenization.postprocess import held_moduli

COPPER = (168.4, 121.4, 75.4)  # C11, C12, C44 (GPa), the library's copper_crystal
NIOBIUM = (246.0, 134.0, 28.7)  # a cubic crystal of Zener ratio below 1


def cubic(c11, c12, c44, density=None) -> ElasticTensor:
    return ElasticTensor(Material.cubic(c11, c12, c44).stiffness, density=density)


def random_tensor(seed: int, density=None) -> ElasticTensor:
    """A stiffness of no symmetry (Mandel notation), positive definite."""
    a = np.random.default_rng(seed).normal(size=(6, 6))
    return ElasticTensor(a @ a.T + 2.0 * np.eye(6), notation="mandel", density=density)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def test_sphere_mesh():
    for s in (0, 1, 3):
        v, f = sphere_mesh(s)
        assert len(v) == 10 * 4**s + 2 and len(f) == 20 * 4**s
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0)
        edges = {tuple(sorted(e)) for t in f for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
        assert len(v) - len(edges) + len(f) == 2  # Euler's relation of a sphere
        normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        assert np.all(np.einsum("ij,ij->i", normals, v[f].mean(axis=1)) > 0)  # outwards
    v, f = sphere_mesh(5)
    area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    assert area.sum() == pytest.approx(4.0 * math.pi, rel=2e-3)  # flat triangles inside
    with pytest.raises(ValueError):
        sphere_mesh(9)


def test_isotropic_solid_is_a_sphere_with_constant_poisson():
    young, nu, rho = 70.0, 0.25, 2.7
    iso = ElasticTensor.isotropic(young, nu, density=rho)
    lam, mu = lame(young, nu)
    bulk = young / (3.0 * (1.0 - 2.0 * nu))
    expected = {"young": young, "linear_compressibility": 1.0 / (3.0 * bulk),
                **dict.fromkeys(("shear_min", "shear_mean", "shear_max"), mu),
                **dict.fromkeys(("poisson_min", "poisson_mean", "poisson_max"), nu),
                "velocity_p": math.sqrt((lam + 2.0 * mu) / rho),
                "velocity_s1": math.sqrt(mu / rho), "velocity_s2": math.sqrt(mu / rho),
                "group_velocity_p": math.sqrt((lam + 2.0 * mu) / rho),
                "slowness_p": math.sqrt(rho / (lam + 2.0 * mu)),
                "power_flow_p": 0.0}  # fmt: skip
    for quantity, value in expected.items():
        surface = iso.surface(quantity, subdivisions=3)
        np.testing.assert_allclose(surface.values, value, rtol=1e-12, atol=1e-6)
        # the points of the surface: a sphere of radius the value
        np.testing.assert_allclose(np.linalg.norm(surface.points, axis=1), abs(value),
                                   rtol=1e-12, atol=1e-6)  # fmt: skip
    rng = np.random.default_rng(1)
    n = unit(rng.normal(size=3))
    m = unit(np.cross(n, rng.normal(size=3)))
    assert iso.shear(n, m) == pytest.approx(mu) and iso.poisson(n, m) == pytest.approx(nu)
    a = iso.anisotropy()
    assert a["universal_anisotropy"] == pytest.approx(0.0, abs=1e-12)
    assert a["log_euclidean_anisotropy"] == pytest.approx(0.0, abs=1e-12)
    assert a["zener_ratio"] == pytest.approx(1.0) and a["cubic"] == 1.0
    assert a["young_ratio"] == pytest.approx(1.0) and a["shear_ratio"] == pytest.approx(1.0)


def test_moduli_with_lateral_directions_held():
    """The strain along a direction normal to the load held at zero, or every strain normal
    to it: the closed forms of an isotropic solid, the moduli along the axes of
    ``held_moduli`` (postprocess), and the same values in turned axes."""
    young, nu = 70.0, 0.25
    iso = ElasticTensor.isotropic(young, nu)
    assert iso.held([1, 2, 2], [2, 1, -2]) == pytest.approx(young / (1 - nu**2))
    assert iso.held([1, 2, 2]) == pytest.approx(young * (1 - nu) / ((1 + nu) * (1 - 2 * nu)))
    any_ = random_tensor(4)
    table = held_moduli(any_.stiffness)
    axes = np.eye(3)
    for i in range(3):
        j, k = (m for m in range(3) if m != i)
        assert any_.held(axes[i], axes[j]) == pytest.approx(table[f"E{i + 1}_held_{j + 1}"])
        assert any_.held(axes[i]) == pytest.approx(table[f"E{i + 1}_held_{j + 1}{k + 1}"])
    q = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
    q = q * np.sign(np.linalg.det(q))
    turned = ElasticTensor(np.einsum("ijkl,ai,bj,ck,dl->abcd", any_.tensor, q, q, q, q))
    n = unit([1.0, -2.0, 0.5])
    m = unit(np.cross(n, [0.3, 0.1, 1.0]))
    assert turned.held(q @ n, q @ m) == pytest.approx(any_.held(n, m))
    assert turned.held(q @ n) == pytest.approx(any_.held(n))
    assert any_.young(n) < any_.held(n, m) < any_.held(n)
    both = any_.held(np.array([n, m]), np.array([m, n]))
    assert both.shape == (2,) and both[0] == pytest.approx(any_.held(n, m))
    surface = any_.surface("confined", subdivisions=2)
    assert np.all(surface.values >= any_.surface("young", subdivisions=2).values)
    plane = ElasticTensor(any_.stiffness[:3, :3])  # as a plane stiffness 11 22 12
    assert plane.held([1, 0]) == pytest.approx(held_moduli(any_.stiffness[:3, :3])["E1_held_2"])


def test_cubic_young_moduli_along_the_axes_and_diagonals():
    """``1 / E(n) = S11 - 2 (S11 - S12 - S44 / 2) (n1^2 n2^2 + n2^2 n3^2 + n3^2 n1^2)`` (Nye
    1957): ``1 / S11`` along <100>, the least of copper (Zener ratio 3.2) and the largest of
    niobium (0.51); along <110> and <111>, a quarter and a third of the anisotropy."""
    for constants in (COPPER, NIOBIUM):
        c = cubic(*constants)
        s = c.compliance
        s0 = s[0, 0] - s[0, 1] - 0.5 * s[3, 3]
        e = {"100": 1.0 / s[0, 0], "110": 1.0 / (s[0, 0] - 0.5 * s0),
             "111": 1.0 / (s[0, 0] - 2.0 * s0 / 3.0)}  # fmt: skip
        for name, value in e.items():
            direction = [int(d) for d in name]
            assert c.young(direction) == pytest.approx(value, rel=1e-12)
            assert c.young(np.array(direction) * [-1, 1, -1]) == pytest.approx(value, rel=1e-12)
        ext = c.extremes("young")
        low, high = ("100", "111") if s0 > 0 else ("111", "100")
        assert ext.minimum == pytest.approx(e[low], rel=1e-12)
        assert ext.maximum == pytest.approx(e[high], rel=1e-12)
        for direction, name in ((ext.min_direction, low), (ext.max_direction, high)):
            target = unit([int(d) for d in name])
            assert np.sort(np.abs(direction)) == pytest.approx(np.sort(target), abs=1e-6)
    assert cubic(*COPPER).young([1, 1, 1]) == pytest.approx(191.1497, rel=1e-6)


def test_cubic_shear_moduli_between_c44_and_their_shear_constant():
    """The shear moduli of a cubic crystal lie between ``C44`` (along <100>, any ``m``) and
    ``(C11 - C12) / 2`` (n = [110], m = [1-10]) (Hayes & Shuvalov 1998); constant over the
    ``m`` normal to <111>."""
    for c11, c12, c44 in (COPPER, NIOBIUM):
        c = cubic(c11, c12, c44)
        prime = 0.5 * (c11 - c12)
        assert c.shear([1, 1, 0], [1, -1, 0]) == pytest.approx(prime, rel=1e-12)
        assert c.shear([1, 0, 0], unit([0, 1, 2])) == pytest.approx(c44, rel=1e-12)
        ext = c.extremes("shear")
        assert ext.minimum == pytest.approx(min(prime, c44), rel=1e-10)
        assert ext.maximum == pytest.approx(max(prime, c44), rel=1e-10)
        # the second direction: normal to the first, and the modulus there the extreme
        for n, m, value in ((ext.min_direction, ext.min_second, ext.minimum),
                            (ext.max_direction, ext.max_second, ext.maximum)):  # fmt: skip
            assert abs(n @ m) < 1e-9 and c.shear(n, m) == pytest.approx(value, rel=1e-10)
        g = [c.values(q, [1, 1, 1]) for q in ("shear_min", "shear_mean", "shear_max")]
        assert g == pytest.approx([g[0]] * 3, rel=1e-12)


def _baughman(c11, c12, c44):
    """Poisson's ratio of a cubic crystal stretched along [110], its contraction along [1-10]
    (Baughman et al. 1998)."""
    a = (c11 + 2.0 * c12) * (c11 - c12)
    return (a - 2.0 * c11 * c44) / (a + 2.0 * c11 * c44)


def test_cubic_metals_auxetic_along_110():
    """Most cubic metals contract laterally along [001] and expand along [1-10] when stretched
    along [110]: nu([110], [1-10]) < 0 (Baughman et al. 1998). The crystals of the library:
    copper, nickel, iron, silver and gold auxetic, aluminium, tungsten, niobium, silicon and
    diamond not; the least Poisson's ratio of an auxetic one at n = <110>, m = <1-10>."""
    from morphogen.library import entry

    signs = {"copper_crystal": -1, "nickel_crystal": -1, "iron_crystal": -1,
             "silver_crystal": -1, "gold_crystal": -1, "aluminium_crystal": 1,
             "tungsten_crystal": 1, "niobium_crystal": 1, "silicon_crystal": 1,
             "diamond_crystal": 1}  # fmt: skip
    for name, sign in signs.items():
        tensor = directional_tensor(name, units="GPa")
        c11, c12, c44 = (tensor.stiffness[0, 0], tensor.stiffness[0, 1], tensor.stiffness[3, 3])
        nu = tensor.poisson([1, 1, 0], [1, -1, 0])
        assert nu == pytest.approx(_baughman(c11, c12, c44), rel=1e-10, abs=1e-14)
        assert np.sign(nu) == sign, name
        assert entry(name).symmetry == "cubic"
    copper = directional_tensor("copper_crystal", units="GPa")
    assert copper.poisson([1, 1, 0], [1, -1, 0]) == pytest.approx(-0.13569, abs=1e-5)
    ext = copper.extremes("poisson")
    assert ext.minimum == pytest.approx(_baughman(*COPPER), rel=1e-10)
    n, m = ext.min_direction, ext.min_second
    assert np.sort(np.abs(n)) == pytest.approx([0.0, 1 / math.sqrt(2), 1 / math.sqrt(2)], abs=1e-6)
    assert np.sort(np.abs(m)) == pytest.approx([0.0, 1 / math.sqrt(2), 1 / math.sqrt(2)], abs=1e-6)
    assert abs(n @ m) < 1e-9
    # its largest: along [001] stretched along [110], -S12 / (S11 - (S11 - S12 - S44 / 2) / 2)
    s = copper.compliance
    largest = -s[0, 1] / (s[0, 0] - 0.5 * (s[0, 0] - s[0, 1] - 0.5 * s[3, 3]))
    assert ext.maximum == pytest.approx(largest, rel=1e-10)
    assert copper.poisson([1, 1, 0], [0, 0, 1]) == pytest.approx(largest, rel=1e-12)


def test_transversely_isotropic_closed_forms():
    """A hexagonal crystal (magnesium), its axis along z: ``1 / E(t) = S11 sin^4 t + S33 cos^4 t
    + (2 S13 + S44) sin^2 t cos^2 t`` (t from the axis), the axial shear modulus ``C44`` for
    any m, the transverse one ``(C11 - C12) / 2``, Poisson's ratios ``-S13 / S33``, ``-S12 /
    S11``, ``-S13 / S11``, the same about the axis."""
    c = ElasticTensor(Material.hexagonal(59.4, 25.6, 21.4, 61.6, 16.4).stiffness)
    s = c.compliance
    t = np.linspace(0.0, math.pi, 19)
    for phi in (0.0, 0.7, 2.0):  # any plane through the axis
        n = np.column_stack([np.sin(t) * math.cos(phi), np.sin(t) * math.sin(phi), np.cos(t)])
        e = 1.0 / (s[0, 0] * np.sin(t) ** 4 + s[2, 2] * np.cos(t) ** 4
                   + (2.0 * s[0, 2] + s[3, 3]) * np.sin(t) ** 2 * np.cos(t) ** 2)  # fmt: skip
        np.testing.assert_allclose(c.young(n), e, rtol=1e-12)
    for m in ([1, 0, 0], [1, 1, 0], [-1, 3, 0]):
        assert c.shear([0, 0, 1], m) == pytest.approx(16.4, rel=1e-12)
        assert c.poisson([0, 0, 1], m) == pytest.approx(-s[0, 2] / s[2, 2], rel=1e-12)
    assert c.shear([1, 0, 0], [0, 1, 0]) == pytest.approx(0.5 * (59.4 - 25.6), rel=1e-12)
    assert c.shear([1, 0, 0], [0, 0, 1]) == pytest.approx(16.4, rel=1e-12)
    assert c.poisson([1, 0, 0], [0, 1, 0]) == pytest.approx(-s[0, 1] / s[0, 0], rel=1e-12)
    assert c.poisson([1, 0, 0], [0, 0, 1]) == pytest.approx(-s[0, 2] / s[0, 0], rel=1e-12)
    ring = np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)])
    for q in ("young", "shear_min", "poisson_max", "linear_compressibility"):
        values = c.values(q, ring)
        np.testing.assert_allclose(values, values[0], rtol=1e-11)


def test_notations_inputs_and_errors():
    stiffness = np.array(Material.hexagonal(59.4, 25.6, 21.4, 61.6, 16.4).stiffness)
    reference = ElasticTensor(stiffness)
    w = np.array([1.0, 1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0), math.sqrt(2.0)])
    compliance = np.linalg.inv(stiffness)
    from morphogen.homogenization.materials import voigt_to_tensor4

    variants = [
        ElasticTensor(w[:, None] * stiffness * w[None, :], notation="mandel"),
        ElasticTensor(compliance=compliance),
        ElasticTensor(compliance=compliance / (w[:, None] * w[None, :]), notation="mandel"),
        ElasticTensor(voigt_to_tensor4(stiffness)),
        directional_tensor(stiffness),
        directional_tensor(compliance, compliance=True),
        directional_tensor({"tensor": stiffness, "compliance": compliance}),
        directional_tensor(Material.hexagonal(59.4, 25.6, 21.4, 61.6, 16.4)),
    ]
    n = np.random.default_rng(2).normal(size=(20, 3))
    for v in variants:
        assert isinstance(v, ElasticTensor)
        np.testing.assert_allclose(v.stiffness, stiffness, rtol=1e-12, atol=1e-12)
        for q in ("young", "shear_min", "poisson_max", "linear_compressibility"):
            np.testing.assert_allclose(v.values(q, n), reference.values(q, n), rtol=1e-11)
    # S44 = 1 / G23 in the Voigt compliance (engineering shears)
    assert reference.compliance[3, 3] == pytest.approx(1.0 / reference.shear([0, 1, 0], [0, 0, 1]))
    assert np.allclose(reference.tensor[1, 2, 1, 2], stiffness[3, 3])
    for bad in ({"stiffness": np.eye(5)}, {"stiffness": -np.eye(6)},
                {"stiffness": np.ones((6, 6))}, {},
                {"stiffness": stiffness, "compliance": compliance},
                {"stiffness": stiffness, "notation": "kelvin"},
                {"stiffness": stiffness, "density": -1.0}):  # fmt: skip
        with pytest.raises(ValueError):
            ElasticTensor(**bad)
    with pytest.raises(ValueError, match="normal to the first"):
        reference.shear([1, 0, 0], [1, 1, 0])
    with pytest.raises(ValueError, match="density"):
        reference.values("velocity_p", [1, 0, 0])
    with pytest.raises(ValueError, match="one of"):
        reference.values("bulk", [1, 0, 0])
    with pytest.raises(ValueError, match="nonzero"):
        reference.young([0, 0, 0])
    with pytest.raises(ValueError):
        directional_tensor(np.eye(4))
    assert set(ELASTIC) | set(WAVES) <= set(DIMENSIONS) and set(ELASTIC) <= set(LABELS)
    assert direction_label([1, 1, 0]) == "[1 1 0]" and direction_label([2, -2, 4]) == "[1 -1 2]"
    assert direction_label([0.3, 0.1, 0.17]).startswith("(")


def test_rotations_and_orientations():
    c = cubic(*COPPER)
    rng = np.random.default_rng(4)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    turned = c.rotated(q)
    n = rng.normal(size=(30, 3))
    m = np.cross(n, rng.normal(size=(30, 3)))
    np.testing.assert_allclose(turned.young(n @ q.T), c.young(n), rtol=1e-12)
    np.testing.assert_allclose(turned.shear(n @ q.T, m @ q.T), c.shear(n, m), rtol=1e-12)
    # the crystal of Bunge angles in the axes of the sample: rotate_stiffness's
    euler = (30.0, 40.0, 50.0)
    expected = rotate_stiffness(c.stiffness, np.array(euler))
    np.testing.assert_allclose(c.rotated(euler=euler).stiffness, expected, atol=1e-10)
    with pytest.raises(ValueError):
        c.rotated(np.ones((3, 3)))


def test_means_and_ranges_over_the_second_direction():
    """The least, largest and mean shear moduli and Poisson's ratios over the circle of the
    ``m`` normal to ``n`` (closed forms: the eigenvalues of a 2 x 2 matrix; the means ``1 /
    (4 sqrt(a1 a2))`` and ``(1 - E beta) / 2``) against 3600 directions ``m``."""
    tensor = random_tensor(5)
    t = np.linspace(0.0, 2.0 * math.pi, 3600, endpoint=False)
    for n in np.random.default_rng(6).normal(size=(5, 3)):
        n = unit(n)
        a = unit(np.cross(n, [0.3, -0.2, 0.9]))
        b = np.cross(n, a)
        m = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
        g = tensor.shear(np.tile(n, (len(t), 1)), m)
        nu = tensor.poisson(np.tile(n, (len(t), 1)), m)
        for name, sampled in (("shear", g), ("poisson", nu)):
            low, mean, high = (tensor.values(f"{name}_{k}", n) for k in ("min", "mean", "max"))
            assert low == pytest.approx(sampled.min(), rel=1e-5)
            assert high == pytest.approx(sampled.max(), rel=1e-5)
            assert low <= sampled.min() + 1e-12 and high >= sampled.max() - 1e-12
            assert mean == pytest.approx(sampled.mean(), rel=1e-10)


def test_isotropic_and_cubic_waves():
    """Isotropic: ``sqrt((lambda + 2 mu) / rho)`` and ``sqrt(mu / rho)`` twice, the group
    velocity the phase velocity along ``n``. Cubic (Kittel 2005): along [100] ``sqrt(C11 /
    rho)``, ``sqrt(C44 / rho)``; along [110] ``sqrt((C11 + C12 + 2 C44) / 2 rho)``, ``sqrt(C44
    / rho)`` polarized along [001] and ``sqrt((C11 - C12) / 2 rho)`` along [1-10]; along [111]
    ``sqrt((C11 + 2 C12 + 4 C44) / 3 rho)`` and ``sqrt((C11 - C12 + C44) / 3 rho)`` twice."""
    c11, c12, c44 = COPPER
    rho = 8.96  # g/cm^3: the speeds in km/s
    c = cubic(c11, c12, c44, density=rho)
    expected = {
        (1, 0, 0): (c11, c44, c44),
        (1, 1, 0): ((c11 + c12 + 2 * c44) / 2, c44, (c11 - c12) / 2),
        (1, 1, 1): ((c11 + 2 * c12 + 4 * c44) / 3, (c11 - c12 + c44) / 3, (c11 - c12 + c44) / 3),
    }
    for direction, moduli in expected.items():
        np.testing.assert_allclose(c.velocities(direction), np.sqrt(np.array(moduli) / rho),
                                   rtol=1e-12)  # fmt: skip
        np.testing.assert_allclose(c.christoffel(direction), c.christoffel(direction).T)
    p = c.polarizations([1, 1, 0])
    assert abs(p[0] @ unit([1, 1, 0])) == pytest.approx(1.0)  # longitudinal
    assert abs(p[1] @ [0, 0, 1]) == pytest.approx(1.0)  # C44, along [001]
    assert abs(p[2] @ unit([1, -1, 0])) == pytest.approx(1.0)  # (C11 - C12) / 2
    # along the axes of symmetry, the energy flows along n
    for direction in expected:
        assert c.values("power_flow_p", direction) == pytest.approx(0.0, abs=1e-6)
    # the slowest and fastest waves: the slow shear wave along <110>, the longitudinal along <111>
    ext = c.extremes("velocity")
    assert ext.minimum == pytest.approx(math.sqrt((c11 - c12) / 2 / rho), rel=1e-10)
    assert ext.maximum == pytest.approx(math.sqrt((c11 + 2 * c12 + 4 * c44) / 3 / rho), rel=1e-10)
    assert c.values("slowness_s2", [1, 1, 0]) == pytest.approx(math.sqrt(2 * rho / (c11 - c12)))


def test_group_velocities_are_the_gradient_of_the_frequency():
    """``V = grad_k omega``, ``omega(k) = |k| v(k / |k|)``: the formula against centred
    differences, ``V . n = v``, and ``|V| >= v`` (the power flow angle)."""
    tensor = random_tensor(7, density=2.0)
    for n in np.random.default_rng(8).normal(size=(4, 3)):
        n = unit(n)
        v = tensor.velocities(n)
        g = tensor.group_velocities(n)
        np.testing.assert_allclose(g @ n, v, rtol=1e-12)
        h = 1e-6
        for mode in range(3):
            fd = [(np.linalg.norm(n + h * e) * tensor.velocities(n + h * e)[mode]
                   - np.linalg.norm(n - h * e) * tensor.velocities(n - h * e)[mode]) / (2 * h)
                  for e in np.eye(3)]  # fmt: skip
            np.testing.assert_allclose(g[mode], fd, rtol=1e-6, atol=1e-8)
        size = np.linalg.norm(g, axis=1)
        assert np.all(size >= v * (1 - 1e-12))
        for mode, name in enumerate(("p", "s1", "s2")):
            angle = math.degrees(math.acos(min(1.0, v[mode] / size[mode])))
            assert tensor.values(f"power_flow_{name}", n) == pytest.approx(angle, abs=1e-6)
            assert tensor.values(f"group_velocity_{name}", n) == pytest.approx(size[mode])


def test_second_order_quadrics():
    """``k(n) = n . K . n`` of a tensor of principal values -1, 2.5, 7 along turned axes: its
    extremes the least and largest principal values along their axes, its transverse part
    zero along the axes and at most ``(k3 - k1) / 2``, at 45 degrees between them."""
    q, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(3, 3)))
    k = SecondOrderTensor(q @ np.diag([-1.0, 2.5, 7.0]) @ q.T, name="thermal_expansion")
    for i, value in enumerate((-1.0, 2.5, 7.0)):
        assert k.values("longitudinal", q[:, i]) == pytest.approx(value)
        assert k.values("transverse", q[:, i]) == pytest.approx(0.0, abs=1e-12)
    n = np.random.default_rng(10).normal(size=(50, 3))
    u = unit_rows(n)
    np.testing.assert_allclose(
        k.values("longitudinal", n), np.einsum("mi,ij,mj->m", u, k.tensor, u)
    )
    ext = k.extremes()
    assert ext.minimum == pytest.approx(-1.0, rel=1e-12) and ext.maximum == pytest.approx(7.0)
    assert abs(ext.min_direction @ q[:, 0]) == pytest.approx(1.0, abs=1e-9)
    assert abs(ext.max_direction @ q[:, 2]) == pytest.approx(1.0, abs=1e-9)
    side = k.extremes("transverse")
    assert side.maximum == pytest.approx(4.0, rel=1e-10) and side.minimum == pytest.approx(
        0.0, abs=1e-9
    )
    assert abs(side.max_direction @ q[:, 1]) == pytest.approx(0.0, abs=1e-6)
    values, _ = k.principal()
    np.testing.assert_allclose(values, [-1.0, 2.5, 7.0])
    plane = SecondOrderTensor([3.0, 1.0], name="conductivity")
    assert plane.dimension == 2 and plane.extremes().maximum == pytest.approx(3.0)
    conductor = directional_tensor(
        Material(young=1.0, poisson=0.3, conductivity=4.0), "conductivity"
    )
    assert conductor.values(None, [1, 2, 3]) == pytest.approx(4.0)


def unit_rows(n):
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def test_piezoelectric_coefficients():
    """Quartz (class 32): ``d(n) = d11 cos 3 phi`` in the plane normal to its axis c (Nye
    1957); a 6mm ceramic poled along z: ``d(t) = cos t ((d31 + d15) sin^2 t + d33 cos^2 t)``,
    its transverse coefficient along x under a field along z ``d31``; the form of the 3 x 6
    matrix (``d_k4 = 2 d_k23``; ``e_k4 = e_k23``)."""
    d11, d14 = 2.3, -0.67  # pC/N
    d = np.zeros((3, 6))
    d[0, 0], d[0, 1], d[0, 3], d[1, 4], d[1, 5] = d11, -d11, d14, -d14, -2 * d11
    quartz = ThirdOrderTensor(d)
    phi = np.linspace(0.0, 2.0 * math.pi, 37)
    n = np.column_stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)])
    np.testing.assert_allclose(quartz.longitudinal(n), d11 * np.cos(3 * phi), atol=1e-14)
    ext = quartz.extremes()
    assert ext.maximum == pytest.approx(abs(d11), rel=1e-10)
    assert ext.minimum == pytest.approx(-abs(d11), rel=1e-10)
    np.testing.assert_allclose(quartz.matrix(), d, atol=1e-15)
    d31, d33, d15 = -274.0, 593.0, 741.0
    d = np.zeros((3, 6))
    d[2, 0], d[2, 1], d[2, 2], d[0, 4], d[1, 3] = d31, d31, d33, d15, d15
    ceramic = ThirdOrderTensor(d)
    t = np.linspace(0.0, math.pi, 25)
    n = np.column_stack([np.sin(t), np.zeros_like(t), np.cos(t)])
    expected = np.cos(t) * ((d31 + d15) * np.sin(t) ** 2 + d33 * np.cos(t) ** 2)
    np.testing.assert_allclose(ceramic.longitudinal(n), expected, atol=1e-12)
    assert ceramic.longitudinal([0, 0, -1]) == pytest.approx(-d33)  # odd in n
    assert ceramic.transverse([0, 0, 1], [1, 0, 0]) == pytest.approx(d31)
    assert ceramic.values("transverse_mean", [0, 0, 1]) == pytest.approx(d31)
    # the stress form: the same tensor written with e_k4 = e_k23
    e = ceramic.matrix("stress")
    assert e[0, 4] == pytest.approx(d15 / 2)
    np.testing.assert_allclose(ThirdOrderTensor(e, form="stress").tensor, ceramic.tensor)
    turned = ceramic.rotated(np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]))  # z to -y
    assert turned.longitudinal([0, -1, 0]) == pytest.approx(d33)
    assert isinstance(directional_tensor({"d": d, "stiffness": np.eye(6)}, "d"), ThirdOrderTensor)


def cap(n, radius: float = 0.05, count: int = 4000) -> np.ndarray:
    """``count`` random directions within ``radius`` (rad) of the unit vector ``n``."""
    rng = np.random.default_rng(14)
    a = unit(np.cross(n, [0.31, -0.52, 0.8]))
    b = np.cross(n, a)
    r = radius * np.sqrt(rng.random(count))
    t = 2.0 * math.pi * rng.random(count)
    tangent = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
    return np.cos(r)[:, None] * n + np.sin(r)[:, None] * tangent


def test_extremes_against_a_dense_sampling():
    """The extremes of the optimizer (a compass search from the best sampled directions) at
    least as good as the 40962 directions of a finer sphere and as 4000 random directions
    within 3 degrees of their own, their values those at their directions, on tensors of no
    symmetry."""
    dense, _ = sphere_mesh(6)
    for seed in (11, 12):
        tensor = random_tensor(seed, density=1.5)
        for q in ("young", "linear_compressibility", "shear_min", "shear_max", "poisson_min",
                  "poisson_max", "velocity_p", "velocity_s1", "velocity_s2"):  # fmt: skip
            ext = tensor.extremes(q)
            v = tensor.values(q, dense)
            scale = np.abs(v).max()
            assert ext.minimum <= v.min() + 1e-12 * scale, q
            assert ext.maximum >= v.max() - 1e-12 * scale, q
            assert tensor.values(q, cap(ext.min_direction)).min() >= ext.minimum - 1e-12 * scale
            assert tensor.values(q, cap(ext.max_direction)).max() <= ext.maximum + 1e-12 * scale
            assert tensor.values(q, ext.min_direction) == pytest.approx(ext.minimum, rel=1e-12)
            assert tensor.values(q, ext.max_direction) == pytest.approx(ext.maximum, rel=1e-12)
            assert ext.sampled[0] >= ext.minimum and ext.sampled[1] <= ext.maximum
    third = ThirdOrderTensor(np.random.default_rng(13).normal(size=(3, 6)))
    v = third.values("longitudinal", dense)
    ext = third.extremes()
    assert ext.minimum <= v.min() + 1e-12 and ext.maximum >= v.max() - 1e-12


def test_plane_elasticity():
    """A plane stiffness (11 22 12): the plane strain moduli of an isotropic solid, ``E / (1 -
    nu^2)``, ``nu / (1 - nu)`` and ``mu`` in every direction, and the in-plane block of a
    stiffness in space as postprocess.directional_modulus has it (plane strain)."""
    from morphogen.homogenization.postprocess import directional_modulus

    young, nu = 70.0, 0.25
    k = [0, 1, 5]
    iso = ElasticTensor(isotropic_matrix(*lame(young, nu))[np.ix_(k, k)])
    assert iso.dimension == 2
    t = np.linspace(0.0, math.pi, 13)
    n = np.column_stack([np.cos(t), np.sin(t)])
    np.testing.assert_allclose(iso.values("young", n), young / (1 - nu**2))
    np.testing.assert_allclose(iso.values("poisson", n), nu / (1 - nu))
    np.testing.assert_allclose(iso.values("shear", n), young / (2 * (1 + nu)))
    c = np.array(Material.hexagonal(59.4, 25.6, 21.4, 61.6, 16.4).stiffness)
    k = [0, 2, 4]  # the plane x-z: 11, 33, 31
    plane = ElasticTensor(c[np.ix_(k, k)])
    np.testing.assert_allclose(plane.young(n), directional_modulus(c, t, plane=(0, 2)))
    ext = plane.extremes("young")
    sampled = plane.values("young", np.column_stack([np.cos(t := np.linspace(0, math.pi, 20001)),
                                                     np.sin(t)]))  # fmt: skip
    assert ext.minimum == pytest.approx(sampled.min(), rel=1e-8) and ext.minimum <= sampled.min()
    assert ext.maximum == pytest.approx(sampled.max(), rel=1e-8)
    turned = plane.rotated(30.0)
    assert turned.young([math.cos(math.radians(30)), math.sin(math.radians(30))]) == \
        pytest.approx(plane.young([1, 0]))  # fmt: skip
    assert directional_tensor(c[np.ix_(k, k)], "elastic").dimension == 2
    with pytest.raises(ValueError):
        plane.surface()
    with pytest.raises(ValueError):
        plane.young([0, 0, 1])
    assert plane.young([1, 0, 0]) == pytest.approx(plane.young([1, 0]))


def test_sections():
    c = cubic(*COPPER)
    t = np.linspace(0.0, 2.0 * math.pi, 361)
    section = c.section("young", "xy")
    np.testing.assert_allclose(section.values,
                               c.young(np.column_stack([np.cos(t), np.sin(t), 0 * t])))  # fmt: skip
    section = c.section("young", "zx")
    np.testing.assert_allclose(section.directions[90], [1.0, 0.0, 0.0], atol=1e-12)
    section = c.section("young", [1, 1, 1])  # the plane normal to [111]: isotropic in it
    np.testing.assert_allclose(section.directions @ unit([1, 1, 1]), 0.0, atol=1e-12)
    np.testing.assert_allclose(section.values, section.values[0], rtol=1e-12)
    section = c.section("young", [[1, 0, 0], [1, 1, 0]])
    np.testing.assert_allclose(section.axes, [[1, 0, 0], [0, 1, 0]], atol=1e-12)
    with pytest.raises(ValueError):
        c.section("young", "xx")


def test_summary():
    summary = cubic(*COPPER, density=8.96).summary()
    assert set(summary) == {"young", "linear_compressibility", "shear", "poisson", "velocity",
                            "anisotropy"}  # fmt: skip
    assert summary["young"]["min_label"] in ("[1 0 0]", "[0 1 0]", "[0 0 1]")
    assert summary["poisson"]["minimum"] < 0 and summary["shear"]["min_second_label"]
    json.dumps(summary)  # plain values
    zener = 2 * COPPER[2] / (COPPER[0] - COPPER[1])
    expected = 6.0 / 5.0 * (math.sqrt(zener) - 1.0 / math.sqrt(zener)) ** 2  # Ranganathan 2008
    assert summary["anisotropy"]["universal_anisotropy"] == pytest.approx(expected, rel=1e-10)


@pytest.mark.slow
def test_homogenized_stiffness():
    """The stiffness of a homogenized laminate (FFT, a periodic image of two layers, the
    result of homogenize as it is): its Young's moduli along the axes those of its
    engineering constants, its universal anisotropy index that of the result."""
    from morphogen.homogenization import homogenize
    from morphogen.image import VoxelImage

    data = np.zeros((4, 4, 4), dtype=np.uint8)
    data[:, :, 2:] = 1
    image = VoxelImage(data=data)
    materials = {0: Material(young=1.0, poisson=0.3), 1: Material(young=10.0, poisson=0.2)}
    result = homogenize(image, materials, properties=["stiffness"], tol=1e-10)["stiffness.periodic"]
    tensor = directional_tensor(result)
    for axis, name in enumerate(("E1", "E2", "E3")):
        assert tensor.young(np.eye(3)[axis]) == pytest.approx(result[name], rel=1e-9)
    assert tensor.anisotropy()["universal_anisotropy"] == pytest.approx(
        result["universal_anisotropy"], rel=1e-9)  # fmt: skip


def test_surface_files(tmp_path):
    """The surfaces as .vtp, .vtu and .ply, read back (and by VTK where it is installed)."""
    from morphogen.io import read_ply, read_vtp, read_vtu

    surface = cubic(*COPPER).surface("poisson_min", subdivisions=3)
    assert surface.negative.any() and not surface.negative.all()
    vtp = surface.save(tmp_path / "nu.vtp")
    back = read_vtp(vtp)
    np.testing.assert_allclose(back["points"], surface.points)
    np.testing.assert_array_equal(back["triangles"], surface.triangles)
    np.testing.assert_allclose(back["point_data"]["poisson_min"], surface.values)
    np.testing.assert_allclose(back["point_data"]["direction"], surface.directions)
    ply = surface.save(tmp_path / "nu.ply")
    back = read_ply(ply)
    np.testing.assert_allclose(back["points"], surface.points, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(back["triangles"], surface.triangles)
    np.testing.assert_allclose(back["values"]["poisson_min"], surface.values, rtol=1e-6, atol=1e-7)
    assert {"red", "green", "blue"} <= set(back["values"])
    vtu = surface.save(tmp_path / "nu.vtu")
    np.testing.assert_allclose(read_vtu(vtu)["point_data"]["poisson_min"], surface.values)
    with pytest.raises(ValueError):
        surface.save(tmp_path / "nu.stl")
    vtk = pytest.importorskip("vtk")
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(vtp))
    reader.Update()
    poly = reader.GetOutput()
    assert poly.GetNumberOfPoints() == len(surface.values)
    assert poly.GetNumberOfPolys() == len(surface.triangles)
    from vtk.util.numpy_support import vtk_to_numpy

    np.testing.assert_allclose(vtk_to_numpy(poly.GetPointData().GetArray("poisson_min")),
                               surface.values)  # fmt: skip
    reader = vtk.vtkPLYReader()
    reader.SetFileName(str(ply))
    reader.Update()
    assert reader.GetOutput().GetNumberOfPolys() == len(surface.triangles)


def test_figures():
    pytest.importorskip("matplotlib")
    from morphogen.viz.figures import directional_figure

    c = cubic(*COPPER, density=8.96)
    fig = directional_figure(c, units="GPa")
    assert len(fig.axes) == 1 + 1 + 3  # the surface, its colour bar, three sections
    assert fig.axes[1].get_ylabel() == "GPa" or "GPa" in fig.axes[1].get_xlabel() + \
        fig.axes[1].get_ylabel()  # fmt: skip
    fig = directional_figure(c, ["young", "linear_compressibility", "shear", "poisson",
                                 "velocity"], units={"stress": "GPa", "speed": "km/s"},
                             planes=("xy", [1, 1, 0]))  # fmt: skip
    assert len(fig.axes) == 5 * 4
    labels = [a.get_ylabel() for a in fig.axes if a.get_ylabel()]
    assert {"GPa", "1/GPa", "km/s"} <= set(labels)
    # the negative Poisson's ratios dashed, said in the legend
    texts = [t.get_text() for a in fig.axes if a.get_legend() for t in a.get_legend().get_texts()]
    assert "negative values" in texts
    plane = ElasticTensor(np.array([[10.0, 3.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 1.0]]))
    fig = directional_figure(plane, ["young", "shear", "poisson"], units="GPa")
    assert len(fig.axes) == 3 and fig.axes[0].get_title() == "Young's modulus (GPa)"
    fig = directional_figure(ThirdOrderTensor(np.random.default_rng(1).normal(size=(3, 6))),
                             ["longitudinal", "transverse"], surface=False)  # fmt: skip
    assert len(fig.axes) == 6
    fig = directional_figure(np.diag([1.0, 2.0, 3.0]), planes=())  # a second-order tensor
    assert len(fig.axes) == 2
    with pytest.raises(ValueError):
        directional_figure(c, surface=False, planes=())
    with pytest.raises(ValueError):
        directional_figure(c, "bulk")
    assert set(FAMILIES["shear"]) <= set(ELASTIC)


def test_command_line(tmp_path, capsys):
    stiffness = np.array(Material.cubic(*COPPER).stiffness)
    path = tmp_path / "copper.json"
    path.write_text(json.dumps({"tensor": stiffness.tolist()}), encoding="utf-8")
    figure = tmp_path / "copper.png"
    surface = tmp_path / "copper.vtp"
    assert cli.main(["directional", str(path), "--quantity", "young", "poisson", "-o",
                     str(figure), "--surface", str(surface), "--json"]) == 0  # fmt: skip
    out = json.loads(capsys.readouterr().out)
    assert out["kind"] == "elastic"
    assert out["extremes"]["young"]["minimum"] == pytest.approx(
        1.0 / np.linalg.inv(stiffness)[0, 0]
    )
    assert out["extremes"]["poisson"]["minimum"] == pytest.approx(_baughman(*COPPER), rel=1e-9)
    assert figure.is_file() and surface.is_file()
    assert cli.main(["directional", "copper_crystal", "--units", "GPa", "--quantity", "velocity",
                     "shear"]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "m/s" in text and "GPa" in text and "universal anisotropy index" in text
    np.savetxt(tmp_path / "k.txt", np.diag([1.0, 2.0, 5.0]))
    assert cli.main(["directional", str(tmp_path / "k.txt"), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["extremes"]["longitudinal"]["maximum"] == pytest.approx(5.0)
    assert cli.main(["directional", str(tmp_path / "k.txt"), "--quantity", "young"]) == 2
