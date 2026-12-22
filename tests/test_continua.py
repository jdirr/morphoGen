"""Generalized continua (morphogen.continua): the isotropic laws against the formulas of
Forest (2006, tables 2.1 to 2.3, misprints corrected) and Mindlin (1964), the mixed
elements against exact uniform states, the closed-form sheared layers of the Cosserat and
second gradient continua and the spectral solutions of layers of every theory, in plane
strain and in space, with second-order convergence."""

import numpy as np
import pytest

from morphogen.continua import (
    CosseratElasticity,
    GeneralizedProblem,
    GeneralizedSpace,
    MicromorphicElasticity,
    MicrostrainElasticity,
    MicrostretchElasticity,
    SecondGradientElasticity,
    cosserat_shear_layer,
    second_gradient_matrix_2d,
    second_gradient_shear_layer,
    theory,
)
from morphogen.continua.analytical import cosserat_hole_concentration, layer_solution
from morphogen.continua.elasticity import polarize, second_gradient_energy, second_gradient_stress
from morphogen.continua.theories import LEVI_CIVITA
from morphogen.homogenization.bloch import voxel_tet_mesh
from morphogen.image import VoxelImage
from morphogen.mesh.triangles import rectangle_mesh
from morphogen.micromorphic import MixedSpace

I3 = np.eye(3)
COSSERAT = CosseratElasticity(1.0, 1.0, 0.5, 0.3, 0.02, 0.01)
MINDLIN = dict(lam=1.0, mu=1.0, b1=0.5, b2=2.0, b3=0.3, g1=0.1, g2=0.2, A1=0.001, A2=0.002,
               A3=0.003, A4=0.002, A5=0.001, A8=0.002, A10=0.02, A11=0.001, A13=0.002,
               A14=0.001, A15=0.001)  # fmt: skip
LAWS = {
    "cosserat": COSSERAT,
    "microstretch": MicrostretchElasticity(1.0, 1.0, 0.5, 0.3, 0.02, 0.01, 0.2, 2.0, 0.03),
    "microstrain": MicrostrainElasticity(1.0, 1.0, 1.5, 2.0, 0.004, 0.003, 0.002, 0.01, 0.002),
    "micromorphic": MicromorphicElasticity(**MINDLIN),
}
GRADIENT = (0.002, 0.003, 0.001, 0.01, 0.002)


def test_the_laws_are_those_of_the_tables():
    rng = np.random.default_rng(0)
    e, k = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    c = COSSERAT
    sigma = c.lam * np.trace(e) * I3 + (c.mu + c.mu_c) * e + (c.mu - c.mu_c) * e.T
    couple = c.alpha * np.trace(k) * I3 + (c.beta + c.gamma) * k + (c.beta - c.gamma) * k.T
    assert np.allclose(c.stress(np.concatenate([e.ravel(), k.ravel()])),
                       np.concatenate([sigma.ravel(), couple.ravel()]), atol=1e-14)  # fmt: skip
    # Mindlin: the double stress printed in table 2.2 is the derivative of the energy
    # whose first term in K is A1 K_iik K_kjj
    p = MINDLIN
    kk = rng.normal(size=(3, 3, 3))
    law = MicromorphicElasticity(**p)
    s = law.stress(np.concatenate([np.zeros(18), kk.ravel()]))[18:].reshape(3, 3, 3)
    e = np.einsum
    printed = (p["A1"] * (e("rii,pq->pqr", kk, I3) + e("iip,qr->pqr", kk, I3))
               + p["A2"] * (e("iiq,pr->pqr", kk, I3) + e("iri,pq->pqr", kk, I3))
               + p["A3"] * e("jjr,pq->pqr", kk, I3) + p["A4"] * e("pii,qr->pqr", kk, I3)
               + p["A5"] * (e("ipi,qr->pqr", kk, I3) + e("qii,pr->pqr", kk, I3))
               + p["A8"] * e("iqi,pr->pqr", kk, I3) + p["A10"] * kk
               + p["A11"] * (e("qrp->pqr", kk) + e("rpq->pqr", kk)) + p["A13"] * e("prq->pqr", kk)
               + p["A14"] * e("qpr->pqr", kk) + p["A15"] * e("rqp->pqr", kk))  # fmt: skip
    assert np.allclose(s, printed, atol=1e-15)
    # second gradient: the double stress is the derivative of the energy; the plane
    # matrix [A] of table 2.3
    sym = rng.normal(size=(3, 3, 3))
    sym = 0.5 * (sym + sym.transpose(1, 0, 2))
    d = polarize(lambda x: second_gradient_energy(x.reshape(*x.shape[:-1], 3, 3, 3), *GRADIENT), 27)
    assert np.allclose(d @ sym.ravel(), second_gradient_stress(sym, *GRADIENT).ravel(), atol=1e-15)
    v = rng.normal(size=6)
    k2 = np.zeros((3, 3, 3))
    k2[0, 0, 0], k2[0, 0, 1], k2[1, 1, 0], k2[1, 1, 1] = v[:4]
    k2[0, 1, 0] = k2[1, 0, 0] = v[4]
    k2[0, 1, 1] = k2[1, 0, 1] = v[5]
    s2 = second_gradient_stress(k2, *GRADIENT)
    picked = [s2[0, 0, 0], s2[0, 0, 1], s2[1, 1, 0], s2[1, 1, 1], s2[0, 1, 0], s2[0, 1, 1]]
    assert np.allclose(picked, second_gradient_matrix_2d(*GRADIENT) @ v, atol=1e-15)


@pytest.mark.parametrize("name", sorted(LAWS))
def test_laws_are_stable_and_symmetric(name):
    law = LAWS[name]
    assert np.allclose(law.matrix, law.matrix.T)
    assert law.is_positive(2) and law.is_positive(3)
    assert theory(name).n_g(2) == len(theory(name).plane)


def test_microrotation_of_cosserat_is_a_skew_microdeformation():
    """The Cosserat deformation is the relative deformation of a micromorphic continuum
    whose microdeformation is ``-ε · Φ``."""
    rng = np.random.default_rng(3)
    grad_u, phi, grad_phi = rng.normal(size=(3, 3)), rng.normal(size=3), rng.normal(size=(3, 3))
    cos = theory("cosserat").measures(theory("cosserat").primary(grad_u, phi, grad_phi))
    chi = -np.einsum("ijk,k->ij", LEVI_CIVITA, phi)
    mm = theory("micromorphic").measures(theory("micromorphic").primary(grad_u, chi.ravel()))
    assert np.allclose(cos[:9], mm[9:18])


def _strip(law, h, n, axis=1, across=2):
    """A layer of ``n`` squares across its height ``h`` along ``axis``, ``across`` squares
    along the other axis, periodic along it."""
    size = h / n
    lower, upper = (0.0, 0.0), (h, size * across) if axis == 0 else (size * across, h)
    shape = (n, across) if axis == 0 else (across, n)
    return GeneralizedProblem(rectangle_mesh(lower, upper, shape, order=2, periodic=True), law)


def _walls(problem, h, axis, bottom, top):
    x = problem.mesh.nodes[:, axis]
    d = problem.dimension
    out = []
    for nodes, fixed in ((np.flatnonzero(np.abs(x) < 1e-12), bottom),
                         (np.flatnonzero(np.abs(x - h) < 1e-12), top)):  # fmt: skip
        for comp, value in fixed.items():
            kept = nodes if comp < d else nodes[problem.space.corner[nodes]]
            out.append((kept, [comp], value))
    return out


@pytest.mark.parametrize("n_g", [0, 2])
def test_the_assembly_is_the_sum_of_the_elements(n_g):
    """The matrix and the vector of a mesh of triangles or of tetrahedra, from those of its
    elements given in two parts, against a sum over the triplets; the space of the
    micromorphic media numbers and assembles as this one."""
    tetrahedra = voxel_tet_mesh(VoxelImage(np.zeros((2, 2, 1), np.uint8), periodic=False))
    triangles = rectangle_mesh((0, 0), (1, 1), (3, 2), order=2)
    for space in (GeneralizedSpace(triangles, n_g), GeneralizedSpace(tetrahedra, n_g),
                  MixedSpace(tetrahedra, n_g)):  # fmt: skip
        m, n = len(space.elements), space.n_local
        rng = np.random.default_rng(1)
        ke, fe = rng.normal(size=(m, n, n)), rng.normal(size=(m, n))
        data, rhs = space.new_matrix_data(), np.zeros(space.n_dofs)
        space.add(0, ke[:5], fe[:5], data, rhs)
        space.add(5, ke[5:], fe[5:], data, rhs)
        dofs = space.offset[space.elements[:, space.lnode]] + space.comp
        dense, vector = np.zeros((space.n_dofs, space.n_dofs)), np.zeros(space.n_dofs)
        np.add.at(dense, (dofs[:, :, None], dofs[:, None, :]), ke)
        np.add.at(vector, dofs, fe)
        assert np.allclose(space.matrix(data).toarray(), dense, rtol=0, atol=1e-12)
        assert np.allclose(rhs, vector, rtol=0, atol=1e-12)


def test_a_uniform_state_is_exact():
    """Affine displacements and microrotations held on the boundary: the elements give the
    uniform state everywhere (the patch test), curved elements included."""
    law = COSSERAT
    mesh = rectangle_mesh((0, 0), (1, 1), (3, 3), order=2, periodic=False)
    nodes = mesh.nodes.copy()
    interior = (nodes > 1e-9).all(axis=1) & (nodes < 1 - 1e-9).all(axis=1)
    nodes[interior] += 0.05 * np.sin(7 * nodes[interior])  # distorted, curved elements
    mesh.nodes[:] = nodes
    p = GeneralizedProblem(mesh, law)
    grad = np.array([[0.01, 0.004], [-0.002, 0.003]])
    phi = 0.5 * (grad[1, 0] - grad[0, 1])  # the rotation: no skew stress, in equilibrium
    x = p.mesh.nodes
    edge = np.flatnonzero(~((x > 1e-9).all(axis=1) & (x < 1 - 1e-9).all(axis=1)))
    u = x @ grad.T
    pres = [(edge, [0], u[edge, 0]), (edge, [1], u[edge, 1]),
            (edge[p.space.corner[edge]], [2], phi)]  # fmt: skip
    s = p.solve(pres)
    assert np.allclose(s.displacement(), u, atol=1e-12)
    assert np.allclose(s.generalized()[p.space.corners], phi, atol=1e-12)
    e = s.measures()[..., :9].reshape(-1, 3, 3)
    expected = np.zeros((3, 3))
    expected[:2, :2] = grad
    expected[0, 1] += phi
    expected[1, 0] -= phi
    assert np.allclose(e, expected, atol=1e-11)


def test_sheared_cosserat_layer_matches_its_closed_form():
    law = CosseratElasticity(1.0, 1.0, 0.5, 0.0, 0.02, 0.02)
    errors = []
    for n in (8, 16):
        p = _strip(law, 1.0, n)
        s = p.solve(_walls(p, 1.0, 1, {0: 0.0, 1: 0.0, 2: 0.0}, {0: 0.01, 1: 0.0, 2: 0.0}),
                    periodic=(0,))  # fmt: skip
        modulus = s.reactions[3][0] / (2.0 / n) / 0.01
        errors.append(abs(modulus / cosserat_shear_layer(law, 1.0, 0.01) - 1))
    assert errors[1] < 1e-3 and errors[0] / errors[1] > 3.5  # second order
    # the closed form: from mu (thick layers) to mu + mu_c (thin ones)
    assert np.isclose(cosserat_shear_layer(law, 1e3, 0.01), 1.0, rtol=1e-3)
    assert np.isclose(cosserat_shear_layer(law, 1e-4, 0.01), 1.5, rtol=1e-3)
    modulus, u, phi = cosserat_shear_layer(law, 1.0, 0.01, [0.0, 0.5, 1.0])
    assert np.allclose(u[[0, 2]], [0.0, 0.01]) and np.allclose(phi[[0, 2]], 0.0)


@pytest.mark.parametrize("name", sorted(LAWS))
@pytest.mark.parametrize("axis", [0, 1])
def test_layers_match_their_spectral_solutions(name, axis):
    law = LAWS[name]
    h = 0.4
    g = law.theory.n_g(2)
    bottom = {c: 0.0 for c in range(2 + g)}
    top = {0: 0.004, 1: 0.0016}
    ref = layer_solution(law, h, bottom, top, axis=axis, points=60)
    p = _strip(law, h, 16, axis=axis)
    s = p.solve(_walls(p, h, axis, bottom, top), periodic=(1 - axis,))
    traction = np.array([s.reactions[len(bottom) + k][0] for k in range(2)]) / (2 * h / 16)
    assert np.allclose(traction, ref.tractions[-1, :2], rtol=2e-3)
    x = p.mesh.nodes
    line = np.flatnonzero((np.abs(x[:, 1 - axis]) < 1e-12) & p.space.corner)
    got = np.column_stack([s.displacement()[line], s.generalized()[line]])
    want = ref.at(x[line, axis])
    assert np.abs(got - want).max() < 3e-3 * np.abs(want).max()


def test_spectral_layer_reproduces_the_cosserat_closed_form():
    law = CosseratElasticity(1.0, 1.0, 0.5, 0.0, 0.02, 0.02)
    ref = layer_solution(law, 1.0, {0: 0.0, 1: 0.0, 2: 0.0}, {0: 0.01, 1: 0.0, 2: 0.0})
    modulus, u, phi = cosserat_shear_layer(law, 1.0, 0.01, ref.y)
    assert np.isclose(ref.tractions[-1, 0], modulus * 0.01, rtol=1e-12)
    assert np.allclose(ref.q[:, 0], u, atol=1e-12) and np.allclose(ref.q[:, 2], phi, atol=1e-12)


@pytest.mark.parametrize("name", ["cosserat", "micromorphic"])
def test_tetrahedra_match_the_spectral_solution(name):
    law = LAWS[name]
    h, n = 0.4, 8
    g = law.theory.n_g(3)
    size = h / n
    mesh = voxel_tet_mesh(VoxelImage(np.zeros((2, n, 2), np.uint8), spacing=(size,) * 3,
                                     periodic=True))  # fmt: skip
    p = GeneralizedProblem(mesh, law)
    bottom = {c: 0.0 for c in range(3 + g)}
    top = {0: 0.004, 1: 0.0016, 2: -0.0008}
    s = p.solve(_walls(p, h, 1, bottom, top), periodic=(0, 2))
    ref = layer_solution(law, h, bottom, top, dimension=3, points=60)
    traction = np.array([s.reactions[len(bottom) + k][0] for k in range(3)]) / (2 * size) ** 2
    assert np.allclose(traction, ref.tractions[-1, :3], rtol=3e-3)


def test_second_gradient_by_multipliers_and_by_penalty():
    """The strain held at the walls: the multipliers converge to the closed form at second
    order; penalties approach it as they grow (the micromorphic approach)."""
    law = SecondGradientElasticity(1.0, 1.0, a4=0.01)
    exact = second_gradient_shear_layer(law, 0.3, 0.01)
    walls = ({0: 0.0, 1: 0.0, 4: 0.0}, {0: 0.003, 1: 0.0, 4: 0.0})  # psi12: component 2 + 2
    errors = []
    for n in (8, 16):
        p = _strip(law, 0.3, n)
        assert p.lagrange
        s = p.solve(_walls(p, 0.3, 1, *walls), periodic=(0,))
        errors.append(abs(s.reactions[3][0] / (0.6 / n) / 0.01 / exact - 1))
    assert errors[1] < 5e-3 and errors[0] / errors[1] > 3.5
    gaps = []
    for penalty in (1e2, 1e4):
        p = _strip(SecondGradientElasticity(1.0, 1.0, a4=0.01, penalty=penalty), 0.3, 32)
        s = p.solve(_walls(p, 0.3, 1, *walls), periodic=(0,))
        gaps.append(abs(s.reactions[3][0] / (0.6 / 32) / 0.01 / exact - 1))
    assert gaps[1] < 1e-3 < gaps[0]
    # without the strain held, the uniform shear: no size effect
    p = _strip(law, 0.3, 8)
    s = p.solve(_walls(p, 0.3, 1, {0: 0.0, 1: 0.0}, {0: 0.003, 1: 0.0}), periodic=(0,))
    assert np.isclose(s.reactions[2][0] / (0.6 / 8) / 0.01, 1.0, rtol=1e-9)


def test_second_gradient_on_tetrahedra():
    law = SecondGradientElasticity(1.0, 1.0, *GRADIENT)
    h, n = 0.4, 8
    size = h / n
    mesh = voxel_tet_mesh(VoxelImage(np.zeros((2, n, 2), np.uint8), spacing=(size,) * 3,
                                     periodic=True))  # fmt: skip
    p = GeneralizedProblem(mesh, law)
    held = {c: 0.0 for c in range(3, 9)}
    s = p.solve(_walls(p, h, 1, {0: 0.0, 1: 0.0, 2: 0.0, **held},
                       {0: 0.004, 1: 0.0, 2: 0.0, **held}), periodic=(0, 2))  # fmt: skip
    shear = s.reactions[9][0] / (2 * size) ** 2
    assert np.isclose(shear, second_gradient_shear_layer(law, h, 0.01) * 0.01, rtol=1e-2)


def _hole_concentration(law, width=40.0):
    """The hoop stress at the top of the hole of a quarter plate pulled along x (its
    symmetry planes: normal displacement and microrotation zero)."""
    from morphogen.continua.meshes import plate_with_hole

    p = GeneralizedProblem(plate_with_hole(1.0, width, radial=56, angular=48, grading=1.1), law)
    x = p.mesh.nodes
    left = np.flatnonzero(np.abs(x[:, 0]) < 1e-12)
    bottom = np.flatnonzero(np.abs(x[:, 1]) < 1e-12)
    corner = p.space.corner
    held = [(left, [0], 0.0), (bottom, [1], 0.0), (left[corner[left]], [2], 0.0),
            (bottom[corner[bottom]], [2], 0.0)]  # fmt: skip
    edges = p.space.boundary_edges()
    right = edges[np.abs(x[edges[:, 2], 0] - width) < 1e-9]
    pull = p.space.edge_load(right, lambda pos, n: np.tile([1.0, 0.0, 0.0], (len(pos), 1)))
    s = p.solve(held, pull)
    top = int(np.argmin(np.linalg.norm(x - [0.0, 1.0], axis=1)))
    around = np.flatnonzero((p.mesh.elements[:, :3] == top).any(axis=1))
    lam = (p.mesh.elements[around, :3] == top).astype(float)
    return float(p.fields_at(s.values, around, lam)[1][:, 0].mean())


def test_hole_in_a_cosserat_plate():
    """The concentration at the hole follows Kaloni & Ariman's formula (Mindlin's for
    couple stresses), once the finite width is accounted for by the classical plate."""
    classical = _hole_concentration(CosseratElasticity(1.0, 1.0, 0.0, 0.0, 1e-6, 1e-6))
    assert abs(classical - 3.0) < 0.01  # a plate of finite width
    for ell, mu_c in ((1.0, 1.0), (0.3, 100.0)):
        law = CosseratElasticity(1.0, 1.0, mu_c, 0.0, 2 * ell**2, 2 * ell**2)
        fe = 3.0 * _hole_concentration(law) / classical
        assert np.isclose(fe, cosserat_hole_concentration(law, 1.0), rtol=1e-3)
    assert (
        cosserat_hole_concentration(CosseratElasticity(1.0, 1.0, 1.0, 0.0, 1e-8, 1e-8), 1.0) > 2.999
    )


def test_closed_forms_against_exact_fields():
    """The hole and torsion formulas against values of exact fields (plane strain hole,
    three-dimensional cylinder), to twelve digits."""
    from morphogen.continua.analytical import cosserat_torsion_rigidity

    hole = {(1.3, 1.2, 0.2, 0.05, 0.3): 2.77969421901, (2.0, 2.2, 1.5, 0.2, 0.5): 2.65683561751}
    for (lam, mu, mu_c, bg, radius), value in hole.items():
        law = CosseratElasticity(lam, mu, mu_c, 0.0, bg / 2, bg / 2)
        assert np.isclose(cosserat_hole_concentration(law, radius), value, rtol=1e-10)
    torsion = {(1.3, 1.2, 0.2, 0.07, 0.035, 0.015, 0.3): 2.74512487649,
               (2.0, 2.2, 1.5, 0.3, 0.075, 0.125, 0.5): 1.78036604861,
               (3.0, 1.0, 0.5, 0.2, 0.01, 0.09, 0.8): 1.09283462560}  # fmt: skip
    for (*moduli, radius), value in torsion.items():
        assert np.isclose(cosserat_torsion_rigidity(CosseratElasticity(*moduli), radius), value,
                          rtol=1e-10)  # fmt: skip


def test_twisted_cosserat_cylinder():
    """A slice of a cylinder of tetrahedra, periodic along its axis and twisted with its
    microrotation: its rigidity over that of the classical cylinder of the same mesh is the
    closed form of Gauthier & Jahsman."""
    from morphogen.continua.analytical import cosserat_torsion_rigidity
    from morphogen.continua.meshes import disk_mesh

    def rigidity(law, radius=0.3, length=0.05):
        p = GeneralizedProblem(disk_mesh(radius, 10).extruded(thickness=length, z0=0.0), law)
        x = p.mesh.nodes
        u = x[:, 2:3] * np.column_stack([-x[:, 1], x[:, 0], np.zeros(len(x))])
        phi = np.zeros((len(x), 3))
        phi[:, 2] = x[:, 2]
        g = p.space.vector(displacement=u, generalized=phi)
        a = int(np.argmin(np.linalg.norm(x, axis=1)))
        b = int(np.argmin(np.linalg.norm(x - [radius, 0, 0], axis=1)))
        s = p.solve([([a], [0, 1, 2], u[a]), ([b], [1], u[b, 1])], periodic=(2,), macro=g)
        return 2 * s.energy() / length

    law = CosseratElasticity(1.3, 1.2, 0.2, 0.07, 0.035, 0.015)
    ratio = rigidity(law) / rigidity(CosseratElasticity(1.3, 1.2, 0.0, 1e-9, 1e-9, 1e-9))
    assert np.isclose(ratio, cosserat_torsion_rigidity(law, 0.3), rtol=2e-3)
