"""Homogenization towards and from generalized continua (morphogen.continua.homogenization):
the second gradient tensors of a periodic cell vanish for a homogeneous cell (unlike
quadratic boundary conditions alone), equal the closed form of a laminate and change sign
with the choice of its cell; the effective stiffness of cells of generalized continua
tends to the classical one for small material lengths and grows with them."""

import numpy as np
import pytest

from morphogen.continua import (
    CauchyElasticity,
    CosseratElasticity,
    MicromorphicElasticity,
    SecondGradientElasticity,
)
from morphogen.continua.homogenization import effective_stiffness, generalized_cell, strain_gradient
from morphogen.continua.meshes import tensor_mesh
from morphogen.continua.problem import GeneralizedProblem
from morphogen.mesh.triangles import TriMesh, rectangle_mesh

SOFT = CauchyElasticity.isotropic(1.0, 0.5)
HARD = CauchyElasticity.isotropic(10.0, 5.0)


def _laminate(n, soft_centre=True):
    """A cell of two layers normal to y, the soft one ``|y - 1/2| < 1/4`` (or the hard
    one)."""
    mesh = rectangle_mesh((0, 0), (2.0 / n, 1.0), (2, n), order=2, periodic=True)
    yc = mesh.nodes[mesh.elements[:, :3]].mean(axis=1)[:, 1]
    inside = np.abs(yc - 0.5) < 0.25
    mesh.phase[:] = np.where(inside == soft_centre, 0, 1)
    return mesh


def _inclusion(n, radius=0.3):
    """A square cell with a central inclusion (phase 1) of elements whose centroid lies in
    the disc."""
    mesh = rectangle_mesh((0, 0), (1, 1), (n, n), order=2, periodic=True)
    c = mesh.nodes[mesh.elements[:, :3]].mean(axis=1)
    mesh.phase[:] = (np.linalg.norm(c - 0.5, axis=1) < radius).astype(mesh.phase.dtype)
    return mesh


def test_a_homogeneous_cell_has_no_strain_gradient_moduli():
    t = strain_gradient(rectangle_mesh((0, 0), (1, 1), (4, 4), order=2, periodic=True), SOFT)
    assert np.abs(t.gradient).max() < 1e-12 and np.abs(t.coupling).max() < 1e-12
    assert np.allclose(t.stiffness, SOFT.stiffness[np.ix_([0, 1, 5], [0, 1, 5])])


@pytest.mark.parametrize("soft_centre", [True, False])
def test_laminate_strain_gradient_closed_form(soft_centre):
    """Along the normal of a laminate, ``A = (M^h)² <y²/M> - M^h <y²>`` (``M = λ + 2μ``):
    negative when the soft layer is at the centre of the cell, positive at its edges."""
    t = strain_gradient(_laminate(8, soft_centre), {0: SOFT, 1: HARD})
    m_soft, m_hard = 2.0, 20.0
    mh = 1.0 / (0.5 / m_soft + 0.5 / m_hard)
    inner, outer = 2 * 0.25**3 / 3, 2 * (0.5**3 - 0.25**3) / 3  # integrals of y²
    centre, edge = (m_soft, m_hard) if soft_centre else (m_hard, m_soft)
    exact = mh**2 * (inner / centre + outer / edge) - mh / 12.0
    assert np.isclose(t.gradient[3, 3], exact, rtol=1e-9)  # K222
    assert np.sign(exact) == (-1 if soft_centre else 1)
    assert np.isclose(t.stiffness[1, 1], mh, rtol=1e-12)
    assert np.abs(t.coupling).max() < 1e-10  # centred on a centre of symmetry
    # the origin of the moments does not matter in a centrosymmetric cell; the cell does
    # (the two cells describe the same laminate)
    shifted = strain_gradient(_laminate(8, soft_centre), {0: SOFT, 1: HARD}, origin=(0.0, 0.75))
    assert np.allclose(shifted.gradient, t.gradient, atol=1e-12)
    assert np.abs(shifted.coupling).max() < 1e-10


def test_strain_gradient_of_an_inclusion_cell():
    """A square cell with a stiff inclusion: the strain gradient tensor is symmetric, its
    plane matrix [A] has the symmetries of table 2.3 (the zeros of the square symmetry)
    and its isotropic part is closest to an isotropic law; no coupling."""
    t = strain_gradient(_inclusion(12), {0: SOFT, 1: HARD})
    a = t.gradient
    assert np.allclose(a, a.T)
    table = t.table()
    zeros = [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 4), (3, 5), (4, 5)]
    scale = np.abs(table).max()
    assert all(abs(table[i, j]) < 1e-8 * scale for i, j in zeros)
    assert np.abs(t.coupling).max() < 1e-8 * np.abs(t.stiffness).max()
    coef, distance = t.isotropic_fit()
    assert coef.shape == (5,) and 0.0 <= distance < 1.0


def _triangle(n):
    """A square cell with a stiff triangle (phase 1): a cell with no centre of symmetry."""
    mesh = rectangle_mesh((0, 0), (1, 1), (n, n), order=2, periodic=True)
    c = mesh.nodes[mesh.elements[:, :3]].mean(axis=1)
    inside = (c[:, 0] > 0.2) & (c[:, 1] > 0.2) & (c[:, 0] + c[:, 1] < 1.0)
    mesh.phase[:] = inside.astype(mesh.phase.dtype)
    return mesh


def _renumbered(mesh, seed=0):
    """The same mesh with its nodes in another order, so that the solver holds another
    node."""
    perm = np.random.default_rng(seed).permutation(len(mesh.nodes))
    inverse = np.empty_like(perm)
    inverse[perm] = np.arange(len(perm))
    return TriMesh(mesh.nodes[perm], inverse[mesh.elements], mesh.phase.copy(), mesh.lower,
                   mesh.upper, periodic=True)  # fmt: skip


def test_strain_gradient_does_not_depend_on_the_node_held():
    """The first-order correctors have zero mean: in a cell with no centre of symmetry, the
    coupling and the strain gradient tensor do not depend on the node that the periodic
    solver holds (the numbering of the nodes)."""
    materials = {0: SOFT, 1: HARD}
    mesh = _triangle(10)
    a = strain_gradient(mesh, materials, keep=True)
    b = strain_gradient(_renumbered(mesh), materials)
    assert np.abs(a.coupling).max() > 1e-3 * np.abs(a.stiffness).max()  # not centrosymmetric
    assert np.allclose(b.stiffness, a.stiffness, rtol=1e-10, atol=1e-12)
    assert np.allclose(b.coupling, a.coupling, rtol=1e-8, atol=1e-10 * np.abs(a.coupling).max())
    assert np.allclose(b.gradient, a.gradient, rtol=1e-8, atol=1e-10 * np.abs(a.gradient).max())
    # the correctors kept have zero mean over the cell
    problem = GeneralizedProblem(mesh, materials)
    first = a.correctors["first"]
    means = np.stack([problem.mean_weights(c) for c in range(2)]) @ first
    assert np.abs(means).max() < 1e-12 * np.abs(first).max()


def test_cosserat_cells_tend_to_the_classical_cell():
    """Without couple modulus the microrotation decouples: the Cosserat cell is the
    Cauchy cell of its λ, μ; with it, larger curvature moduli (lengths) stiffen the cell,
    monotonically (a size effect)."""
    mesh = _inclusion(10)
    classical = effective_stiffness(mesh, {0: SOFT, 1: HARD})
    uncoupled = {0: CosseratElasticity(1.0, 0.5, 0.0, 0.0, 0.01, 0.01),
                 1: CosseratElasticity(10.0, 5.0, 0.0, 0.0, 0.1, 0.1)}  # fmt: skip
    free = effective_stiffness(mesh, uncoupled)
    assert np.allclose(free, classical, rtol=1e-10, atol=1e-12)
    shear = []
    for beta in (1e-4, 1e-3, 1e-2, 1e-1):
        laws = {0: CosseratElasticity(1.0, 0.5, 0.5, 0.0, beta, beta),
                1: CosseratElasticity(10.0, 5.0, 5.0, 0.0, 10 * beta, 10 * beta)}  # fmt: skip
        shear.append(effective_stiffness(mesh, laws)[2, 2])
    assert np.all(np.diff(shear) > 0) and shear[0] > classical[2, 2]


def test_micromorphic_and_second_gradient_cells():
    """The effective stiffness of a homogeneous cell is that of its Cauchy part, whatever
    the theory; heterogeneous second gradient and micromorphic cells are stiffer than
    their Cauchy counterparts."""
    mesh = _inclusion(8)
    plain = effective_stiffness(rectangle_mesh((0, 0), (1, 1), (4, 4), order=2, periodic=True),
                                SecondGradientElasticity(1.0, 0.5, a4=0.05))  # fmt: skip
    assert np.allclose(plain, SOFT.stiffness[np.ix_([0, 1, 5], [0, 1, 5])], rtol=1e-10)
    classical = effective_stiffness(mesh, {0: SOFT, 1: HARD})
    sg = effective_stiffness(mesh, {0: SecondGradientElasticity(1.0, 0.5, a4=0.01),
                                    1: SecondGradientElasticity(10.0, 5.0, a4=0.1)})  # fmt: skip
    assert np.all(np.diag(sg) > np.diag(classical) * (1 + 1e-4))
    mm = effective_stiffness(
        mesh,
        {
            0: MicromorphicElasticity.simplified(1.0, 0.5, 1.0, 1.0, 1.0, 0.001, 0.01),
            1: MicromorphicElasticity.simplified(10.0, 5.0, 10.0, 10.0, 10.0, 0.01, 0.1),
        },
    )
    assert np.all(np.diag(mm) > np.diag(classical) * (1 - 1e-9))


def test_effective_stiffness_is_that_of_the_classical_plane_solver():
    """The Cauchy cell of the continua is the cell of morphogen.homogenization.plane."""
    from morphogen.homogenization.apparent import stiffness_tensor
    from morphogen.homogenization.materials import Material
    from morphogen.homogenization.plane import PlaneElasticProblem

    mesh = _inclusion(10)
    mine = effective_stiffness(mesh, {0: SOFT, 1: HARD})
    mats = {0: Material.from_moduli(bulk=1.0 + 2 * 0.5 / 3, shear=0.5),
            1: Material.from_moduli(bulk=10.0 + 2 * 5.0 / 3, shear=5.0)}  # fmt: skip
    theirs = stiffness_tensor(PlaneElasticProblem(mesh, mats, "periodic", plane="strain"))[0]
    assert np.allclose(mine, theirs[np.ix_([0, 1, 5], [0, 1, 5])], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("method", ["periodic", "asymptotic"])
def test_generalized_cell_of_a_homogeneous_medium(method):
    """A homogeneous cell gives back its law, but for the curvature moduli of the periodic
    scheme: a microrotation linear across the cell rotates relative to a periodic
    displacement, an energy that grows as the square of the size of the cell when it is
    small against the material lengths (the analogue of the quadratic conditions of the
    strain gradient)."""
    law = CosseratElasticity(1.0, 0.7, 0.3, 0.1, 0.02, 0.01)
    extra = []
    for size in (0.5, 0.25):
        mesh = rectangle_mesh((0, 0), (size, size), (3, 3), order=2, periodic=True)
        eff = generalized_cell(mesh, law, method=method)
        gap = eff.primary - law.primary_matrix(2)
        assert np.abs(gap[:5]).max() < 1e-12 and np.abs(gap[:, :5]).max() < 1e-12
        extra.append(gap[5, 5])
    if method == "asymptotic":
        assert max(abs(e) for e in extra) < 1e-12
    else:
        assert extra[0] > 0 and 3.5 < extra[0] / extra[1] < 4.0 + 1e-9
    law_m = MicromorphicElasticity.simplified(1.0, 0.5, 1.0, 1.0, 0.5, 0.01, 0.02)
    mesh = rectangle_mesh((0, 0), (1, 1), (3, 3), order=2, periodic=True)
    gap = generalized_cell(mesh, law_m, method=method).primary - law_m.primary_matrix(2)
    head = 4 + 4  # (∇U, χ̄): exact in both schemes
    assert np.abs(gap[:head, :head]).max() < 1e-12


def test_cosserat_laminate_curvature_moduli():
    """Layers normal to y: the curvature moduli of the asymptotic scheme are the arithmetic
    mean of β + γ along the layers and the harmonic one across them; the periodic scheme
    adds the first moments of the force stresses."""
    mesh = _laminate(8)
    a = CosseratElasticity(1.0, 0.5, 0.5, 0.0, 0.01, 0.01)
    b = CosseratElasticity(10.0, 5.0, 5.0, 0.0, 0.2, 0.2)
    eff = generalized_cell(mesh, {0: a, 1: b}, method="asymptotic").cosserat_moduli()
    assert np.isclose(eff["C3131"], 0.5 * (0.02 + 0.4), rtol=1e-12)
    assert np.isclose(eff["C3232"], 1.0 / (0.5 / 0.02 + 0.5 / 0.4), rtol=1e-12)
    periodic = generalized_cell(mesh, {0: a, 1: b}, method="periodic")
    h = periodic.primary
    head = 5  # (u1,1 u1,2 u2,1 u2,2 Phi3) against the gradients (Phi3,1 Phi3,2)
    assert np.abs(h[:head, head:]).max() < 1e-10 * np.abs(h).max()  # centrosymmetric


def test_the_cell_of_forest_dendievel_and_canova():
    """The plane cell of their section 4.1 (square inclusions, f = 60 %): the curvature
    modulus of the asymptotic scheme is their C3131 = 88 810 MPa mm²; the two schemes
    agree on the force-stress moduli (their published ones, 8 to 9 % lower for the
    symmetric part and with a smaller couple modulus, are not reproduced: their mesh and
    the microrotation held at one node may explain it)."""

    def lame(e, nu):
        return e * nu / ((1 + nu) * (1 - 2 * nu)), e / (2 * (1 + nu))

    li, mi = lame(600000.0, 0.4)
    lm, mm = lame(40000.0, 0.3)
    inclusion = CosseratElasticity(li, mi, 200000.0, 0.0, mi * 0.36, mi * 0.36)
    matrix = CosseratElasticity(lm, mm, 10000.0, 0.0, mm * 1.44, mm * 1.44)
    half = 0.5 * np.sqrt(0.6)
    xs = np.concatenate([np.linspace(-0.5, -half, 9)[:-1], np.linspace(-half, half, 25)[:-1],
                         np.linspace(half, 0.5, 9)])  # fmt: skip
    mesh = tensor_mesh(xs, xs, lambda c: (np.abs(c) < half).all(axis=1).astype(int))
    asym = generalized_cell(mesh, {0: matrix, 1: inclusion}, method="asymptotic").cosserat_moduli()
    per = generalized_cell(mesh, {0: matrix, 1: inclusion}, method="periodic").cosserat_moduli()
    assert np.isclose(asym["C3131"], 88810.0, rtol=1e-3)
    for key in ("D1111", "D1122", "D1212", "D1221"):
        assert np.isclose(asym[key], per[key], rtol=2e-2)
    assert np.isclose(asym["D1212"] + asym["D1221"], per["D1212"] + per["D1221"], rtol=2e-3)
