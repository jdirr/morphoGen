"""Flexoelectricity of second gradient media (morphogen.continua.electric): the enthalpy
and its derivatives, the bent plate (direct and converse effects) and the laminate against
their closed forms, the apparent piezoelectricity of cells of a non-piezoelectric solid
(zero for centrosymmetric cells, reversed with the cell, vanishing as the cell grows)."""

import itertools

import numpy as np
import pytest

from morphogen.continua import GeneralizedProblem
from morphogen.continua.electric import (
    FlexoelectricElasticity,
    PiezoelectricElasticity,
    electromechanical_cell,
    flexoelectric_laminate,
    flexoelectric_plate,
    flexoelectric_tensor,
)
from morphogen.continua.meshes import tensor_mesh
from morphogen.homogenization.materials import isotropic_matrix
from morphogen.mesh.triangles import rectangle_mesh

ISOTROPIC = FlexoelectricElasticity.isotropic(1.0, 1.0, 1.0, 0.3, 0.1, length=0.1)
GENERAL = FlexoelectricElasticity(1.0, 1.0, 1.0, flexoelectric_tensor(0.5, 0.3, 0.1), a1=0.002,
                                  a2=0.003, a3=0.001, a4=0.01, a5=0.002)  # fmt: skip
LAYERS = (FlexoelectricElasticity.isotropic(1.0, 1.0, 1.0, 0.3, 0.1, length=0.05),
          FlexoelectricElasticity.isotropic(3.0, 2.0, 2.0, -0.2, 0.05, length=0.08),
          FlexoelectricElasticity.isotropic(2.0, 0.5, 0.5, 0.1, 0.2, length=0.03))  # fmt: skip
THICKNESSES = (0.3, 0.45, 0.25)


def test_the_enthalpy_and_its_derivatives():
    """``D = κ E + e : ε + f ⋮ K``, ``σ = C : ε - eᵀ E``, ``S = A ⋮ K - fᵀ E`` (``E = -∇V``)."""
    rng = np.random.default_rng(1)
    e_piezo = rng.normal(size=(3, 6))
    law = FlexoelectricElasticity(1.0, 1.0, 2.0, flexoelectric_tensor(0.5, 0.3, 0.1),
                                  a4=0.01, piezo=e_piezo)  # fmt: skip
    eps = rng.normal(size=(3, 3))
    eps = 0.5 * (eps + eps.T)
    k = rng.normal(size=(3, 3, 3))
    k = 0.5 * (k + k.transpose(1, 0, 2))
    field = rng.normal(size=3)
    measures = np.concatenate([eps.ravel(), np.zeros(9), k.ravel(), -field])
    blocks = law.stresses(measures)
    voigt = np.array([eps[0, 0], eps[1, 1], eps[2, 2], 2 * eps[1, 2], 2 * eps[2, 0], 2 * eps[0, 1]])
    f = law.flexo_tensor
    d = 2.0 * field + e_piezo @ voigt + np.einsum("lijk,ijk->l", f, k)
    assert np.allclose(blocks["electric displacement"], d, atol=1e-13)
    stress = law.mechanical.stresses(measures[:-3])["stress"] - np.einsum(
        "lij,l->ij", law.piezo_tensor, field
    )
    assert np.allclose(blocks["stress"], stress, atol=1e-13)
    double = law.mechanical.stresses(measures[:-3])["double stress"] - np.einsum(
        "lijk,l->ijk", f, field
    )
    assert np.allclose(blocks["double stress"], double, atol=1e-13)
    assert np.isclose(f[0, 0, 0, 0], 0.5) and np.isclose(f[1, 0, 0, 1], 0.3)
    iso = FlexoelectricElasticity.isotropic(1, 1, 1, 0.3, 0.1).flexo_tensor  # f11 = f12 + 2 f44
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turned = np.einsum("ai,bj,ck,dl,ijkl->abcd", rotation, rotation, rotation, rotation, iso)
    assert np.allclose(turned, iso, atol=1e-13)


def _plate(law, h, n):
    size = h / n
    mesh = rectangle_mesh((0, -h / 2), (2 * size, h / 2), (2, n), order=2, periodic=True)
    p = GeneralizedProblem(mesh, law)
    y = p.mesh.nodes[:, 1]
    corner = p.space.corner
    faces = (np.flatnonzero(np.isclose(y, -h / 2) & corner),
             np.flatnonzero(np.isclose(y, h / 2) & corner))  # fmt: skip
    return p, faces, 2 * size


def _bending(p, e0, kappa):
    x = p.mesh.nodes
    u = np.column_stack([(e0 - kappa * x[:, 1]) * x[:, 0], 0.5 * kappa * x[:, 0] ** 2])
    return p.space.vector(displacement=u)


@pytest.mark.parametrize("law", [ISOTROPIC, GENERAL], ids=["simplified", "general"])
def test_bent_flexoelectric_plate(law):
    """Cylindrical bending, the elements periodic along the plate: the charge of the
    short-circuited plate, the voltage of the open circuit, the bending stiffness and the
    curvature of the free plate under a voltage (the converse effect) against their closed
    forms; the elements converge at first order (the relaxed strain, free at the faces)."""
    ref = flexoelectric_plate(law, 1.0)
    keys = ("coefficient", "voltage", "stiffness", "curvature")
    errors = []
    for n in (16, 32):
        p, (bottom, top), width = _plate(law, 1.0, n)
        v = 2 + p.space.n_g - 1  # the potential
        short = [(bottom, [v], 0.0), (top, [v], 0.0)]
        bent = p.solve(short, periodic=(0,), macro=_bending(p, 0.0, 1.0))
        charge = bent.reactions[1][0] / width
        open_ = p.solve([(bottom[:1], [v], 0.0)], periodic=(0,), macro=_bending(p, 0.0, 1.0))
        potential = open_.generalized()[:, -1]
        voltage = potential[top].mean() - potential[bottom].mean()
        stretched = p.solve(short, periodic=(0,), macro=_bending(p, 1.0, 0.0)).values
        powered = p.solve([(bottom, [v], 0.0), (top, [v], 1.0)], periodic=(0,)).values
        k = p.stiffness()
        units = (stretched, bent.values)
        q = np.array([[a @ k @ b for b in units] for a in units]) / width
        xi = -np.linalg.solve(q, [a @ k @ powered / width for a in units])
        got = (-charge, voltage, q[1, 1], xi[1])
        errors.append([abs(g / ref[key] - 1) for g, key in zip(got, keys, strict=True)])
        assert abs(xi[0]) < 1e-10  # no stretching
    errors = np.array(errors)
    assert np.all(errors[1] < 2e-3) and np.all(errors[1] < errors[0])
    assert np.isclose(ref["apparent_piezoelectric"], 2 * ref["coefficient"])
    if law is ISOTROPIC:  # one length: the effective coefficient of the beams, f_T - ν' f_L
        assert np.isclose(ref["coefficient"], 0.3 - 0.5 / 3.0)


def _laminate_cell(n, laws=LAYERS):
    edges = np.concatenate([[0.0], np.cumsum(THICKNESSES)])
    ys = np.concatenate([np.linspace(a, b, n + 1)[:-1] for a, b in itertools.pairwise(edges)]
                        + [[1.0]])  # fmt: skip
    xs = np.array([0.0, 1 / (3 * n), 2 / (3 * n)])
    mesh = tensor_mesh(xs, ys, lambda c: np.searchsorted(edges[1:-1], c[:, 1]))
    return electromechanical_cell(mesh, dict(enumerate(laws)))


def test_flexoelectric_laminate_cells():
    """Three layers: the apparent piezoelectricity of the stacking, the stiffness and the
    permittivity of the cell (extrapolated from two meshes, first order) against the
    closed form; reciprocal; none for a centrosymmetric stacking of two materials."""
    ref = flexoelectric_laminate(LAYERS, THICKNESSES)
    assert np.isclose(ref["coupling"], ref["piezoelectric"], rtol=1e-12)  # reciprocity
    coarse, fine = _laminate_cell(16), _laminate_cell(32)
    for key, pick in (("stiffness", lambda c: c.stiffness[1, 1]),
                      ("piezoelectric", lambda c: c.piezoelectric[1, 1]),
                      ("permittivity", lambda c: c.permittivity[1, 1])):  # fmt: skip
        extrapolated = 2 * pick(fine) - pick(coarse)
        assert np.isclose(extrapolated, ref[key], rtol=3e-3)
    # the mirror x -> -x: no polarization along the layers but that of the shear (the
    # shear strain gradients at the interfaces), none across them from the shear
    assert np.abs(fine.piezoelectric[0, :2]).max() < 1e-12 and abs(fine.piezoelectric[1, 2]) < 1e-12
    two = flexoelectric_laminate(LAYERS[:2], (0.4, 0.6))
    assert abs(two["piezoelectric"]) < 1e-14
    cell = _laminate_cell(8, (LAYERS[0], LAYERS[0], LAYERS[2]))
    assert abs(cell.piezoelectric[1, 1]) < 1e-12


def test_apparent_piezoelectricity_vanishes_as_the_cell_grows():
    """The laminate: ``e*`` falls as the inverse of the period (``e* s`` tends to a constant);
    cells of triangular inclusions: piezoelectric, reversed with the triangle, none for a
    centrosymmetric square inclusion, smaller in a larger cell."""
    scaled = [flexoelectric_laminate(LAYERS, s * np.asarray(THICKNESSES))["piezoelectric"] * s
              for s in (64, 128, 256)]  # fmt: skip
    assert (
        np.isclose(scaled[1], scaled[2], rtol=1e-2)
        and abs(scaled[0] - scaled[2]) < abs(scaled[0] - scaled[1]) * 3
    )
    matrix = FlexoelectricElasticity.isotropic(1.0, 1.0, 1.0, 0.05, 0.02, length=0.02)
    inclusion = FlexoelectricElasticity.isotropic(10.0, 10.0, 5.0, 0.0, 0.0, length=0.02)

    def cell(size, shape, flip=False, n=16):
        xs = np.linspace(-size / 2, size / 2, n + 1)

        def phase(c):
            i = np.clip(np.searchsorted(xs, c) - 1, 0, n - 1)
            x, y = (0.5 * (xs[i] + xs[i + 1]) / size).T
            y = -y if flip else y
            if shape == "square":
                return ((np.abs(x) < 0.3) & (np.abs(y) < 0.3)).astype(int)
            base, height = -0.2, 0.6
            return ((y > base) & (y < base + height)
                    & (np.abs(x) < (base + height - y) / np.sqrt(3))).astype(int)  # fmt: skip

        return electromechanical_cell(tensor_mesh(xs, xs, phase), {0: matrix, 1: inclusion})

    up = cell(1.0, "triangle").piezoelectric
    down = cell(1.0, "triangle", flip=True).piezoelectric
    square = cell(1.0, "square").piezoelectric
    assert abs(up[1, 1]) > 1e-3 and np.allclose(down, -up, atol=1e-10 * abs(up).max())
    assert np.abs(square).max() < 1e-10 * abs(up).max()
    assert np.abs(up[0, :2]).max() < 1e-10 and np.abs(up[1, 2]) < 1e-10  # the mirror x -> -x
    assert abs(cell(2.0, "triangle").piezoelectric[1, 1]) < abs(up[1, 1])


def test_a_piezoelectric_cell_gives_back_its_law():
    """A homogeneous cell of a piezoelectric solid: the effective stiffness, piezoelectric
    matrix and permittivity of the law (in plane strain), the conventions of the cells."""
    rng = np.random.default_rng(4)
    e = rng.normal(size=(3, 6))
    kappa = np.diag([2.0, 3.0, 4.0]) + 0.1
    law = PiezoelectricElasticity(isotropic_matrix(1.0, 0.7), e, kappa)
    cell = electromechanical_cell(rectangle_mesh((0, 0), (1, 1), (3, 3), order=2), law)
    plane = [0, 1, 5]
    assert np.allclose(cell.stiffness, isotropic_matrix(1.0, 0.7)[np.ix_(plane, plane)])
    assert np.allclose(cell.piezoelectric, e[:2][:, plane])
    assert np.allclose(cell.permittivity, kappa[:2, :2])
