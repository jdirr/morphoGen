"""Shape sensitivities on conforming meshes (:mod:`morphogen.optimization.shape`,
docs/theory.md §345): the velocity of the nodes of the interfaces, the derivatives of the
homogenized tensors under it against the exact derivatives of a laminate and the finite
differences of the moved mesh, the volume of the Steinmetz solid under an offset of its
cylinders (its sharp edges following both), and a gyroid against the finite differences of
its remeshed levels."""

from __future__ import annotations

import numpy as np
import pytest

import morphogen as mg
from morphogen.domain import Grid
from morphogen.homogenization import Material
from morphogen.homogenization.apparent import conductivity_tensor, stiffness_tensor
from morphogen.homogenization.fe import FEElasticProblem, FEThermalProblem
from morphogen.image import VoxelImage
from morphogen.mesh.conforming import conforming_mesh, has_mmg
from morphogen.mesh.tetra import TetMesh
from morphogen.models.combination import Combined
from morphogen.models.union import PrimitiveUnion
from morphogen.optimization.shape import (
    held_velocity,
    interface_faces,
    parameter_speed,
    shape_velocity,
    tensor_sensitivity,
    volume_sensitivity,
)
from morphogen.primitives import Segments

pytestmark = pytest.mark.skipif(not has_mmg(), reason="MMG (pymmg) is not installed")

K1, K0 = 5.0, 1.0
MATERIALS = {
    1: Material(young=100.0, poisson=0.3, conductivity=K1),
    0: Material(young=10.0, poisson=0.25, conductivity=K0),
}


class Layer:
    """Phase 1 in the layer ``|z - centre| < thickness / 2`` of a periodic box: a periodic
    distance."""

    lipschitz = 1.0

    def __init__(self, domain, centre, thickness):
        self.domain, self.centre, self.thickness = domain, centre, thickness

    def implicit_phases(self):
        return [0, 1]

    def level_set_at(self, points, reach=np.inf):
        length = self.domain.lengths[2]
        z = np.asarray(points)[:, 2]
        return (
            np.abs(np.mod(z - self.centre + length / 2, length) - length / 2) - self.thickness / 2
        )

    def phase_level_sets_at(self, points, reach=np.inf):
        f = self.level_set_at(points)
        return {1: f, 0: -f}

    def level_set(self, shape=None, *, voxel_size=None, grid=None):
        grid = grid or Grid.for_domain(self.domain, shape=shape, voxel_size=voxel_size)
        values = self.level_set_at(grid.center_points()).reshape(grid.shape)
        return VoxelImage(values, spacing=tuple(grid.spacing), origin=tuple(grid.origin))


LENGTH, CENTRE, THICKNESS = 1.0, 0.45, 0.37


def layer() -> Layer:
    return Layer(mg.Domain.cube(LENGTH, periodic=True), CENTRE, THICKNESS)


@pytest.mark.parametrize("order", [1, 2])
def test_laminate_against_its_exact_derivatives(order):
    """Thickening the layer by θ on both sides: the conductivities along and across it,
    ``(k1 h1 + k0 h0) / L`` and ``L / (h1/k1 + h0/k0)``, change at ``2 (k1 - k0) / L`` and
    ``-2 L (1/k1 - 1/k0) / (h1/k1 + h0/k0)^2`` (exactly: plane interfaces are meshed
    exactly), the volume of the layer at ``2 L^2``; the elastic tensor as the finite
    differences of the moved mesh, to round-off."""
    micro = layer()
    mesh = conforming_mesh(micro, size=0.2, order=order)
    thermal = FEThermalProblem(mesh, MATERIALS, bc="periodic")
    velocity = shape_velocity(thermal.mesh, micro)  # an outward offset of phase 1
    k, dk = tensor_sensitivity(thermal, velocity)
    h1, h0 = THICKNESS, LENGTH - THICKNESS
    along = (K1 * h1 + K0 * h0) / LENGTH
    across = LENGTH / (h1 / K1 + h0 / K0)
    assert np.diag(k) == pytest.approx([along, along, across], rel=1e-5)
    d_along = 2.0 * (K1 - K0) / LENGTH
    d_across = -2.0 * LENGTH * (1 / K1 - 1 / K0) / (h1 / K1 + h0 / K0) ** 2
    assert np.diag(dk) == pytest.approx([d_along, d_along, d_across], rel=1e-5)
    assert np.abs(dk - np.diag(np.diag(dk))).max() < 1e-6
    assert volume_sensitivity(thermal.mesh, velocity, phases=[1]) == pytest.approx(2.0, rel=1e-6)
    elastic = FEElasticProblem(mesh, MATERIALS, bc="periodic")
    v = held_velocity(elastic.mesh, shape_velocity(elastic.mesh, micro), "periodic")
    _, dc = tensor_sensitivity(elastic, v)
    step = 1e-4

    def moved(sign):
        m = elastic.mesh
        nodes = m.nodes + sign * step * v
        return stiffness_tensor(FEElasticProblem(TetMesh(nodes, m.elements, m.phase, m.lower,
                                                         m.upper, m.periodic), MATERIALS,
                                                 bc="periodic"))[0]  # fmt: skip

    differences = (moved(1.0) - moved(-1.0)) / (2.0 * step)
    assert np.abs(dc - differences).max() < 1e-6 * np.abs(dc).max()


def test_velocity_and_its_options():
    """The faces of the interfaces and their leaf; a speed by leaf, its errors; the nodes of
    the faces of the box held by kinematic conditions, sliding with their images under
    periodic ones; a parameter by the finite differences of the structure (the thickness
    of the layer: ``∂f/∂h = -1/2``)."""
    micro = layer()
    mesh = conforming_mesh(micro, size=0.25)
    faces, leaves, names = interface_faces(mesh)
    assert names == ("",) and len(faces) > 10 and not leaves.any()
    centres = mesh.nodes[faces].mean(axis=1)
    assert np.abs(micro.level_set_at(centres)).max() < 1e-9  # on the two planes
    v = shape_velocity(mesh, micro)
    moving = np.abs(v).sum(axis=1) > 0
    assert np.allclose(np.abs(v[moving, 2]), 1.0) and np.allclose(v[moving, :2], 0.0)
    assert np.allclose(shape_velocity(mesh, micro, {"": -2.0}), 2.0 * v)
    with pytest.raises(ValueError, match="not leaves"):
        shape_velocity(mesh, micro, {"shell": -1.0})
    held = held_velocity(mesh, v, "kubc")
    on_box = mesh.boundary_nodes()
    assert np.all(held[on_box] == 0.0)
    slid = held_velocity(mesh, v, "periodic")
    tol = mesh.tolerance()
    on_x = np.abs(mesh.nodes[:, 0] - mesh.lower[0]) <= tol
    assert np.all(slid[on_x, 0] == 0.0) and np.abs(slid[on_x, 2]).max() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="periodic or kinematic"):
        held_velocity(mesh, v, "subc")

    def structure(h):
        return Layer(micro.domain, CENTRE, h)

    speed = parameter_speed(structure, THICKNESS, 1e-3)
    assert np.allclose(speed(centres, 0), -0.5)
    problem = FEThermalProblem(mesh, MATERIALS, bc="periodic")
    with pytest.raises(ValueError, match="a row per node"):
        tensor_sensitivity(problem, v[:-1])
    with pytest.raises(ValueError, match="periodic or kinematic"):
        tensor_sensitivity(FEThermalProblem(mesh, MATERIALS, bc="subc"), v)


def test_steinmetz_solid_under_an_offset():
    """The volume of the Steinmetz solid, ``16 R^3 / 3``, grows at ``16 R^2`` as both
    cylinders swell (the discrete area of its mesh, within 0.3 %); one cylinder alone moves
    the sharp edges along the other: the nodes of the edges move at the unit normal speed
    of the first and slide on the second."""
    domain = mg.Domain(size=(3.0, 3.0, 3.0), origin=(-1.5, -1.5, -1.5), periodic=False)

    def cylinder(axis):
        a = np.zeros(3)
        a[axis] = 5.0
        return PrimitiveUnion(domain, segments=Segments(-a[None], a[None], np.array([1.0]), False))

    micro = Combined(domain, "intersection", [cylinder(0), cylinder(1)], None)
    mesh = conforming_mesh(micro, size=0.25, phases="solid")
    assert volume_sensitivity(mesh, shape_velocity(mesh, micro)) == pytest.approx(16.0, rel=3e-3)
    v = shape_velocity(mesh, micro, {"c0": -1.0})
    nodes = np.unique(mesh.sharp)
    x, w = mesh.nodes[nodes], v[nodes]
    n0 = np.stack([np.zeros(len(x)), x[:, 1], x[:, 2]], axis=1)
    n1 = np.stack([x[:, 0], np.zeros(len(x)), x[:, 2]], axis=1)
    n0 /= np.linalg.norm(n0, axis=1)[:, None]
    n1 /= np.linalg.norm(n1, axis=1)[:, None]
    assert np.median(np.einsum("ij,ij->i", n0, w)) == pytest.approx(1.0, abs=0.01)
    assert np.median(np.abs(np.einsum("ij,ij->i", n1, w))) < 0.03


@pytest.mark.slow
def test_gyroid_against_its_remeshed_levels():
    """The level of a gyroid sheet (curved 10-node elements of 0.1): the derivatives of its
    volume, conductivity and bulk and shear moduli against the centred differences of meshes
    made afresh at ``t ± 0.01``, within 0.6 % (theory §345: 0.15, 0.3, 0.3 and 0.1 %)."""
    mat = {1: Material(young=1.0, poisson=0.3, conductivity=1.0)}

    def gyroid(t):
        model = mg.models.TPMS(surface="gyroid", variant="sheet", cell_size=1.0, level=t,
                               volume_fraction=None)  # fmt: skip
        return model.generate(mg.Domain.cube(1.0, periodic=True))

    def solved(t):
        micro = gyroid(t)
        mesh = conforming_mesh(micro, size=0.1, phases="solid", order=2)
        return (
            micro,
            mesh,
            FEThermalProblem(mesh, mat, bc="periodic"),
            FEElasticProblem(mesh, mat, bc="periodic"),
        )

    t0, d = 0.45, 0.01
    micro, _, thermal, elastic = solved(t0)
    speed = parameter_speed(gyroid, t0, 1e-4)
    v = shape_velocity(thermal.mesh, micro, speed)
    _, dk = tensor_sensitivity(thermal, v)
    _, dc = tensor_sensitivity(elastic, shape_velocity(elastic.mesh, micro, speed))
    dvol = volume_sensitivity(thermal.mesh, v)
    ends = [solved(t0 + s * d) for s in (1.0, -1.0)]
    vol = [float(np.abs(e[1].volumes()).sum()) for e in ends]
    k = [np.trace(conductivity_tensor(e[2])[0]) / 3 for e in ends]
    c = [stiffness_tensor(e[3])[0] for e in ends]
    assert dvol == pytest.approx((vol[0] - vol[1]) / (2 * d), rel=6e-3)
    assert np.trace(dk) / 3 == pytest.approx((k[0] - k[1]) / (2 * d), rel=6e-3)
    bulk = [x[:3, :3].sum() / 9 for x in c]
    assert dc[:3, :3].sum() / 9 == pytest.approx((bulk[0] - bulk[1]) / (2 * d), rel=6e-3)
    assert dc[3, 3] == pytest.approx((c[0][3, 3] - c[1][3, 3]) / (2 * d), rel=6e-3)
