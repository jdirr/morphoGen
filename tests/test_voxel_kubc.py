"""Kinematic conditions on voxel images: the projected FFT solver against the same elements
assembled with their faces displaced, closed forms, and the order of the conditions."""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from morphogen.homogenization import VOID, FFTElasticProblem, FFTThermalProblem, Loading, Material
from morphogen.homogenization.apparent import conductivity_tensor, stiffness_tensor
from morphogen.homogenization.kernels import CORNERS
from morphogen.homogenization.voxel_kubc import KinematicElasticProblem, KinematicThermalProblem
from morphogen.image import VoxelImage

MATS = {0: Material(1.0, 0.3, conductivity=1.0), 1: Material(20.0, 0.2, conductivity=8.0)}


def _image(shape=(5, 4, 6), seed=0, spacing=(1.0, 1.2, 0.9)):
    data = (np.random.default_rng(seed).random(shape) < 0.5).astype(np.uint8)
    return VoxelImage(data, spacing=spacing)


def _assembled(problem, nd):
    """The tensor of the energies of the elements assembled on all the nodes of the box, the
    displacements of those of its faces imposed."""
    shape = np.array(problem.shape)
    h = np.array(problem.image.spacing)
    nodes = np.stack(np.meshgrid(*[np.arange(n + 1) for n in shape], indexing="ij"), -1)
    nodes = nodes.reshape(-1, 3)
    strides = np.array([(shape[1] + 1) * (shape[2] + 1), shape[2] + 1, 1])
    voxels = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1).reshape(-1, 3)
    corners = (voxels[:, None, :] + np.asarray(CORNERS)[None]) @ strides
    dofs = (nd * corners[..., None] + np.arange(nd)).reshape(len(voxels), -1)
    size = dofs.shape[1]
    values = problem.element_matrices[problem.mat.reshape(-1)]
    rows, cols = np.repeat(dofs, size, axis=1), np.tile(dofs, (1, size))
    k = sp.csr_matrix((values.ravel(), (rows.ravel(), cols.ravel())), shape=(nd * len(nodes),) * 2)
    x = nodes * h
    if nd == 1:
        u = x.copy()
    else:
        u = np.zeros((3 * len(nodes), 6))
        for q, (a, b) in enumerate([(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]):
            e = np.zeros((3, 3))
            e[a, b] += 0.5
            e[b, a] += 0.5
            u[:, q] = (x @ e).ravel()
    inside = np.repeat(np.all((nodes > 0) & (nodes < shape), axis=1), nd)
    u[inside] = sla.spsolve(k[inside][:, inside].tocsc(), -(k[inside][:, ~inside] @ u[~inside]))
    return u.T @ (k @ u) / np.prod(shape * h)


def test_elasticity_is_that_of_the_assembled_elements():
    problem = KinematicElasticProblem(_image(), MATS, tol=1e-11)
    c, solutions = stiffness_tensor(problem)
    assert problem.bc == "kubc" and solutions[0].bc == "kubc"
    np.testing.assert_allclose(c, _assembled(problem, 3), rtol=0, atol=1e-9 * np.abs(c).max())


def test_conduction_is_that_of_the_assembled_elements():
    problem = KinematicThermalProblem(_image(seed=1), MATS, tol=1e-11)
    k, _ = conductivity_tensor(problem)
    np.testing.assert_allclose(k, _assembled(problem, 1), rtol=0, atol=1e-9 * np.abs(k).max())


def test_kinematic_conditions_bound_the_periodic_ones_from_above():
    image = _image((8, 8, 8), seed=2)
    c, _ = stiffness_tensor(KinematicElasticProblem(image, MATS, tol=1e-10))
    p, _ = stiffness_tensor(FFTElasticProblem(image, MATS, tol=1e-10))
    assert np.linalg.eigvalsh(c - p)[0] > 1e-3
    k, _ = conductivity_tensor(KinematicThermalProblem(image, MATS, tol=1e-10))
    q, _ = conductivity_tensor(FFTThermalProblem(image, MATS, tol=1e-10))
    assert np.linalg.eigvalsh(k - q)[0] > 1e-3


def test_a_homogeneous_box_keeps_its_stiffness_and_the_faces_their_displacement():
    image = VoxelImage(np.ones((4, 4, 4), dtype=np.uint8))
    c, _ = stiffness_tensor(KinematicElasticProblem(image, {1: MATS[1]}))
    np.testing.assert_allclose(c, MATS[1].matrix("elastic"), rtol=1e-12, atol=1e-12)
    problem = KinematicElasticProblem(_image(), MATS)
    w = problem.fluctuation([0.01, 0, 0, 0, 0, 0.02])
    assert np.abs(w).max() > 0
    assert not w[0].any() and not w[:, 0].any() and not w[:, :, 0].any()


def test_a_planar_image_is_invariant_along_its_thickness():
    """One voxel across: the column of the same voxels repeated, with its faces across the
    thickness periodic; layers along x under a gradient along z conduct in parallel."""
    data = np.zeros((6, 6, 1), dtype=np.uint8)
    data[3:] = 1
    k, _ = conductivity_tensor(KinematicThermalProblem(VoxelImage(data), MATS, tol=1e-12))
    assert k[2, 2] == pytest.approx(0.5 * (1.0 + 8.0), rel=1e-12)
    assert k[1, 1] == pytest.approx(4.5, rel=1e-10)  # the affine field is the solution
    assert k[0, 0] > 1.0 / (0.5 / 1.0 + 0.5 / 8.0)


def test_mixed_loadings_and_voids():
    """A tension along x with the other stresses free, from the strains of the faces, is that
    of the compliance of the apparent stiffness; a void image bears nothing."""
    data = (np.random.default_rng(3).random((6, 6, 6)) < 0.8).astype(np.uint8)
    mats = {0: VOID, 1: Material(1.0, 0.3)}
    problem = KinematicElasticProblem(VoxelImage(data), mats, tol=1e-11)
    c, _ = stiffness_tensor(problem)
    solution = problem.solve(Loading.uniaxial(0, stress=1.0))
    assert solution.strain[0, 0] == pytest.approx(np.linalg.inv(c)[0, 0], rel=1e-8)
    empty = KinematicElasticProblem(VoxelImage(np.zeros((3, 3, 3), dtype=np.uint8)), mats)
    assert not stiffness_tensor(empty)[0].any()
