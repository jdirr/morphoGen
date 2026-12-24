"""Isosurface stuffing (:mod:`morphogen.mesh.stuffing`, docs/theory.md §348): meshes of two
phases without MMG, conforming, filling the box, their periodic faces matching, their
dihedral angles within the bounds of Labelle and Shewchuk, the volume of a sphere converging
at second order (and closely with curved elements)."""

import numpy as np
import pytest

from morphogen.domain import Domain
from morphogen.mesh.stuffing import dihedral_angles, stuffed_mesh
from morphogen.mesh.tetra import TET_FACES
from morphogen.models.implicit_particles import ImplicitParticleStructure, ImplicitShape


def _sphere(centre, radius=0.6, periodic=True):
    shape = ImplicitShape.sphere(radius)
    return ImplicitParticleStructure(Domain.cube(2.0, periodic=periodic), shape, [centre],
                                     [np.eye(3)])  # fmt: skip


def _faces(mesh):
    """The faces used by more than two elements, and the free faces that are not on the box."""
    faces = np.sort(mesh.elements[:, :4][:, np.array(TET_FACES)].reshape(-1, 3), axis=1)
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    x = mesh.nodes[unique[counts == 1]]
    on_box = np.zeros(len(x), dtype=bool)
    for d in range(3):
        for plane in (mesh.lower[d], mesh.upper[d]):
            on_box |= np.all(np.abs(x[:, :, d] - plane) < 1e-12, axis=1)
    return int((counts > 2).sum()), int((~on_box).sum())


def test_a_sphere():
    """The volume of the sphere at three sizes, the box filled exactly, the angles, the
    faces."""
    micro = _sphere([1.0, 1.0, 1.0])
    exact = 4.0 / 3.0 * np.pi * 0.6**3
    errors = []
    for size in (0.2, 0.1):
        mesh = stuffed_mesh(micro, size=size)
        volumes = mesh.volumes()
        assert np.all(volumes > 0)
        assert volumes.sum() == pytest.approx(8.0, rel=1e-12)
        errors.append(volumes[mesh.phase == 1].sum() / exact - 1.0)
        angles = dihedral_angles(mesh)
        assert angles.min() > 10.7 and angles.max() < 164.8
        assert _faces(mesh) == (0, 0)
        assert mesh.matching_faces()
        assert mesh.metadata["mesher"] == "isosurface stuffing" and mesh.metadata["warped"] > 0
    assert -0.03 < errors[0] < errors[1] < 0  # inscribed, converging
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.25)
    curved = stuffed_mesh(micro, size=0.1, order=2)
    assert curved.order == 2
    assert curved.volumes()[curved.phase == 1].sum() == pytest.approx(exact, rel=5e-5)


def test_the_faces_of_a_periodic_box():
    """A sphere through the faces of a periodic box (its images on the other side): the box
    keeps its shape, its opposite faces match; phase 1 alone."""
    micro = _sphere([0.15, 1.9, 1.0])
    mesh = stuffed_mesh(micro, size=0.1)
    assert mesh.volumes().sum() == pytest.approx(8.0, rel=1e-12)
    assert _faces(mesh) == (0, 0)
    assert mesh.matching_faces()
    for axis in range(3):
        pairs = mesh.periodic_pairs(axis)
        assert len(pairs) == mesh.face_nodes(axis, 0).size
    exact = 4.0 / 3.0 * np.pi * 0.6**3
    assert mesh.volumes()[mesh.phase == 1].sum() == pytest.approx(exact, rel=0.01)
    solid = stuffed_mesh(micro, size=0.1, phases=[1])
    assert set(np.unique(solid.phase)) == {1}
    assert solid.volumes().sum() == pytest.approx(mesh.volumes()[mesh.phase == 1].sum())


def test_errors():
    micro = _sphere([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="order"):
        stuffed_mesh(micro, size=0.2, order=3)
    with pytest.raises(ValueError, match="phases"):
        stuffed_mesh(micro, size=0.2, phases=[2])
