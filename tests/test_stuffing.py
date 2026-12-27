"""Isosurface stuffing (:mod:`morphogen.mesh.stuffing`, docs/theory.md §348): meshes of two
phases without MMG, conforming, filling the box, their periodic faces matching, the dihedral
angles of the elements off the faces of the box within the bounds that Labelle and Shewchuk
(2007, Table 1) prove for any surface, the volume of a sphere converging at second order
(and closely with curved elements)."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.domain import Domain
from morphogen.mesh.stuffing import ALPHAS, BOUNDS, dihedral_angles, stuffed_mesh
from morphogen.mesh.tetra import TET_FACES
from morphogen.models.base import Microstructure
from morphogen.models.implicit_particles import ImplicitParticleStructure, ImplicitShape


class _Field(Microstructure):
    """A structure of a function of one's own (phase 1 where it is negative)."""

    kind = "test_field"

    def __init__(self, domain, function):
        super().__init__(domain)
        self.function = function

    def level_set_at(self, points, reach=np.inf):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        return np.clip(self.function(points), -reach, reach)

    def voxelize(self, shape=None, *, voxel_size=None, grid=None, supersampling=1):
        raise NotImplementedError

    def _geometry(self):
        return {}

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        raise NotImplementedError


def _off_the_box(mesh, size):
    """The angles of the elements none of whose nodes lies within a cube of the faces of the
    box (the pieces of the tetrahedra of the lattice that touch them left out)."""
    x = mesh.nodes[mesh.elements[:, :4]]
    near = np.zeros(mesh.n_elements, dtype=bool)
    for d in range(3):
        near |= np.any((x[:, :, d] - mesh.lower[d] < 1.01 * size)
                       | (mesh.upper[d] - x[:, :, d] < 1.01 * size), axis=1)  # fmt: skip
    return dihedral_angles(mesh)[~near]


def _within(angles, sides):
    low, high = BOUNDS[sides]
    return bool(angles.min() >= low - 1e-6 and angles.max() <= high + 1e-6)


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
        assert _within(dihedral_angles(mesh), "double")  # the sphere keeps off the box
        assert _faces(mesh) == (0, 0)
        assert mesh.matching_faces()
        assert mesh.metadata["mesher"] == "isosurface stuffing" and mesh.metadata["warped"] > 0
        assert mesh.metadata["sides"] == "double"
        assert mesh.metadata["alpha"] == list(ALPHAS["double"])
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
    assert mesh.metadata["held_back"] > 0  # cut points held back off the faces
    solid = stuffed_mesh(micro, size=0.1, phases=[1])
    assert set(np.unique(solid.phase)) == {1} and solid.metadata["sides"] == "single"
    assert solid.matching_faces()
    alike = stuffed_mesh(micro, size=0.1, phases=[1], sides="double")
    assert alike.volumes().sum() == pytest.approx(mesh.volumes()[mesh.phase == 1].sum())


def test_the_bounds_of_the_paper():
    """Planes, spheres and thin slabs at random, and a gyroid sheet: the angles of the
    elements off the faces of the box within the paper's bounds, for both sides (both
    phases) and for one."""
    rng = np.random.default_rng(0)
    box = Domain.cube(1.0, periodic=False)
    checked = 0
    for trial in range(9):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        c = rng.uniform(0.3, 0.7)
        if trial % 3 == 0:

            def function(x, n=n, c=c):
                return x @ n - c
        elif trial % 3 == 1:
            centre, radius = rng.uniform(0.35, 0.65, 3), rng.uniform(0.15, 0.3)

            def function(x, centre=centre, radius=radius):
                return np.linalg.norm(x - centre, axis=1) - radius
        else:
            width = rng.uniform(0.03, 0.15)

            def function(x, n=n, c=c, width=width):
                return np.abs(x @ n - c) - width

        micro = _Field(box, function)
        for phases, sides in (("all", "double"), ([1], "single")):
            mesh = stuffed_mesh(micro, size=1 / 12, phases=phases)
            angles = _off_the_box(mesh, 1 / 12)
            checked += len(angles)
            assert _within(angles, sides) if len(angles) else True
    assert checked > 50_000
    model = mg.models.TPMS(surface="gyroid", variant="sheet", cell_size=1.0, level=0.45,
                           volume_fraction=None)  # fmt: skip
    gyroid = model.generate(Domain.cube(1.0))
    mesh = stuffed_mesh(gyroid, size=0.05)
    assert _within(_off_the_box(mesh, 0.05), "double")
    assert _faces(mesh) == (0, 0) and mesh.matching_faces()
    assert mesh.metadata["surface_conflicts"] == 0


def test_errors():
    micro = _sphere([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="order"):
        stuffed_mesh(micro, size=0.2, order=3)
    with pytest.raises(ValueError, match="phases"):
        stuffed_mesh(micro, size=0.2, phases=[2])
    with pytest.raises(ValueError, match="sides"):
        stuffed_mesh(micro, size=0.2, sides="both")
