"""Quantities compared with their own scale: small numbers (lengths of a micrometre or a
nanometre in metres, moduli in another unit) give the results of those of about 1."""

import numpy as np
import pytest

from morphogen.domain import Domain
from morphogen.fracture import lefm
from morphogen.fracture.mixed import KinkedCrack
from morphogen.homogenization.acoustics import panel_transmission
from morphogen.homogenization.bounds import cubic_shear_bounds, levin_expansion
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.interop.arrays import spectral_grid
from morphogen.io.vtk import write_vti
from morphogen.kernels.collective import stealthy_wave_vectors
from morphogen.lattices import lattice_structure
from morphogen.lattices.hierarchy import LatticeBeam, nested_lattice
from morphogen.mesh.tetra import TetMesh
from morphogen.models.image import ImageModel
from morphogen.models.particles import ellipsoid_area
from morphogen.morphology.reconstruction import descriptors_of_image


def test_the_area_of_a_small_ellipsoid():
    area = ellipsoid_area([5.0, 2.0], [2.0, 2.0], [1.0, 2.0])
    small = ellipsoid_area([5e-9, 2e-9], [2e-9, 2e-9], [1e-9, 2e-9])
    np.testing.assert_allclose(small, 1e-18 * area, rtol=1e-12)


@pytest.mark.parametrize(("n", "chi"), [(55, 0.37), (125, 0.45), (230, 0.37)])
def test_the_shells_of_wave_vectors_are_complete_in_any_box(n, chi):
    def indices(edge):
        k = stealthy_wave_vectors(n, [edge] * 3, chi) * edge / (2.0 * np.pi)
        return sorted(map(tuple, np.round(k).astype(int).tolist()))

    expected = indices(1.0)
    for edge in (1e-9, 1e-6, 1e-5, 1e6):
        assert indices(edge) == expected


def test_the_sections_of_a_small_image_give_the_same_descriptors():
    data = np.random.default_rng(3).random((12, 12, 1)) < 0.4

    def target(h):
        image = VoxelImage(data.astype(np.uint8), (h, h, h), periodic=True)
        return descriptors_of_image(image, (12, 12, 12), (h, h, h), max_lag=4 * h)

    ours, small = target(1.0), target(1e-9)
    assert np.array_equal(small.mask, ours.mask)
    np.testing.assert_allclose(small.two_point, ours.two_point, atol=1e-12)


def test_the_struts_of_a_small_lattice_keep_their_beams():
    def total(scale):
        s = lattice_structure((1, 1, 1), scale, ("octet",), 0.02 * scale)
        s.nodes = s.nodes * np.array([1.0, 1.02, 1.05])  # struts of three close lengths
        frame = nested_lattice(s, LatticeBeam("cubic", cells=4, radius=0.1))
        p, q = frame.nodes[frame.struts[:, 0]], frame.nodes[frame.struts[:, 1]]
        return np.linalg.norm(q - p, axis=1).sum() / scale

    assert total(1e-8) == pytest.approx(total(1.0), rel=1e-9)


def test_a_thin_film_of_two_stiffnesses_is_not_isotropic():
    """Turned by a quarter of a turn, it lets the same diffuse field through."""
    along = 1e-8 * np.array([[1.0, 0.1, 0.0], [0.1, 0.02, 0.0], [0.0, 0.0, 0.03]])
    across = along[np.ix_([1, 0, 2], [1, 0, 2])]
    f = [1e6, 3e6]
    a, b = (panel_transmission(f, mass=4e-3, bending=d, loss=0.02, incidence="diffuse")["loss"]
            for d in (along, across))  # fmt: skip
    np.testing.assert_allclose(a, b, rtol=1e-9)


def test_the_bounds_do_not_depend_on_the_unit_of_the_moduli():
    low, high = cubic_shear_bounds(168.0, 121.0, 75.0)  # copper (GPa)
    small = cubic_shear_bounds(168e-10, 121e-10, 75e-10)
    assert small == pytest.approx((1e-10 * low, 1e-10 * high), rel=1e-12, abs=0.0)
    assert low < 0.95 * high

    def expansion(unit):
        a = Material(young=70.0 * unit, poisson=0.3, expansion=2.3e-5)
        b = Material(young=400.0 * unit, poisson=0.2, expansion=4e-6)
        return levin_expansion([0.7, 0.3], [a, b], 90.0 * unit)

    assert expansion(1e-10) == pytest.approx(expansion(1.0), rel=1e-12)


def test_two_small_grids_are_not_one(tmp_path):
    data = np.zeros((4, 4, 4), np.uint8)
    ref = VoxelImage(data, (2e-9,) * 3, name="phase")
    same = VoxelImage(data, (2e-9 * (1 + 1e-9),) * 3, (1e-16, 0.0, 0.0), name="same")
    write_vti(tmp_path / "same.vti", [ref, same])
    for other in (VoxelImage(data, (5e-9,) * 3, name="other"),
                  VoxelImage(data, (2e-9,) * 3, (2e-9, 0.0, 0.0), name="other")):  # fmt: skip
        with pytest.raises(ValueError, match="same grid"):
            write_vti(tmp_path / "two.vti", [ref, other])


def test_the_mesh_of_the_phases_is_that_of_the_box_of_the_crack():
    corners = 1e-9 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    phases = TetMesh(corners, np.array([[0, 1, 2, 3]]), np.zeros(1, int), (0,) * 3, (1e-9,) * 3)
    crack = KinkedCrack(((0.0, 1e-9, 0.0), (5e-10, 1e-9, 0.0)))
    with pytest.raises(ValueError, match="not that of the box"):
        lefm.crack_mesh((0.0, 0.0, 0.0), (2e-9,) * 3, crack, 1e-9, morphology=phases)


def test_the_voxels_of_a_spectral_solver_are_cubic_at_any_scale():
    data = np.zeros((4, 4, 4), np.uint8)
    cube = VoxelImage(data, (2e-9,) * 3, periodic=True)
    assert spectral_grid(cube)["domain_extent"] == pytest.approx(8e-9, rel=1e-12)
    with pytest.raises(ValueError, match="cubic"):
        spectral_grid(VoxelImage(data, (2e-9, 2e-9, 3e-9), periodic=True))


def test_a_periodic_domain_takes_the_whole_of_a_small_image(tmp_path):
    data = np.random.default_rng(1).integers(0, 2, (10, 10, 10)).astype(np.uint8)
    np.save(tmp_path / "image.npy", data)
    model = ImageModel(file=str(tmp_path / "image.npy"), spacing=1e-7)
    whole = model.generate(Domain(size=(1e-6,) * 3), seed=0)
    assert np.array_equal(whole.voxelize(shape=(10, 10, 10)).data, data)
    with pytest.raises(ValueError, match="whole image"):
        model.generate(Domain(size=(1e-6, 1e-6, 0.995e-6)), seed=0)
