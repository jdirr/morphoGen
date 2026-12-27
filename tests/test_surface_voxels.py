"""A closed surface on voxels (``SurfaceMesh.voxelize``): boxes and spheres against their exact
solids, a cavity, points of the lattice on edges and vertices of the triangles, the marching
cubes of an image back to the image, and an open surface refused."""

import numpy as np
import pytest

from morphogen.image import VoxelImage
from morphogen.mesh.surface import SurfaceMesh, merge_vertices, surface_mesh

_CUBE = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])  # fmt: skip


def _box(low, high):
    (a, b, c), (d, e, f) = low, high
    corners = [
        (a, b, c),
        (d, b, c),
        (d, e, c),
        (a, e, c),
        (a, b, f),
        (d, b, f),
        (d, e, f),
        (a, e, f),
    ]
    return np.array(corners, dtype=float), _CUBE


def _join(*parts):
    vertices, faces, n = [], [], 0
    for v, f in parts:
        vertices.append(v)
        faces.append(np.asarray(f) + n)
        n += len(v)
    return SurfaceMesh(np.concatenate(vertices), np.concatenate(faces))


def _centres(image):
    axes = [image.origin[a] + image.spacing[a] * (np.arange(image.data.shape[a]) + 0.5)
            for a in range(3)]  # fmt: skip
    return np.meshgrid(*axes, indexing="ij")


def test_a_box():
    surface = _join(_box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0)))
    assert surface.volume() == pytest.approx(6.0)
    image = surface.voxelize(0.1, margin=2)
    assert image.data.shape == (14, 24, 34) and image.origin == pytest.approx((-0.2,) * 3)
    assert image.data.sum() == 6000 and image.data[2:-2, 2:-2, 2:-2].all()
    # the same with its faces the other way
    assert np.array_equal(SurfaceMesh(surface.vertices, surface.faces[:, ::-1]).voxelize(
        0.1, margin=2).data, image.data)  # fmt: skip


def test_centres_on_the_edges_of_the_triangles():
    """The diagonals of the faces run through the centres of the voxels, and so do the sides:
    each line crosses one triangle of the two that share the edge."""
    for shift in (0.0, 0.5, 0.25):
        surface = _join(_box((shift, shift, 0.0), (8.0 + shift, 8.0 + shift, 5.0)))
        image = surface.voxelize(1.0, box=((0, 0, 0), (10, 10, 6)))
        assert image.data.shape == (10, 10, 6) and image.data.sum() == 8 * 8 * 5


def test_a_sphere_with_a_cavity():
    skimage = pytest.importorskip("skimage.measure")
    x, y, z = np.meshgrid(*[np.linspace(-1.2, 1.2, 97)] * 3, indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    v, f, _, _ = skimage.marching_cubes(np.maximum(r - 1.0, 0.5 - r), 0.0, spacing=(0.025,) * 3)
    surface = SurfaceMesh(v.astype(float) - 1.2, f)
    image = surface.voxelize(0.031)
    radius = np.sqrt(sum(c**2 for c in _centres(image)))
    inside = (radius < 1.0) & (radius > 0.5)
    sure = (np.abs(radius - 1.0) > 0.002) & (np.abs(radius - 0.5) > 0.002)
    assert np.array_equal(image.data[sure] == 1, inside[sure])
    assert image.data.sum() * 0.031**3 == pytest.approx(abs(surface.volume()), rel=0.01)


def test_an_image_back_from_its_surface():
    pytest.importorskip("skimage")
    rng = np.random.default_rng(5)
    data = (rng.random((12, 11, 10)) < 0.3).astype(np.uint8)
    image = VoxelImage(data, spacing=(0.5, 0.5, 0.5), origin=(1.0, 2.0, 3.0))
    surface = surface_mesh(image)
    high = np.array(image.origin) + 0.5 * np.array(data.shape)
    back = surface.voxelize(0.5, box=(image.origin, high))
    assert np.array_equal(back.data, data)
    assert np.array_equal(
        merge_vertices(surface).voxelize(0.5, box=(image.origin, high)).data, data
    )


def test_an_open_surface_is_refused():
    v, f = _box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="open"):
        SurfaceMesh(v, f[2:]).voxelize(0.1)
    with pytest.raises(ValueError, match="positive"):
        SurfaceMesh(v, f).voxelize(0.0)


def test_stl_files_of_text_and_binary(tmp_path):
    from morphogen.io.meshes import read_stl, write_stl

    surface = _join(_box((0.0, -1.0, 0.25), (1.0, 2.0, 3.0)))
    write_stl(tmp_path / "binary.stl", surface)
    lines = ["solid a box"]
    for face in surface.vertices[surface.faces]:
        lines += ["  facet normal 0 0 0", "    outer loop"]
        lines += ["      vertex " + " ".join(f"{x:.6e}" for x in point) for point in face]
        lines += ["    endloop", "  endfacet"]
    (tmp_path / "text.stl").write_text("\n".join([*lines, "endsolid a box", ""]))
    for name in ("binary.stl", "text.stl"):
        back = read_stl(tmp_path / name)
        assert back.faces.shape == (12, 3) and back.volume() == pytest.approx(surface.volume())
        np.testing.assert_allclose(back.vertices, surface.vertices[surface.faces].reshape(-1, 3))
    raw = (tmp_path / "binary.stl").read_bytes()
    (tmp_path / "cut.stl").write_bytes(raw[:-20])
    with pytest.raises(ValueError, match="cut short"):
        read_stl(tmp_path / "cut.stl")
