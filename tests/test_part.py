"""Parts ready to print: infills in shapes, with shells, skins and supports, conformal
TPMS and the distance to closed surfaces (theory.md §143)."""

import numpy as np
import pytest

import morphogen as mg
from morphogen import io
from morphogen.image import VoxelImage
from morphogen.mesh.distance import (
    fitted,
    interpolate,
    is_closed,
    merged,
    read_surface,
    signed_distance_grid,
)
from morphogen.mesh.surface import SurfaceMesh, surface_mesh
from morphogen.models.base import Microstructure
from morphogen.models.part import Part, PartStructure
from morphogen.models.tpms import TPMS

GYROID = {"type": "tpms", "surface": "gyroid", "variant": "sheet", "volume_fraction": 0.2}


def _torus(path, shape=(100, 100, 40)):
    """A closed torus surface (R = 3, r = 1, about z through the origin) written as STL."""
    domain = mg.Domain(size=(10.0, 10.0, 4.0), origin=(-5.0, -5.0, -2.0), periodic=False)
    grid = domain.grid(shape=shape)
    p = grid.center_points()
    phi = np.hypot(np.hypot(p[:, 0], p[:, 1]) - 3.0, p[:, 2]) - 1.0
    image = VoxelImage.from_grid(phi.reshape(grid.shape).astype(np.float32), grid,
                                 name="level_set")  # fmt: skip
    io.save_mesh(surface_mesh(image, closed=True), path)
    return domain


def test_sandwich_and_beam():
    """The skins of a sandwich (full plates at the faces along z) and the supports of a
    beam (full blocks at its ends along x), the infill between them."""
    domain = mg.Domain(size=(6.0, 3.0, 2.0), periodic=False)
    model = Part(infill=GYROID, skins=(0.25, 0.125), supports=(0.5, 0.0))
    micro = model.generate(domain, seed=1)
    img = micro.voxelize(shape=(96, 48, 32))
    assert img.data[:, :, :4].all() and img.data[:, :, -2:].all()
    assert img.data[:8].all() and not img.data[-8:, :, 8:-8].all()
    core = img.data[16:-16, :, 6:-4]
    assert 0.12 < core.mean() < 0.3
    assert np.array_equal(micro.level_set(shape=(96, 48, 32)).data <= 0, img.data == 1)


@pytest.mark.parametrize("shape", ["cylinder", "tube", "sphere"])
def test_shapes_and_shells(shape):
    """Nothing outside the shape, a full shell along its boundary, the exact volume of
    the shape, the level set and the points of the solid; a realization read back."""
    domain = mg.Domain(size=(2.0, 2.0, 4.0), periodic=False)
    model = Part(infill=GYROID, shape=shape, shell=0.1, radius=0.9, inner_radius=0.5)
    micro = model.generate(domain, seed=2)
    grid_shape = (48, 48, 96)
    img = micro.voxelize(shape=grid_shape)
    pts = img.grid().center_points()
    s = micro.shape_distance(pts).reshape(grid_shape)
    assert img.data[s > 0].sum() == 0
    assert img.data[(s < -0.02) & (s > -0.08)].all()
    expected = {
        "cylinder": np.pi * 0.9**2 * 4.0,
        "tube": np.pi * (0.9**2 - 0.5**2) * 4.0,
        "sphere": 4.0 / 3.0 * np.pi * 0.9**3,
    }[shape]
    assert micro.shape_volume() == pytest.approx(expected)
    assert np.mean(s <= 0) * 16.0 == pytest.approx(expected, rel=0.03)
    assert np.array_equal(micro.level_set(shape=grid_shape).data <= 0, img.data == 1)
    assert np.array_equal(micro.contains(pts).reshape(grid_shape), img.data == 1)
    back = Microstructure.from_dict(micro.to_dict())
    assert isinstance(back, PartStructure)
    assert np.array_equal(back.voxelize(shape=24).data, micro.voxelize(shape=24).data)


def test_distance_to_a_surface(tmp_path):
    """The signed distance to a closed surface on a grid: exact near the surface (within
    the error of the surface itself), of the right sign everywhere, interpolated between
    the nodes; STL files binary and ASCII; a surface fitted into a box."""
    path = tmp_path / "torus.stl"
    _torus(path)
    surface = read_surface(path)
    assert is_closed(surface)
    domain = mg.Domain(size=(10.0, 10.0, 4.0), origin=(-5.0, -5.0, -2.0), periodic=False)
    grid = domain.grid(shape=(80, 80, 32))
    sdf = signed_distance_grid(surface, grid)
    p = grid.center_points()
    exact = np.hypot(np.hypot(p[:, 0], p[:, 1]) - 3.0, p[:, 2]) - 1.0
    near = np.abs(exact) < 0.25
    assert np.abs(sdf.ravel() - exact)[near].max() < 0.01
    assert (
        np.array_equal(sdf.ravel() <= 0, exact <= 0)
        or np.mean((sdf.ravel() <= 0) == (exact <= 0)) > 0.999
    )
    q = np.random.default_rng(0).uniform([-4, -4, -1], [4, 4, 1], (2000, 3))
    exact_q = np.hypot(np.hypot(q[:, 0], q[:, 1]) - 3.0, q[:, 2]) - 1.0
    band = np.abs(exact_q) < 0.2
    assert np.abs(interpolate(sdf, grid, q) - exact_q)[band].max() < 0.02
    # an ASCII STL of a tetrahedron
    ascii_path = tmp_path / "tetra.stl"
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    lines = ["solid t"]
    for f in faces:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += [f"vertex {v[i][0]} {v[i][1]} {v[i][2]}" for i in f]
        lines += ["endloop", "endfacet"]
    ascii_path.write_text("\n".join([*lines, "endsolid t"]))
    tetra = read_surface(ascii_path)
    assert len(tetra.vertices) == 4 and len(tetra.faces) == 4 and is_closed(tetra)
    box = fitted(tetra, [0, 0, 0], [2, 4, 2])
    assert np.allclose(box.vertices.min(axis=0), [0.04, 1.04, 0.04])
    assert np.allclose(box.vertices.max(axis=0), [1.96, 2.96, 1.96])
    open_surface = merged(SurfaceMesh(v, np.array(faces[:3])))
    assert not is_closed(open_surface)
    with pytest.warns(UserWarning, match="not closed"):
        signed_distance_grid(open_surface, mg.Domain.cube(1.0, periodic=False).grid(8))


def test_infill_of_a_surface(tmp_path):
    """A torus read from a file filled with a gyroid, with a shell: nothing beyond the
    surface, a full shell, the volume of the torus; the surface fitted into a domain."""
    path = tmp_path / "torus.stl"
    domain = _torus(path)
    model = Part(infill={**GYROID, "cell_size": 0.5}, shape="mesh", mesh=str(path), shell=0.1)
    micro = model.generate(domain, seed=1)
    img = micro.voxelize(shape=(100, 100, 40))
    q = img.grid().center_points()
    d = (np.hypot(np.hypot(q[:, 0], q[:, 1]) - 3.0, q[:, 2]) - 1.0).reshape(img.shape)
    assert img.data[d > 0.05].sum() == 0
    assert img.data[(d < -0.03) & (d > -0.07)].all()
    assert micro.shape_volume() == pytest.approx(2 * np.pi**2 * 3.0, rel=0.02)
    small = mg.Domain(size=(2.0, 2.0, 1.0), periodic=False)
    fit = Part(infill=GYROID, shape="mesh", mesh=str(path), fit=True).generate(small, 1)
    assert np.allclose(fit.surface.vertices.min(axis=0)[:2], [0.04, 0.04], atol=0.01)


def test_conformal_tpms():
    """Cells wrapped around an axis: the solid invariant by the rotation of one cell
    about the axis, the level set a distance across the surface (slope about 1), the
    level set and the voxels alike; a tube filled with them."""
    domain = mg.Domain(size=(4.0, 4.0, 4.0), periodic=False)
    model = TPMS(surface="gyroid", variant="sheet", volume_fraction=0.25, cell_size=0.5,
                 cells_around=16)  # fmt: skip
    micro = model.generate(domain)
    q = np.random.default_rng(0).uniform(0.5, 3.5, (2000, 3))
    t = 2.0 * np.pi / 16
    rot = np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])
    turned = (q - 2.0) @ rot.T + 2.0
    assert np.allclose(micro.level_set_at(q), micro.level_set_at(turned), atol=1e-10)
    near = q[np.abs(micro.level_set_at(q)) < 0.01][:100]
    slopes = [
        np.linalg.norm([(micro.level_set_at(p + e)[0] - micro.level_set_at(p - e)[0]) / 2e-5
                        for e in 1e-5 * np.eye(3)])
        for p in near
    ]  # fmt: skip
    assert np.median(slopes) == pytest.approx(1.0, abs=0.05)
    img = micro.voxelize(shape=48)
    assert np.array_equal(micro.level_set(shape=48).data <= 0, img.data == 1)
    about_x = TPMS(surface="schwarz_p", volume_fraction=0.3, cells_around=8, cylinder_axis=0)
    one = about_x.generate(domain)
    t = 2.0 * np.pi / 8
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t), -np.sin(t)], [0.0, np.sin(t), np.cos(t)]])
    assert np.allclose(one.level_set_at(q), one.level_set_at((q - 2.0) @ rot_x.T + 2.0))
    tube = Part(infill=model, shape="tube", radius=1.8, inner_radius=1.2, shell=0.05)
    assert 0.08 < tube.generate(domain).voxelize(shape=48).data.mean() < 0.25
    with pytest.raises(ValueError, match="non-periodic"):
        model.generate(mg.Domain.cube(4.0))
    with pytest.raises(ValueError, match="cells_around"):
        TPMS(volume_fraction=0.3, cells_around=0)


def test_errors_and_configuration(tmp_path):
    """Errors, and a cylinder with end plates from a configuration to its STL surface."""
    with pytest.raises(ValueError, match="infill"):
        Part()
    with pytest.raises(ValueError, match="shape"):
        Part(infill=GYROID, shape="cone")
    with pytest.raises(ValueError, match="mesh"):
        Part(infill=GYROID, shape="mesh")
    with pytest.raises(ValueError, match="inner_radius"):
        Part(infill=GYROID, shape="tube", radius=0.5, inner_radius=0.6)
    with pytest.raises(ValueError, match="skins"):
        Part(infill=GYROID, skins=(0.1,))
    with pytest.raises(ValueError, match="level set"):
        Part(infill={"type": "voronoi", "n_cells": 5})
    with pytest.raises(ValueError, match="periodic"):
        Part(infill=GYROID).generate(mg.Domain.cube(2.0))
    from morphogen import pipeline
    from morphogen.config import load_config

    config = {
        "model": {"type": "part", "shape": "cylinder", "shell": 0.1, "skins": [0.1, 0.1],
                  "infill": {"type": "strut_lattice", "cell": "octet", "volume_fraction": 0.15,
                             "cell_size": 0.5}},
        "domain": {"size": [2.0, 2.0, 3.0], "periodic": False},
        "voxels": {"shape": [32, 32, 48]},
        "outputs": {"directory": str(tmp_path), "name": "column", "surface": ["stl"]},
    }  # fmt: skip
    outdir = pipeline.run(load_config(config))
    assert list(outdir.rglob("column*.stl"))
