"""A foam crushed (``validation.foam_crush``) on shapes made here: the measured surfaces (117 MB)
are compared in ``examples/foam_crush.py``."""

import math

import numpy as np
import pytest

from morphogen.image import VoxelImage
from morphogen.mesh.surface import SurfaceMesh, surface_mesh
from morphogen.validation import foam_crush as fc


def _struts(turn=0.0, size=1.0, radius=0.7, h=0.2):
    """Oblique struts without any symmetry, turned about the axis, enlarged."""
    n = (60, 60, 60)
    g = [h * (np.arange(m) - 0.5 * (m - 1)) for m in n]
    x = np.stack(np.meshgrid(*g, indexing="ij"), axis=-1) / size
    c, s = math.cos(turn), math.sin(turn)
    x = x @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]).T
    solid = np.zeros(n, dtype=bool)
    ends = [((-3, -3, -4), (3, 1, 4)), ((3, 1, 4), (1, 4, -4)), ((-3, -3, -4), (-2, 3, 3)),
            ((-2, 3, 3), (3, 1, 4)), ((0, -4, 0), (1, 4, -4))]  # fmt: skip
    for p, q in ends:
        p, q = np.array(p, float), np.array(q, float)
        along = np.clip(((x - p) @ (q - p)) / ((q - p) @ (q - p)), 0, 1)
        solid |= np.linalg.norm(x - p - along[..., None] * (q - p), axis=-1) < radius
    half = 0.5 * h * np.array(n)
    return VoxelImage(solid.astype(np.uint8), spacing=(h,) * 3, origin=tuple(-half))


def test_a_copy_registered_on_its_original():
    original = _struts()
    copy = _struts(turn=math.radians(75.0), size=0.96)
    motion = fc.register(copy, original, step=0.4, turns=40)
    assert motion["correlation"] > 0.99 and motion["size"] == pytest.approx(1 / 0.96, abs=0.01)
    c, s = math.cos(math.radians(75)), math.sin(math.radians(75))
    np.testing.assert_allclose(np.abs(motion["turn"]), np.abs([[c, s, 0], [s, c, 0], [0, 0, 1]]),
                               atol=0.03)  # fmt: skip
    same = fc.likeness(copy, original, motion)
    assert same["overlap"] > 0.95 and same["ratio"] == pytest.approx(1.0, abs=0.04)
    thick = fc.likeness(_struts(radius=0.9), original,
                        {"turn": np.eye(3), "shift": np.zeros(3), "size": 1.0})  # fmt: skip
    assert thick["apart"] == pytest.approx(0.2, abs=0.06) and thick["ratio"] > 1.4


def test_the_scale_of_a_surface():
    """A solid cylinder, smaller than its foam by a known factor."""
    pytest.importorskip("skimage")
    h, factor = 0.25, 1.2
    x = h * (np.arange(48) - 23.5)
    disc = np.hypot(*np.meshgrid(x, x, indexing="ij")) < fc.DIAMETER / 2
    image = VoxelImage(np.repeat(disc[:, :, None], 72, axis=2).astype(np.uint8), spacing=(h,) * 3)
    surface = surface_mesh(image)
    small = SurfaceMesh(surface.vertices / factor, surface.faces)
    got = fc.scales(small, 0.98 * 18.0 / 18.3)
    assert got["height"] == pytest.approx(factor * 18.3 / 18.0, rel=0.02)
    assert got["diameter"] == pytest.approx(factor, rel=0.03)
    assert got["density"] == pytest.approx(factor, rel=0.02)
    back = fc.foam(small, factor, 0.5)
    assert back.data.sum() * 0.5**3 == pytest.approx(disc.sum() * h * h * 18.0, rel=0.03)


def test_the_crushing_of_a_pillar():
    """A square pillar between its platens: elastic, then at the yield strength times its
    section (a little above it, the platens holding its ends)."""
    h, side, height = 0.5, 4, 40
    data = np.zeros((10, 10, height), dtype=np.uint8)
    data[3 : 3 + side, 3 : 3 + side] = 1
    image = VoxelImage(data, spacing=(h,) * 3)
    got = fc.crush(image, strain=0.01, seat=1.0, steps=4, strength=100.0)
    section, free = (side * h) ** 2, (height - 4) * h
    assert got["peak"] == pytest.approx(100.0 * section, rel=0.03)
    assert got["stiffness"] == pytest.approx(fc.METAL["young"] * section / free, rel=0.03)
    assert fc.contact(image, 1.0) == pytest.approx((section, section))
    # an uneven end: a crumb on the pillar, passed by the seat of the platens
    data = np.concatenate([data, np.zeros((10, 10, 2), dtype=np.uint8)], axis=2)
    data[3, 3, height:] = 1
    uneven = VoxelImage(data, spacing=(h,) * 3)
    assert fc.contact(uneven, 1.0)[1] == pytest.approx(h * h)
    assert fc.crush(uneven, strain=0.01, seat=1.0, steps=4, strength=100.0)["peak"] == (
        pytest.approx(got["peak"], rel=0.02))  # fmt: skip


def test_the_foams_of_the_paper():
    assert {f["density"] for f in fc.FOAMS.values()} == {0.125, 0.136, 0.139}
    assert all(f["member"].endswith("0mm.stl") for f in fc.FOAMS.values())
