"""Topologically interlocked layers: the five Platonic solids (their volumes, edges, contacts
and the share of their slab), layers of identical dodecahedra and icosahedra (their count,
their joints, translates, the share of the blocks), blocks held or free by the linear program
of their translations, layers of tilted blocks (their count, their joints, the share of the
blocks), osteomorphic blocks (their curved ends, their volumes, held), the errors."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pytest

import morphogen as mg
from morphogen.models.interlocking import (
    PHI,
    block_vertices,
    contact_fraction,
    face_normals,
    interlocked,
    platonic_normals,
)
from morphogen.models.particles import overlapping


@pytest.mark.parametrize(
    ("block", "edges", "edge", "contact", "fill"),
    [
        ("tetrahedron", 6, 2.0, 0.5, 2 / 3),
        ("cube", 12, math.sqrt(2 / 3), 0.25, 4 / 9),
        ("octahedron", 12, 2 / math.sqrt(3), 0.5, 8 / 9),
        ("dodecahedron", 30, 2 / (math.sqrt(3) * PHI**2), (15 - math.sqrt(5)) / 20,
         (10 - 2 * math.sqrt(5)) / 9),
        ("icosahedron", 30, 4 / (math.sqrt(6) * PHI**2), 3 / (8 * PHI**2), 40 / (9 * PHI**4)),
    ],
)  # fmt: skip
def test_platonic_layers(block, edges, edge, contact, fill):
    """Regular solids of the edges and volumes given by their middle sections (a square, a
    hexagon or, for the icosahedron, a dodecagon about a circle of the tile size); the shares
    of their faces against their neighbours that touch them and of the slab of their height;
    held; their faces against their neighbours those of the tilted blocks of their tiling."""
    model = mg.models.Interlocking(block=block)
    tiling, tilt, thickness = model.layout()
    v = block_vertices(block, tiling, 1.0, tilt, thickness)
    d = np.array([np.linalg.norm(a - b) for a, b in combinations(v, 2)])
    assert np.sum(np.isclose(d, edge)) == edges and d.min() == pytest.approx(edge)
    volume = {"tetrahedron": edge**3 / (6 * math.sqrt(2)), "cube": edge**3,
              "octahedron": math.sqrt(2) * edge**3 / 3,
              "dodecahedron": (15 + 7 * math.sqrt(5)) / 4 * edge**3,
              "icosahedron": 5 * (3 + math.sqrt(5)) / 12 * edge**3}[block]  # fmt: skip
    if block in ("dodecahedron", "icosahedron"):
        normals = platonic_normals(block)
        assert len(normals) == {"dodecahedron": 12, "icosahedron": 20}[block]
        for n in face_normals(tiling, tilt):
            assert np.min(np.linalg.norm(normals - n, axis=1)) < 1e-12
    th = model.theory()
    assert th["block_volume"] == pytest.approx(volume)
    assert th["contact_fraction"] == pytest.approx(contact)
    assert th["solid_fraction"] == pytest.approx(fill)
    assert th["interlocked"] == 1.0


@pytest.mark.parametrize("block", ["dodecahedron", "icosahedron"])
def test_layers_of_platonic_solids(block):
    """A periodic layer of whole dodecahedra or icosahedra, translates of one another on the
    hexagonal tiling: their count, no two nearer than the joint and each at the joint from
    its neighbours, the share of the blocks against the theory by random points, the round
    trip."""
    model = mg.models.Interlocking(block=block, joint=0.02)
    h = model.layer_thickness()
    domain = mg.Domain((2.0, 2.0 * math.sqrt(3.0), 1.1 * h), periodic=True)
    s = model.generate(domain, seed=1)
    assert s.n_bodies == 8 == round(model.expected_count(domain))
    assert np.allclose(s.bodies.rotations, np.eye(3))
    assert not overlapping(s.bodies, domain.lengths, True, gap=0.02 * 0.999)
    assert overlapping(s.bodies, domain.lengths, True, gap=0.02 * 1.001)
    rng = np.random.default_rng(0)
    pts = rng.random((200_000, 3)) * domain.lengths
    share = np.mean(s.label_of(pts) < s.n_bodies)
    expected = model.theory()["solid_fraction"] / 1.1
    assert share == pytest.approx(expected, abs=0.005)
    assert s.summary()["solid_fraction"] == pytest.approx(expected, rel=1e-9)
    assert s.summary()["locked"]
    back = mg.models.Microstructure.from_dict(s.to_dict())
    assert np.array_equal(back.labels(shape=24).data, s.labels(shape=24).data)


def test_tilted_blocks_held_or_free():
    """Faces tilted in turn hold a block; vertical faces (prisms) or faces all tilted the same
    way leave it a translation; the contact of tilted faces shrinks with the tilt."""
    assert interlocked(face_normals("square", 15.0))
    assert interlocked(face_normals("hexagonal", 15.0))
    assert not interlocked(face_normals("square", 0.0))
    same = face_normals("square", 15.0)
    same[:, 2] = abs(same[:, 2])  # every face narrowing the block upwards: it slides out
    same[1::2, 2] *= -1.0
    same[2:, 2] *= -1.0
    assert not interlocked(same)
    fractions = [contact_fraction("square", 1.0, t, 0.5) for t in (5.0, 15.0, 25.0)]
    assert fractions[0] > fractions[1] > fractions[2]


def test_layers_of_tilted_blocks():
    """Two layers of the square tiling in a periodic box: their count, no two blocks nearer
    than the joint, quarter turns between neighbours, the share of the blocks against the
    theory by random points, the round trip."""
    model = mg.models.Interlocking(tilt=20.0, thickness=0.5, joint=0.04, layers=2)
    domain = mg.Domain((4.0, 4.0, 1.25), periodic=True)
    s = model.generate(domain, seed=1)
    assert s.n_bodies == 32 == round(model.expected_count(domain))
    assert not overlapping(s.bodies, domain.lengths, True, gap=0.04 * 0.999)
    assert overlapping(s.bodies, domain.lengths, True, gap=0.04 * 1.001)
    turns = np.round(
        np.degrees(np.arctan2(s.bodies.rotations[:, 1, 0], s.bodies.rotations[:, 0, 0]))
    )
    assert set(turns.tolist()) == {0.0, 90.0}
    rng = np.random.default_rng(0)
    pts = rng.random((200_000, 3)) * domain.lengths
    share = np.mean(s.label_of(pts) < s.n_bodies)
    expected = model.theory()["solid_fraction"] * 1.0 / 1.25
    assert share == pytest.approx(expected, abs=0.005)
    assert s.summary()["solid_fraction"] == pytest.approx(expected, rel=1e-9)
    back = mg.models.Microstructure.from_dict(s.to_dict())
    assert np.array_equal(back.labels(shape=32).data, s.labels(shape=32).data)


def test_osteomorphic_blocks():
    """Rows of blocks whose ends are the surfaces x = kL + A sin(πz/h) sin(2πy/w): points just
    either side of an end in two blocks; every block of the volume L w h without joints (by
    random points), held by its two neighbours; joints of their share."""
    model = mg.models.Interlocking(
        block="osteomorphic", tile_size=1.0, width=0.5, thickness=0.5, amplitude=0.1
    )
    domain = mg.Domain((3.0, 2.0, 0.5), periodic=True)
    s = model.generate(domain, seed=1)
    assert s.n_blocks == 12 and s.summary()["locked"]
    rng = np.random.default_rng(1)
    y = rng.random(500) * 0.5  # across the first row, from its side
    z = (rng.random(500) - 0.5) * 0.5  # from the midplane of the layer
    # the end between the first two blocks of the first row (a block centred at the corner
    # of the box; the box filled by the layer, its faces through the middle of it)
    x = 1.0 - 0.5 + s.surface(y, z)
    at = np.c_[x, y - 0.25, z + s.bottom + 0.25]
    step = np.array([1e-9, 0.0, 0.0])
    left = s.label_of(at - step)
    right = s.label_of(at + step)
    assert np.all(left == 0) and np.all(right == 1)
    pts = rng.random((240_000, 3)) * domain.lengths
    counts = np.bincount(s.label_of(pts), minlength=13)
    assert counts[12] == 0
    np.testing.assert_allclose(counts[:12] / len(pts), 1 / 12, rtol=0.05)
    joints = mg.models.Interlocking(block="osteomorphic", joint=0.05, layers=2)
    stack = joints.generate(mg.Domain((2.0, 2.0, 1.0), periodic=True), seed=2)
    pts = rng.random((200_000, 3)) * 2.0 * [1.0, 1.0, 0.5]
    share = np.mean(stack.label_of(pts) < stack.n_blocks)
    assert share == pytest.approx(joints.theory()["solid_fraction"], abs=0.005)
    back = mg.models.Microstructure.from_dict(stack.to_dict())
    assert np.array_equal(back.labels(shape=32).data, stack.labels(shape=32).data)


def test_errors():
    with pytest.raises(ValueError, match="block"):
        mg.models.Interlocking(block="sphere")
    with pytest.raises(ValueError, match="whole periods"):
        mg.models.Interlocking().generate(mg.Domain((3.0, 4.0, 1.0), periodic=True))
    with pytest.raises(ValueError, match="stacked layers"):
        mg.models.Interlocking(block="cube", layers=2)
    with pytest.raises(ValueError, match="joint"):
        mg.models.Interlocking(joint=1.5)
    with pytest.raises(ValueError, match="thicker"):
        mg.models.Interlocking(block="tetrahedron").generate(
            mg.Domain((2.0, 2.0, 1.0), periodic=True)
        )
