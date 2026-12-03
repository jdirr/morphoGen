"""Polycrystals with defects: lenses of a dihedral angle on the faces between grains, needles
along the triple lines, spheres at the quadruple points, precipitates of the variants of their
grain outside the zones free of them, films and cracks on chosen boundaries, and the round trip
of the geometry."""

from __future__ import annotations

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.models.defects import _Sites, nearest_faces
from morphogen.models.particles import family_directions
from morphogen.orientations import euler_to_matrix

BOX = mg.Domain.cube(50.0, periodic=True)


def test_the_sites_of_a_tessellation():
    """The faces of the box's tessellation between two grains, their areas summing to the
    surface of the boundaries, their triple lines on three faces and their quadruple points on
    six; points on the faces at distance zero of the boundaries."""
    model = mg.models.DefectivePolycrystalModel(grain_size=12.0)
    s = model.generate(BOX, seed=1)
    sites = _Sites.of(s.grains)
    rng = np.random.default_rng(0)
    pts, _ = sites.on_faces(rng, 500)
    depth = s.grains.boundary_distance(pts, 1.0)
    assert depth.max() < 1e-9
    a, b = sites.vertices[sites.edges[:, 0]], sites.vertices[sites.edges[:, 1]]
    assert len(sites.edges) and len(sites.corners)
    mid = 0.5 * (a + b)
    # a triple line lies on faces: points moved off it are no farther from a face
    shift = 1e-3 * rng.normal(size=(min(200, len(mid)), 3))
    _, d, _ = nearest_faces(s.grains, mid[:200] + shift, 1.0)
    assert np.all(d <= np.linalg.norm(shift, axis=1) + 1e-12)
    # the quadruple points: about 6.77 per grain in a Voronoi tessellation (2 x 27.07 / 8)
    assert 3.0 < len(sites.corners) / s.n_grains < 8.0


def test_pores_on_faces_edges_and_vertices():
    """Lenses on the faces at the dihedral angle (their thickness over their diameter
    tan(ψ/4), their axis along the normal of their face), needles along the triple lines,
    spheres at the quadruple points; none overlapping; the fraction of the lenses asked."""
    defects = [
        {
            "kind": "pores",
            "site": "faces",
            "diameter": 1.5,
            "fraction": 0.004,
            "dihedral_angle": 120,
        },
        {"kind": "pores", "site": "edges", "diameter": 1.0, "fraction": 0.001, "aspect_ratio": 4},
        {"kind": "pores", "site": "vertices", "diameter": 1.2, "number_density": 0.0005},
    ]
    model = mg.models.DefectivePolycrystalModel(grain_size=12.0, defects=defects)
    s = model.generate(BOX, seed=2)
    b = s.particles.bodies
    lens = b.codes == 6
    assert lens.sum() == s.summary()["defects[0]_particles"]
    ratio = b.params[lens, 2] / b.params[lens, 0]
    np.testing.assert_allclose(ratio, math.tan(math.radians(120) / 4))
    assert model.theory()["defects[0]_lens_aspect"] == pytest.approx(math.tan(math.radians(30)))
    vol = b.volumes()
    assert vol[lens].sum() / BOX.volume == pytest.approx(0.004, rel=0.05)
    # the lenses on the faces, along their normals
    _, d, _ = nearest_faces(s.grains, b.centers[lens], 1.0)
    assert np.all(d < 1e-9)
    from morphogen.models.particles import ParticleStructure

    assert not mg.models.particles.overlapping(b, BOX.lengths, True)
    assert isinstance(s.particles, ParticleStructure)
    needles = b.codes == 5
    assert needles.sum() > 0
    _, d, _ = nearest_faces(s.grains, b.centers[needles], 1.0)
    assert np.all(d < 1e-6)  # on triple lines: on faces too
    image = s.voxelize(shape=100).data
    assert (image == 0).mean() > 0.003


def test_precipitates_free_zones_films_and_cracks():
    """Plates of the {100} variants of the crystal of their grain, none within the free zone
    of the boundaries; films on 30 % of the area of the boundaries; cracks on the boundaries
    within 30 degrees of being across z only; the phases of the image."""
    defects = [
        {
            "kind": "precipitates",
            "site": "bulk",
            "shape": "plate",
            "aspect_ratio": 0.1,
            "diameter": 0.8,
            "fraction": 0.01,
            "orientation": "{100}",
            "pfz": 1.0,
        },
        {"kind": "films", "fraction": 0.3, "thickness": 0.4},
        {"kind": "cracks", "fraction": 0.1, "thickness": 0.3, "normal": [0, 0, 1], "angle": 30},
    ]
    model = mg.models.DefectivePolycrystalModel(grain_size=12.0, defects=defects)
    s = model.generate(BOX, seed=3)
    b = s.particles.bodies
    depth = s.grains.boundary_distance(b.centers, 2.0)
    assert depth.min() >= 1.0
    cell = s.grains.cell_of(b.centers)
    g = euler_to_matrix(s.grains.orientations[cell])
    normals = np.einsum("nij,nj->ni", g, b.rotations[:, :, 2])  # in the axes of the crystal
    fam = family_directions("{100}")
    np.testing.assert_allclose(np.abs(normals @ fam.T).max(axis=1), 1.0, atol=1e-9)
    sites = _Sites.of(s.grains)
    key = {tuple(p) for p in s.crack_pairs}
    across = [
        abs(sites.normals[f, 2])
        for f in range(len(sites.faces))
        if tuple(sites.face_cells[f]) in key
    ]
    assert len(across) and min(across) >= math.cos(math.radians(30)) - 1e-9
    films = {tuple(p) for p in s.film_pairs}
    area = sum(
        sites.areas[f] for f in range(len(sites.faces)) if tuple(sites.face_cells[f]) in films
    )
    assert area / sites.areas.sum() == pytest.approx(0.3, abs=0.05)
    image = s.voxelize(shape=100).data
    assert set(np.unique(image)) == {0, 1, 2, 3}
    back = mg.models.Microstructure.from_dict(s.to_dict())
    assert np.array_equal(back.labels(shape=40).data, s.labels(shape=40).data)
    with pytest.raises(ValueError, match="site"):
        mg.models.DefectivePolycrystalModel(
            defects=[{"kind": "pores", "site": "corners", "fraction": 0.01}]
        )
    with pytest.raises(ValueError, match="kind"):
        mg.models.DefectivePolycrystalModel(defects=[{"kind": "voids"}])
