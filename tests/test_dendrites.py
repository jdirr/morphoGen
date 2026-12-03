"""Microstructures of solidification: columnar dendrites (their trunks along the axis at the
density of a hexagonal array of the primary spacing, their secondary arms along the ⟨100⟩ of
their grain every secondary spacing, the dendrites of a grain of one crystal), equiaxed
dendrites whose arms stop at the boundaries of their grains, a solid fraction solved by the
radii, and the walls of cellular growth at their fraction to first order."""

from __future__ import annotations

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.orientations import euler_to_matrix

BOX = mg.Domain.cube(300.0, periodic=True)


def _arms(s, b):
    """The capsules of body ``b``: their start and end points (world) and radii."""
    bodies = s.bodies
    sl = slice(bodies.start[b], bodies.start[b] + bodies.count[b])
    centre = bodies.centers[b]
    off = bodies.offsets[sl]
    axes = bodies.axes_in_body[sl]
    half = bodies.params[sl, 2]
    u = axes[:, :, 2]
    return centre + off - half[:, None] * u, centre + off + half[:, None] * u, bodies.params[sl, 0]


def test_columnar_dendrites():
    """Trunks along z at the density of a hexagonal array of spacing λ1, none closer than
    0.75 λ1; secondary arms along the two ⟨100⟩ of their crystal across z, at levels λ2
    apart; the dendrites of a grain of one crystal, its ⟨001⟩ along z."""
    model = mg.models.Dendrites(
        morphology="columnar", primary_spacing=60.0, secondary_spacing=15.0, grain_size=150.0
    )
    s = model.generate(BOX, seed=1)
    n = s.n_bodies
    assert n == round(300.0**2 / (60.0**2 * math.sqrt(3) / 2))
    xy = s.bodies.centers[:, :2]
    d = xy[:, None, :] - xy[None, :, :]
    d -= 300.0 * np.round(d / 300.0)
    dist = np.linalg.norm(d, axis=2) + np.eye(n) * 1e9
    assert dist.min() >= 0.75 * 60.0 - 1e-9
    g = euler_to_matrix(s.crystals)
    np.testing.assert_allclose(np.abs(g[:, 2, 2]), 1.0, atol=1e-12)  # ⟨001⟩ along z
    for b in range(min(n, 6)):
        a, e, _ = _arms(s, b)
        u = (e - a) / np.linalg.norm(e - a, axis=1)[:, None]
        across = np.abs(u[:, 2]) < 1e-9
        # the secondary arms along the [100] and [010] of the crystal
        np.testing.assert_allclose(np.abs(u[across] @ g[b].T).max(axis=1), 1.0, atol=1e-12)
        levels = np.unique(np.round(a[across, 2], 6))
        steps = np.diff(levels)
        np.testing.assert_allclose(steps, 15.0, atol=1e-6)
        trunk = ~across
        assert np.allclose(np.abs(u[trunk, 2]), 1.0)
        assert abs(np.sum(np.linalg.norm(e[trunk] - a[trunk], axis=1)) - 300.0) < 1e-6
    # the dendrites of a grain share its crystal: fewer crystals than dendrites
    assert len(np.unique(np.round(s.crystals, 6), axis=0)) < n
    assert s.summary()["solid_fraction"] == pytest.approx(
        np.mean(s.voxelize(shape=120).data == 1), abs=0.01
    )


def test_equiaxed_dendrites_stop_at_their_grains():
    """Six primary arms along ±⟨100⟩ of each crystal; every arm's axis within the grain of
    its nucleus (the Voronoi cell), short of its boundary by the gap along the arm."""
    model = mg.models.Dendrites(
        morphology="equiaxed", secondary_spacing=12.0, grain_size=120.0, arm_gap=2.0
    )
    s = model.generate(BOX, seed=2)
    nuclei = s.bodies.centers
    tess = mg.models.Tessellation(BOX, nuclei)
    g = euler_to_matrix(s.crystals)
    for b in range(s.n_bodies):
        a, e, _ = _arms(s, b)
        u = (e - a) / np.maximum(np.linalg.norm(e - a, axis=1), 1e-300)[:, None]
        # the axes in the cell, short of its boundary by the gap along them
        own = tess.cell_of(np.concatenate([a, e, e + 1.999 * u]))
        assert np.all(own == b)
        np.testing.assert_allclose(np.abs(u @ g[b].T).max(axis=1), 1.0, atol=1e-9)


def test_a_solid_fraction_and_the_cells():
    """The radii scaled to a solid fraction of 0.5 (within 0.02 at random points); cellular
    growth: prisms along the axis, walls at their fraction 2 t / λ1 within 15 % (the cells of
    random discs a little longer in perimeter than hexagons)."""
    model = mg.models.Dendrites(
        morphology="columnar", primary_spacing=60.0, secondary_spacing=15.0, solid_fraction=0.5
    )
    s = model.generate(mg.Domain.cube(180.0, periodic=True), seed=3)
    assert s.summary()["solid_fraction"] == pytest.approx(0.5, abs=0.02)
    back = mg.models.Microstructure.from_dict(s.to_dict())
    assert np.array_equal(back.labels(shape=32).data, s.labels(shape=32).data)
    cells = mg.models.Dendrites(
        morphology="cellular", primary_spacing=20.0, wall_thickness=1.5, grain_size=100.0
    )
    c = cells.generate(mg.Domain((200.0, 200.0, 20.0), periodic=True), seed=4)
    image = c.voxelize(shape=(200, 200, 4)).data
    assert np.array_equal(image[:, :, 0], image[:, :, 3])  # prisms along z
    walls = np.mean(image == 0)
    assert walls == pytest.approx(cells.theory()["wall_fraction_first_order"], rel=0.15)
    with pytest.raises(ValueError, match="morphology"):
        mg.models.Dendrites(morphology="globular")
