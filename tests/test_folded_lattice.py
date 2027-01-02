"""Folded and crossed lattices: the volume, the sections, the periods and the implicit functions
of the lattice that they transform."""

from __future__ import annotations

import math

import numpy as np
import pytest

from morphogen.domain import Domain, Grid
from morphogen.models import AuxeticLattice, CrossedLattice, FoldedLattice, RotatingUnits
from morphogen.models.base import Microstructure, model_from_config

LATTICE = AuxeticLattice(axis=0, rib_length=1.0, thickness=0.1)


def _points(micro, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    return micro.domain.lower + rng.random((n, 3)) * micro.domain.lengths


def test_folds_move_the_sections_of_the_lattice():
    model = FoldedLattice(model=LATTICE, angle=30.0, length=1.5)
    micro = model.generate(model.cell_domain((2, 1, 1)), seed=0)
    slope = math.tan(math.radians(30.0))
    assert micro.direction == 2 and np.allclose(micro.domain.lengths, [6.0, *LATTICE.period])
    assert np.allclose(micro.folds(), [1.5, 3.0, 4.5])
    # a zigzag: from one extreme on the lower face to the other at the first fold, and back
    assert np.allclose(micro.shift([0.0, 0.75, 1.5, 2.25, 3.0]),
                       slope * np.array([-0.75, 0.0, 0.75, 0.0, -0.75]))  # fmt: skip
    p = _points(micro, 20_000)
    assert np.allclose(micro.unfold(micro.fold(p)), p)
    straight = LATTICE.generate(Domain(tuple(micro.domain.lengths)), seed=0)
    assert np.array_equal(micro.contains(micro.fold(p)), straight.contains(p))
    # the same density (within the error of the points), and its periods
    shares = [s.contains(_points(s)).mean() for s in (micro, straight)]
    assert shares[0] == pytest.approx(shares[1], abs=4 * math.sqrt(2 * 0.15 / 200_000))
    moved = p + np.array([6.0, 0.0, -LATTICE.period[1]])
    assert np.array_equal(micro.contains(p), micro.contains(moved))
    # no fold: the lattice itself
    flat = FoldedLattice(model=LATTICE, angle=0.0, length=1.5)
    assert np.array_equal(flat.generate(micro.domain, seed=0).contains(p), straight.contains(p))


def test_crossed_strips():
    model = CrossedLattice(model=LATTICE, width=0.6)
    micro = model.generate(model.cell_domain(1), seed=0)
    u, v = LATTICE.period  # along y, across the long ribs, and along z
    assert (micro.across, micro.normal) == (2, 1)
    assert np.allclose(micro.domain.lengths, [v, u, v])
    assert np.allclose(micro.strips(0), [[0.25 * v - 0.3, 0.25 * v + 0.3]])
    lattice = LATTICE.generate(Domain((v, u, v)), seed=0)
    p = _points(micro)
    strip = np.abs(p[:, 0] - 0.25 * v) < 0.3
    turned = np.abs(p[:, 2] - 0.25 * v) < 0.3
    expected = (strip & lattice.contains(p)) | (turned & lattice.contains(p[:, [2, 1, 0]]))
    assert np.array_equal(micro.contains(p), expected)
    # a quarter turn (and a mirror) exchanges the two families
    assert np.array_equal(micro.contains(p), micro.contains(p[:, [2, 1, 0]]))
    half = CrossedLattice(model=LATTICE, width=0.6, pitch=0.5 * v, offset=0.5)
    assert np.allclose(half.generate(half.cell_domain(1), seed=0).strips(0).mean(axis=1),
                       [0.25 * v, 0.75 * v])  # fmt: skip


@pytest.mark.parametrize("model", [FoldedLattice(model=LATTICE, angle=40.0, length=1.0),
                                   FoldedLattice(model=LATTICE, angle=20.0, direction=1),
                                   CrossedLattice(model=LATTICE, width=0.8)])  # fmt: skip
def test_queries_images_and_files(model):
    micro = model.generate(model.cell_domain(1), seed=0)
    p = _points(micro, 20_000)
    inside = micro.contains(p)
    values = micro.level_set_at(p, 0.2)
    assert np.array_equal(values < 0.0, inside)
    step = np.random.default_rng(1).normal(size=p.shape)
    step *= 1e-5 / np.linalg.norm(step, axis=1)[:, None]
    slope = np.abs(micro.level_set_at(p + step, 0.2) - values).max() / 1e-5
    assert 0.9 < slope <= micro.lipschitz * (1 + 1e-5)
    image = micro.voxelize(shape=40)
    centres = image.grid().center_points()
    assert np.array_equal(np.asarray(image.data).ravel(order="C") > 0,
                          micro.contains(centres).reshape(image.data.shape).ravel())  # fmt: skip
    field = micro.level_set(shape=40)
    assert np.array_equal(np.asarray(field.data) < 0.0, image.data > 0)
    again = Microstructure.from_dict(micro.to_dict())
    assert np.array_equal(again.contains(p), inside)
    assert again.model == model == model_from_config(model.to_config())
    fine = Grid(image.grid().domain, tuple(2 * n for n in image.data.shape))
    samples = np.asarray(micro.voxelize(grid=fine).data, dtype=float)
    fraction = micro.voxelize(grid=image.grid(), supersampling=2)
    assert np.mean(fraction.data) == pytest.approx(samples.mean(), abs=1e-6)


def test_other_lattices_and_errors():
    units = FoldedLattice(model=RotatingUnits(axis=2), angle=10.0, length=0.5)
    micro = units.generate(units.cell_domain(1), seed=0)
    assert micro.axis == 2 and 0.0 < micro.voxelize(shape=24).data.mean() < 1.0
    for build, match in (
        (lambda: FoldedLattice(model=LATTICE, angle=85.0), "angle"),
        (lambda: FoldedLattice(model=LATTICE, length=0.0), "length"),
        (lambda: FoldedLattice(model=LATTICE, direction=0), "direction"),
        (lambda: FoldedLattice(model=AuxeticLattice(cell="re_entrant_3d")), "not a cell of"),
        (lambda: CrossedLattice(model=LATTICE, normal=0), "normal"),
        (lambda: CrossedLattice(model=LATTICE, width=0.0), "width"),
        (lambda: CrossedLattice(model=LATTICE, width=2.0, pitch=1.0), "at most the pitch"),
        (lambda: CrossedLattice(model=LATTICE, offset=1.5), "offset"),
        (lambda: FoldedLattice(model=LATTICE).generate(Domain((1.5, *LATTICE.period))), "folds"),
        (lambda: CrossedLattice(model=LATTICE).generate(Domain((2.0, *LATTICE.period))),
         "cells of the lattice"),
        (lambda: CrossedLattice(model=LATTICE, pitch=0.7).cell_domain(), "no small period"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            build()
