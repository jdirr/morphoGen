"""Joints between cells and voxels held in their optimization (theory notes §417)."""

from __future__ import annotations

import numpy as np
import pytest

from morphogen.optimization import (
    METHODS,
    CellFamily,
    CellOptimization,
    cell_frame,
    cell_joint,
)


def _bars(first, thickness=8, n=32):
    """Bars along x, of the voxels ``first`` to ``first + thickness`` along y."""
    cell = np.zeros((n, n, 1))
    cell[:, first : first + thickness] = 1.0
    return cell


def test_cells_uniform_along_the_axis_join_without_resistance():
    """The same cell on both sides, and layers normal to the axis whatever their densities."""
    same = cell_joint(_bars(0), _bars(0))
    assert same.resistance == pytest.approx(0.0, abs=1e-6)
    assert same.efficiency == pytest.approx(1.0) and same.contact == 1.0 and same.connected
    a, b = np.full((8, 8, 8), 0.3), np.full((8, 8, 8), 0.8)
    joint = cell_joint(a, b, "z", conductivity=5.0)
    k = [5.0 * (1e-3 + (1 - 1e-3) * v) for v in (0.3, 0.8)]
    assert np.allclose(joint.conductivities, k)
    assert joint.stack == pytest.approx(2 / (1 / k[0] + 1 / k[1]), rel=1e-6)
    assert joint.resistance == pytest.approx(0.0, abs=1e-5)


def test_a_constriction_scales_with_the_cell_and_not_with_the_stack():
    """Thin bars into thick ones: a positive resistance, the same for one cell of each or two,
    twice for cells twice as large, half for a solid that conducts twice as well."""
    a, b = _bars(12), _bars(4, 24)
    one, two = cell_joint(a, b, cells=1), cell_joint(a, b, cells=2)
    assert one.resistance > 0 and one.contact == 1.0
    assert two.resistance == pytest.approx(one.resistance, rel=0.02)
    assert cell_joint(a, b, cells=1, voxel_size=2.0).resistance == pytest.approx(
        2 * one.resistance, rel=1e-3
    )
    assert cell_joint(a, b, cells=1, conductivity=2.0).resistance == pytest.approx(
        one.resistance / 2, rel=1e-3
    )


def test_the_resistance_of_a_step_is_exact():
    """A bar that widens three times in one step, its sides insulated: conformal mapping gives
    ``R = (W / 2π) [(ε + 1/ε) ln((1 + ε) / (1 - ε)) - 2 ln(4ε / (1 - ε²))]`` for the ratio ε
    of the widths (half that of a step on one side), which the voxels approach."""
    e = 1 / 3
    exact = ((e + 1 / e) * np.log((1 + e) / (1 - e)) - 2 * np.log(4 * e / (1 - e * e))) / (
        2 * np.pi
    )
    errors = []
    for n in (32, 64, 128):
        joint = cell_joint(_bars(3 * n // 8, n // 4, n), _bars(n // 8, 3 * n // 4, n), cells=1,
                           void=1e-5, voxel_size=1 / n)  # fmt: skip
        errors.append(1 - joint.resistance / exact)
    assert errors[0] > 2 * errors[1] > 4 * errors[2] > 0
    assert errors[2] < 0.007


def test_bars_that_miss_each_other_and_their_frame():
    a, b = _bars(0), _bars(16)
    missed = cell_joint(a, b)
    assert not missed.connected and missed.contact == 0.0 and missed.efficiency < 0.05
    frame = cell_frame((32, 32, 1), 2)
    framed = cell_joint(np.maximum(a, frame), np.maximum(b, frame))
    assert framed.connected and framed.contact == 1.0 and framed.efficiency > 0.6
    # the frame costs density; the bars alone, as dense as the framed cells, still miss
    assert framed.stack > 10 * missed.stack


def test_members_of_one_family_join_better_than_two_cells():
    cross = np.zeros((32, 32, 1), dtype=bool)
    cross[12:20] = cross[:, 12:20] = True
    family = CellFamily(cross)
    graded = cell_joint(family.member(0.3), family.member(0.5))
    other = cell_joint(family.member(0.3), np.roll(family.member(0.5), 16, axis=1))
    assert graded.contact == pytest.approx(1.0) and graded.connected
    assert graded.efficiency > other.efficiency


def test_what_a_joint_refuses():
    a = _bars(0)
    for args, options in (
        ((a, a[:16]), {}),
        ((a, 2 * a), {}),
        ((a, 0 * a), {}),
        ((a, a, "w"), {}),
        ((a, a, "z"), {}),
        ((a, a), {"cells": 0}),
        ((a, a), {"void": 0.0}),
    ):
        with pytest.raises(ValueError):
            cell_joint(*args, **options)


@pytest.mark.parametrize("method", METHODS)
def test_every_method_leaves_the_voxels_held(method):
    n = 24
    frame = cell_frame((n, n, 1), 2)
    hole = np.zeros((n, n, 1), dtype=bool)
    hole[10:14, 10:14] = True
    design = CellOptimization(
        (n, n, 1), 0.5, objective="conductivity", method=method, iterations=30,
        held_solid=frame, held_void=hole, projection=8.0 if method in ("mma", "oc") else 0.0,
    ).run(np.random.default_rng(0))  # fmt: skip
    assert np.all(design.density[frame] == 1.0)
    assert design.density[hole].max() <= 1e-3
    assert design.volume_fraction == pytest.approx(0.5, abs=0.02)  # they count in it
    alone = np.where(frame, 1.0, 0.0)
    assert design.density.sum() > alone.sum()


def test_voxels_held_refused():
    n = 16
    corner = np.zeros((n, n, 1), dtype=bool)
    corner[0, 0] = True
    frame = cell_frame((n, n, 1), 2)
    for options, message in (
        ({"held_solid": corner}, "symmetry"),
        ({"held_solid": frame, "held_void": frame}, "both"),
        ({"held_solid": frame[:8]}, "shape"),
        ({"held_solid": cell_frame((n, n, 1), 5)}, "volume_fraction"),
    ):
        with pytest.raises(ValueError, match=message):
            CellOptimization((n, n, 1), 0.5, objective="conductivity", **options)
