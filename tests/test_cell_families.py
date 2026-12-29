"""Families of graded cells and their density laws (theory notes §415): the thinning of
periodic images, the members of a family, laws against laminates and bounds."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from morphogen.analysis import (
    connected_components,
    euler_characteristic,
    periodic_distance,
    periodic_skeleton,
)
from morphogen.analysis.connectivity import wrapping
from morphogen.optimization import CellFamily, DensityLaw, cell_frame, model_law, sample_law


def _cross(n=32, half=4):
    """A planar cell of two crossed walls."""
    cell = np.zeros((n, n, 1), dtype=bool)
    middle = slice(n // 2 - half, n // 2 + half)
    cell[middle] = cell[:, middle] = True
    return cell


def _gyroid(n=32, level=0.0):
    x, y, z = np.meshgrid(*[2 * np.pi * (np.arange(n) + 0.5) / n] * 3, indexing="ij")
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x) > level


def test_periodic_distance_of_a_laminate_across_the_faces():
    """The layer goes through the faces of the box: the distances are those of the period."""
    layer = np.zeros((16, 4, 4), dtype=bool)
    layer[[14, 15, 0, 1]] = True
    d = periodic_distance(layer)[:, 0, 0]
    assert np.allclose(d[[14, 15, 0, 1]], [0.5, 1.5, 1.5, 0.5])
    assert np.allclose(d[2:14], [-0.5, -1.5, -2.5, -3.5, -4.5, -5.5,
                                 -5.5, -4.5, -3.5, -2.5, -1.5, -0.5])  # fmt: skip


def test_the_skeleton_keeps_the_topology():
    """A network and its complement (gyroid): the same components, Euler characteristic and
    percolation, a few percent of the voxels; a planar cross thins to its two lines."""

    def count(mask):
        return connected_components(mask, periodic=True).n_components

    solid = _gyroid(level=0.3)
    thin = periodic_skeleton(solid)
    assert not np.any(thin & ~solid) and thin.mean() < 0.12 * solid.mean()
    for a, b in ((solid, thin), (~solid, ~thin)):
        assert count(a) == count(b)
    assert wrapping(thin.astype(np.uint8)) == wrapping(solid.astype(np.uint8))
    assert euler_characteristic(thin, periodic=True) == euler_characteristic(solid, periodic=True)
    lines = periodic_skeleton(_cross())
    assert lines.sum() == 2 * 32 - 1
    ball = np.zeros((9, 9, 1), dtype=bool)
    ball[3:6, 3:6] = True
    assert periodic_skeleton(ball).sum() == 1  # an island: one voxel


def test_members_are_nested_and_of_the_density_asked():
    family = CellFamily(_gyroid(24, 0.3), width=2.0)
    densities = family.densities(7)
    members = [family.member(rho) for rho in densities]
    for rho, member in zip(densities, members, strict=True):
        assert member.mean() == pytest.approx(rho, abs=1e-6)
    for thin, thick in pairwise(members):
        assert np.all(thin <= thick + 1e-12)
    assert all(wrapping((members[0] >= 0.5).astype(np.uint8)).values())
    with pytest.raises(ValueError):
        family.member(0.5 * family.min_density)


def test_thinned_without_its_skeleton_a_cell_is_cut():
    """Two blocks joined by a neck: the offsets cut it, the skeleton keeps it."""
    cell = np.zeros((32, 32, 1), dtype=bool)
    cell[6:26, 6:26] = True
    cell[:, 14:18] = True  # the necks, 4 voxels
    plain, kept = CellFamily(cell, skeleton=False), CellFamily(cell, width=2.0)
    rho = 0.2
    assert not wrapping(plain.image(rho).astype(np.uint8))["x"]
    assert wrapping(kept.image(rho).astype(np.uint8))["x"]


def test_the_law_of_a_laminate_is_exact():
    """Layers normal to x: the harmonic mean across them at the samples (layers of whole
    voxels), the arithmetic mean along them at every density, and the slope is the
    derivative."""
    layer = np.zeros((40, 4, 1), dtype=bool)
    layer[16:24] = True
    law = CellFamily(layer, width=2.0).law(np.arange(2, 21) / 20, void=0.05)
    for rho in (0.13, 0.41, 0.77):
        k = law.conductivity_at(rho)
        assert k[1, 1] == pytest.approx(rho + 0.05 * (1 - rho), rel=1e-6)
    sampled = law.densities[3]
    assert law.conductivity_at(sampled)[0, 0] == pytest.approx(
        1 / (sampled + (1 - sampled) / 0.05), rel=1e-4
    )
    h = 1e-6
    rise = (law.conductivity_at(0.5 + h) - law.conductivity_at(0.5 - h)) / (2 * h)
    assert np.allclose(law.conductivity_at(0.5, slope=True), rise, atol=1e-6)
    assert law.check()["conductivity"]["inside_bounds"]
    with pytest.raises(ValueError):
        law.conductivity_at(0.5 * law.min_density)


def test_a_law_increases_stays_inside_the_bounds_and_is_kept(tmp_path):
    family = CellFamily(_cross(), name="cross")
    law = family.law(8, physics=("thermal", "elastic"), void=1e-3)
    check = law.check()
    for key in ("conductivity", "stiffness"):
        assert check[key]["increase"] > -1e-4
        assert check[key]["interpolation_error"] < 0.1
    assert check["conductivity"]["inside_bounds"]
    again = DensityLaw.load(law.save(tmp_path / "law.json"))
    assert np.array_equal(again.conductivity_at(0.4), law.conductivity_at(0.4))
    assert np.array_equal(again.stiffness_at(0.4), law.stiffness_at(0.4))
    material = law.material(0.4)
    assert np.allclose(material.conductivity, law.conductivity_at(0.4))


def test_a_frame_is_held_in_every_member():
    frame = cell_frame((24, 24, 24), 2, "edges")
    assert frame[0, 0].all() and not frame[0, 12, 12]
    framed = CellFamily(_gyroid(24)).framed(2, "edges")
    assert np.all(framed.member(framed.min_density)[frame] == 1.0)
    walls = cell_frame((24, 24, 1), 1)
    assert walls.sum() == 24 * 24 - 22 * 22
    with pytest.raises(ValueError):
        cell_frame((8, 8, 1), 4)


def test_laws_of_a_function_and_of_a_model():
    def square(rho):  # a square bar along z in the middle of the cell
        n = 20
        side = round(n * rho**0.5)
        cell = np.zeros((n, n, 4))
        cell[:side, :side] = 1.0
        return cell

    law = sample_law(square, [0.09, 0.25, 0.49, 1.0])
    assert np.allclose(law.conductivity[:, 2, 2], law.densities, atol=1e-6)
    gyroid = model_law({"type": "tpms", "surface": "gyroid"}, [0.2, 0.4, 0.6], voxels=24,
                       supersampling=2)  # fmt: skip
    assert gyroid.max_density == 1.0 and gyroid.check()["conductivity"]["inside_bounds"]
