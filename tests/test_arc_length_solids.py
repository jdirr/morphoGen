"""Solids in three dimensions followed through their snaps by the arc length
(:class:`morphogen.fracture.ArcLengthControl`): a shallow arch pressed at its crown, by a
load then by a rigid plate that moves down on it, whose work is the energy that it stores;
what the control refuses."""

import numpy as np
import pytest

from morphogen.contact import ContactProblem, Obstacle, Surface
from morphogen.fracture import ArcLengthControl
from morphogen.homogenization.bloch import voxel_tet_mesh
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage

HALF, RISE = 20.0, 5.0


@pytest.fixture(scope="module")
def arch():
    """Half of a shallow arch (span 40, rise 5, 1 mm thick) of 10-node tetrahedra: its
    mesh, the coordinates of its nodes along it and across its thickness."""
    n = 12
    s = HALF / n
    image = VoxelImage(np.zeros((n, 1, 1), np.uint8), spacing=(s,) * 3, periodic=False)
    mesh = voxel_tet_mesh(image).quadratic()
    flat = mesh.nodes / [HALF, s, s]
    x = HALF * flat[:, 0]
    middle = 0.5 * RISE * (1.0 + np.cos(np.pi * x / HALF))
    slope = -0.5 * RISE * np.pi / HALF * np.sin(np.pi * x / HALF)
    z, c = flat[:, 2] - 0.5, np.hypot(1.0, slope)
    mesh.nodes[:] = np.column_stack([x - z * slope / c, flat[:, 1], middle + z / c])
    return mesh, flat


def _held(flat):
    """The foot clamped, the crown on its plane of symmetry, plane strain across."""
    foot, crown = np.flatnonzero(flat[:, 0] > 1 - 1e-9), np.flatnonzero(flat[:, 0] < 1e-9)
    return [(foot, [0, 2], 0.0), (crown, 0, 0.0), (np.arange(len(flat)), 1, 0.0)]


def _problem(mesh, motion=None, gap=50.0):
    plate = Obstacle.plane(Surface.of(mesh), (0, 0, RISE + 0.5 + gap), (0, 0, -1.0), motion=motion)
    return ContactProblem(mesh, {0: Material(young=1000.0, poisson=0.3)}, obstacles=[plate])


def test_arch_pressed_at_its_crown(arch):
    """The path passes the maximum of the force and its minimum, below zero: the arch pulls;
    the work of the load is the energy stored, all along."""
    mesh, flat = arch
    top = np.flatnonzero((flat[:, 0] < 1e-9) & (flat[:, 2] > 1 - 1e-9))
    held = [*_held(flat), (top, 2, -1.0)]
    control = ArcLengthControl(step=0.1, longest=12.0)
    res = _problem(mesh).run(held, 2.0 * RISE, steps=20, control=control)
    force = -res.reactions[:, 3, 2]
    assert res.loads[-1] >= 2.0 * RISE  # (the last step may pass it)
    slope = np.diff(force)
    assert (np.diff(np.sign(slope)) != 0).sum() >= 2
    assert force.min() < 0.0 < force.max()
    assert res.work["external"][-1] == pytest.approx(res.work["bulk"][-1], rel=1e-5)


@pytest.mark.slow
def test_arch_pressed_by_a_plate(arch):
    """A rigid plate that moves down onto the arch: nothing moves before it touches, then the
    force rises and falls; its work is the energy stored."""
    mesh, flat = arch
    problem = _problem(mesh, motion=(0, 0, -1.0), gap=0.02)
    control = ArcLengthControl(step=0.1, longest=8.0)
    res = problem.run(_held(flat), 0.8 * RISE, steps=10, control=control)
    force = np.abs(res.forces[:, 0, 2])
    peak = int(np.argmax(force))
    assert force[0] == 0.0 and 0 < peak < len(force) - 1
    assert force[-1] < 0.7 * force[peak]
    assert res.work["obstacles"][-1] == pytest.approx(res.work["bulk"][-1], rel=5e-3)


def test_refused_settings(arch):
    mesh, flat = arch
    held = [*_held(flat), (np.flatnonzero(flat[:, 0] < 1e-9)[:1], 2, -1.0)]
    with pytest.raises(ValueError):
        _problem(mesh).run(held, 1.0, control=ArcLengthControl(), duration=1.0)
    for bad in ({"step": -1.0}, {"longest": 0.0}, {"iterations": 0}, {"max_steps": 0}):
        with pytest.raises(ValueError):
            ArcLengthControl(**bad)
