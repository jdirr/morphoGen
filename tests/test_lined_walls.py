"""Walls lined with continuous fibres (morphogen.printing.lined_walls): straight walls against
the mixtures of their strips in stretching and in bending, slender cells against the bending
modulus of their walls, and the compression at which fibres kink."""

import math

import numpy as np
import pytest

from morphogen.homogenization import Material
from morphogen.homogenization.plane_specimens import (
    PlaneCell,
    PlaneSpecimen,
    integration_points,
    plane_stiffness,
)
from morphogen.laminates.plies import Ply
from morphogen.mesh.triangles import rectangle_mesh, section_mesh
from morphogen.models.auxetics import AuxeticLattice
from morphogen.printing.lined_walls import LinedWalls, Lining, turned, wall_frames

POLYMER = Material(young=1.0, poisson=0.0)
LININGS = [Lining(1.0), Lining(1.0, offset=0.5, share=0.5), Lining(0.5, strips=2, share=0.25)]


def filament(young=30.0):
    return Ply.orthotropic("filament", E1=young, E2=1.0, G12=0.5, nu12=0.0, thickness=0.1,
                           density=1.0)  # fmt: skip


def wall(shape=(16, 40)):
    """A straight wall, 4 thick and 40 long."""
    return rectangle_mesh((0.0, 0.0), (4.0, 40.0), shape, periodic=False, order=2)


# -- strips ---------------------------------------------------------------------------------


def test_the_frames_of_a_wall():
    """The distance to the sides, not to the grips, and the direction of the sides."""
    mesh = wall()
    points = np.array([[0.5, 1.0], [3.0, 20.0], [2.5, 39.9]])
    distance, direction = wall_frames(mesh, points)
    assert np.allclose(distance, [0.5, 1.0, 1.5])
    assert np.allclose(np.abs(direction), [0.0, 1.0])
    distance, direction = wall_frames(mesh, points, pull=0)
    assert np.allclose(distance, [1.0, 20.0, 0.1])
    assert np.allclose(np.abs(direction), [1.0, 0.0])
    closed = rectangle_mesh((0.0, 0.0), (4.0, 4.0), (4, 4), order=2)
    with pytest.raises(ValueError, match="free surface"):
        wall_frames(closed, points)


@pytest.mark.parametrize("lining", LININGS)
def test_length_and_volume(lining):
    """The paths of the two sides of a straight wall, and the volume of its strips."""
    strips = LinedWalls(wall(), lining)
    assert strips.length() == pytest.approx(2 * 40.0 * lining.strips, rel=1e-6)
    volume = 2 * 40.0 * lining.strips * lining.width * 0.2 * lining.share
    assert strips.volume(0.2) == pytest.approx(volume, rel=1e-6)


def test_a_filament_turned():
    """A quarter turn exchanges the axes; the invariant of the stiffness stays."""
    q = plane_stiffness(POLYMER)
    assert np.allclose(turned(q, np.array([math.cos(0.7), math.sin(0.7)])), q)  # isotropic
    q = filament().Q()
    assert np.allclose(turned(q, np.array([1.0, 0.0])), q)
    assert np.allclose(turned(q, np.array([0.0, 1.0])), q[np.ix_([1, 0, 2], [1, 0, 2])])
    c = turned(q, np.array([math.cos(0.3), math.sin(0.3)]))
    assert c[0, 0] + c[1, 1] + 2 * c[0, 1] == pytest.approx(q[0, 0] + q[1, 1] + 2 * q[0, 1])


def test_linings_refused():
    for options in ({"width": 0.0}, {"width": 1.0, "offset": -0.1}, {"width": 1.0, "strips": 0},
                    {"width": 1.0, "share": 0.0}, {"width": 1.0, "share": 1.5}):  # fmt: skip
        with pytest.raises(ValueError):
            Lining(**options)


# -- stiffness ------------------------------------------------------------------------------


@pytest.mark.parametrize("lining", LININGS)
def test_a_straight_wall(lining):
    """Stretched, the mixture ``E_s``; bent by the exact displacements of a beam, the energy of
    ``E_b``."""
    mesh = wall()
    specimen = PlaneSpecimen(mesh, LinedWalls(mesh, lining).stiffness(filament(), POLYMER),
                             thickness=1.0)  # fmt: skip
    stretch, bend = lining.wall_moduli(4.0, 30.0, 1.0)
    pulled = specimen.elongate(1.0, grips="sliding")
    assert pulled.stiffness[0] * 40.0 / 4.0 == pytest.approx(stretch, rel=3e-3)
    x, y = (mesh.nodes - [2.0, 20.0]).T
    e = specimen.strain(np.column_stack([-0.5 * y**2, x * y]))  # a unit curvature
    energy = np.einsum("mq,mqa,mqab,mqb->", specimen.weights, e, specimen.stiffness, e)
    assert energy / (4.0**3 / 12.0 * 40.0) == pytest.approx(bend, rel=6e-3)


def test_the_moduli_of_a_wall():
    """By hand: strips on the outer quarters carry 7/8 of the bending; moved to the middle,
    1/8."""
    stretch, bend = Lining(1.0).wall_moduli(4.0, 11.0, 1.0)
    assert (stretch, bend) == pytest.approx((1.0 + 10.0 * 0.5, 1.0 + 10.0 * 7.0 / 8.0))
    stretch, bend = Lining(1.0, offset=1.0, share=0.5).wall_moduli(4.0, 11.0, 1.0)
    assert (stretch, bend) == pytest.approx((1.0 + 5.0 * 0.5, 1.0 + 5.0 / 8.0))
    # strips too wide for the wall stop at its middle
    assert Lining(1.5, strips=2).wall_moduli(4.0, 11.0, 1.0) == pytest.approx((11.0, 11.0))


def test_slender_cells_follow_the_bending_modulus():
    """The lined cell over the plain one tends to ``E_b / E_m`` as its walls get thinner."""
    gaps = []
    for t in (0.1, 0.05):
        model = AuxeticLattice(rib_length=1.0, angle=-30.0, length_ratio=2.0, thickness=t)
        mesh = section_mesh(model.generate(model.cell_domain(1), seed=0), size=t / 2.0,
                            phases="solid", order=2)  # fmt: skip
        lining = Lining(0.25 * t)
        plain = PlaneCell(mesh, POLYMER).moduli()["E2"]
        lined = PlaneCell(mesh, LinedWalls(mesh, lining).stiffness(filament(3.0), POLYMER))
        bend = lining.wall_moduli(t, 3.0, 1.0)[1]
        gaps.append(bend * plain / lined.moduli()["E2"] - 1.0)
    assert 0.0 < gaps[1] < 0.6 * gaps[0]
    assert gaps[1] < 0.15


# -- compression ----------------------------------------------------------------------------


def test_kinking():
    """A wall pushed uniformly: the stress along the fibres over the shear modulus of the
    strips, negative when it is pulled."""
    mesh = wall((8, 10))
    lining = Lining(1.0, share=0.5)
    walls = LinedWalls(mesh, lining)
    specimen = PlaneSpecimen(mesh, walls.stiffness(filament(), POLYMER))
    response = specimen.elongate([-0.4, 0.4], grips="sliding")
    points, _ = integration_points(mesh)
    inside = np.isfinite(walls.kinking(response))
    assert np.array_equal(inside, walls.cover > 0.5)
    deep = np.minimum(points[..., 0], 4.0 - points[..., 0]) < 0.7
    # strain 0.01, modulus along the strips (30 + 1) / 2, shear modulus 0.5
    assert np.allclose(walls.kinking(response, 0)[deep], 0.01 * 15.5 / 0.5, rtol=5e-3)
    assert np.allclose(walls.kinking(response, 1)[deep], -0.01 * 15.5 / 0.5, rtol=5e-3)
    assert np.allclose(walls.fibre_strain(response, 0)[inside], -0.01, rtol=5e-3)
