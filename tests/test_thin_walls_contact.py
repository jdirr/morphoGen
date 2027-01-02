"""The contact of thin walls (morphogen.contact.thin_walls, theory note §518): the nearest point of
a triangle, the pressure of two parallel walls, exact forces and tangents, and a wall gone
through another."""

import numpy as np
import pytest

from morphogen.contact.thin_walls import WallContact, nearest_on_triangles


def wall(height, slope=0.0, n=3, thickness=0.1, shift=0.0):
    g = np.linspace(0.0, 1.0, n + 1)
    xy = np.array([(a + shift, b) for b in g for a in g])
    z = height + slope * xy[:, 0] + 0.02 * slope * np.sin(5 * xy[:, 1])
    at = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    face = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=-1).reshape(-1, 4)
    nodes = np.vstack([np.c_[xy, z + s * thickness / 2] for s in (-1, 1)])
    return nodes, np.hstack([face, face + len(xy)])


def two_walls(gap, slope=0.0):
    a, ea = wall(0.0)
    b, eb = wall(gap, slope)
    return np.vstack([a, b]), np.vstack([ea, eb + len(a)]), len(a)


def test_nearest_point_of_a_triangle():
    rng = np.random.default_rng(0)
    corners = rng.normal(size=(400, 3, 3))
    points = 2.0 * rng.normal(size=(400, 3))
    weights, where = nearest_on_triangles(points, corners)
    assert weights.min() >= 0.0 and set(np.unique(where)) == {0, 1, 2, 3, 4}
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    foot = np.einsum("na,nak->nk", weights, corners)
    distance = np.linalg.norm(points - foot, axis=1)
    s = rng.dirichlet(np.ones(3), size=3000)  # no nearer point among many of the triangle
    some = np.einsum("sa,nak->nsk", s, corners)
    best = np.linalg.norm(points[:, None] - some, axis=2).min(axis=1)
    assert np.all(distance <= best + 1e-12)
    assert np.all(best <= distance + 0.25)


def test_two_parallel_walls():
    """At the distance 0.94 of the thickness, on the ramp, then beyond it: each wall presses
    the other by its pressure, over its area, counted from both sides."""
    nodes, elements, half = two_walls(0.3)
    contact = WallContact(nodes, elements, 0.1, 50.0, ramp=0.2)
    assert contact.evaluate(nodes).energy == 0.0
    for overlap in (0.006, 0.05):
        x = nodes.copy()
        x[half:, 2] -= 0.2 + overlap
        out = contact.evaluate(x)
        r = 0.02
        p = 50.0 * overlap**2 / (2 * r) if overlap < r else 50.0 * (overlap - r / 2)
        up = out.forces.reshape(-1, 3)[half:].sum(axis=0)
        # half of the points face the line between two triangles, which both press them a little
        assert -2.0 * p * 1.08 < up[2] < -2.0 * p and np.abs(up[:2]).max() < 1e-12
        assert out.area == pytest.approx(2.0) and out.overlap == pytest.approx(overlap)
        assert np.abs(out.forces.reshape(-1, 3).sum(axis=0)).max() < 1e-12


def test_a_point_as_near_to_two_walls():
    """A small wall in the corner of two others, moved from the one to the other: the forces
    change little by little where the nearest one changes, or Newton's method never ends."""
    floor, e_floor = wall(0.0)
    upright = floor[:, [2, 1, 0]] * [-1.0, 1.0, 1.0]
    small, e_small = wall(0.0, n=1)
    small = (small - [0.5, 0.5, 0.0]) * [0.1, 0.1, 1.0]
    small = small @ (np.array([[1, 0, -1], [0, 2**0.5, 0], [1, 0, 1]]) / 2**0.5)
    nodes = np.vstack([floor, upright, small + 0.5])
    elements = np.vstack([e_floor, e_floor + len(floor), e_small + 2 * len(floor)])
    contact = WallContact(nodes, elements, 0.1, 50.0)
    assert contact.evaluate(nodes).energy == 0.0
    forces = []
    for s in np.linspace(-0.03, 0.03, 601):
        x = nodes.copy()
        x[2 * len(floor) :] = small + np.array([0.07 + s, 0.4, 0.07 - s])
        forces.append(contact.evaluate(x, tangent=False).forces)
    change = np.abs(np.diff(forces, axis=0)).max(axis=1)
    assert np.abs(forces[0]).max() > 0.0
    assert change.max() < 0.01 * np.abs(forces).max()


@pytest.mark.parametrize("seed", [0, 1])
def test_exact_derivatives(seed):
    nodes, elements, half = two_walls(0.3, 0.3)
    contact = WallContact(nodes, elements, 0.1, 50.0)
    rng = np.random.default_rng(seed)
    x = nodes + 0.01 * rng.normal(size=nodes.shape)
    x[half:] += [0.45, 0.07, -0.27]  # feet on faces, edges and corners
    out = contact.evaluate(x)
    assert out.energy > 0.0
    v, h = rng.normal(size=x.shape), 1e-6
    above, below = (contact.evaluate(x + s * v, tangent=False) for s in (h, -h))
    assert above.stiffness is None
    assert (above.energy - below.energy) / (2 * h) == pytest.approx(out.forces @ v.ravel())
    change = out.stiffness @ v.ravel()
    np.testing.assert_allclose((above.forces - below.forces) / (2 * h), change,
                               atol=1e-5 * np.abs(change).max())  # fmt: skip
    assert abs(out.stiffness - out.stiffness.T).max() < 1e-10


def test_linked_elements_do_not_touch():
    """The elements of one wall, neighbours or not, at rest: nothing presses."""
    nodes, elements = wall(0.0, n=12, thickness=0.2)  # elements shorter than the thickness
    out = WallContact(nodes, elements, 0.2, 50.0).evaluate(nodes)
    assert out.energy == 0.0 and out.stiffness is None


def test_a_wall_gone_through_another():
    nodes, elements, half = two_walls(0.15)
    contact = WallContact(nodes, elements, 0.1, 50.0)
    near, through, far = nodes.copy(), nodes.copy(), nodes.copy()
    near[half:, 2] -= 0.1
    through[half:, 2] -= 0.2
    far[half:, 2] += 0.5
    assert not contact.crossed(nodes, near)
    assert contact.crossed(nodes, through)
    assert not contact.crossed(far, nodes)
    with pytest.raises(ValueError, match="positive"):
        WallContact(nodes, elements, 0.0, 50.0)
