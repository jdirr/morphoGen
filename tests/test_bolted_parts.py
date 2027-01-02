"""Parts held and loaded by bolts (morphogen.optimization.solid_parts.bolts), whatever gives the
bolts; the bodies of designs checked for buckling."""

import numpy as np
import pytest

from morphogen.optimization import SolidPartOptimization
from morphogen.optimization.solid_parts import (
    Component,
    Fastener,
    SolidPart,
    bolt_forces,
    bolted_part,
)

G = 9806.65
ALUMINIUM = {"young": 70e3, "poisson": 0.33, "density": 2700}


def plate():
    """Two screws that hold a part 36 mm long, two threads in it that hold 0.2 kg."""
    fixed = [Fastener("A", [0, 0, 6], [0, 0, 2], True, "M4"),
             Fastener("B", [36, 0, 6], [0, 0, 1], True, "M4")]  # fmt: skip
    own = [Fastener(name, [x, 18, 6], [0, 0, 1], True, "M4") for name, x in (("C", 8), ("D", 28))]
    return fixed, [Component("camera", 0.2, [18, 18, 0], own)]


def test_a_part_between_bolts():
    fixed, components = plate()
    assert fixed[0].direction.tolist() == [0, 0, 1] and components[0].fasteners[0].hole == 4.0
    cases = {"down": [0, 0, -30 * G], "aside": [20 * G, 0, 0]}
    part = bolted_part(fixed, components, ALUMINIUM, cases, 2.0, margin=8.0, depth=6.0,
                       upper=(None, None, 12.0))  # fmt: skip
    assert part.case_names == ("down", "aside") and part.density == pytest.approx(2.7e-9)
    assert part.origin == pytest.approx((-8, -8, 6)) and part.size == pytest.approx((52, 34, 6))
    ((carried, link),) = part.carried
    assert carried == pytest.approx(2e-4) and link.point == pytest.approx([18, 18, 0])
    forces = bolt_forces(components, cases, 6.0)
    assert set(forces) == set(cases) and set(forces["down"]) == {"C", "D"}
    np.testing.assert_allclose(forces["down"]["C"], [0, 0, -0.1 * 30 * G * 1e-3], atol=1e-9)
    np.testing.assert_allclose(sum(forces["aside"].values()), [0.2 * 20 * G * 1e-3, 0, 0],
                               atol=1e-9)  # fmt: skip
    # the mass below its bolts pulls one and pushes the other
    assert forces["aside"]["C"][2] * forces["aside"]["D"][2] < 0
    tab = bolted_part(fixed, components, ALUMINIUM, cases, 2.0, margin=8.0, depth=6.0,
                      upper=(None, None, 12.0), only=("A", "C"))  # fmt: skip
    assert tab.carried == [] and tab.size[0] < 30
    light = bolted_part(fixed, components, ALUMINIUM, None, 2.0, margin=8.0, depth=6.0,
                        upper=(None, None, 12.0))  # fmt: skip
    assert light.case_names == ()
    with pytest.raises(ValueError, match="no bolt named X"):
        bolted_part(fixed, components, ALUMINIUM, cases, 2.0, depth={"X": 3.0})
    with pytest.raises(ValueError, match="with the load cases"):
        bolted_part(fixed, components, ALUMINIUM, None, 2.0, only=("A", "C"))


def connected(bolts, lengths, place, force):
    """The force on each bore and its moment about the middle of the bore when a connection that
    adds no stiffness joins a force at a ``place`` to points spread over the walls of the bores:
    at each, the traction a + b x (point - place), balanced by the force."""
    turn, rows = 2 * np.pi * np.arange(36) / 36, (np.arange(200) + 0.5) / 200
    circle, walls = np.stack([np.cos(turn), np.sin(turn)], axis=1), []
    for bolt, length in zip(bolts, lengths, strict=True):
        ring = 0.5 * bolt.hole * circle @ np.linalg.svd(bolt.side[None])[2][1:]
        along = length * rows[:, None, None] * bolt.side
        walls.append((bolt.location + ring + along).reshape(-1, 3) - place)
    weights = [0.5 * bolt.hole * length for bolt, length in zip(bolts, lengths, strict=True)]
    balance = np.zeros((6, 6))
    for k, unit in enumerate(np.eye(6)):
        for x, w in zip(walls, weights, strict=True):
            f = w * (unit[:3] + np.cross(unit[3:], x))
            balance[:, k] += [*f.sum(axis=0), *np.cross(x, f).sum(axis=0)]
    motion = np.linalg.solve(balance, [*force, 0, 0, 0])
    out = []
    for x, w in zip(walls, weights, strict=True):
        f = w * (motion[:3] + np.cross(motion[3:], x))
        out.append((f.sum(axis=0), np.cross(x - x.mean(axis=0), f).sum(axis=0)))
    return out


@pytest.mark.parametrize("places", [[(30, 0), (30, 40)], [(30, 0), (30, 20), (30, 40)],
                                    [(30, 0), (30, 40), (50, 20)]])  # fmt: skip
def test_the_pieces_of_a_part_bear_the_moments_of_their_bolts(places):
    """Each piece has the force and the moment of its bolt by a connection drawn with points, and
    the pieces together the whole load, which the forces alone are not for bolts in a line."""
    own = [Fastener(f"L{i}", [*p, 0], [0, 0, 1], True, "M4") for i, p in enumerate(places)]
    fixed = [Fastener(f"F{i}", [x - 22, y, 0], [0, 0, 1], True, "M4")
             for i, (x, y) in enumerate(places)]  # fmt: skip
    component = Component("box", 0.5, [33.0, 17.0, -29.0], own)
    depth = {f.name: 6.0 + 1.5 * i for i, f in enumerate(own)}
    cases = {"x": [30 * G, 0, 0], "y": [0, 20 * G, 0], "z": [7 * G, 0, -30 * G]}
    total = {k: np.zeros((2, 3)) for k in cases}
    for i, bolt in enumerate(own):
        piece = bolted_part(fixed, [component], ALUMINIUM, cases, 1.5, margin=5.0, depth=depth,
                            only=(f"F{i}", bolt.name))  # fmt: skip
        middle = bolt.location + 0.5 * depth[bolt.name] * bolt.side
        for k, (name, a) in enumerate(cases.items()):
            weight = 0.5e-3 * np.asarray(a, dtype=float)
            force, moment = connected(own, list(depth.values()), component.position, weight)[i]
            nodal = piece.forces[..., k]
            size = np.linalg.norm(weight)
            np.testing.assert_allclose(nodal.sum(axis=0), force, atol=1e-4 * size)
            np.testing.assert_allclose(np.cross(piece.nodes - middle, nodal).sum(axis=0), moment,
                                       atol=1e-3 * size)  # fmt: skip
            about = np.cross(piece.nodes - component.position, nodal).sum(axis=0)
            total[name] += [nodal.sum(axis=0), about]
    for name, a in cases.items():
        np.testing.assert_allclose(total[name][0], 0.5e-3 * np.asarray(a), atol=1e-8)
        np.testing.assert_allclose(total[name][1], 0.0, atol=1e-6)
    forces = bolt_forces([component], cases, depth)["x"]
    missed = sum(np.cross(f.location + 0.5 * depth[f.name] * f.side - component.position,
                          forces[f.name]) for f in own)  # fmt: skip
    weight = 0.5e-3 * 30 * G * 29.0  # about the line of the bolts
    assert (np.linalg.norm(missed) > weight) == (len({x for x, _ in places}) == 1)


def test_bolts_that_are_none():
    with pytest.raises(ValueError, match="a bolt of size"):
        Fastener("A", [0, 0, 0], [0, 0, 1], True, "M7")
    with pytest.raises(ValueError, match="a nonzero vector"):
        Fastener("A", [0, 0, 0], [0, 0, 0], True, "M4")


def test_the_buckling_of_the_body_of_a_design():
    """A strut whose voxels are all solid: the factor of its body is Euler's, and the same pull
    does not buckle it but reversed."""
    young, size = 1000.0, (2.0, 2.0, 20.0)
    end = {"plane": {"z": "max"}}
    part = SolidPart(size, (4, 4, 40), [{"type": "fixed", "plane": {"z": "min"}}],
                     young=young, poisson=0.3, density=1e-9,
                     cases={"push": [{"type": "force", "value": [0, 0, -1.0], **end}],
                            "pull": [{"type": "force", "value": [0, 0, 2.0], **end}]},
                     zones=[{"type": "solid", "box": [[0, 0, 0], [2, 2, 19]]}])  # fmt: skip
    design = SolidPartOptimization(part, limits={"volume_fraction": 1.0}, iterations=1).run()
    mesh = design.body.mesh(1.0, 2, mesher="stuffing")
    checked = design.body.check(mesh=mesh, buckling=True)
    assert "buckling" not in design.body.check(mesh=mesh)
    exact = young * size[0] ** 4 / 12 * (0.5 * np.pi / size[2]) ** 2
    push, pull = checked["buckling"]["push"], checked["buckling"]["pull"]
    assert push["critical"] == pytest.approx(exact, rel=3e-2) and push["reversed"] is None
    assert pull["critical"] is None and pull["reversed"] == pytest.approx(0.5 * push["critical"])
