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


def assert_bosses_and_planes(part, bolts, lengths, near):
    """Points on the grid of the voxels carried on past the box of a ``part``: all those of the
    bosses of its ``bolts`` are solid, and none of those ``near`` the axis of a bolt, behind its
    plane, is in the part."""
    axes = [o + (np.arange(-n, 2 * n) + 0.5) * h
            for o, n, h in zip(part.origin, part.shape, part.spacing, strict=True)]  # fmt: skip
    x = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    solid, inside = np.zeros(x.shape[:3], dtype=bool), np.zeros(x.shape[:3], dtype=bool)
    box = tuple(slice(n, 2 * n) for n in part.shape)
    solid[box], inside[box] = part.solid, part.inside
    for f, length in zip(bolts, lengths, strict=True):
        along = (x - f.location) @ f.side
        away = np.linalg.norm(x - f.location - along[..., None] * f.side, axis=-1)
        boss = (along > 1e-9) & (along < length - 1e-9)
        boss &= (away > 0.5 * f.hole) & (away < 0.5 * (f.head or 1.5 * f.nominal) + 0.4)
        assert boss.sum() > 50 and solid[boss].all(), f.name
        behind = (along < -1e-9) & (away < near)
        assert behind.any() == (near > 0) and not inside[behind].any(), f.name


UP, ASIDE = (0, 0, 1), (1, 0, 0)


@pytest.mark.parametrize("tilt", [0.0, 0.2])
@pytest.mark.parametrize("size, held, facing, own", [
    ("M4", [(0, 0, 0), (36, 0, 0)], UP, [(0, 20, 0), (36, 20, 0)]),
    ("M8", [(0, 0, 0), (36, 0, 0)], UP, [(0, 24, 0), (36, 24, 0)]),
    ("M4", [(0, 0, 0), (36, 0, 0)], UP, [(0, 20, 5), (36, 20, 5)]),
    ("M4", [(0, 0, 0), (36, 0, 0)], UP, [(0, 20, 10), (36, 20, 10)]),
    ("M4", [(0, 0, 0), (36, 0, 0)], UP, [(0, 20, 20), (36, 20, 20)]),
    ("M8", [(0, 0, 0), (36, 0, 0)], UP, [(0, 13.8, 5), (36, 13.8, 5)]),
    ("M4", [(0, 0, 4), (0, 36, 4)], ASIDE, [(24, 0, 12), (24, 36, 12)]),
], ids=["flat", "flat M8", "step 5", "step 10", "step 20", "close on a step", "wall"])  # fmt: skip
def test_the_box_of_a_part_holds_its_bosses_and_stops_behind_its_planes(
    size, held, facing, own, tilt
):
    """Bolts on one plane, on two planes that face the same way, and on a wall beside a floor."""
    turn = np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]])
    fixed = [Fastener(f"F{i}", turn @ x, -turn @ facing, False, size) for i, x in enumerate(held)]
    own = [Fastener(f"L{i}", turn @ x, turn @ UP, True, size) for i, x in enumerate(own)]
    part = bolted_part(fixed, [Component("box", 0.2, turn @ [20, 10, -9], own)], ALUMINIUM, None,
                       1.5)  # fmt: skip
    length = 3.0 * fixed[0].nominal  # the one by default
    assert_bosses_and_planes(part, [*fixed, *own], 4 * [length], near=5.0)


def test_a_component_between_a_floor_and_a_ledge():
    """Its bolts look down, on a plane between those of the bolts that hold the part."""
    held = [(0, 0, 0), (0, 30, 0), (60, 0, 20), (60, 30, 20)]
    fixed = [Fastener(f"F{i}", x, UP, True, "M4") for i, x in enumerate(held)]
    own = [Fastener(f"L{i}", [30, y, 15], [0, 0, -1], True, "M4") for i, y in enumerate((0, 30))]
    part = bolted_part(fixed, [Component("box", 0.2, [30, 15, 25], own)], ALUMINIUM, None, 1.5)
    assert_bosses_and_planes(part, [*fixed, *own], 6 * [12.0], near=5.0)


def test_a_small_margin_cuts_no_boss_and_a_boss_that_is_lost_is_told():
    fixed = [Fastener(f"F{i}", [x, 0, 0], UP, True, "M8") for i, x in enumerate((0, 40))]
    own = [Fastener("L0", [20, 20, 0], UP, True, "M8")]
    mass = [Component("box", 0.2, [20, 20, -9], own)]
    part = bolted_part(fixed, mass, ALUMINIUM, None, 1.0, margin=3.0)
    assert_bosses_and_planes(part, [*fixed, *own], 3 * [24.0], near=0.0)
    assert np.allclose(part.size, [40 + 2 * 6.9, 20 + 2 * 6.9, 24 + 3.0])
    above = [Component("box", 0.2, [0, 0, 20], [Fastener("L0", [0, 0, 30], UP, True, "M8")])]
    with pytest.raises(ValueError, match="nothing of the boss of F0"):  # behind the plane of L0
        bolted_part(fixed, above, ALUMINIUM, None, 1.0)


def test_a_corner_of_the_box_past_the_plane_of_a_bolt():
    """A component that stands on a plate of 8 mm, and a box raised to 20 mm for a rib: the place
    of the component stays free."""
    fixed = [Fastener(f"F{i}", [0, y, 0], [0, 0, 1], True, "M4") for i, y in enumerate((0, 30))]
    own = [Fastener(f"L{i}", [36, y, 8], [0, 0, 1], False, "M4") for i, y in enumerate((0, 30))]
    part = bolted_part(fixed, [Component("box", 0.2, [36, 15, 14], own)], ALUMINIUM, None, 1.0,
                       depth=6.0, upper=(None, None, 20))  # fmt: skip
    assert part.size[2] == 20.0 and part.inside[..., -1].any()
    assert_bosses_and_planes(part, [*fixed, *own], 4 * [6.0], near=14.9)
    for corner in ((0, 0, None, 20), (None, 20)):
        with pytest.raises(ValueError, match="upper: x, y and z"):
            bolted_part(fixed, [Component("box", 0.2, [36, 15, 14], own)], ALUMINIUM, None, 1.0,
                        upper=corner)  # fmt: skip


def test_bolts_that_are_none():
    with pytest.raises(ValueError, match="a bolt of size"):
        Fastener("A", [0, 0, 0], [0, 0, 1], True, "M7")
    with pytest.raises(ValueError, match="a nonzero vector"):
        Fastener("A", [0, 0, 0], [0, 0, 0], True, "M4")
    assert Fastener("A", [0, 0, 0], [0, 0, 1], True, "#12").hole == pytest.approx(5.4864)
    with pytest.raises(ValueError, match="no clearance hole is known for a bolt of size #12"):
        Fastener("A", [0, 0, 0], [0, 0, 1], False, "#12")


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
