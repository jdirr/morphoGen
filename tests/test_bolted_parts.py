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
