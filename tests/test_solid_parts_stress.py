"""Limits on the stresses of the parts designed for their stiffness: the stresses against a beam and
a uniform strain, the sensitivities against finite differences, and designs held to the yield of
their solid."""

import json

import numpy as np
import pytest

from morphogen.cli import main
from morphogen.config import ConfigError
from morphogen.optimization.solid_parts import optimizer
from morphogen.optimization.solid_parts.optimizer import SolidPartOptimization
from morphogen.optimization.solid_parts.part import SolidPart
from morphogen.optimization.solid_parts.run import build_solid_part_design, load_solid_part_config


def beam(shape=(30, 10, 1), size=(3.0, 1.0, 0.1), force=1.0, others=None, **options):
    """Held at its left end, and pulled down at the middle of the other; ``others``: more cases."""
    return SolidPart(size, shape, [{"type": "fixed", "plane": {"x": "min"}}], young=1.0,
                         poisson=0.3, density=1.0, cases={"down": [
                             {"type": "force", "box": [[3.0, 0.4, 0.0], [3.0, 0.6, 0.1]],
                              "value": [0, -force, 0]}], **(others or {})}, **options)  # fmt: skip


def test_the_stress_of_a_beam_of_three_voxels_is_that_of_its_skin():
    height, width, long = 0.6, 0.2, 6.0
    part = SolidPart((long, height, width), (30, 3, 1), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [0, 1.0, 0]},
    ], young=1000.0, poisson=0.3, density=0.0)  # fmt: skip
    o = SolidPartOptimization(part, limits={"volume_fraction": 0.5, "stress": 50.0}, apart=0.5)
    state = o.solved(part.inside)
    stress, ratios = o.strength.stresses(state.displacements)
    x = part.centres().reshape(-1, 3)[o.strength.places]
    middle = np.flatnonzero((np.abs(x[:, 0] - 3.1) < 1e-9) & (x[:, 1] > 0.4))
    skin = (long - 3.1) * 0.5 * height / (width * height**3 / 12)  # M c / I
    # the points: the centres of the faces x-, y-, z-, x+, y+, z+
    assert np.abs(stress[middle, 4, 0, 0]) == pytest.approx(skin, rel=2e-3)
    assert ratios[middle, 4, 0] * 50.0 == pytest.approx(skin, rel=2e-3)
    # and the centre of the voxel sees two thirds of it: what the faces are for
    centre = 0.5 * np.abs(stress[middle, 0, 0, 0] + stress[middle, 3, 0, 0])
    assert centre == pytest.approx(skin * 2 / 3, rel=0.02)
    assert np.all(x[:, 0] > 0.5)


def test_the_sensitivities_of_the_largest_stresses_are_those_of_finite_differences():
    rng = np.random.default_rng(3)
    part = SolidPart((6, 3, 3), (6, 3, 3), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "mass", "box": [[6, 0, 0], [6, 1, 3]], "value": 2.0, "at": [7, 0, 1]},
    ], young=100.0, poisson=0.3, density=0.05, cases={
        "push": [{"type": "traction", "plane": {"z": "max"}, "value": [0.1, 0, -0.2]}],
        "weight": [{"type": "gravity", "value": [0, 1.0, -3.0]}],
    })  # fmt: skip
    o = SolidPartOptimization(part, "mass", limits={"stress": {"push": 2.0, "weight": 5.0}},
                              filter_radius=1.5, apart=0.6)  # fmt: skip
    o.strength.factor = np.array([0.7, 1.2])
    x = 0.05 + 0.9 * rng.random(int(o.free.sum()))
    d = rng.normal(size=x.size)

    def limits(values):
        rho, _ = o.physical(values, 4.0)
        o.strength._adjoint = None
        return o.analyse(rho, tolerance=(1e-12, 1e-11))[1]["stress"]

    _, slope = o.physical(x, 4.0)
    slopes = [o.backward(g, slope) @ d for g in limits(x)[1]]
    h = 1e-5
    differences = (limits(x + h * d)[0] - limits(x - h * d)[0]) / (2 * h)
    assert slopes == pytest.approx(differences, rel=1e-5)


def test_a_beam_as_light_as_its_yield_allows():
    part = beam()
    o = SolidPartOptimization(part, "mass", limits={"stress": 250.0}, filter_radius=0.25,
                              iterations=100, apart=0.15)  # fmt: skip
    full = o.strength.worst(o.solved(part.inside).displacements) * 250.0
    design = o.run()
    assert full[0] < 250.0 < 1.6 * full[0]  # the whole block has a margin, not a large one
    assert design.excess <= 0.0 and design.joins and design.fraction < 0.75
    assert design.stresses["down"] == pytest.approx(250.0, rel=0.1)
    field = design.fields()["stress"]
    assert field.max() == pytest.approx(design.stresses["down"] / 250.0)
    assert not field[~design.layout].any() and not field[0].any()  # the void, the held end
    data = design.summary()
    assert data["stresses"] == design.stresses and data["optimization"]["apart"] == 0.15
    assert design.history["stress"][-1] > 0.0
    # its body shows a higher stress: the limit of the voxels is lowered in the same ratio
    assert o.refine(design, {"down": 249.0}) is None
    o.iterations = 40
    after = o.refine(design, {"down": 280.0})
    lowered = 250.0**2 / 280.0
    assert o.strength.limits[0] == pytest.approx(lowered)
    assert after.stresses["down"] <= lowered * (1 + 1e-9) and after.mass > design.mass
    assert after.excess < -0.05  # against what is allowed


def test_the_best_design_under_a_stress_is_told_with_its_own_values(monkeypatch):
    # the iterations go on without a better one, and end
    monkeypatch.setattr(optimizer, "PATIENCE", 5)
    o = SolidPartOptimization(beam((15, 5, 1)), "mass", limits={"stress": 250.0}, projection=4.0,
                              filter_radius=0.4, iterations=150, apart=0.3,
                              tolerance=1e-7)  # fmt: skip
    design = o.run()
    told, last = design.summary()["before_projection"], design.history["fraction"][-1]
    assert design.converged and told["fraction"] != last
    share = design.density.sum() / o.part.inside.sum()
    assert share == pytest.approx(told["fraction"], rel=1e-9) != last


def test_a_case_without_a_load_changes_nothing():
    nothing = {"type": "force", "box": [[3.0, 0.4, 0.0], [3.0, 0.6, 0.1]], "value": [0, 0.0, 0]}
    designs = [SolidPartOptimization(part, "mass", limits={"stress": 250.0}, filter_radius=0.25,
                                     iterations=12, apart=0.15).run()
               for part in (beam(), beam(others={"rest": [nothing]}))]  # fmt: skip
    assert np.isfinite(designs[1].density).all() and designs[1].stresses["rest"] == 0.0
    assert designs[1].history["objective"] == pytest.approx(designs[0].history["objective"],
                                                            rel=1e-3)  # fmt: skip


def test_a_corner_is_mended_by_the_voxels_around_it():
    o = SolidPartOptimization(beam(), "mass", limits={"stress": 300.0}, filter_radius=0.15,
                              apart=0.15)  # fmt: skip
    frame = np.zeros((30, 10, 1), dtype=bool)
    frame[:, :3], frame[:, -3:], frame[-3:] = True, True, True
    state = o.solved(frame)
    hot = o.strength.passed(state.displacements, frame)
    assert 0 < hot.sum() < 60 and not hot[~frame].any()
    kept, state, excess = o._mended(frame, state, frame.astype(float))
    assert excess <= 0.0 and kept[frame].all() and kept.sum() < 260
    assert o.excess(o.solved(kept), kept) <= 1e-6


@pytest.mark.parametrize("limits, options, message", [
    ({"stress": {"up": 1.0}}, {}, "no case named up"),
    ({"stress": -1.0}, {}, "positive"),
    ({"stress": 1.0}, {"apart": -1.0}, "apart"),
    ({"stress": 1.0}, {"apart": 5.0}, "every voxel is within"),
])  # fmt: skip
def test_limits_refused(limits, options, message):
    with pytest.raises(ValueError, match=message):
        SolidPartOptimization(beam((6, 5, 1)), "mass", limits=limits, **options)


def test_the_stresses_alone_prove_no_bound():
    o = SolidPartOptimization(beam((6, 5, 1)), "mass", limits={"stress": 1e4})
    with pytest.raises(ValueError, match="prove no least mass"):
        o.bound()


SPEC = {
    "size": [24, 12, 5],
    "grid": [24, 12, 5],
    "young": 68900,
    "poisson": 0.33,
    "density": 2.7e-9,
    "conditions": [{"type": "fixed", "plane": {"x": "min"}}],
    "cases": {"down": [{"type": "force", "box": [[24, 4, 0], [24, 8, 5]], "value": [0, 0, -150]}]},
    "objective": "mass",
    "limits": {"stress": 184},
    "symmetry": "y",
    "iterations": 30,
}


def test_a_design_is_taken_again_until_its_smooth_body_bears_its_loads(tmp_path, capsys):
    spec = {**SPEC, "body": {"size": 1.5, "passes": 1}}
    text = json.dumps({"solid_part_design": spec, "outputs": {"name": "b", "image": ["npz"]}})
    (tmp_path / "b.json").write_text(text, encoding="utf-8")
    assert main(["optimize", str(tmp_path / "b.json"), "-o", str(tmp_path / "out")]) == 0
    assert "largest stress down" in capsys.readouterr().out
    data = json.loads((tmp_path / "out" / "solid_part_design.json").read_text(encoding="utf-8"))
    assert data["stresses"]["down"] <= 184 * (1 + 1e-9) and data["excess"] <= 0.0
    assert (tmp_path / "out" / "b_stress.npz").stat().st_size > 0
    body = data["body"]
    assert body["excess"] == pytest.approx(body["stresses"]["down"] / 184 - 1.0)
    passes = body.get("passes")
    if passes is None:
        assert body["excess"] <= 5e-3
    else:
        first, second = passes
        assert first["excess"] > 5e-3
        assert second["limits_of_the_voxels"]["down"] < 184
        assert body["excess"] <= first["excess"]


@pytest.mark.parametrize("change, message", [
    ({"bound": True}, "prove no least mass"),
    ({"body": {"passes": -1}}, "passes"),
    ({"limits": {"stress": "allowed"}}, "with a bracket"),
])  # fmt: skip
def test_configurations_refused(change, message, tmp_path):
    with pytest.raises(ConfigError, match=message):
        build_solid_part_design(load_solid_part_config({"solid_part_design": {**SPEC, **change}},
                                                     base_dir=tmp_path))  # fmt: skip
