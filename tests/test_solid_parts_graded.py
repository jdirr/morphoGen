"""Graded parts: the cells of a family in the voxels of a solid part, against derivatives by
differences, exact laws, the bound of every design, and their cells drawn and solved."""

import json

import numpy as np
import pytest

from morphogen.cli import main
from morphogen.config import ConfigError
from morphogen.optimization import CellFamily, DensityLaw, SolidPart, SolidPartOptimization
from morphogen.optimization.multigrid import _brick_law
from morphogen.optimization.solid_parts import GradedPartOptimization
from morphogen.optimization.solid_parts.run import load_solid_part_config

YOUNG, POISSON = 1000.0, 0.3


def law(power=2.0, least=0.1, poisson=POISSON, soft=0.5, young=1.0):
    """Cubic cells stiffer along their axes: a law in closed form."""
    rho = np.linspace(least, 1.0, 10)
    full = _brick_law(young, poisson)
    axes = np.diag([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) * soft * young
    c = rho[:, None, None] ** power * full + (rho * (1 - rho))[:, None, None] * axes * least
    return DensityLaw(rho, stiffness=c, name="cubic")


def cantilever(shape=(12, 6, 4), density=0.0, **options):
    conditions = [{"type": "fixed", "plane": {"x": "min"}}]
    if density:
        conditions.append({"type": "mass", "plane": {"x": "max"}, "value": 2e-3,
                           "at": [shape[0] + 1.0, 0.5 * shape[1], 0.5 * shape[2]]})  # fmt: skip
    cases = {"down": [{"type": "force", "plane": {"x": "max"}, "value": [0, -1, 0]}],
             "aside": [{"type": "force", "plane": {"x": "max"}, "value": [0, 0, 1]}]}  # fmt: skip
    if density:
        cases["weight"] = [{"type": "gravity", "value": [0, -9.81, 0]}]
    return SolidPart(shape, shape, conditions, young=YOUNG, poisson=POISSON, density=density,
                     cases=cases, **options)  # fmt: skip


def test_derivatives():
    """Of the compliances, with the weight of the part, and of the frequencies, in both fields and
    in the two stages, by differences."""
    part = cantilever((6, 4, 2), density=1e-5)
    o = GradedPartOptimization(part, limits={"volume_fraction": 0.5, "frequency": 1.0},
                               cells=law(), modes=2)  # fmt: skip
    rng = np.random.default_rng(1)
    n = part.n_elements
    for sought in (True, False):
        y = np.concatenate([rng.uniform(0.05, 1.0, n), rng.uniform(0.15, 0.95, n)])
        if not sought:
            y[:n] = 1.0
        d = rng.normal(size=2 * n) * np.tile(~part.solid.ravel(), 2)
        d[:n] *= sought

        def at(y, sought=sought):
            return o.solve_with(*y.reshape(2, *part.shape), tolerance=(1e-12, 1e-12),
                                sought=sought)[1]  # fmt: skip

        out, h = at(y), 1e-5
        high, low = at(y + h * d), at(y - h * d)
        for key in ("compliances", "eigenvalues"):
            slope = (high[key][0] - low[key][0]) / (2 * h)
            assert out[key][1] @ d == pytest.approx(slope, rel=2e-5)
        slope = (high["fraction"] - low["fraction"]) / (2 * h)
        assert out["material"] @ d == pytest.approx(slope, rel=1e-6)


def test_cells_of_a_law():
    """The stiffness of the voxels is that of the law for the solid of the part, whatever the one it
    was made of; the whole solid at a density of 1."""
    part = cantilever((4, 2, 2))
    one = GradedPartOptimization(part, limits={"volume_fraction": 0.5}, cells=law())
    two = GradedPartOptimization(part, limits={"volume_fraction": 0.5}, cells=law(young=70.0))
    chi, rho = np.ones(part.shape), np.linspace(0.1, 1.0, 16).reshape(part.shape)
    a, b = (o.stiffness(chi, rho, sought=False)[0] for o in (one, two))
    assert a == pytest.approx(b)
    free = ~part.solid.ravel()
    assert a[free] == pytest.approx(YOUNG * law().stiffness_at(rho.ravel()[free]))
    full = one.solve_with(chi, chi, sought=False)[0]
    assert full.compliances == pytest.approx(part.solve(chi, chi).compliances, rel=1e-6)


def test_design_between_its_bound_and_even_cells():
    """A cantilever under two loads: stiffer than the same mass of even cells and than graded ones
    without a layout, above the bound of every design; its limit met, its layout void or cell, its
    densities in the range of the cells; symmetric as asked."""
    part = cantilever()
    options = {"limits": {"volume_fraction": 0.35}, "cells": law(), "symmetry": "z"}
    design = GradedPartOptimization(part, **options, iterations=150).run()
    plain = GradedPartOptimization(part, **options, layout=False, iterations=60).run()
    even = plain.optimization.solve_with(np.ones(part.shape), np.where(part.solid, 1.0, 0.35),
                                         sought=False)[0]  # fmt: skip
    assert design.converged and design.fraction == pytest.approx(0.35, rel=2e-3)
    assert design.value < plain.value < float(even.compliances.sum())
    assert design.value > design.certify().value and 0 < design.distance < 1.5
    held = design.layout & ~part.solid
    assert design.density[held].min() >= 0.1 - 1e-12 and not design.density[~design.layout].any()
    assert np.array_equal(design.layout, np.flip(design.layout, 2))
    assert np.allclose(design.density, np.flip(design.density, 2), atol=1e-6)
    assert np.array_equal(part.joined(design.layout), design.layout)
    assert plain.layout.all() and plain.density.min() >= 0.1 - 1e-12
    beta = np.array(design.history["beta"])
    assert beta.max() == 32 and beta[-1] == 0  # the densities of the layout, at the end
    report = design.summary()
    assert report["bound"]["distance"] == design.distance and report["cells"]["least"] >= 0.1 - 1e-9
    assert report["relaxed"] == design.relaxed == pytest.approx(design.value, rel=0.15)
    assert set(design.fields()) == {"density", "layout"}


def test_cells_that_bend_leave_room_for_the_void():
    """Cells whose stiffness is their share of the solid need no layout to be the best: the design
    is within 2 % of the bound; of cells in the square of their density, farther."""
    part = cantilever((10, 5, 2))
    rho = np.linspace(0.01, 1.0, 5)
    ideal = DensityLaw(rho, stiffness=rho[:, None, None] * _brick_law(1.0, POISSON))
    options = {"limits": {"volume_fraction": 0.4}, "layout": False, "iterations": 150,
               "filter_radius": 0.5}  # fmt: skip
    best = GradedPartOptimization(part, cells=ideal, **options).run()
    worse = GradedPartOptimization(part, cells=law(), **options).run()
    best.certify(tolerance=2e-3)
    assert 0 <= best.distance < 0.02
    assert worse.value > 1.2 * best.value


def test_least_mass_and_frequency():
    """The least mass under a deflection and a frequency, both met; then the highest frequency for
    this mass: another local optimum, within 7 % of what the first design had."""
    part = cantilever((10, 5, 4), density=1e-5)
    full = SolidPartOptimization(part, limits={"volume_fraction": 0.99, "frequency": 1.0})
    solid = full.solved(part.inside)
    goal = 0.6 * float(solid.frequencies[0])
    caps = {"down": 3.0 * float(solid.compliances[0])}
    light = GradedPartOptimization(part, "mass", limits={"frequency": goal, "compliance": caps},
                                   cells=law(), iterations=150).run()  # fmt: skip
    assert light.excess < 2e-3 and light.fraction < 0.75
    assert light.frequencies[0] >= goal * (1 - 2e-3)
    assert light.compliances["down"] <= caps["down"] * (1 + 2e-3)
    high = GradedPartOptimization(part, "frequency", limits={"volume_fraction": light.fraction},
                                  cells=law(), iterations=150).run()  # fmt: skip
    assert high.value > 0.93 * goal and high.excess < 2e-3


@pytest.fixture(scope="module")
def family():
    x = 2 * np.pi * (np.arange(16) + 0.5) / 16
    x, y, z = np.meshgrid(x, x, x, indexing="ij")
    return CellFamily(np.cos(x) + np.cos(y) + np.cos(z) > 0.3, name="schwarz")


def test_cells_drawn_and_solved(family):
    """The cells of a family drawn at three sizes in the part: their mass is that of the design, and
    the smaller they are the nearer the part is to the homogenized one."""
    part = SolidPart((16, 8, 8), (16, 8, 8), [
        {"type": "fixed", "plane": {"x": "min"}},
        {"type": "force", "plane": {"x": "max"}, "value": [0, -1, 0]},
    ], young=YOUNG, poisson=POISSON)  # fmt: skip
    o = GradedPartOptimization(part, limits={"volume_fraction": 0.5}, cells=family, samples=5,
                               layout=False, iterations=25, filter_radius=4.0)  # fmt: skip
    design = o.run()
    drawn = [design.resolve(size, 16) for size in (8.0, 4.0, 2.0)]
    assert design.resolved == drawn and design.summary()["resolved"][0] is drawn[0]
    for one in drawn:
        assert one["fraction"] == pytest.approx(design.fraction, rel=2e-3)
        assert one["ratio"] == pytest.approx(one["objective"] / design.value)
    away = [abs(one["ratio"] - 1.0) for one in drawn]
    assert away[0] > 1.5 * away[1] > 3.0 * away[2] and away[2] < 0.04
    image = design.drawing(4.0, 8)
    assert image.data.shape == (32, 16, 16) and image.spacing == pytest.approx((0.5,) * 3)
    assert image.data[:2].min() >= 0 and np.all(image.data[-2:] == 1.0)  # (the loaded face)
    for size, voxels in ((5.0, 8), (4.0, 6)):
        with pytest.raises(ValueError, match=r"cell_size|multiple"):
            design.draw(size, voxels)


def test_refusals(family):
    part = cantilever((4, 4, 2))
    limits = {"volume_fraction": 0.5}
    for bad, words in (
        ({"cells": law(poisson=0.2)}, "Poisson"),
        ({"cells": "gyroid"}, "a CellFamily"),
        ({"cells": DensityLaw([0.1, 0.5], stiffness=np.stack([np.eye(6)] * 2))}, "density 1"),
        ({"limits": {**limits, "stress": 1.0}}, "no stress"),
        ({"layout": False, "limits": {"volume_fraction": 0.3}}, "the lightest cells"),
        ({"finish": 0}, "finish"),
    ):
        with pytest.raises(ValueError, match=words):
            GradedPartOptimization(part, **{"limits": limits, "cells": law(), **bad})
    over = law()
    over = DensityLaw(over.densities, stiffness=over.stiffness * (2 - over.densities)[:, None, None]
                      / over.densities[:, None, None])  # fmt: skip
    with pytest.raises(ValueError, match="stiffer than its share"):
        GradedPartOptimization(part, limits=limits, cells=over)
    design = GradedPartOptimization(part, limits=limits, cells=law(), iterations=2, finish=1).run()
    with pytest.raises(ValueError, match="CellFamily"):
        design.draw(4.0, 4)


SPEC = {
    "size": [8, 4, 4], "grid": [8, 4, 4], "young": YOUNG, "poisson": POISSON,
    "conditions": [{"type": "fixed", "plane": {"x": "min"}},
                   {"type": "force", "plane": {"x": "max"}, "value": [0, -1, 0]}],
    "limits": {"volume_fraction": 0.5}, "iterations": 12, "projection": 2,
    "cells": {"model": {"type": "tpms", "surface": "schwarz_p", "variant": "sheet",
                        "volume_fraction": 0.4}, "voxels": 16, "samples": 4, "finish": 5},
    "resolve": {"cell_size": 4.0, "voxels": 8},
}  # fmt: skip


def test_configuration(tmp_path, capsys):
    """A part filled with a surface of the registry, from a file to its images, its law and the
    surface of its cells."""
    out = {"directory": "out", "name": "b", "image": ["npz"], "drawing": ["npz", "stl"]}
    path = tmp_path / "part.json"
    path.write_text(json.dumps({"solid_part_design": SPEC, "outputs": out}), encoding="utf-8")
    assert main(["optimize", str(path)]) == 0
    said = capsys.readouterr().out
    assert "graded cells, homogenized" in said and "drawn and solved" in said
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["b_cells.npz", "b_cells.stl", "b_density.npz", "b_layout.npz", "history.csv",
                     "solid_part_design.json"]  # fmt: skip
    data = json.loads((tmp_path / "out" / "solid_part_design.json").read_text(encoding="utf-8"))
    assert data["resolved"][0]["voxels"] == 8 and data["law"]["check"]["stiffness"]
    assert data["optimization"]["finish"] == 5 and data["cells"]["least"] > 0
    data["law"].pop("check")
    DensityLaw.from_dict(data["law"]).save(tmp_path / "law.json")
    spec = {**SPEC, "cells": {"law": "law.json", "layout": False}}
    del spec["resolve"]
    cfg = load_solid_part_config({"solid_part_design": spec}, base_dir=tmp_path)
    assert cfg.cells == spec["cells"] and cfg.body is None


@pytest.mark.parametrize(("change", "words"), [
    ({"cells": {"voxels": 8}}, "one of design, model"),
    ({"cells": None}, "those of the cells"),
    ({"cells": {"law": "law.json"}}, "a law alone is not drawn"),
    ({"body": True}, "body: not with cells"),
    ({"architecture": {"cell": 2, "thickness": 1}}, "architecture: not with cells"),
    ({"limits": {"volume_fraction": 0.5, "stress": 1.0}}, "stress: not with cells"),
    ({"finer": {"times": 2}}, "finer: neither"),
    ({"resolve": {"voxels": 8}}, "cell_size"),
])  # fmt: skip
def test_configurations_refused(change, words):
    with pytest.raises(ConfigError, match=words):
        load_solid_part_config({"solid_part_design": {**SPEC, **change}})
