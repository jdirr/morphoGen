"""Parts designed for the conduction of heat (theory notes §416): their finite elements against
exact solutions, the sensitivities against finite differences, the certified bound, the designs
of each kind of cell and their drawings, configuration files."""

from __future__ import annotations

import json

import numpy as np
import pytest

from morphogen.cli import main
from morphogen.config import ConfigError
from morphogen.optimization import (
    CellFamily,
    GridPart,
    HeatOptimization,
    MeshPart,
    conduction_bound,
    wall_conductivity,
)
from morphogen.optimization.cell import PeriodicCell
from morphogen.optimization.heat_run import load_heat_config

SINK = {"type": "temperature", "value": 0.0, "plane": {"x": "min"}}
SOURCE = {"type": "source", "value": 1.0}


def _plate(n=16, sink=0.25):
    """Half of a unit plate heated all over, cooled by a part of one side."""
    return GridPart((1.0, 0.5, 1.0), (n, n // 2, 1),
                    [{**SINK, "box": [[0, 0, 0], [0, sink, 1]]}, SOURCE])  # fmt: skip


def _family():
    cell = np.zeros((32, 32, 1), dtype=bool)
    cell[12:20] = cell[:, 14:18] = True  # stiffer along y than along x
    return CellFamily(cell, name="cross")


def test_a_bar_heated_and_cooled_by_a_fluid():
    """k θ'' = -q, insulated at one end, a fluid at the other: exact on linear elements at the
    nodes; the dual energy of the solution is its compliance."""
    q, k, h, area = 3.0, 1.5, 2.0, 0.06
    part = GridPart((1.0, 0.3, 0.2), (20, 4, 3),
                    [{"type": "convection", "value": h, "ambient": 5.0, "plane": {"x": "max"}},
                     {"type": "source", "value": q}])  # fmt: skip
    state = part.solve(np.full(part.n_elements, k))
    assert state.temperature.max() == pytest.approx(5.0 + q / h + q / (2 * k), rel=1e-7)
    exact = area * q * (q / h + q / (3 * k))
    assert state.compliance == pytest.approx(exact, rel=2e-3)
    unit = np.eye(3)
    mesh = part.simplicial
    linear = mesh.solve(np.full(mesh.n_elements, k))
    dual = mesh.dual(linear.rise, k * unit, (k + 1e-9) * unit, area)
    assert dual == pytest.approx(linear.compliance, rel=1e-6)


def test_parts_refuse_two_sinks():
    with pytest.raises(ValueError, match="temperature"):
        GridPart((1, 1, 1), (4, 4, 1), [SINK, {**SINK, "value": 5.0, "plane": {"x": "max"}}])
    with pytest.raises(ValueError):
        GridPart((1, 1, 1), (4, 4, 1), [SOURCE])  # nowhere for the heat to leave


def test_the_bound_of_a_strip_is_exact():
    """A strip cooled over its whole end: the flux at x is q (1 - x), so that the best density
    is proportional to (1 - x) and C = q² (∫ (1 - x) dx)² / (k V) while it stays below 1 (void
    insulating); the bound comes within the void's contribution and the mesh of it."""
    volume = 0.3
    part = GridPart((1.0, 0.1, 1.0), (100, 2, 1), [SINK, SOURCE])
    bound = conduction_bound(part, volume, void=1e-6, tolerance=1e-4, iterations=300)
    exact = 0.1 * 0.25 / volume
    assert bound.value <= bound.relaxed
    assert bound.value <= exact * (1 + 1e-9)
    assert bound.value == pytest.approx(exact, rel=0.01)


def test_the_bound_holds_whenever_it_stops_and_below_every_design():
    part = _plate()
    rough, fine = (conduction_bound(part, 0.4, iterations=n) for n in (2, 60))
    assert rough.value <= fine.value * (1 + 1e-6) <= fine.relaxed * (1 + 1e-6)
    assert fine.gap < 5e-3
    rng = np.random.default_rng(0)
    for _ in range(5):  # any structure of the volume, on the simplices of the bound
        mesh = part.simplicial
        solid = np.zeros(mesh.n_elements)
        solid[rng.permutation(mesh.n_elements)[: int(0.4 * mesh.n_elements)]] = 1.0
        assert mesh.solve(1e-3 + (1 - 1e-3) * solid).compliance > fine.relaxed


def test_wall_conductivity_against_the_cells_themselves():
    """Exact for the walls of one direction, below the FFT solver for crossed walls, and its
    derivatives those of finite differences."""
    k, rho = wall_conductivity([[0.25, 0.0]], 1.0, 0.01)
    assert rho[0] == pytest.approx(0.25)
    assert np.allclose(k[0], [1 / (0.25 + 0.75 / 0.01), 0.25 + 0.75 * 0.01])
    n = 32
    solver = PeriodicCell((n, n, 1), physics="thermal", tol=1e-8)
    for a, b in ((8, 4), (16, 16), (2, 24)):
        cell = np.zeros((n, n, 1))
        cell[:a] = cell[:, :b] = 1.0
        full = np.diag(solver.solve(0.01 + 0.99 * cell)[0])[:2]
        low, density = wall_conductivity([[a / n, b / n]], 1.0, 0.01)
        assert density[0] == pytest.approx(cell.mean())
        assert np.all(low[0] <= full * (1 + 1e-6)) and np.all(low[0] > 0.5 * full)
        assert low[0].max() > 0.84 * full.max()  # close along the thickest walls
    w, h = np.array([[0.2, 0.5, 0.35]]), 1e-6
    _, _, dk, d_rho = wall_conductivity(w, 2.0, 0.02, slope=True)
    for j in range(3):
        up, down = w.copy(), w.copy()
        up[0, j] += h
        down[0, j] -= h
        (ku, ru), (kd, rd) = (wall_conductivity(x, 2.0, 0.02) for x in (up, down))
        assert np.allclose(dk[0, :, j], (ku - kd)[0] / (2 * h), rtol=1e-6)
        assert d_rho[0, j] == pytest.approx((ru - rd)[0] / (2 * h), rel=1e-6)


@pytest.mark.parametrize("cell", ["solid", "graded", "walls"])
def test_the_gradient_given_to_the_optimizer(cell, monkeypatch):
    """The derivatives of the compliance and of the volume with respect to the variables,
    through the cells, the projection and the filter, against finite differences."""
    from morphogen.optimization import heat

    seen = []

    class Probe:
        """Stands for the optimizer: moves a few variables one at a time."""

        def __init__(self, n, *args, **options):
            rng = np.random.default_rng(1)
            self.x = 0.3 + 0.4 * rng.random(n)
            self.at = rng.choice(n, 4, replace=False)

        def reset(self):
            pass

        def update(self, x, f, g, c, dc):
            seen.append((f, np.array(g), c[0], np.array(dc[0])))
            new = self.x.copy()
            k = len(seen) - 2  # the point itself, then both sides of each variable
            if 0 <= k < 8:
                new[self.at[k // 2]] += 1e-4 * (1 if k % 2 == 0 else -1)
            return new

    monkeypatch.setattr(heat, "MMA", Probe)
    options = {"family": _family()} if cell == "graded" else {}
    HeatOptimization(_plate(8), 0.4, cell=cell, iterations=10, **options).run()
    probe = Probe(seen[0][1].size)
    _, gradient, _, volume_gradient = seen[1]
    for k, j in enumerate(probe.at):
        up, down = seen[2 + 2 * k], seen[3 + 2 * k]
        assert gradient[j] == pytest.approx((up[0] - down[0]) / 2e-4, rel=1e-4, abs=1e-6)
        assert volume_gradient[j] == pytest.approx((up[2] - down[2]) / 2e-4, rel=1e-4, abs=1e-8)


def test_designs_of_each_cell_against_the_bound_and_each_other():
    """Every design keeps the volume and stays above the bound; graded cells of a law beat one
    uniform cell of it, and turning them along the flux beats leaving them."""
    part, family = _plate(24), _family()
    law = family.law(7, void=1e-3)
    made = {}
    for cell, options in (("solid", {}), ("uniform", {"family": law, "density": 0.6}),
                          ("graded", {"family": law}), ("aligned", {"family": law}),
                          ("walls", {})):  # fmt: skip
        design = HeatOptimization(part, 0.4, cell=cell, iterations=120, **options).run()
        assert design.volume_fraction <= 0.4 * (1 + 1e-6), cell
        assert design.volume_fraction > 0.38, cell
        made[cell] = design.compliance
    bound = conduction_bound(part, 0.4)
    assert min(made.values()) > bound.value
    assert made["aligned"] < made["graded"] < made["uniform"]
    assert made["walls"] < 1.35 * bound.value


def test_a_design_drawn_at_its_size_conducts_as_it_says():
    """The cells drawn and solved: the volume of the design, and its compliance within a few
    percent; solid designs are drawn as they are."""
    part = _plate(24)
    walls = HeatOptimization(part, 0.4, cell="walls", iterations=60).run()
    got = walls.resolve(1.0 / 16, 16)
    assert got["volume_fraction"] == pytest.approx(walls.volume_fraction, rel=0.02)
    assert got["ratio"] == pytest.approx(1.0, abs=0.08)
    graded = HeatOptimization(part, 0.4, cell="graded", family=_family(), iterations=60).run()
    got = graded.resolve(1.0 / 16, 16)
    assert got["volume_fraction"] == pytest.approx(graded.volume_fraction, rel=0.02)
    assert got["ratio"] == pytest.approx(1.0, abs=0.1)
    black = graded.resolve(1.0 / 16, 32, binary=True)
    assert black["binary"] and black["ratio"] == pytest.approx(1.0, abs=0.1)
    assert set(np.unique(graded.draw(1.0 / 16, 32, binary=True))) == {0.0, 1.0}
    solid = HeatOptimization(part, 0.4, iterations=40).run()
    assert solid.resolve(1.0 / 24, 1)["ratio"] == pytest.approx(1.0, rel=1e-6)
    turned = HeatOptimization(part, 0.4, cell="aligned", family=_family(), iterations=1).run()
    with pytest.raises(ValueError, match="graded"):
        turned.draw(1.0 / 16, 16)


def test_walls_thinner_than_a_voxel_are_lost_in_black_and_white():
    """Free walls end thinner than any voxel: kept as voxels filled in part, lost in black and
    white, and the part conducts worse; walls of two voxels at least stay."""
    part = _plate(24)
    free = HeatOptimization(part, 0.4, cell="walls", widths=(0.0, 1.0), layout=False).run()
    assert np.mean(free.grading < 1 / 32) > 0.1
    assert free.resolve(1.0 / 24, 16)["ratio"] == pytest.approx(1.0, abs=0.08)
    assert free.resolve(1.0 / 24, 16, binary=True)["ratio"] > 1.2
    thick = HeatOptimization(part, 0.4, cell="walls", widths=(0.125, 1.0)).run()
    assert thick.resolve(1.0 / 24, 16, binary=True)["ratio"] == pytest.approx(1.0, abs=0.1)


def test_what_an_optimization_refuses():
    part = _plate(8)
    for options, message in (
        ({"cell": "foam"}, "cell"),
        ({"cell": "graded"}, "family"),
        ({"cell": "walls", "widths": (0.6, 0.2)}, "widths"),
        ({"cell": "walls", "widths": (0.5, 1.0), "layout": False}, "volume_fraction"),
        ({"cell": "uniform", "family": _family()}, "density"),
        ({"layout": False}, "layout"),
        ({"density": 0.5}, "density"),
    ):
        with pytest.raises(ValueError, match=message):
            HeatOptimization(part, 0.4, **options)


def test_a_part_of_a_cad_file():
    """A plate with a hole, 4-node tetrahedra: a bar of the same mesh conducts as it should, and
    a design stays above the bound."""
    pytest.importorskip("gmsh", exc_type=ImportError)
    from morphogen.io.cad import mesh_cad, shape_step

    def meshed(tmp, spec, size):
        return mesh_cad(shape_step(tmp, spec), size=size, order=1)

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as folder:
        bar = meshed(Path(folder) / "bar.step", {"box": {"size": [10, 4, 2]}}, 1.0)
        plate = meshed(Path(folder) / "plate.step",
                       {"box": {"size": [20, 15, 4]},
                        "holes": [{"center": [10, 7.5], "radius": 3, "axis": "z"}]},
                       2.0)  # fmt: skip
    through = MeshPart(bar, [SINK, {"type": "heat", "value": 6.0, "plane": {"x": "max"}}])
    state = through.solve(np.full(through.n_elements, 0.5))
    assert state.rise.max() == pytest.approx(6.0 * 10 / (0.5 * 8), rel=1e-6)
    part = MeshPart(plate, [{"type": "convection", "value": 0.5, "ambient": 20.0,
                             "plane": {"x": "min"}},
                            {"type": "heat", "value": 10.0, "plane": {"x": "max"}}])  # fmt: skip
    design = HeatOptimization(part, 0.4, cell="walls", iterations=40).run()
    design.certify(iterations=40)
    assert 0.0 < design.excess < 0.4
    assert design.temperature.min() > 20.0
    with pytest.raises(ValueError, match="grid"):
        design.draw(1.0, 8)


CONFIG = {
    "heat_design": {
        "size": [1.0, 0.5, 1.0],
        "grid": [16, 8, 1],
        "volume_fraction": 0.4,
        "conditions": [{**SINK, "box": [[0, 0, 0], [0, 0.25, 1]]}, SOURCE],
        "cell": "walls",
        "iterations": 15,
        "bound": {"iterations": 20},
        "resolve": {"cell_size": 0.125, "voxels": 8},
    },
    "outputs": {"directory": "out", "name": "plate", "image": ["vti"], "drawing": ["npy"]},
}


def test_a_section_heat_design_run_by_morphogen_optimize(tmp_path, capsys):
    path = tmp_path / "sink.json"
    path.write_text(json.dumps(CONFIG), encoding="utf-8")
    assert main(["optimize", str(path)]) == 0
    assert "certified" in capsys.readouterr().out
    out = tmp_path / "out"
    data = json.loads((out / "heat_design.json").read_text(encoding="utf-8"))
    assert data["bound"]["compliance"] < data["compliance"]
    assert data["resolved"][0]["cell_size"] == 0.125
    assert np.load(out / "plate_cells.npy").squeeze().shape == (64, 32)
    assert (out / "plate_density.vti").is_file() and (out / "history.csv").is_file()


def test_a_family_of_an_optimized_cell_in_a_configuration(tmp_path):
    from morphogen.optimization.heat_run import build_heat_design

    spec = {**CONFIG["heat_design"], "cell": "graded",
            "family": {"design": {"grid": [16, 16, 1], "volume_fraction": 0.5,
                                  "objective": "conductivity", "symmetry": "orthotropic",
                                  "method": "beso", "iterations": 15},
                       "frame": {"width": 1}, "samples": 5}}  # fmt: skip
    made = build_heat_design(load_heat_config({"heat_design": spec}, base_dir=tmp_path))
    assert made.family.held.any() and made.law.densities.size <= 6
    saved = made.law.save(tmp_path / "law.json")
    spec["family"] = {"law": saved.name}
    again = build_heat_design(load_heat_config({"heat_design": spec}, base_dir=tmp_path))
    assert again.law.min_density == made.law.min_density


def test_configurations_refused(tmp_path):
    good = CONFIG["heat_design"]
    for change, message in (
        ({"part": "a.step"}, "heat_design"),
        ({"mesh": 1.0}, "mesh"),
        ({"family": {}}, "family"),
        ({"family": {"model": {}, "law": "a.json"}}, "family"),
        ({"conditions": []}, "conditions"),
        ({"resolve": {"voxels": 3}}, "cell_size"),
        ({"cells": "walls"}, "cells"),
    ):
        with pytest.raises(ConfigError, match=message):
            load_heat_config({"heat_design": {**good, **change}}, base_dir=tmp_path)
