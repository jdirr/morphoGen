"""Cells that tolerate a moved outline: the thresholds of the filter, the outline moved by a
true distance, and an auxetic cell that stays so."""

import json

import numpy as np
import pytest

import morphogen as mg
from morphogen.optimization.filters import DensityFilter
from morphogen.optimization.intensity import IntensityOptimization
from morphogen.optimization.outlines import (
    fine_factor,
    moved_outline,
    moved_outlines,
    outline_threshold,
)
from morphogen.optimization.run import load_optimization_config
from morphogen.optimization.topology import CellDesign, CellOptimization, initial_density


@pytest.mark.parametrize("dims", [2, 3])
def test_the_threshold_of_a_straight_edge(dims):
    """A half-space filtered: its density half a voxel (and more) off the edge is the
    threshold of the outline there."""
    n, radius = 40, 8.0
    shape = (n, 24, 1) if dims == 2 else (n, 24, 24)
    x = np.zeros(shape)
    x[: n // 2] = 1.0
    line = DensityFilter(shape, radius)(x)[:, 0, 0]
    for k in range(4):
        found = outline_threshold(radius, k + 0.5, dims)
        assert found == pytest.approx(line[n // 2 + k], abs=2e-3)
        assert outline_threshold(radius, -k - 0.5, dims) == pytest.approx(1.0 - found)
    assert outline_threshold(radius, 0.0, dims) == 0.5
    with pytest.raises(ValueError, match="below the radius"):
        outline_threshold(2.0, 2.0)


def _design(density):
    return CellDesign(density=density, design=density, tensor=None, binary_tensor=None,
                      objective=0.0, volume_fraction=float(density.mean()),
                      binary_fraction=0.0, iterations=0, converged=True,
                      settings={"objective": "bulk_modulus"})  # fmt: skip


def test_a_wall_and_a_disc_moved():
    """A wall of 8 voxels in 24, across the face of the cell, and a disc: their areas."""
    wall = np.zeros((24, 24, 1))
    wall[20:] = wall[:4] = 1.0
    d = _design(wall)
    for offset in (-1.0, 0.0, 0.5, 2.0):
        area = moved_outline(d, offset, 4).mean()
        assert area == pytest.approx((8.0 + 2.0 * offset) / 24.0, abs=0.25 / 24)
    x = np.arange(48) + 0.5 - 24.0
    r = np.hypot(x[:, None], x[None, :])[:, :, None]
    d = _design(np.clip(12.5 - r, 0.0, 1.0))
    for offset in (-3.0, 3.0):
        area = moved_outline(d, offset, 3).sum() / 9.0
        assert area == pytest.approx(np.pi * (12.0 + offset) ** 2, rel=0.03)


@pytest.mark.parametrize("offset, plane, space", [(0.5, 4, 2), (0.6, 5, 5), (0.3, 10, 3),
                                                  (1.0, 4, 2), (1 / 3, 6, 3)])  # fmt: skip
def test_a_wall_moves_by_the_offsets(offset, plane, space):
    """The grid of the moved outlines is taken to hold the offsets: the faces of a wall move by
    just that, in the plane and in space, or by the offset told where no grid holds it."""
    for shape, factor in (((16, 4, 1), plane), ((16, 4, 4), space)):
        wall = np.zeros(shape)
        wall[4:12] = 1.0
        d = _design(wall)
        assert fine_factor((-offset, 0.0, offset), shape) == factor
        applied = 1 / 3 if (offset, factor) == (0.3, 3) else offset
        found = moved_outlines(d, (-offset, 0.0, offset))
        np.testing.assert_allclose([q["offset"] for q in found], [-applied, 0.0, applied])
        for q in found:
            assert q["volume_fraction"] == pytest.approx((8.0 + 2.0 * q["offset"]) / 16.0)


def test_the_finer_grid_stays_small(caplog):
    """Above 4 times finer in the plane and 2 in space, half a million voxels at most: an offset
    that it does not hold is moved by the nearest distance, told, and a warning tells where that
    is none."""
    offsets = (-0.6, 0.0, 0.6)
    assert [fine_factor(offsets, (n, n, 1)) for n in (36, 200)] == [5, 4]
    assert [fine_factor(offsets, (n, n, n)) for n in (12, 15, 16, 40)] == [5, 5, 3, 2]
    wall = np.zeros((16, 4, 1))
    wall[4:12] = 1.0
    d = _design(wall)
    assert moved_outlines(d, (0.6,), factor=2)[0]["offset"] == 0.5 and not caplog.text
    same = moved_outlines(d, (0.04,))[0]
    assert same["offset"] == 0.0 and same["volume_fraction"] == 0.5
    assert "this outline is not moved" in caplog.text


def test_a_neck_thinned_to_nothing():
    """A wall one voxel thick moved inwards by half a voxel: nothing bears any more."""
    wall = np.zeros((16, 4, 1))
    wall[8] = 1.0
    thin, same = moved_outlines(_design(wall), (-0.5, 0.0))
    assert thin["volume_fraction"] == 0.0 and np.abs(thin["tensor"]).max() < 1e-6
    assert same["tensor"][1, 1] > 0.05


def test_the_stiffness_of_a_moved_wall():
    """Walls along y: the stiffness along them follows their thickness."""
    wall = np.zeros((16, 4, 1))
    wall[4:12] = 1.0
    thin, same, thick = moved_outlines(_design(wall), (-1.0, 0.0, 1.0), factor=2)
    young = [q["properties"]["young_2"] for q in (thin, same, thick)]
    np.testing.assert_allclose(np.array(young) / young[1], [0.75, 1.0, 1.25], rtol=1e-3)
    assert thin["volume_fraction"] == pytest.approx(6.0 / 16.0)


def _chiral(tolerance, iterations=60, n=30):
    model = mg.get_model("auxetic_lattice")(cell="anti_tetrachiral", thickness=0.12)
    start = initial_density(model.generate(model.cell_domain()), (n, n, 1))
    return CellOptimization(
        (n, n, 1), float(start.mean()), objective="poisson_ratio", symmetry="none",
        initial=start, min_stiffness=0.02, filter_radius=2.5, projection=32, move=0.1,
        iterations=iterations, solver_tol=1e-3, outline_tolerance=tolerance,
    )  # fmt: skip


def _ratio(q):
    c = q["tensor"]
    return 2.0 * c[0, 1] / (c[0, 0] + c[1, 1]), 0.5 * (c[0, 0] + c[1, 1])


@pytest.mark.slow
def test_an_auxetic_cell_keeps_its_ratio_when_its_outline_moves():
    """The cell designed for a tolerance of 0.6 voxel (2 % of the cell) is auxetic with its
    outline moved either way by true distances, where the cell designed as drawn has lost its
    stiffness once thinned."""
    d = _chiral(0.6, iterations=100).run(np.random.default_rng(0))
    assert [q["offset"] for q in d.outlines] == [-0.6, 0.0, 0.6]
    assert len(d.history["thinner"]) == d.iterations
    moved = [_ratio(q) for q in d.outlines]
    assert max(ratio for ratio, _ in moved) < -0.6
    drawn = _chiral(0.0, iterations=100).run(np.random.default_rng(0))
    assert not drawn.outlines
    thin, same = (_ratio(q) for q in moved_outlines(drawn, (-0.6, 0.0)))
    assert same[0] < moved[1][0]  # better as drawn
    assert moved[0][1] > 0.005 > 10.0 * thin[1]  # and nothing left once thinned


def test_the_volume_is_that_of_the_cell_as_drawn():
    o = CellOptimization((20, 20, 1), 0.5, filter_radius=3.0, projection=8.0, iterations=40,
                         outline_tolerance=0.8)  # fmt: skip
    d = o.run(np.random.default_rng(0))
    assert d.volume_fraction == pytest.approx(0.5, abs=0.01)
    thin, same, thick = (q["volume_fraction"] for q in d.outlines)
    assert thin < same < thick
    # the worst of the three is the thin cell, and the objective is near it
    worst = d.history["thinner"][-1]
    assert worst > d.history["drawn"][-1] > d.history["thicker"][-1]
    assert d.objective == pytest.approx(worst, rel=0.1)
    assert d.settings["outline_tolerance"] == 0.8
    o.iterations = 0  # the start itself
    start = o.run(np.random.default_rng(0))
    assert start.iterations == 0 and len(start.outlines) == 3 and start.tensor[0, 0] > 0.0


def test_the_soft_maximum_descends_along_its_gradient():
    """The objective of the last iterations is below that of the first, at one sharpness."""
    d = _chiral(0.5, iterations=12, n=20).run(np.random.default_rng(0))
    assert d.history["objective"][-1] < d.history["objective"][0]


def test_refusals_and_configurations():
    for kw in ({"method": "oc"}, {"projection": 0.0}, {"filter_radius": 1.0}):
        options = {"projection": 8.0, "filter_radius": 3.0, "outline_tolerance": 1.5, **kw}
        with pytest.raises(ValueError, match="outline_tolerance"):
            CellOptimization((8, 8, 1), 0.5, **options)
    for radius in (0.0, 1.0):  # no tolerance asked: nothing to refuse
        assert CellOptimization((8, 8, 1), 0.5, filter_radius=radius).outline_tolerance == 0.0
    model = mg.get_model("boolean_spheres")(radius=0.2, volume_fraction=0.3)
    with pytest.raises(ValueError, match="for a design of voxels"):
        IntensityOptimization(model, (8, 8, 8), 0.2, outline_tolerance=0.5)
    config = load_optimization_config({
        "optimization": {"grid": [8, 8, 1], "volume_fraction": 0.5, "projection": 8.0,
                         "filter_radius": 2.0, "outline_tolerance": 0.5},
    })  # fmt: skip
    assert config.optimization.outline_tolerance == 0.5


def test_a_configuration_writes_and_prints_the_three_outlines(tmp_path, capsys):
    from morphogen.cli import main

    config = {
        "optimization": {"grid": [12, 12, 1], "volume_fraction": 0.5, "projection": 8.0,
                         "filter_radius": 2.5, "iterations": 4, "outline_tolerance": 0.5},
        "outputs": {"directory": str(tmp_path / "out")},
    }  # fmt: skip
    path = tmp_path / "cell.json"
    path.write_text(json.dumps(config))
    assert main(["optimize", str(path)]) == 0
    printed = capsys.readouterr().out
    assert "outline moved" in printed and "+0.5 voxel" in printed
    found = json.loads((tmp_path / "out" / "optimization.json").read_text())["outlines"]
    assert [q["offset"] for q in found] == [-0.5, 0.0, 0.5]
    assert found[0]["volume_fraction"] < found[1]["volume_fraction"]
    header = (tmp_path / "out" / "history.csv").read_text().splitlines()[0]
    assert header.endswith("thinner,drawn,thicker")
