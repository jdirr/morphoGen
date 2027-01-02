"""Blocks of cells of several kinds crushed, from the curves of the uniform ones (theory notes,
§480): against layers in series and columns in parallel, and against elastic and plastic blocks
computed in full."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import (
    CrushLayer,
    Material,
    block_curves,
    energy_absorption,
    equal_compression,
    homogenize,
    parallel_curve,
    stack_curve,
)
from morphogen.image import VoxelImage

CORE = np.ones((4, 4, 4), dtype=int)
CORE[1:3, 1:3, 1:3] = 0
COLUMN = np.ones((4, 4, 4), dtype=int)
COLUMN[1:3, 1:3, :] = 0
LAYERS = np.broadcast_to([0, 1, 0, 1], (4, 4, 4)).copy()
MIXED = np.random.default_rng(1).integers(0, 2, (4, 4, 4))


def hardening(level, density, end=0.6):
    """A curve that rises: linear to ``level`` at 0.02, then by half of it over the rest."""
    return CrushLayer(1.0, [0.0, 0.02, end], [0.0, level, 1.5 * level], density)


def serrated(peak, trough, density):
    """A peak, a plateau and a densification."""
    return CrushLayer(1.0, [0.0, 0.05, 0.1, 0.6, 0.8],
                      [0.0, peak, trough, trough, 6.0 * peak], density)  # fmt: skip


def line(modulus, stress=0.5):
    return CrushLayer(1.0, [0.0, stress / modulus], [0.0, stress])


def _slope(curve, at=0.02) -> float:
    return float(np.interp(at, curve.strain, curve.stress)) / at


def test_columns_side_by_side():
    """The forces of two columns add up at each compression, weighted by their areas, to the
    end of the shorter curve; where one of them falls at once, the sum falls with it."""
    a, b = hardening(1.0, 0.1), hardening(4.0, 0.3, end=0.5)
    found = parallel_curve([a, b], [3.0, 1.0])
    for e in (0.01, 0.02, 0.3, 0.5):
        by_hand = 0.75 * np.interp(e, a.strain, a.stress) + 0.25 * np.interp(e, b.strain, b.stress)
        assert np.interp(e, found.strain, found.stress) == pytest.approx(by_hand, rel=1e-12)
    assert found.strain[-1] == 0.5 and found.density == pytest.approx(0.15)
    row = serrated(2.0, 0.8, 0.2)
    rows = stack_curve([row] * 3)  # three peaks, each followed by a fall at once
    jumps = np.flatnonzero(np.diff(rows.strain) == 0)
    assert jumps.size
    both = parallel_curve([rows, a])
    for k in jumps:
        at = np.flatnonzero(both.strain == rows.strain[k])
        fall = both.stress[at[0]] - both.stress[at[-1]]
        before, after = (rows.stress[rows.strain == rows.strain[k]][i] for i in (0, -1))
        assert fall == pytest.approx(0.5 * (before - after), rel=1e-9)
    alone = parallel_curve([rows])
    assert np.trapezoid(alone.stress, alone.strain) == pytest.approx(
        np.trapezoid(rows.stress, rows.strain), rel=1e-12
    )
    assert parallel_curve([a, hardening(1.0, None)]).density is None


def test_blocks_of_layers_and_of_columns():
    """Layers are the stack in series and columns the sum of the parallel, both ways; a block
    of one model has its curve; a core lies between its two estimates; the axis of the crush
    turns layers into columns."""
    soft, stiff = hardening(1.0, 0.1), hardening(4.0, 0.3)
    layers = block_curves(LAYERS, [soft, stiff])
    series = stack_curve([soft, stiff])
    at = np.linspace(0.0, 0.5, 40)
    for one in (layers.columns, layers.layers):
        assert np.interp(at, one.strain, one.stress) == pytest.approx(
            np.interp(at, series.strain, series.stress), rel=1e-9
        )
        assert one.density == pytest.approx(0.2)
    column = block_curves(COLUMN, [soft, stiff])
    side = parallel_curve([soft, stiff], [0.25, 0.75])
    for one in (column.columns, column.layers):
        assert np.interp(at, one.strain, one.stress) == pytest.approx(
            np.interp(at, side.strain, side.stress), rel=1e-9
        )
    assert column.shares == (0.25, 0.75)
    turned = block_curves(LAYERS, [soft, stiff], axis=0)
    assert _slope(turned.columns) == pytest.approx(0.5 * (50.0 + 200.0))
    own = block_curves(np.zeros((2, 2, 2), dtype=int), [serrated(2.0, 0.8, 0.2), stiff])
    assert own.columns.stress == pytest.approx(serrated(2.0, 0.8, 0.2).stress)
    early = block_curves(LAYERS, [soft, stiff], beyond="stop")
    assert early.columns.strain[-1] == early.layers.strain[-1] < 0.32 < layers.layers.strain[-1]
    core = block_curves(CORE, [soft, stiff])
    low, high = core.energies(0.4)
    assert low < high
    assert core.interaction(core.columns.strain, core.columns.stress, 0.4)[0] == pytest.approx(0)
    between = 0.5 * (low + high) / low - 1.0
    wide = core.interaction(at, np.full(40, 0.5 * (low + high) / 0.4), 0.4)
    assert wide[0] == pytest.approx(between, rel=1e-6) and wide[1] < 0 < wide[0]


@pytest.mark.parametrize("poisson", [0.0, 0.3])
@pytest.mark.parametrize("cells", [CORE, MIXED, LAYERS], ids=["core", "mixed", "layers"])
def test_elastic_blocks_in_full(cells, poisson):
    """Blocks of elastic cells of moduli 5 and 1, computed in full: the columns are a lower
    bound of their stiffness; the layers an upper bound when the cells do not widen, exact for
    layers; with a Poisson's ratio of 0.3, the stiff layers hold the soft ones sideways and
    the block passes the series."""
    found = block_curves(cells, [line(5.0), line(1.0)])
    low, high = _slope(found.columns), _slope(found.layers)
    image = VoxelImage.from_grid(
        (np.kron(cells, np.ones((4, 4, 4))) + 1).astype(np.uint8), mg.Domain.cube(1.0).grid(16)
    )
    solids = {1: Material(young=5.0, poisson=poisson), 2: Material(young=1.0, poisson=poisson)}
    full = homogenize(image, solids, properties=["stiffness"])["stiffness.periodic"]["E3"]
    assert low <= full * (1 + 1e-6)
    if poisson == 0.0:
        assert full <= high * (1 + 1e-6)
        if cells is LAYERS:
            assert full == pytest.approx(high, rel=1e-5)
    elif cells is LAYERS:
        assert full > 1.1 * high


def test_a_plastic_core_in_full():
    """A core twice as strong as the cells around it, of perfectly plastic von Mises solids:
    the columns are below the bounds of limit analysis on the load of the block."""
    pytest.importorskip("clarabel")
    from morphogen.homogenization import LimitAnalysis, LimitCell

    def plastic(level):
        return CrushLayer(1.0, [0.0, level / 1000.0, 0.5], [0.0, level, level * (1 + 1e-9)])

    low = block_curves(CORE, [plastic(2.0), plastic(1.0)]).columns
    analysis = LimitAnalysis(LimitCell.from_image(CORE + 1), {1: 2.0, 2: 1.0})
    limit = analysis.strength({"33": 1.0})
    columns = float(np.interp(0.1, low.strain, low.stress))
    assert columns == pytest.approx(1.0, rel=1e-6)  # each column yields with its weakest cell
    assert columns <= limit.upper * (1 + 1e-6)


def test_equal_compression():
    """A test that goes further seems the better absorber: up to its own end, it has more
    energy than a stronger block whose test stops before; at the same compression, less."""
    weak = energy_absorption([0.0, 0.01, 0.6], [0.0, 1.0, 1.0], density=0.2)
    strong = energy_absorption([0.0, 0.01, 0.4], [0.0, 1.2, 1.2], density=0.2)
    assert weak.absorbed > strong.absorbed
    table = equal_compression({"weak": weak, "strong": strong})
    assert table["weak"]["compression"] == pytest.approx(0.4)
    assert table["weak"]["per_mass"] == pytest.approx(0.395 / 0.2)
    assert table["strong"]["energy"] == pytest.approx(1.2 * 0.395)
    assert table["strong"]["mean_stress"] == pytest.approx(1.2 * 0.395 / 0.4)
    assert equal_compression({"weak": weak}, 0.2)["weak"]["energy"] == pytest.approx(0.195)
    assert weak.absorbed_up_to(0.6) == pytest.approx(weak.absorbed)
    with pytest.raises(ValueError, match="a compression on the curve"):
        equal_compression({"weak": weak, "strong": strong}, 0.5)
    with pytest.raises(ValueError, match="at least one"):
        equal_compression({})


def test_errors():
    a = hardening(1.0, 0.1)
    for call, error, message in (
        (lambda: parallel_curve([]), ValueError, "at least one"),
        (lambda: parallel_curve([a, a], [1.0]), ValueError, "shares"),
        (lambda: parallel_curve([a, a], [1.0, 0.0]), ValueError, "shares"),
        (lambda: parallel_curve([(0, 1)]), TypeError, "CrushLayer"),
        (lambda: block_curves(CORE, [a]), ValueError, "curves, for models"),
        (lambda: block_curves(CORE[0], [a, a]), ValueError, "x, y and z"),
        (lambda: block_curves(CORE, [a, 3.0]), TypeError, "CrushLayer"),
        (lambda: block_curves(CORE, [a, a], axis=3), ValueError, "axis"),
    ):
        with pytest.raises(error, match=message):
            call()
