"""Melting histories (:mod:`morphogen.io.melting`) and the grains grown from them
(:meth:`morphogen.models.laser_grains.LaserGrains.grow`): the files of ExaCA read back, the pools
of known tracks measured again, the growth against the analytic front and against the model's own
pool, cells that melt several times, and, where the calibration part of Rolchigo et al. (2027) is
at hand, its own history."""

import gzip
import math
import os

import numpy as np
import pytest

from morphogen.domain import Domain
from morphogen.io import melting, read_melting_history
from morphogen.io.melting import MeltingHistory
from morphogen.kernels.solidification import LIQUID, _velocity, solidify_history
from morphogen.models.laser_grains import STEEL_316L, LaserGrains
from morphogen.validation.two_phase_steel import MEASURED, POOL, Ferrite, _areas, history_section


def _raster(pool, *, speed=750.0, hatch=75.0, angle=131.0, tracks=3, size=(300.0, 300.0),
            cell=5.0, pause=5e-3, offset=0.0, under=0.0):  # fmt: skip
    """The history of tracks laid back and forth by a half ellipsoid, as a simulation gives it: one
    of them at the distance ``offset`` of the middle, the highest cells ``under`` the surface."""
    x, y = ((np.arange(round(s / cell)) + 0.5) * cell - 0.5 * s for s in size)
    z = -under - np.arange(math.ceil((pool["depth"] - under) / cell)) * cell
    grid = np.meshgrid(x, y, z, indexing="ij")
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    half, events, clock = 0.5 * pool["width"], [], 0.0
    for k in range(tracks):
        across = c * grid[1] - s * grid[0] - (k - 0.5 * (tracks - 1)) * hatch - offset
        square = 1.0 - (across / half) ** 2 - (grid[2] / pool["depth"]) ** 2
        at = np.nonzero(square > 0)
        if not len(at[0]):
            continue  # beside the box
        root = np.sqrt(square[at])
        along = (1 - 2 * (k % 2)) * (c * grid[0] + s * grid[1])[at]
        start = (along - half * root) / (1e3 * speed)
        end = (along + (pool["length"] - half) * root) / (1e3 * speed)
        shift = clock - start.min()
        cells = np.column_stack(at) * [1, 1, -1] + [0, 0, len(z) - 1]
        events.append((cells, start + shift, end + shift))
        clock = end.max() + shift + pause
    cells, start, end = (np.concatenate(v) for v in zip(*events, strict=True))
    rate = np.full(len(start), pool["cooling_rate"])
    return MeltingHistory(cells, start, end, rate, cell, (x[0], y[0], z[-1]))


@pytest.fixture(scope="module")
def raster():
    return _raster(POOL)


def _write(path, history, names="x,y,z,tm,tl,cr"):
    metres = 1e-6 * (np.array(history.origin) + history.spacing * history.cells)
    rows = np.column_stack([metres, history.melting, history.liquidus, history.cooling_rate])
    if path.suffix == ".catemp":
        rows.astype("<f8").tofile(path)
        return path
    text = names + "\n" + "\n".join(",".join(f"{v:.9g}" for v in row) for row in rows) + "\n"
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)
    return path


@pytest.mark.parametrize("name", ["layer.csv", "layer.csv.gz", "layer.catemp"])
def test_a_history_is_read_back(tmp_path, raster, name, monkeypatch):
    monkeypatch.setattr(melting, "CHUNK", 1000)  # several blocks
    path = _write(tmp_path / name, raster)
    found = read_melting_history(path)
    assert found.spacing == pytest.approx(raster.spacing)
    assert np.allclose(found.origin, raster.origin) and found.shape == raster.shape
    assert np.array_equal(found.cells, raster.cells)
    assert np.allclose(found.melting, raster.melting, rtol=1e-8, atol=1e-12)
    assert np.allclose(found.liquidus, raster.liquidus, rtol=1e-8, atol=1e-12)
    assert found.top == pytest.approx(0.0, abs=1e-6)
    # a part of it, read or cut
    part = read_melting_history(path, x=(-50, 60), y=(-100, 0), unit="um")
    cut = raster.crop(x=(-50, 60), y=(-100, 0))
    assert part.count == cut.count < raster.count and part.shape == cut.shape
    assert np.array_equal(part.cells, cut.cells) and np.allclose(part.origin, cut.origin)
    millimetres = read_melting_history(path, unit="mm")
    assert millimetres.spacing == pytest.approx(1e-3 * raster.spacing)


def test_the_columns_by_their_names(tmp_path, raster):
    """The files of the calibration part name the end of the melting ``ts``; some codes write the
    rate as ``r``; and a member of an archive is read without unpacking it."""
    import io
    import tarfile

    few = raster.crop(x=(-20, 20), y=(-20, 20))
    path = _write(tmp_path / "a.csv", few, "x,y,z,tm,ts,r")
    assert np.allclose(read_melting_history(path).liquidus, few.liquidus)
    lines = path.read_text().splitlines()
    order = [5, 2, 0, 1, 4, 3]
    shuffled = "\n".join(",".join(np.array(v.split(","))[order]) for v in lines) + "\n\n"
    (tmp_path / "b.csv").write_text(shuffled)
    again = read_melting_history(tmp_path / "b.csv")
    assert np.array_equal(again.cells, few.cells) and np.allclose(again.melting, few.melting)
    with tarfile.open(tmp_path / "all.tar.gz", "w:gz") as archive:
        archive.add(path, "a.csv")
    with tarfile.open(tmp_path / "all.tar.gz", "r|gz") as archive:  # (a stream, not seekable)
        for member in archive:
            read = read_melting_history(archive.extractfile(member))
    assert np.array_equal(read.cells, few.cells)
    assert read_melting_history(io.BytesIO(path.read_bytes())).count == few.count


def test_files_that_are_not_histories(tmp_path, raster):
    few = raster.crop(x=(-20, 20), y=(-20, 20))
    path = tmp_path / "a.csv"
    for text, message in (("x,y,z,tm,tl\n", "columns"), ("x,y,z,tm,tl,cr\n", "no point melts"),
                          ("x,y,z,tm,tl,cr\n1,2,3,4,5\n", "not a melting history"),
                          ("x,y,z,tm,tl,cr\n0,0,0,nan,1,1\n1,0,0,1,1,1\n", "finite"),
                          ("x,y,z,tm,tl,cr\n0,0,0,1,2,1\n", "spacing"),
                          ("x,y,z,tm,tl,cr\n0,0,0,1,2,1\n1,0,0,1,2,1\n2.5,0,0,1,2,1\n", "grid"),
                          ("x,y,z,tm,tl,cr\n0,0,0,3,2,1\n1,0,0,1,2,1\n", "before it melts"),
                          ("x,y,z,tm,tl,cr\n0,0,0,1,2,0\n1,0,0,1,2,1\n", "above zero"),
                          ):  # fmt: skip
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            read_melting_history(path)
    path.write_text("x,y,z,tm,tl,cr\n0,0,0,1,2,1\n")
    assert read_melting_history(path, spacing=2.0).spacing == 2.0
    (tmp_path / "a.catemp").write_bytes(b"\0" * 40)
    with pytest.raises(ValueError, match="six real numbers"):
        read_melting_history(tmp_path / "a.catemp")
    _write(path, few)
    with pytest.raises(ValueError, match="between these bounds"):
        read_melting_history(path, x=(1e3, 2e3))
    with pytest.raises(ValueError, match="low, high"):
        read_melting_history(path, x=(1, 0))
    with pytest.raises(ValueError, match="unit"):
        read_melting_history(path, unit="parsec")
    with pytest.raises(ValueError, match=r"\.csv"):
        read_melting_history(tmp_path / "a.txt")
    with pytest.raises(ValueError, match="in this part"):
        few.crop(x=(1e3, 2e3))
    with pytest.raises(ValueError, match="whole number"):
        few.coarsen(0)


@pytest.mark.parametrize("angle, size", [(131.0, (300.0, 300.0)), (131.0, (100.0, 500.0)),
                                         (0.0, (300.0, 300.0)), (67.0, (300.0, 200.0)),
                                         ])  # fmt: skip
def test_the_pools_of_known_tracks(angle, size):
    """The width, the depth, the length, the speed and the direction of the tracks, within a cell,
    whatever their angle and the box."""
    table = _raster(POOL, angle=angle, size=size, tracks=2, cell=2.5).tracks()
    assert len(table["start"]) == 2 and np.all(np.diff(table["start"]) > 0)
    assert table["speed"] == pytest.approx([750.0] * 2, rel=2e-3)
    turned = np.mod(table["angle"] - [angle, angle + 180.0] + 180.0, 360.0) - 180.0
    assert np.abs(turned).max() < 0.2
    assert table["width"] == pytest.approx([POOL["width"]] * 2, abs=6.0)
    assert table["depth"] == pytest.approx([POOL["depth"]] * 2, abs=2.5)
    assert table["length"] == pytest.approx([POOL["length"]] * 2, rel=0.01)
    assert table["cooling_rate"] == pytest.approx([POOL["cooling_rate"]] * 2)


def test_coarser_cells_keep_the_surface(raster):
    coarse = raster.coarsen(2)
    assert coarse.spacing == 10.0 and coarse.top == pytest.approx(raster.top)
    assert coarse.count == pytest.approx(raster.count / 8, rel=0.05)
    assert np.allclose(np.mod(np.array(coarse.origin) - raster.origin, 5.0) % 5.0, 0.0)
    # each cell keeps its times
    where = np.rint((np.array(coarse.origin) - raster.origin) / 5.0).astype(int)
    fine = {(*c, round(1e9 * t)) for c, t in zip(raster.cells.tolist(), raster.melting,
                                                strict=True)}  # fmt: skip
    kept = zip((2 * coarse.cells + where).tolist(), coarse.melting, strict=True)
    assert all((*c, round(1e9 * t)) in fine for c, t in kept)


def _column(shape, rate, speed):
    """A box of cells that melts at once and freezes upwards behind a liquidus that rises at a
    speed (cells per second), on a plate of one plane."""
    cells = np.argwhere(np.ones(shape))
    cells = cells[cells[:, 2] > 0]
    melted = np.zeros(len(cells))
    liquidus = 1.0 + cells[:, 2] / speed
    return np.ravel_multi_index(cells.T, shape), melted, liquidus, np.full(len(cells), rate)


@pytest.mark.parametrize("law", [0, 1])
def test_the_undercooling_of_a_steady_front(law):
    """A planar front of one crystal along its axis runs behind the liquidus by the undercooling
    whose velocity is the speed of the liquidus: the same check as that of :func:`solidify`."""
    laws = LaserGrains(**STEEL_316L).laws()
    laws[:, [1, 3]] /= 1e-6  # cells of 1 um
    speed, rate, shape = 0.05e6, 2e6, (5, 5, 60)
    grain = np.full(shape, -1, np.int32)
    grain[:, :, 0] = 0
    last = np.zeros(shape, np.uint8)
    cell, melted, liquidus, rates = _column(shape, rate, speed)
    # the first plane solidifies as the phase that is studied: a nucleus in each of its cells
    event = np.flatnonzero(cell % shape[2] == 1) if law else np.zeros(0, int)
    none = np.zeros(len(event))
    grew = solidify_history(grain, last, np.repeat(np.eye(3)[None], 1 + len(event), 0), cell,
                            melted, liquidus, rates, laws, event, liquidus[event] + none,
                            none.astype(np.uint8) + law, 1)  # fmt: skip
    assert grew == len(event) and np.all(last[:, :, 1:] == law + 1)
    assert np.all(grain[:, :, 1:] >= 0)
    under = np.linspace(0.0, 24.0, 24001)
    steady = under[np.argmax([_velocity(u, laws[law]) >= speed for u in under])]
    assert 0.0 < steady < 24.0
    # a nucleus ahead of the front is taken over only if it starts before the front comes: the
    # time of the front at the middle of the box, by bisection on the time of the nucleus
    low, high = 0.0, 40.0
    middle = np.flatnonzero((cell // (shape[1] * shape[2]) == 2) & (cell % shape[2] == 40)
                            & ((cell // shape[2]) % shape[1] == 2))  # fmt: skip
    for _ in range(12):
        u = 0.5 * (low + high)
        grain[:, :, 1:], last[:] = -1, 0
        axes = np.repeat(np.eye(3)[None], 2 + len(event), 0)
        sites = np.sort(np.concatenate([event, middle]))  # in the order of the events
        new = np.flatnonzero(sites == middle)[0]
        times = liquidus[sites] + np.where(sites == middle, u, 0.0) / rate
        solidify_history(grain, last, axes, cell, melted, liquidus, rates, laws, sites, times,
                         np.full(len(sites), law, np.uint8), 1)  # fmt: skip
        low, high = (u, high) if grain[2, 2, 40] == 1 + new else (low, u)
    assert high == pytest.approx(steady, rel=0.03)


def test_a_cell_melted_again_forgets_its_grain():
    """Two pools over a plate: the second melts what the first made, and leaves what lies under
    it; the solid that it wets grows on as austenite, the metal in which a nucleus started is
    ferrite until it melts again."""
    laws = LaserGrains(**STEEL_316L).laws()
    laws[:, [1, 3]] /= 1e-6
    shape = (5, 5, 12)
    cell, melted, liquidus, _ = _column(shape, 2e6, 0.05e6)
    height = cell % shape[2]
    over = height >= 7
    cells = np.concatenate([cell, cell[over]])
    start = np.concatenate([melted, melted[over] + 2.0])
    end = np.concatenate([liquidus, liquidus[over] + 2.0])
    axes = np.repeat(np.eye(3)[None], 2, 0)
    nucleus = np.flatnonzero(cells % shape[2] == 1)[:1]

    def run(count):
        grain, last = np.full(shape, -1, np.int32), np.zeros(shape, np.uint8)
        grain[:, :, 0] = 0
        n = solidify_history(grain, last, axes, cells[:count], start[:count], end[:count],
                             np.full(count, 2e6), laws, nucleus, end[nucleus],
                             np.ones(1, np.uint8), 1)  # fmt: skip
        assert n == 1
        return grain, last

    first, once = run(len(cell))
    second, twice = run(len(cells))
    assert np.all(once[:, :, 6:] == 2) and np.all(first[:, :, 6:] == 1)  # ferrite is the faster
    assert np.array_equal(once[:, :, :7], twice[:, :, :7])
    assert np.array_equal(first[:, :, :7], second[:, :, :7])
    assert np.all(twice[:, :, 7:] == 1) and np.all(second[:, :, 7:] == 1)


def test_a_crystal_that_melts_before_it_reaches_its_neighbour():
    """The cell above a nucleus stays liquid long after it; the nucleus has melted again before its
    tips get there: the cell waits for what grows next, the crystal of the plate."""
    laws = LaserGrains(**STEEL_316L).laws()
    laws[:, [1, 3]] /= 1e-6
    grain = np.array([[[0, -1, -1]]], np.int32)
    last, axes = np.zeros((1, 1, 3), np.uint8), np.repeat(np.eye(3)[None], 2, 0)

    def run(count):
        grew = solidify_history(grain, last, axes, np.array([1, 2, 1])[:count],
                                np.array([0.0, 0.0, 2.0])[:count],
                                np.array([1.0, 3.0, 4.0])[:count], np.full(count, 1e6), laws,
                                np.zeros(1, int), np.ones(1), np.ones(1, np.uint8), 1)  # fmt: skip
        assert grew == 1
        return grain.ravel().tolist(), last.ravel().tolist()

    assert run(2) == ([0, 1, 1], [0, 2, 2])
    grain[0, 0, 1:], last[:] = -1, 0
    assert run(3) == ([0, 0, 0], [0, 1, 1])


def test_a_nucleus_of_a_melt_that_is_over():
    """A cell under the liquidus melts again before its nucleus starts: that nucleus is lost."""
    laws = LaserGrains(**STEEL_316L).laws()
    laws[:, [1, 3]] /= 1e-6
    for again, count in ((1.0 + 1e-7, 0), (1.0 + 5e-6, 1)):
        grain, last = np.array([[[0, -1]]], np.int32), np.zeros((1, 1, 2), np.uint8)
        grew = solidify_history(grain, last, np.repeat(np.eye(3)[None], 2, 0), np.array([1, 1]),
                                np.array([0.0, again]), np.array([1.0, 3.0]), np.full(2, 1e6),
                                laws, np.zeros(1, int), np.full(1, 1.0 + 2e-6),
                                np.ones(1, np.uint8), 1)  # fmt: skip
        assert grew == count and grain[0, 0, 1] == 0 and last[0, 0, 1] == 1


def test_cells_that_no_solid_reaches():
    grain, last = np.full((3, 3, 3), -1, np.int32), np.zeros((3, 3, 3), np.uint8)
    one = np.ones(1)
    grew = solidify_history(grain, last, np.eye(3)[None], np.array([13]), 0 * one, one, 1e6 * one,
                            LaserGrains().laws(), np.zeros(0, int), one[:0],
                            np.zeros(0, np.uint8), 0)  # fmt: skip
    assert grew == 0 and grain[1, 1, 1] == LIQUID and np.sum(grain == -1) == 26


def _same_layer(seed, pool=POOL, cell=5.0):
    """A layer of the model's own pool, and the same tracks given as a history: the share of
    ferrite of each and the number of its grains, over the layer without its sides."""
    scan = {"hatch": 75.0, "layer": 50.0, "substrate_grain": 12.5}
    model = LaserGrains(**STEEL_316L, **pool, **scan, speed=750.0, cell=cell, angles=(0.0,),
                        run_in=0.0)  # fmt: skip
    box = Domain((250.0, 250.0, 50.0), periodic=False, unit="um")
    own = model.generate(box, seed)
    history = _raster(pool, angle=0.0, tracks=7, size=(250.0, 250.0), cell=cell, under=0.5 * cell,
                      offset=own.attributes["last_scan"][1])  # fmt: skip
    grown = model.grow(history, seed)
    middle = slice(round(50 / cell), -round(50 / cell))
    out = []
    for part in (own, grown):
        planes = np.s_[middle, middle, -round(50 / cell) :]
        out.append((np.mean(part.phases[planes] == 2), len(np.unique(part.cell_labels[planes]))))
    return out


def test_the_grains_of_a_history_and_those_of_the_same_pool():
    """The tracks of the model's own pool, given as a history, make the same steel, within the
    scatter of the draws."""
    own, grown = np.mean([_same_layer(seed) for seed in range(3)], axis=0)
    assert 0.7 < own[0] < 0.9
    assert grown[0] == pytest.approx(own[0], abs=0.02)
    assert grown[1] == pytest.approx(own[1], rel=0.05)


def test_the_result_of_a_history(raster):
    model = LaserGrains(**STEEL_316L, layer=50.0, substrate_grain=12.5)
    part = model.grow(raster, 0)
    assert part.phases.shape == (*raster.shape[:2], raster.shape[2] + 2)
    melted = raster.melted(part.domain)
    assert np.array_equal(melted.sum(), len(np.unique(raster.cells, axis=0)))
    assert np.all(part.phases[~melted] <= 1) and not np.any(part.phases[melted] == 0)
    assert np.mean(part.phases[melted] == 2) == pytest.approx(part.attributes["second_phase"])
    assert part.orientations.shape == (part.cell_labels.max() + 1, 3)
    assert part.attributes["layers"] == 1
    # the same draw, and another one
    again, other = (model.grow(raster, k) for k in (0, 1))
    assert np.array_equal(part.cell_labels, again.cell_labels)
    assert not np.array_equal(part.cell_labels, other.cell_labels)
    # no nuclei, no ferrite: only the grains of the plate
    plain = LaserGrains(**{**STEEL_316L, "nuclei": 0.0}, layer=50.0).grow(raster, 0)
    assert plain.attributes["second_phase"] == 0.0 and set(np.unique(plain.phases)) <= {0, 1}


def test_a_stack_of_layers(raster):
    """Each layer melts the top of the one before, and the box holds them all."""
    small = _raster(POOL, tracks=2, size=(150.0, 150.0), cell=7.5)
    model = LaserGrains(**STEEL_316L, layer=52.5, substrate_grain=20.0)
    one, two = model.grow(small, 3), model.grow([small, small], 3)
    assert two.attributes["layers"] == 2
    assert two.phases.shape[2] == one.phases.shape[2] + 7
    assert two.domain.origin == one.domain.origin
    foot = small.shape[2] + 2 - 1 - round(POOL["depth"] / 7.5)
    assert np.array_equal(one.phases[:, :, :foot], two.phases[:, :, :foot])
    first, second = small.melted(two.domain), small.melted(two.domain, raised=52.5)
    assert first.sum() == second.sum() and np.all(two.phases[first | second] > 0)
    alone = first & ~second
    assert np.array_equal(two.phases[alone], one.phases[small.melted(one.domain)][
        ~second[first]])  # fmt: skip
    # what one track leaves of the powder: no metal, or its grains
    track = _raster(POOL, tracks=1, size=(300.0, 150.0), cell=7.5)
    bare, powder = (model.grow(track, 3, powder_grain=d) for d in (0.0, 30.0))
    melted, plate = track.melted(bare.domain), np.arange(bare.phases.shape[2]) < 11
    assert bare.phases.shape[2] == 2 + 16 == 11 + 7  # planes of 7.5 um, over 115 and 52.5 um
    assert np.array_equal(bare.phases == 0, ~melted & ~plate)
    assert bare.attributes["unmelted"] == pytest.approx(np.mean(~melted & ~plate)) != 0.0
    assert np.all(powder.phases > 0) and powder.attributes["unmelted"] == 0.0


def test_the_parameters_of_grow(raster):
    model = LaserGrains(layer=20.0)
    few = raster.crop(x=(-20, 20), y=(-20, 20))
    for history, changes, message in (
        ([], {}, "one layer"),
        (few, {"powder_grain": -1.0}, "powder"),
        ([few, few.coarsen(2)], {}, "same cells"),
    ):
        with pytest.raises(ValueError, match=message):
            model.grow(history, 0, **changes)
    with pytest.raises(ValueError, match="whole number of cells"):
        LaserGrains(layer=12.0).grow(few, 0)
    moved = MeltingHistory(few.cells, few.melting, few.liquidus, few.cooling_rate, few.spacing,
                           (few.origin[0] + 2.0, *few.origin[1:]))  # fmt: skip
    with pytest.raises(ValueError, match="one grid"):
        model.grow([few, moved], 0)
    with pytest.raises(ValueError, match="per event"):
        MeltingHistory(few.cells, few.melting[1:], few.liquidus, few.cooling_rate, 5.0)


def test_the_count_of_the_article():
    """Patches of a section: a grain cut in two counts twice, and pieces of at most six cells of
    1.25 um go to their neighbours, whose own pieces may then touch again."""
    labels = np.zeros((12, 12), int)
    labels[:, 6:] = 1
    labels[5, 2:4] = 2  # two cells: too small
    labels[0:4, 8:11] = 3  # twelve cells
    labels[6, 6:] = 4  # six cells: too small, though it cuts grain 1 in two
    ferrite, pool = np.ones((12, 12), bool), np.ones((12, 12), bool)
    pool[:, 0] = False
    by_label = _areas(labels, ferrite, pool, 1.25, False) / 1.25**2
    assert sorted(by_label) == [2, 6, 12, 54, 58]
    patches = _areas(labels, ferrite, pool, 1.25, True) / 1.25**2
    assert len(patches) == 3 and patches.min() == 12 and patches.sum() == 132
    assert patches.max() <= 61  # (a cell as near to both grains goes to either)
    labels[6:8, 6:] = 4  # twelve cells: the two pieces of grain 1 count as two
    patches = _areas(labels, ferrite, pool, 1.25, True) / 1.25**2
    assert sorted(patches) == [12, 12, 24, 24, 60]
    assert len(_areas(labels, ~ferrite, pool, 1.25, True)) == 0


def test_the_section_of_a_history(raster):
    found = history_section(raster, 0)
    assert isinstance(found, Ferrite) and 0.6 < found.share < 0.95 and found.grain > 25.0
    assert history_section(raster, 0, at=(-20.0, 20.0)) != found
    with pytest.raises(ValueError, match="inside the box"):
        history_section(raster, 0, at=(1e4,))


@pytest.mark.slow
@pytest.mark.skipif("MORPHOGEN_ORNL_RASTER" not in os.environ, reason="the melting history of the "
                    "calibration part (the .csv of raster_pad.tar.gz) of the dataset "
                    "10.13139/OLCF/3438646")  # fmt: skip
def test_the_calibration_part():
    """The history of the calibration part: its pool is :data:`POOL`, and the ferrite grown from
    it has the size measured on the etched section."""
    part = read_melting_history(os.environ["MORPHOGEN_ORNL_RASTER"], x=(2450, 2550))
    table = part.tracks()
    assert table["speed"] == pytest.approx([750.0] * 8, rel=2e-3)
    for name, value in POOL.items():
        assert table[name].mean() == pytest.approx(value, rel=0.01)
    found = history_section(part.coarsen(2), 0, at=(2475.0, 2500.0, 2525.0))
    assert found.grain == pytest.approx(MEASURED.grain, rel=0.15)
    assert 0.75 < found.share < 0.85
