"""The benchmark of descriptors (morphogen.benchmarks.structures, .descriptors): its images,
drawn again and checked against their table, the kernels that draw them, the reading of a table
of numbers and its scores, the results files, the inputs for other codes and the command line."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from morphogen import VoxelImage
from morphogen.analysis import covariance, parallel_sets
from morphogen.benchmarks import descriptors as bd
from morphogen.benchmarks import structures as st
from morphogen.cli import main
from morphogen.kernels import benchmark_images as kernels

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results" / "descriptors"
COUNT = st.COUNT * len(st.STRUCTURES)


# -- the kernels, against plain sums over the points ---------------------------------------------


def _offsets(n, nz, sub, points, box):
    """The periodic distances along each axis from the centres of the voxels to the points."""
    x = np.arange(n) * sub + sub // 2
    grid = np.stack(np.meshgrid(x, x, x[:nz], indexing="ij"), axis=-1)
    d = np.abs(grid[..., None, :] - points)
    return np.minimum(d, box - d)


def test_the_kernels_of_the_balls():
    rng = np.random.default_rng(1)
    n, sub = 14, 64
    box = n * sub
    points = rng.integers(0, box, (9, 3))
    radii = rng.integers(100, 260, 9)
    for nz in (n, 1):
        d2 = (_offsets(n, nz, sub, points, box) ** 2).sum(axis=-1)
        union = kernels.balls_distance(n, nz, points, radii, box, sub)
        assert np.array_equal(union, (np.sqrt(d2) - radii).min(axis=-1))
        assert np.array_equal(kernels.nearest_point(n, nz, points, box, sub), d2.argmin(axis=-1))
        inside = d2 <= radii**2
        first = np.where(inside.any(axis=-1), inside.argmax(axis=-1), -1)
        assert np.array_equal(kernels.first_ball(n, nz, points, radii, box, sub), first)


def test_the_kernel_of_the_rods():
    rng = np.random.default_rng(2)
    n, half = 12, 5.0
    centres = rng.random((4, 3)) * n
    axes = rng.normal(size=(4, 3))
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    found = kernels.segments_distance(n, n, centres, axes, half, float(n))
    x = np.arange(n) + 0.5
    grid = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1)
    best = np.full((n, n, n), np.inf)
    for shift in np.ndindex(5, 5, 5):  # every image of the box around it
        for c, u in zip(centres, axes, strict=True):
            d = grid - c - (np.array(shift) - 2) * n
            t = np.clip(d @ u, -half, half)
            best = np.minimum(best, ((d - t[..., None] * u) ** 2).sum(axis=-1))
    assert np.allclose(found, best, rtol=0, atol=1e-9)


def _separations(points, box):
    d = np.abs(points[:, None] - points[None])
    d = np.minimum(d, box - d)
    r = np.sqrt((d**2).sum(axis=-1))
    return r[np.triu_indices(len(points), 1)]


def test_the_spheres_come_apart_and_stay_apart():
    stream = st._Stream(3)
    box, radii = 20 * 1024, np.full(12, 3 * 1024)
    centres = stream.integers(box, (12, 3))
    assert _separations(centres, box).min() < 6 * 1024
    rounds = 0
    while kernels.move_spheres(centres, radii, box, 1024, stream.raw(2400)):
        rounds += 1
        assert rounds < 100
    before = centres.copy()
    assert kernels.move_spheres(centres, radii, box, 1024, stream.raw(2400)) == 0
    assert _separations(centres, box).min() >= 6 * 1024
    assert not np.array_equal(before, centres)
    assert centres.min() >= 0 and centres.max() < box


def test_the_points_are_added_apart():
    stream = st._Stream(4)
    points, box, apart = np.zeros((40, 3), dtype=np.int64), 1000, 180
    placed = 0
    while placed < len(points):
        placed = kernels.add_points(points, placed, apart, box, stream.raw(200))
    assert _separations(points, box).min() >= apart


def test_the_random_numbers_do_not_depend_on_the_version_of_numpy():
    """The raw stream of PCG64 is kept by NumPy (these are its numbers in the versions 2.1, 2.5
    and 2.6); the laws are ours."""
    s = st._Stream(1, 2, 3)
    assert [int(v) for v in s.raw(2)] == [12368030237656201616, 2047858591075935483]
    assert s.integers(1000, 4).tolist() == [511, 356, 704, 479]
    u = s.uniform(20_000)
    assert 0.0 < u.min() < u.max() < 1.0 and u.mean() == pytest.approx(0.5, abs=0.01)
    g = s.normal(20_000)
    assert (g.mean(), g.std()) == pytest.approx((0.0, 1.0), abs=0.03)
    counts = [s.poisson(20.0) for _ in range(2000)]
    assert (np.mean(counts), np.var(counts)) == pytest.approx((20.0, 20.0), rel=0.1)


# -- the images ----------------------------------------------------------------------------------


def test_the_table_is_whole():
    for case in st.CASES:
        rows = st.entries(case)
        assert [e.number for e in rows] == list(range(COUNT))
        assert [e.structure for e in rows] == list(st.STRUCTURES) * st.COUNT
        assert [e.index for e in rows[::12]] == list(range(st.COUNT))
        assert np.bincount([e.fold for e in rows]).tolist() == [COUNT // st.FOLDS] * st.FOLDS
        assert len({e.sum for e in rows}) == COUNT  # no image twice
        parameters = np.array([e.parameter for e in rows])
        assert 0.0 <= parameters.min() < 0.05 and 0.95 < parameters.max() <= 1.0
    assert st.entries("noisy") == st.entries("volumes")
    assert {name.removesuffix("_negative") for name in st.STRUCTURES} == set(st.PARAMETERS)
    k = np.array([e.conductivity for e in st.entries("volumes")])
    low = 0.01 + 0.5 / (1 / 0.99 + 0.5 / 0.03)  # the bounds of Hashin and Shtrikman
    high = 1.0 - 0.5 / (1 / 0.99 - 0.5 / 3.0)
    assert low < k.min() and k.max() < high
    assert all(math.isnan(e.conductivity) for e in st.entries("sections"))


@pytest.mark.parametrize("case", ["volumes", "sections"])
def test_the_images_are_those_of_the_table(case):
    """One image of each structure drawn again: its sum (checked by image), its volume
    fraction, its surface (Crofton), and the same surface by the parallel sets."""
    for number in range(12):
        im = st.image(case, number)
        n = st.EDGE[case]
        assert im.data.shape == (n, n, 1 if case == "sections" else n)
        assert im.periodic and im.data.dtype == np.uint8 and set(np.unique(im.data)) == {0, 1}
        assert im.data.mean() == pytest.approx(0.5, abs=st.FRACTION_TOLERANCE)
        s = st.surface(im.data)
        assert s == pytest.approx(st.SURFACE[case], rel=st.TOLERANCE)
        if number == 0:
            assert s == pytest.approx(parallel_sets(im, 1, [0.0])["specific_surface"][0])


def test_an_image_that_differs_is_refused(monkeypatch):
    table = st._table()
    wrong = (table["sections"][0].__class__(**{**vars(table["sections"][0]), "sum": "0" * 12}),)
    monkeypatch.setattr(st, "_table", lambda: {**table, "sections": wrong})
    with pytest.raises(RuntimeError, match="not those of the benchmark"):
        st.image("sections", 0)


def test_the_noise_keeps_the_volume_fraction():
    plain, noisy = st.image("volumes", 1).data, st.image("noisy", 1).data
    lost, gained = (plain == 1) & (noisy == 0), (plain == 0) & (noisy == 1)
    assert lost.sum() == gained.sum() == round(st.NOISE * plain.size / 2)
    assert np.array_equal(noisy, st.image("noisy", 1).data)
    assert not np.array_equal(noisy, st.with_noise(plain, 1, 1))


def test_a_new_image_of_the_same_law():
    found = st.search("sections", "gaussian", 1000)
    assert abs(st.surface(found["voxels"]) / st.SURFACE["sections"] - 1.0) <= st.TOLERANCE
    voxels, q = st.draw("sections", "gaussian", 1000, found["attempt"])
    assert np.array_equal(voxels, found["voxels"]) and q == found["parameter"]
    assert st.draw("sections", "gaussian", 1000, 0, parameter=0.25)[1] == 0.25
    with pytest.raises(ValueError, match="structure"):
        st.draw("sections", "foam", 0)
    with pytest.raises(ValueError, match="case"):
        st.draw("surfaces", "gaussian", 0)


def test_the_covariance_does_not_tell_a_structure_from_its_negative():
    """At the fraction 1/2 the two phases have the same covariance: the reason of the pairs."""
    im = st.image("volumes", 2)
    other = VoxelImage(1 - im.data, periodic=True)
    p = im.data.mean()
    a, b = (covariance(x, max_lag=20).values["x"] for x in (im, other))
    assert np.allclose(a - p**2, b - (1 - p) ** 2, atol=1e-12)


# -- the reading of a table and the scores -------------------------------------------------------


def _labels(case="volumes"):
    return np.array([e.structure for e in st.entries(case)])


def test_a_perfect_descriptor_and_empty_ones():
    labels = _labels()
    perfect = (labels[:, None] == np.array(list(st.STRUCTURES))).astype(float)
    assert bd.score("sections", perfect) == {"numbers": 12, "recognition": 100.0}
    constant = bd.score("volumes", np.ones(COUNT))
    assert constant["recognition"] == pytest.approx(bd.CHANCE)
    noise = bd.score("volumes", np.random.default_rng(5).random((COUNT, 10)))
    assert noise["recognition"] == pytest.approx(bd.CHANCE, abs=5.0)
    k = np.array([e.conductivity for e in st.entries("volumes")])
    spread = 100.0 * np.std(np.log(k))
    assert constant["conductivity_error"] == pytest.approx(spread, rel=0.01)
    assert noise["conductivity_error"] > 0.97 * spread
    assert bd.score("volumes", k)["conductivity_error"] < 0.1 * spread
    # the structure known, and nothing else: the spread within the structures is left
    within = np.log(k) - np.log(k).reshape(-1, 12).mean(axis=0)[np.arange(COUNT) % 12]
    left = bd.score("volumes", perfect)["conductivity_error"]
    assert left == pytest.approx(100.0 * np.sqrt(np.mean(within**2)), rel=0.05)


def test_units_and_logarithms_change_nothing():
    rng = np.random.default_rng(6)
    codes = np.unique(_labels(), return_inverse=True)[1]
    table = np.stack([codes + rng.normal(0, 2, COUNT), codes**2 + rng.normal(0, 9, COUNT)], axis=1)
    first = bd.score("volumes", table)
    assert 100 / 12 < first["recognition"] < 100
    for changed in (1e-6 * table, np.exp(0.1 * table), np.arcsinh(table) + 7.0):
        again = bd.score("volumes", changed)
        assert again["recognition"] == first["recognition"]
        assert again["conductivity_error"] == pytest.approx(first["conductivity_error"])


def test_the_images_of_a_fold_are_read_without_their_answers(monkeypatch):
    """The structures and the conductivities of the images of a fold do not enter what is found
    for them."""
    table = np.random.default_rng(7).random((COUNT, 4))
    rows = st.entries("volumes")
    first, before = bd.recognize("volumes", table), bd.predict("volumes", table)
    names = list(st.STRUCTURES)
    changed = tuple(
        e.__class__(**{**vars(e), "conductivity": 0.3,
                       "structure": names[(names.index(e.structure) + 5) % 12]})
        if e.fold == 0 else e
        for e in rows
    )  # fmt: skip
    monkeypatch.setattr(bd, "entries", lambda case: changed)
    again, after = bd.recognize("volumes", table), bd.predict("volumes", table)
    fold = np.array([e.fold == 0 for e in rows])
    assert np.array_equal(first[fold], again[fold]) and np.allclose(before[fold], after[fold])
    assert not np.array_equal(first[~fold], again[~fold])
    assert not np.allclose(before[~fold], after[~fold])


def test_the_regression_against_plain_fits():
    """The width and the ridge of the kernel regression are those of the smallest error when each
    fold is left out and the others fitted again, one after the other."""
    rng = np.random.default_rng(3)
    x, new = rng.normal(size=(60, 3)), rng.normal(size=(7, 3))
    y = np.sin(x[:, 0]) + 0.3 * x[:, 1] ** 2 + 0.05 * rng.normal(size=60)
    folds = np.arange(60) % 4
    rest = y - y.mean()

    def kernel(a, b, width):
        square = ((a[:, None] - b[None]) ** 2).mean(axis=2)
        return np.exp(-square / (2.0 * width**2))

    def fitted(kept, points, width, ridge):
        k = kernel(x[kept], x[kept], width) + ridge * 60 * np.eye(int(kept.sum()))
        return kernel(points, x[kept], width) @ np.linalg.solve(k, rest[kept])

    errors = {}
    for width in bd._WIDTHS:
        for ridge in bd._RIDGES:
            errors[width, ridge] = sum(
                ((fitted(folds != f, x[folds == f], width, ridge) - rest[folds == f]) ** 2).sum()
                for f in range(4)
            )
    best = min(errors, key=errors.get)
    assert best[0] not in bd._WIDTHS[[-1]] and best[1] not in bd._RIDGES[[0, -1]]
    expected = y.mean() + fitted(np.ones(60, bool), new, *best)
    assert np.allclose(bd._regression(x, y, folds, new), expected, atol=1e-8)


def test_the_confusions():
    labels = _labels()
    names = list(st.STRUCTURES)
    pairs = np.array([names.index(name.removesuffix("_negative")) for name in labels])
    rows = bd.by_structure("volumes", (pairs[:, None] == np.unique(pairs)).astype(float))
    assert [r["structure"] for r in rows] == names
    for r in rows[:8]:  # a structure and its negative have the same numbers
        partner = r["structure"].removesuffix("_negative")
        assert r["mistaken for"] in ("", partner, partner + "_negative")
        assert r["recognition"] + r["share"] == pytest.approx(100.0)
    assert all(r["recognition"] == 100.0 and not r["mistaken for"] for r in rows[8:])
    assert np.mean([r["recognition"] for r in rows]) == pytest.approx(200.0 / 3.0)


def test_wrong_tables_are_refused():
    with pytest.raises(ValueError, match="600 rows"):
        bd.score("volumes", np.ones((10, 3)))
    table = np.ones((COUNT, 3))
    table[7, 2] = np.nan
    with pytest.raises(ValueError, match="image 7, column 2"):
        bd.score("volumes", table)
    with pytest.raises(ValueError, match="case"):
        bd.score("surfaces", np.ones((COUNT, 3)))
    with pytest.raises(ValueError, match="volumes"):
        bd.predict("sections", np.ones((COUNT, 3)))


def test_the_descriptors_of_morphogen():
    numbers, times = bd.measure(st.image("volumes", 5))
    assert list(numbers) == list(times) == list(bd.DESCRIPTORS)
    assert all(np.isfinite(v).all() and v.ndim == 1 for v in numbers.values())
    levels = len(bd.RADII)
    assert len(numbers["minkowski_curves"]) == 4 * levels
    assert np.array_equal(numbers["euler_curve"], numbers["minkowski_curves"][-levels:])
    assert numbers["euler_curve"][levels // 2] == numbers["minkowski"][-1]
    pieces, tunnels, cavities = numbers["betti_curves"].reshape(3, levels)
    # between two whole radii no voxel lies at the distance itself, in or out by convention
    some = (bd.RADII % 1.0 == 0.5) & (numbers["volume_curve"] < 1.0)
    euler = numbers["euler_curve"] * 64**3
    assert some.sum() >= 15 and np.allclose((pieces - tunnels + cavities)[some], euler[some])
    planar, _ = bd.measure(st.image("sections", 5))
    assert set(bd.DESCRIPTORS) - set(planar) == {"curvature_curve"}
    assert list(bd.measure(st.image("sections", 5), "covariance")[0]) == ["covariance"]
    with pytest.raises(ValueError, match="descriptor"):
        bd.measure(st.image("sections", 5), "texture")


# -- the results files ---------------------------------------------------------------------------


def _document(**changes):
    values = {"numbers": 3, "recognition": 50.0, "conductivity_error": 20.0}
    return {"benchmark": "descriptors", "version": 1, "descriptor": 'mine: "three" numbers',
            "code": "a code", "cases": {"volumes": values}, **changes}  # fmt: skip


def test_results_files(tmp_path):
    path = bd.write_results(tmp_path / "deep" / "mine.yaml", _document())
    doc = bd.read_results(path)
    assert bd.is_results(path) and doc["descriptor"] == 'mine: "three" numbers'
    assert doc["cases"]["volumes"]["time_ms"] is None
    assert bd.read_results(doc) == doc
    better = _document(cases={"volumes": {"numbers": 9, "recognition": 70.0,
                                          "conductivity_error": 15.0, "time_ms": 2.5},
                              "sections": {"numbers": 7, "recognition": 40.0}})  # fmt: skip
    planar = _document(cases={"sections": {"numbers": 1, "recognition": 60.0}})
    first, second, third = bd.ranking([path, better, planar])  # by the means 60, 55 and 50
    assert first["volumes"] is None and first["ms, volume"] is None
    assert second["numbers"] == "9/7" and second["ms, volume"] == 2.5
    assert third["sections"] is None and third["volumes, conductivity"] == 20.0
    for wrong, message in (
        ({"version": 2}, "version"),
        ({"colour": "red"}, "unknown keys"),
        ({"cases": {}}, "cases"),
        ({"cases": {"surfaces": {}}}, "surfaces"),
        ({"cases": {"sections": {"numbers": 3, "recognition": 120.0}}}, "at most 100"),
        ({"cases": {"sections": {"numbers": 3}}}, "sections.recognition"),
        ({"cases": {"sections": {"numbers": 3, "recognition": 1.0, "area": 2}}}, "'area'"),
    ):
        with pytest.raises(ValueError, match=message):
            bd.read_results(_document(**wrong))
    with pytest.raises(ValueError, match="not a results file"):
        bd.read_results({"benchmark": "spheres"})


def test_the_results_of_the_repository():
    """Every file reads, and those of morphoGen's descriptors hold what theory says of the
    simplest: the fraction and the surface say nothing, the covariance stays under the ceiling
    of the pairs."""
    assert len(bd.ranking(RESULTS.glob("*.yaml"))) >= len(bd.DESCRIPTORS)
    found = {name: bd.read_results(RESULTS / f"morphogen_{name}.yaml")["cases"]
             for name in bd.DESCRIPTORS}  # fmt: skip
    for case in st.CASES:
        nothing = found["fraction_surface"][case]["recognition"]
        assert nothing == pytest.approx(bd.CHANCE, abs=5.0)
        ceiling = 100.0 * (4 + 8 / 2) / 12
        assert found["covariance"][case]["recognition"] < ceiling + 4.0
        assert found["minkowski_curves"][case]["recognition"] > 80.0


@pytest.mark.slow
def test_a_score_of_the_repository_is_found_again():
    """The densities of Minkowski of the sections, measured on every image again by two
    processes."""
    numbers, times = bd.tables("sections", "minkowski", processes=2)
    assert list(numbers) == list(times) == ["minkowski"] and times["minkowski"] > 0.0
    last = bd.measure(st.image("sections", COUNT - 1), "minkowski")[0]["minkowski"]
    assert np.array_equal(numbers["minkowski"][-1], last)
    found = bd.score("sections", numbers["minkowski"])
    kept = bd.read_results(RESULTS / "morphogen_minkowski.yaml")["cases"]["sections"]
    assert found["numbers"] == kept["numbers"]
    assert found["recognition"] == pytest.approx(kept["recognition"], abs=0.06)


# -- the inputs of other codes and the command line ----------------------------------------------


def _few(monkeypatch, count=12):
    """The benchmark reduced to its first images."""
    table = {case: rows[:count] for case, rows in st._table().items()}
    monkeypatch.setattr(st, "_table", lambda: table)


def test_the_inputs(tmp_path, monkeypatch):
    _few(monkeypatch)
    written = bd.write_inputs(tmp_path, cases=["sections", "noisy"], formats=("npy", "raw"))
    assert [p.name for p in written] == ["README.md", "images.csv", "sections.npy", "sections.raw",
                                         "noisy.npy", "noisy.raw"]  # fmt: skip
    data = np.load(tmp_path / "noisy.npy")
    assert data.shape == (12, 64, 64, 64) and data.dtype == np.uint8
    assert np.array_equal(data[4], st.image("noisy", 4).data)
    raw = np.fromfile(tmp_path / "sections.raw", np.uint8).reshape(12, 128, 128)
    assert np.array_equal(raw[7], st.image("sections", 7).data[:, :, 0])
    rows = list(csv.DictReader((tmp_path / "images.csv").open()))
    assert len(rows) == 24 and rows[3]["structure"] == "packing_negative"
    assert rows[0]["conductivity"] == "" and 0.0 < float(rows[12]["conductivity"]) < 1.0
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert all(f"`{name}`" in text for name in (*st.STRUCTURES, *st.CASES))
    with pytest.raises(ValueError, match="formats"):
        bd.write_inputs(tmp_path, cases=["sections"], formats=("tif",))


def test_tables_of_numbers_from_files(tmp_path):
    table = np.array([[1.5, 2.0], [3.0, -4.0], [5.0, 6e-3]])
    np.save(tmp_path / "a.npy", table)
    (tmp_path / "b.csv").write_text("# mine\nl, chi\n1.5, 2\n3, -4\n5, 6e-3\n")
    (tmp_path / "c.txt").write_text("1.5 2\n3 -4\n5 6e-3\n")
    (tmp_path / "d.csv").write_text("image;l;chi\n2;5;6e-3\n0;1.5;2\n1;3;-4\n")
    for name in ("a.npy", "b.csv", "c.txt", "d.csv"):
        assert np.array_equal(bd.read_numbers(tmp_path / name), table), name
    for text, message in (("", "no number"), ("1,2\n3\n", "as many"), ("1,2\n3,x\n", "'x'"),
                          ("image,l\n0,1\n0,2\n", "each number once")):  # fmt: skip
        (tmp_path / "e.csv").write_text(text)
        with pytest.raises(ValueError, match=message):
            bd.read_numbers(tmp_path / "e.csv")


def test_morphogen_scores_itself(monkeypatch):
    _few(monkeypatch, 120)
    calls = []
    documents = bd.solve(["fraction_surface", "covariance"], cases=["sections"],
                         progress=lambda done, count: calls.append((done, count)))  # fmt: skip
    assert calls[-1] == (120, 120)
    assert list(documents) == ["fraction_surface", "covariance"]
    for doc in documents.values():
        values = bd.read_results(doc)["cases"]["sections"]
        assert 0.0 <= values["recognition"] <= 100.0 and values["time_ms"] > 0.0


def test_the_command_line(tmp_path, capsys):
    assert main(["benchmark", "list"]) == 0
    assert "noisy" in capsys.readouterr().out
    assert main(["benchmark", "show", "descriptors"]) == 0
    assert "conductivity_error" in capsys.readouterr().out
    assert main(["benchmark", "show", "descriptors", "--json"]) == 0
    about = json.loads(capsys.readouterr().out)
    assert about["cases"]["noisy"]["noise"] == st.NOISE and len(about["structures"]) == 12
    codes = np.unique(_labels(), return_inverse=True)[1]
    np.savetxt(tmp_path / "v.csv", np.stack([codes // 2, codes % 2], axis=1), delimiter=",")
    np.save(tmp_path / "s.npy", codes)
    out = tmp_path / "mine.yaml"
    command = ["benchmark", "score", f"volumes={tmp_path / 'v.csv'}", f"sections={tmp_path / 's.npy'}"]  # fmt: skip # noqa: E501
    assert main([*command, "-o", str(out), "--code", "a code", "--descriptor", "codes"]) == 0
    assert "chance recognizes 8.3 %" in capsys.readouterr().out
    doc = bd.read_results(out)
    assert doc["code"] == "a code" and doc["cases"]["volumes"]["numbers"] == 2
    assert main([*command, "--json"]) == 0
    scores = json.loads(capsys.readouterr().out)
    assert scores["volumes"]["recognition"] == pytest.approx(doc["cases"]["volumes"]["recognition"], abs=0.06)  # fmt: skip # noqa: E501
    assert main([*command, "--structures"]) == 0
    assert "mistaken for" in capsys.readouterr().out
    assert main(["benchmark", "check", str(out)]) == 0
    assert "codes" in capsys.readouterr().out
    assert main(["benchmark", "compare", str(out), str(out), "--markdown"]) == 0
    assert capsys.readouterr().out.startswith("| descriptor")
    for wrong, message in ((["score", "volume=x.csv"], "CASE=FILE"),
                           (["solve", "descriptors", "--quick"], "--processes"),
                           (["solve", "flow", "--descriptor", "covariance"], "descriptors"),
                           (["inputs", "descriptors", "-o", str(tmp_path), "--voxels", "32"],
                            "without --voxels")):  # fmt: skip
        assert main(["benchmark", *wrong]) != 0
        assert message in capsys.readouterr().err
