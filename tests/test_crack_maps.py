"""Cracks found in the sheet of a wall and what they cost (morphogen.analysis.crack_maps):
drawn cracks of known lengths, openings and directions found again under blur and noise,
none where there are none; the shape of their openings; the crack density tensors in closed
form; the stiffness against the exact solution of a stack of rows of cracks in line, and
the estimate without interactions; the model of cracked media fitted to them."""

import math

import numpy as np
import pytest
from scipy import ndimage

from morphogen import Domain
from morphogen.analysis.crack_maps import (
    CrackMap,
    crack_limits,
    false_cracks,
    find_cracks,
    opening_profile,
    openings_through,
)
from morphogen.analysis.wall_scans import StraightenedWall
from morphogen.models.cracks import Cracks

H = 0.1  # mm


def drawn(ends, openings, shape, *, ellipse=False, sub=5) -> np.ndarray:
    """A sheet of sound metal (1) with cracks of the given openings: the missing metal
    summed on a grid ``sub`` times finer, then averaged over the pixels."""
    fine = np.zeros((shape[0] * sub, shape[1] * sub))
    h = H / sub
    for (a, b), w in zip(ends, openings, strict=True):
        length = np.hypot(*(b - a))
        n = math.ceil(4 * length / h)
        t = (np.arange(n) + 0.5) / n
        width = w * np.sqrt(1 - (2 * t - 1) ** 2) if ellipse else np.full(n, w)
        i, j = ((a + t[:, None] * (b - a)) / h).astype(int).T
        np.add.at(fine, (i, j), width * (length / n) / h**2)
    return 1.0 - fine.reshape(shape[0], sub, shape[1], sub).mean(axis=(1, 3))


def scanned(sheet, rng, *, blur=1.0, noise=0.01) -> np.ndarray:
    """A sheet through the blur of a scan, with a noise as blurred, of deviation ``noise``."""
    grain = ndimage.gaussian_filter(rng.normal(size=sheet.shape), blur)
    return ndimage.gaussian_filter(sheet, blur, mode="nearest") + noise * grain / grain.std()


def cracks_apart(rng, shape):
    """Cracks near the vertical, of many lengths, on a jittered lattice so that none meet:
    their ends, openings (from 20 to 100 µm), lengths and angles (degrees)."""
    x, z = (np.arange(4.0, n * H - 3, d) for n, d in zip(shape, (4.0, 8.0), strict=True))
    middle = np.stack(np.meshgrid(x, z, indexing="ij"), axis=-1).reshape(-1, 2)
    middle = middle + rng.uniform(-1, 1, middle.shape)
    n = len(middle)
    length = rng.lognormal(math.log(2.8), 0.35, n).clip(1.5, 6.5)
    angle = rng.normal(0, 10, n)
    u = np.column_stack([np.sin(np.radians(angle)), np.cos(np.radians(angle))])
    half = 0.5 * length[:, None] * u
    return (
        np.stack([middle - half, middle + half], axis=1),
        rng.uniform(0.02, 0.1, n),
        length,
        angle,
    )


@pytest.mark.parametrize("ellipse", [False, True])
def test_drawn_cracks_found_and_measured(ellipse):
    """Every crack of 20 to 100 µm found in voxels of 100 µm, and no other: their angles
    within 3°, the lengths of those of constant opening within 3 % and their openings
    within 3 % (medians); those that close as ellipses found 1.24 times too short, as said,
    and told by the shape of their openings; no bright line where they were taken out."""
    rng = np.random.default_rng(4)
    shape = (600, 400)
    ends, openings, length, angle = cracks_apart(rng, shape)
    sheet = scanned(drawn(ends, openings, shape, ellipse=ellipse), rng)
    found = find_cracks(sheet, H, lean=45)
    d = np.hypot(*(found.centres[:, None] - ends.mean(axis=1)[None]).transpose(2, 0, 1))
    pair = d.argmin(axis=1)
    assert len(found) == len(ends) and np.all(np.sort(pair) == np.arange(len(ends)))
    assert d.min(axis=1).max() < 0.5
    assert np.sqrt(np.mean((found.angles - angle[pair]) ** 2)) < 3.0
    ratio = float(np.median(found.lengths / length[pair]))
    assert ratio == pytest.approx(1 / 1.24 if ellipse else 1.0, abs=0.035)
    mean = openings * (np.pi / 4 if ellipse else 1.0)  # over their whole length
    of_metal = np.sum(found.openings * found.lengths) / np.sum(mean * length)
    assert of_metal == pytest.approx(0.94 if ellipse else 1.0, abs=0.05)
    _, w = opening_profile(sheet, H, found, positions=[-0.9, 0.0, 0.9])
    assert w[1] == pytest.approx(1.10 if ellipse else 1.0, abs=0.04)
    assert 0.5 * (w[0] + w[2]) == pytest.approx(0.76 if ellipse else 0.89, abs=0.05)
    assert len(false_cracks(sheet, H, found, lean=45)) <= 1


def test_sound_wall_and_closed_sheet():
    """No crack in noise alone, slow shades and a step; one crack across the seam where a
    closed wall meets itself, found whole; points left out of the search."""
    rng = np.random.default_rng(0)
    shape = (500, 300)
    x = np.linspace(0, 1, shape[0])[:, None]
    shade = 1 + 0.05 * np.sin(2 * np.pi * x)
    assert len(find_cracks(scanned(np.ones(shape), rng) * shade, H, lean=45)) <= 1
    tilted = np.array([[[1.5, 10.0], [2.5, 14.0]]])
    sheet = drawn(tilted, [0.08], shape)
    sheet = scanned(np.roll(sheet, -20, axis=0), rng)
    sheet = np.where(np.arange(shape[1]) >= 280, np.nan, sheet)  # the top of the wall
    whole = find_cracks(sheet, H, closed=True)
    assert len(whole) == 1
    assert whole.lengths[0] == pytest.approx(math.hypot(1, 4), rel=0.1)
    assert whole.angles[0] == pytest.approx(math.degrees(math.atan2(1, 4)), abs=2)
    assert whole.size[0] == pytest.approx(50.0) and whole.size[1] < 28.0
    skip = np.zeros(shape, dtype=bool)
    skip[:, 80:160] = True
    left = find_cracks(sheet, H, closed=True, skip=skip)
    assert len(left) == 0 and left.area == pytest.approx(whole.area - 50.0 * 8.0)


def test_density_tensors_and_estimates():
    """Vertical cracks soften the wall along its path only, by ``1 + 2 pi rho``; cracks of
    every direction as much in every direction; the density, length and number per unit
    area; the cracks of a selection and stretched ones."""
    a, n = 1.5, 8
    x = 5.0 * np.arange(n) + 2.0
    up = np.stack([np.column_stack([x, np.full(n, y)]) for y in (5 - a, 5 + a)], axis=1)
    m = CrackMap(up, 400.0, (40.0, 10.0))
    rho = n * a * a / 400.0
    assert (m.density, m.p21, m.number_density) == pytest.approx((rho, n * 2 * a / 400, n / 400))
    np.testing.assert_allclose(m.tensor, [[rho, 0], [0, 0]], atol=1e-15)
    np.testing.assert_allclose(m.angles, 0.0)
    k = m.moduli(0.3)
    assert k["young_along"] == pytest.approx(1 / (1 + 2 * math.pi * rho))
    assert k["young_up"] == 1.0
    assert k["shear"] == pytest.approx(1 / (1 + math.pi * rho / 1.3))
    t = math.pi * np.arange(6) / 6
    u = a * np.column_stack([np.sin(t), np.cos(t)])
    star = CrackMap(np.stack([5 - u, 5 + u], axis=1), 100.0, (10.0, 10.0))
    np.testing.assert_allclose(star.tensor, 0.5 * star.density * np.eye(2), atol=1e-12)
    np.testing.assert_allclose(star.angles, [0, 30, 60, 90, -60, -30], atol=1e-9)
    np.testing.assert_allclose(np.einsum("ki,ki->k", star.normals, u), 0.0, atol=1e-12)
    assert star.stretched(2.0).density == pytest.approx(4 * star.density)
    np.testing.assert_allclose(star.stretched(2.0).centres, star.centres)
    assert len(star.select([0, 3])) == 2 and star.select(t < 0.1).density == a * a / 100.0
    with pytest.raises(ValueError, match="area"):
        CrackMap(up, 0.0, (1.0, 1.0))


@pytest.mark.parametrize("ratio", [0.5, 0.8])
def test_stiffness_of_cracks_in_line(ratio):
    """Rows of cracks in line, one above the other at a pitch ``W``, in a wall long before
    their size: the opening of a row, ``-(4 s W / pi E) ln cos(pi a / W)``, exact, added to
    the length of the wall. The estimate without interactions is too stiff, increasingly."""
    w, long = 1.0, 3.0
    a = 0.5 * ratio * w
    m = CrackMap([[[long / 2, w / 2 - a], [long / 2, w / 2 + a]]], long * w, (long, w))
    added = -4 * w / (math.pi * long) * math.log(math.cos(math.pi * a / w))
    k = m.stiffness(w / 80, poisson_ratio=0.3)
    assert 1 / k["young_along"] - 1 == pytest.approx(added, rel=0.02)
    assert k["young_up"] == pytest.approx(1.0, abs=5e-3)
    estimate = 1 / m.moduli()["young_along"] - 1
    assert estimate == pytest.approx(2 * math.pi * a * a / (long * w)) and estimate < 0.9 * added
    assert m.stiffness(w / 80, poisson_ratio=0.0)["shear"] < k["shear"] < 1.0


def test_stiffness_of_few_cracks_is_the_estimate():
    """Few cracks far apart, at random places on the grid: the estimate without
    interactions, for the stretch along the wall and for the shear at two Poisson's
    ratios. A wall without cracks is sound."""
    rng = np.random.default_rng(2)
    middle = np.array([[4.0, 4.0], [12.0, 12.0], [20.0, 4.0], [28.0, 12.0]])
    middle += rng.uniform(-0.5, 0.5, middle.shape)
    u = np.array([0.0, 1.0])
    m = CrackMap(np.stack([middle - u, middle + u], axis=1), 32.0 * 16.0, (32.0, 16.0))
    for nu in (0.0, 0.3):
        exact, close = m.stiffness(0.1, poisson_ratio=nu), m.moduli(nu)
        for key in ("young_along", "shear"):
            assert 1 / exact[key] - 1 == pytest.approx(1 / close[key] - 1, rel=0.08)
    none = CrackMap(np.zeros((0, 2, 2)), 1.0, (1.0, 1.0))
    assert none.stiffness() == none.moduli() == {"young_along": 1.0, "young_up": 1.0, "shear": 1.0}


def test_stiffness_of_cracks_that_do_not_reach_the_faces():
    """In a plate with free faces, cracks through all of its thickness cost what they cost in
    plane stress; the less deep, the less; a small deep-lying one what a penny of its area
    costs in an infinite solid, within the difference of a square to a disc."""
    w, long, t = 6.0, 9.0, 2.8
    m = CrackMap([[[long / 2, 1.5], [long / 2, 4.5]]], long * w, (long, w))
    added = {}
    for depth in (2.8, 2.24, 1.68):
        added[depth] = 1 / m.stiffness(0.15, thickness=t, depths=depth)["young_along"] - 1
    plane = 1 / m.stiffness(0.15)["young_along"] - 1
    assert added[2.8] == pytest.approx(plane, rel=0.03)
    assert added[1.68] < 0.3 * added[2.8] and added[1.68] < 0.6 * added[2.24]
    # one limit at a face, a crack that runs out: more than the same depth in the middle
    edge = m.stiffness(0.15, thickness=t, depths=[[-1.4, 0.28]])["young_along"]
    assert 1 / edge - 1 > 1.2 * added[1.68]
    small = CrackMap([[[2.57, 1.93], [2.57, 3.13]]], 25.0, (5.0, 5.0))
    one = 1 / small.stiffness(0.1, thickness=4.8, depths=1.2)["young_along"] - 1
    radius = 1.2 / math.sqrt(math.pi)  # of the disc of its area
    penny = 16 * (1 - 0.3**2) * radius**3 / (3 * 5.0**2 * 4.8)
    assert one == pytest.approx(penny, rel=0.05)
    with pytest.raises(ValueError, match="thickness"):
        m.stiffness(depths=1.0)
    with pytest.raises(ValueError, match="increasing"):
        m.stiffness(thickness=1.0, depths=[[0.5, -0.5]])


def test_depth_of_cracks_through_a_wall():
    """Slots drawn in a wall 3 mm thick, blurred: one through it, one in its middle, one that
    runs out at a face: their openings layer by layer and their limits."""
    along, across, up = 0.1 * np.arange(300), 0.1 * np.arange(-24, 25), 0.1 * np.arange(200)
    grey = np.zeros((300, 49, 200), dtype=np.float32)
    grey[:, np.abs(across) < 1.51] = 1.0
    limits = [(-1.5, 1.5), (-0.8, 0.8), (-1.5, 0.4)]
    ends = np.array([[[x, 6.0], [x, 12.0]] for x in (6.0, 15.0, 24.0)])
    for (low, high), e in zip(limits, ends, strict=True):
        cut = (across > low - 0.01) & (across < high + 0.01)
        grey[round(e[0, 0] / 0.1), cut, 60:121] = 0.5  # half a voxel open: 50 µm
    grey = ndimage.gaussian_filter(grey, 0.8)
    wall = StraightenedWall(grey, along, across, up, closed=False)
    m = CrackMap(ends, 600.0, (30.0, 20.0))
    x, w = openings_through(wall, m, step=0.2, flatten=2.0, reach=1.5)
    assert w.shape == (3, len(x)) and np.allclose(np.diff(x), 0.2)
    np.testing.assert_allclose(w[:, np.abs(x) < 0.25], 0.05, rtol=0.12)
    found = crack_limits(x, w, low=-1.5, high=1.5)
    np.testing.assert_allclose(found, limits, atol=0.12)
    assert np.all(np.nan_to_num(w[1, np.abs(x) > 1.05]) < 0.01)
    with pytest.raises(ValueError, match="reach"):
        openings_through(wall, m, step=0.5, reach=0.5)


def test_image_of_cracks_cuts_the_wall():
    """A crack drawn on pixels cuts every path across it (its pixels share sides), and is as
    long in pixels as it is, on average over its places."""
    rng = np.random.default_rng(5)
    covered = []
    for _ in range(200):
        start = rng.uniform(2, 3, 2)
        m = CrackMap([[start, (start[0], start[1] + 2.05)]], 64.0, (8.0, 8.0))
        covered.append(m.image(0.1).sum())
    assert np.mean(covered) == pytest.approx(20.5, abs=0.1)
    slanted = CrackMap([[[-1.0, -0.6], [9.0, 8.4]]], 64.0, (8.0, 8.0)).image(0.1)
    _, n = ndimage.label(~slanted, np.ones((3, 3)))
    assert n == 2  # the metal on its two sides does not touch, even by the corners


def test_model_of_the_cracks():
    """The model of cracked media fitted to a map: its law of diameters has the mean and
    deviation of the lengths, its normals those of the cracks, and a realization the same
    area of cracks per unit volume."""
    rng = np.random.default_rng(7)
    n = 400
    length, angle = rng.lognormal(0.9, 0.3, n), np.radians(rng.normal(8.0, 6.0, n))
    middle = rng.uniform(0, 100, (n, 2))
    half = 0.5 * length[:, None] * np.column_stack([np.sin(angle), np.cos(angle)])
    m = CrackMap(np.stack([middle - half, middle + half], axis=1), 1e4, (100.0, 100.0),
                 openings=np.full(n, 0.03))  # fmt: skip
    model = m.model()
    assert isinstance(model, Cracks) and model.shape == "disc"
    assert model.diameter.mean() == pytest.approx(length.mean())
    assert model.diameter.std() == pytest.approx(length.std())
    assert model.aspect_ratio == pytest.approx(0.03 / length.mean())
    axis = np.asarray(model.normals.axis, dtype=float)
    lean = math.degrees(math.atan2(-axis[2] * np.sign(axis[0]), abs(axis[0])))
    assert lean == pytest.approx(math.degrees(angle.mean()), abs=1.0) and abs(axis[1]) < 0.02
    cell = model.generate(Domain((30.0, 30.0, 30.0)), seed=1)
    assert cell.density_measures()["p32"] == pytest.approx(m.p21, rel=0.1)
    # the discs soften it along the wall and little up it
    moduli = cell.effective_moduli(0.3)
    assert moduli["young_x"] < 0.97 < moduli["young_z"]
    assert m.model(law="constant", orientation=None, aspect_ratio=0.01).aspect_ratio == 0.01
    with pytest.raises(ValueError, match="law one of"):
        m.model(law="cauchy")
    with pytest.raises(ValueError, match="no crack"):
        m.select([]).model()


def test_arguments_refused():
    sheet = np.ones((40, 40))
    with pytest.raises(ValueError, match="two axes"):
        find_cracks(np.ones(5), H)
    with pytest.raises(ValueError, match="smaller than wide"):
        find_cracks(sheet, H, width=0.2, wide=0.1)
    with pytest.raises(ValueError, match="lean"):
        find_cracks(sheet, H, lean=120)
    with pytest.raises(ValueError, match="far enough"):
        find_cracks(sheet[:8, :8], H)
