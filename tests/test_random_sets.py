"""Choquet capacities, morphological covariance, Minkowski functionals and Betti numbers
against the closed forms of Boolean and Gaussian models."""

from __future__ import annotations

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen import analysis as an
from morphogen.image import VoxelImage


@pytest.fixture(scope="module")
def spheres():
    structure = mg.models.BooleanSpheres(radius=0.06, volume_fraction=0.3).generate(
        mg.Domain.cube(1.0, periodic=True), seed=3
    )
    # the closed forms at the intensity of the realization: its own fluctuations aside
    model = mg.models.BooleanSpheres(radius=0.06, intensity=float(len(structure.spheres)))
    return model, structure.voxelize((96, 96, 96))


def test_capacity_of_boolean_spheres(spheres):
    model, img = spheres
    h = img.spacing[0]
    r = model.radius.moment(1)
    t = an.choquet_capacity(img, "ball", np.array([0.0, 1, 2, 4]) * h)
    assert t.values[0] == pytest.approx(t.volume_fraction)
    # -log Q(B_r) is proportional to (R + r)^3: the digital dilation of the digitized
    # spheres is that of spheres a third of a voxel smaller
    lq = np.log(t.complement)
    radius = r * (lq / lq[0]) ** (1.0 / 3.0) - t.sizes
    assert np.all(np.abs(radius - r) < 0.5 * h)
    np.testing.assert_allclose(
        t.values, model.choquet_capacity("ball", t.sizes + radius - r), rtol=0.01
    )
    # segments: -log Q(l) / -log q = 1 + 3 l / 4 R (the spheres swept along them)
    for direction in ((1, 0, 0), (1, 1, 1)):
        seg = an.choquet_capacity(img, "segment", np.array([4, 12, 24]) * h, direction=direction)
        ratio = np.log(seg.complement) / lq[0]
        np.testing.assert_allclose(ratio, 1.0 + 0.75 * seg.sizes / r, rtol=0.04)
    pair = an.choquet_capacity(img, "pair", np.array([2, 6, 20]) * h, direction=(0, 1, 0))
    np.testing.assert_allclose(pair.values, model.choquet_capacity("pair", pair.sizes), rtol=0.03)
    # H(r): the distribution of the distance to the spheres from outside
    hs = t.contact_distribution()
    assert hs[0] == pytest.approx(0.0, abs=1e-12) and np.all(np.diff(hs) > 0)


def test_capacity_minus_sampling_and_elements(spheres):
    _, img = spheres
    h = img.spacing[0]
    per = an.choquet_capacity(img, "ball", [3 * h])
    box = an.choquet_capacity(img, "ball", [3 * h], periodic=False)
    assert box.values[0] == pytest.approx(per.values[0], abs=0.02)
    # the capacity is the volume fraction of the dilation, whatever the estimator
    for element, size in (("ball", 3 * h), ("segment", 5 * h), ("cube", 3 * h), ("pair", 6 * h)):
        t = an.choquet_capacity(img, element, [size])
        dilated = an.dilation(img, element, size)
        assert dilated.mean() == pytest.approx(t.values[0], abs=1e-12)
    # openings are inside the set and closings contain it
    x = an.indicator(img, 1)
    o, c = an.opening(img, "ball", 2 * h), an.closing(img, "ball", 2 * h)
    assert not np.any(o & ~x) and not np.any(x & ~c)


def test_capacity_of_poisson_fibers():
    model = mg.models.PoissonFibers(radius=0.03, volume_fraction=0.2)
    img = model.generate(mg.Domain.cube(1.0, periodic=False), seed=5).voxelize((96, 96, 96))
    h, r = img.spacing[0], model.radius.mean()  # a constant law of radii
    # minus sampling; -log Q(B_r) is proportional to (R + r)^2, -log Q(l) to 1 + l / 2R
    t = an.choquet_capacity(img, "ball", np.array([0.0, 2, 5]) * h)
    lq = np.log(t.complement)
    radius = r * np.sqrt(lq / lq[0]) - t.sizes
    assert np.all(np.abs(radius - r) < 0.5 * h)
    seg = an.choquet_capacity(img, "segment", np.array([6, 20]) * h, direction=(1, 1, 0))
    np.testing.assert_allclose(np.log(seg.complement) / lq[0], 1.0 + 0.5 * seg.sizes / r, rtol=0.05)
    assert model.choquet_capacity("ball", 0.0) == pytest.approx(model.theory()["volume_fraction"])


def test_morphological_covariance_of_gaussian_field():
    ell = 3.0 / 96
    model = mg.models.GaussianExcursion(correlation_length=ell, volume_fraction=0.5)
    field = model.generate(mg.Domain.cube(1.0, periodic=True), seed=11).field((96, 96, 96))
    k = an.morphological_covariance(field, max_lag=12)
    lags, values = k.mean()
    z = np.asarray(field.data)
    rho = np.exp(-0.5 * (lags / ell) ** 2)
    # E[min(X, Y)] = m - s sqrt((1 - rho) / pi) for a Gaussian pair of correlation rho
    expected = z.mean() - z.std() * np.sqrt((1.0 - rho) / math.pi)
    np.testing.assert_allclose(values, expected, atol=0.02)
    hi = an.morphological_covariance(field, max_lag=12, operation="dilation").mean()[1]
    np.testing.assert_allclose(
        hi + values, 2.0 * z.astype(float).mean(), atol=1e-6
    )  # min + max = X + Y
    binary = an.morphological_covariance(
        VoxelImage((z > 0).astype(float), periodic=True), max_lag=6
    )
    cov = an.covariance(VoxelImage((z > 0).astype(np.uint8), periodic=True), max_lag=6)
    np.testing.assert_allclose(binary.values["x"], cov.values["x"], atol=1e-12)


def test_minkowski_functionals_of_boolean_spheres(spheres):
    model, img = spheres
    m = an.minkowski(img)
    th = model.theory()
    assert m.volume_fraction == pytest.approx(th["volume_fraction"], rel=0.01)
    assert m.specific_surface == pytest.approx(th["specific_surface"], rel=0.06)
    # spheres closer than a voxel touch on the image: M_V is a little low (and the
    # Euler characteristic, a difference of nearly equal terms, too noisy to test here)
    assert m.mean_curvature == pytest.approx(th["mean_curvature_density"], rel=0.15)
    n, radius = 64, 20.0  # one ball: M = 4 pi R, chi = 1
    ball = VoxelImage(_ball(n, (31.5, 31.5, 31.5), radius).astype(np.uint8))
    one = an.minkowski(ball)
    assert one.mean_curvature * n**3 == pytest.approx(4.0 * math.pi * radius, rel=0.03)
    assert one.euler_density * n**3 == pytest.approx(1.0)


def test_minkowski_curves_of_gaussian_excursions():
    ell = 4.0 / 96
    levels = [-1.0, 0.0, 1.0]
    model = mg.models.GaussianExcursion(correlation_length=ell, threshold=0.0)
    field = model.generate(mg.Domain.cube(1.0, periodic=True), seed=2).field((96, 96, 96))
    z = np.asarray(field.data)
    z = (z - z.mean()) / z.std()
    curves = an.minkowski_curves(VoxelImage(z, spacing=field.spacing, periodic=True), levels)
    for i, u in enumerate(levels):
        th = mg.models.GaussianExcursion(correlation_length=ell, threshold=u).theory()
        assert curves["volume_fraction"][i] == pytest.approx(th["volume_fraction"], abs=0.01)
        assert curves["specific_surface"][i] == pytest.approx(th["specific_surface"], rel=0.05)
        # the scales of M_V and chi_V (both vanish at some levels)
        m_scale, chi_scale = ell**-2 / math.sqrt(2.0 * math.pi), ell**-3 / (4.0 * math.pi**2)
        assert curves["mean_curvature"][i] == pytest.approx(
            th["mean_curvature_density"], abs=0.08 * m_scale
        )
        assert curves["euler_density"][i] == pytest.approx(
            th["euler_density"], abs=0.05 * chi_scale
        )


DENSITIES = ("volume_fraction", "specific_surface", "mean_curvature", "euler_density")


def _same_densities(curves, k, mask, spacing, periodic):
    """The values ``k`` of curves of densities are those of ``minkowski`` on a mask: counts
    over one number, equal, and for the surface a sum of 13 terms (rounded otherwise)."""
    one = an.minkowski(VoxelImage(mask.astype(np.uint8), spacing=spacing, periodic=periodic))
    for name in DENSITIES:
        exact = getattr(one, name)
        if name == "specific_surface":
            assert curves[name][k] == pytest.approx(exact, rel=1e-14, abs=0.0)
        else:
            assert curves[name][k] == exact, name


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("shape", [(7, 6, 5), (9, 1, 8), (2, 2, 2), (1, 1, 6), (12, 13, 11)])
def test_the_curves_of_one_pass_are_those_of_each_level(shape, periodic):
    """The levels in any order, twice the same, below and above every value; the values
    equal to a level outside its set; voxels of three sizes; whole and real values."""
    rng = np.random.default_rng(sum(shape))
    levels = [0.0, -2.0, 2.0, 1.0, 1.0, -10.0, 10.0, 0.37]
    for z in (rng.integers(-3, 4, size=shape), rng.normal(size=shape).astype(np.float32)):
        image = VoxelImage(z, spacing=(0.5, 0.7, 1.3), periodic=periodic)
        curves = an.minkowski_curves(image, levels)
        assert curves["thresholds"].tolist() == levels
        for k, u in enumerate(levels):
            _same_densities(curves, k, z > u, image.spacing, periodic)


def test_parallel_sets_are_the_dilations_and_the_erosions():
    """At radii equal to distances between voxels and between them, in any order: the sets of
    ``dilation`` and ``erosion`` by balls, voxels of one size or of three."""
    rng = np.random.default_rng(5)
    for spacing in ((0.25, 0.25, 0.25), (0.5, 0.7, 1.1)):
        seeds = VoxelImage((rng.random((14, 12, 13)) < 0.12).astype(np.uint8), spacing=spacing,
                           periodic=True)  # fmt: skip
        phase = an.dilation(seeds, "ball", 1.3 * max(spacing)).astype(np.uint8)
        image = VoxelImage(phase, spacing=spacing, periodic=True)
        radii = [-3.0, -2.0, -math.sqrt(2.0), -1.2, -1.0, 0.0, 0.4, 1.0, math.sqrt(3.0), 2.5]
        radii = min(spacing) * rng.permutation(radii)
        curves = an.parallel_sets(image, radii=radii)
        assert curves["radii"].tolist() == radii.tolist()
        for k, r in enumerate(radii):
            grown = an.dilation if r >= 0.0 else an.erosion
            _same_densities(curves, k, grown(image, "ball", abs(r)), spacing, True)


def test_the_euler_curve_of_a_ball_around_a_periodic_box():
    """A ball of radius 10 alone in a periodic box of 48 is a simple cubic lattice of balls.
    As it grows it touches its images across the faces of the box (1 - 3 handles: -2), then
    fills the squares of their centres across the edges (+ 3: 1), then the cube across the
    corners (- 1: 0); eroded, it stays one ball until it vanishes. The voxels of a digital
    ball lie within the square root of 3 of the sphere, which delays or advances each event
    by as much at most."""
    n, radius = 48, 10.0
    image = VoxelImage(_ball(n, (24.0, 24.0, 24.0), radius).astype(np.uint8), periodic=True)
    curves = an.parallel_sets(image)
    r, chi = curves["radii"], np.rint(curves["euler_density"] * n**3)
    assert curves["volume_fraction"][0] == 0.0 < curves["volume_fraction"][1]
    assert curves["volume_fraction"][-1] == 1.0 > curves["volume_fraction"][-2]
    assert -radius - math.sqrt(3.0) <= r[0] <= -radius + 1.0  # the first erosion to nothing
    events = [n / 2 * math.sqrt(k) - radius for k in (1, 2, 3)]  # faces, edges, corners
    late = math.sqrt(3.0)
    assert np.all(chi[(r > r[0]) & (r < events[0])] == 1)
    assert np.all(chi[(r >= events[0] + late) & (r < events[1])] == -2)
    assert np.all(chi[(r >= events[1] + late) & (r < events[2])] == 1)
    assert np.all(chi[r >= events[2] + late] == 0) and chi[-1] == 0
    # the ball of radius R + r: its volume between those of the radii R + r - sqrt(3) and
    # R + r + sqrt(3); its curvature 2 pi times its width, 2 (R + r) + 1 planes of voxels
    alone = (r > r[0]) & (r < events[0])
    equal = np.cbrt(curves["volume_fraction"][alone] * n**3 / (4.0 / 3.0 * math.pi))
    assert np.all(np.abs(equal - (radius + r[alone])) <= late)
    np.testing.assert_allclose(curves["mean_curvature"][alone] * n**3,
                               2.0 * math.pi * (2.0 * (radius + r[alone]) + 1.0),
                               rtol=1e-12)  # fmt: skip


def test_parallel_sets_of_a_section_and_of_whole_boxes():
    """A section one voxel thick has the functionals of its plane; an image of partial volumes
    is cut at one half; a phase absent, or alone, is the same at every radius."""
    from morphogen.morphology.identification import boundary_length_density, euler_density_2d

    x, y = np.meshgrid(np.arange(60) - 22.0, np.arange(50) - 25.0, indexing="ij")
    ring = (np.hypot(x, y) <= 14.0) & (np.hypot(x, y) >= 9.0)
    section = VoxelImage(ring[:, :, None].astype(np.uint8), spacing=(0.5, 0.5, 0.5))
    curves = an.parallel_sets(section, radii=[-1.5, -1.0, 0.0, 2.0, 4.0, 5.0])
    distance = an.signed_distance(section)
    for k, r in enumerate(curves["radii"]):
        grown = distance <= r if r >= 0.0 else distance < r
        one = VoxelImage(grown.astype(np.uint8), spacing=section.spacing)
        assert curves["euler_density"][k] == euler_density_2d(one)
        assert curves["specific_surface"][k] == pytest.approx(
            4.0 / math.pi * boundary_length_density(one), rel=1e-14
        )
        assert curves["volume_fraction"][k] == grown.mean()
    chi = np.rint(curves["euler_density"] * 60 * 50 * 0.25)
    assert chi.tolist() == [0, 0, 0, 0, 0, 1]  # a ring, its hole of radius 4.5 closed at last
    parts = an.parallel_sets(VoxelImage(0.6 * ring[:, :, None] + 0.2, spacing=section.spacing),
                             radii=curves["radii"])  # fmt: skip
    for name in DENSITIES:
        assert parts[name].tolist() == curves[name].tolist()
    empty = VoxelImage(np.zeros((5, 5, 5), dtype=np.uint8))
    assert an.parallel_sets(empty)["radii"].tolist() == [0.0]
    assert not an.parallel_sets(empty, radii=[-1.0, 3.0])["volume_fraction"].any()
    whole = an.parallel_sets(empty, 0, [-1.0, 3.0])  # the faces of a box do not erode it
    assert whole["volume_fraction"].tolist() == [1.0, 1.0]
    np.testing.assert_allclose(whole["euler_density"], 1.0 / 5**3)
    voxel = an.parallel_sets(VoxelImage(np.ones((1, 1, 1), dtype=np.uint8)))
    assert [voxel[k][0] for k in DENSITIES] == [1.0, 0.0, 2.0 * math.pi, 1.0]
    with pytest.raises(ValueError, match="three dimensions"):
        an.parallel_sets(ring)


def _ball(n, centre, radius):
    g = np.indices((n, n, n)).transpose(1, 2, 3, 0) - np.asarray(centre)
    return np.linalg.norm(g, axis=-1) <= radius


def test_betti_numbers():
    n = 40
    g = np.indices((n, n, n)).transpose(1, 2, 3, 0) - (n - 1) / 2.0
    rho = np.hypot(g[..., 0], g[..., 1])
    torus = (rho - 12.0) ** 2 + g[..., 2] ** 2 <= 4.0**2
    shell = _ball(n, (19.5, 19.5, 19.5), 15) & ~_ball(n, (19.5, 19.5, 19.5), 10)
    two = _ball(n, (10, 10, 10), 6) | _ball(n, (29, 29, 29), 6)
    eight = ((np.hypot(g[..., 0] - 9, g[..., 1]) - 7.0) ** 2 + g[..., 2] ** 2 <= 2.5**2) | (
        (np.hypot(g[..., 0] + 9, g[..., 1]) - 7.0) ** 2 + g[..., 2] ** 2 <= 2.5**2
    )
    for mask, expected in (
        (torus, (1, 1, 0)),
        (shell, (1, 0, 1)),
        (two, (2, 0, 0)),
        (eight, (1, 2, 0)),
    ):
        b = an.betti_numbers(VoxelImage(mask.astype(np.uint8)))
        assert (b.b0, b.b1, b.b2) == expected
        assert b.euler == b.b0 - b.b1 + b.b2
    assert an.connectivity_density(VoxelImage(torus.astype(np.uint8))) == pytest.approx(1 / n**3)


def test_morphological_measures_by_name(spheres):
    _, img = spheres
    out = an.measure(img, ["minkowski", "betti"])
    assert {"V_V", "S_V", "M_V", "chi_V", "betti_0", "betti_1", "betti_2"} <= set(out)
    assert out["V_V"] == pytest.approx(an.volume_fraction(img))


def test_the_measure_of_the_parallel_sets():
    """The lattice of a ball of radius 10 in a periodic box of 48, in voxels of 0.5: the
    lowest Euler characteristic, -2 for the box, from the contacts across its faces on
    (radius 14), negative from there to the filling of its squares (radius 23.9), read to
    the voxel; nothing of a ball alone in a box, of a phase absent or alone."""
    n, h = 48, 0.5
    ball = _ball(n, (24.0, 24.0, 24.0), 10.0).astype(np.uint8)
    out = an.measure(VoxelImage(ball, spacing=(h, h, h), periodic=True), ["parallel_sets"])
    assert out["parallel_euler_min"] == pytest.approx(-2.0 / (n * h) ** 3)
    assert out["parallel_euler_min_radius"] == 14.0 * h
    assert out["parallel_euler_negative_from"] == pytest.approx(14.0 * h, abs=h)
    assert out["parallel_euler_negative_to"] == pytest.approx(
        (n / 2 * math.sqrt(2.0) - 10.0) * h, abs=h
    )
    assert an.measure(VoxelImage(ball), ["parallel_sets"]) == {}
    for value in (0, 1):
        same = VoxelImage(np.full((6, 6, 6), value, dtype=np.uint8), periodic=True)
        assert an.measure(same, ["parallel_sets"]) == {}


def test_openings_and_closings_keep_the_size_of_the_voxels():
    """The second step of an opening or a closing takes the voxels of the image: the same
    image with voxels of 0.25 and a ball of 0.5 is the image with voxels of 1 and a ball of
    2, and the opening lies between the erosion and the phase, the closing between the
    phase and the dilation."""
    from morphogen.analysis import closing, dilation, erosion, opening

    micro = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
        mg.Domain.cube(8.0), seed=2
    )
    fine = micro.voxelize(shape=32)  # voxels of 0.25
    unit = VoxelImage(fine.data, spacing=(1.0, 1.0, 1.0), periodic=True)
    for op in (opening, closing):
        assert np.array_equal(op(fine, "ball", 0.5), op(unit, "ball", 2.0))
    phase = fine.data.astype(bool)
    opened, closed = opening(fine, "ball", 0.5), closing(fine, "ball", 0.5)
    assert np.all(erosion(fine, "ball", 0.5) <= opened) and np.all(opened <= phase)
    assert np.all(phase <= closed) and np.all(closed <= dilation(fine, "ball", 0.5))
    assert opened.sum() > erosion(fine, "ball", 0.5).sum()
