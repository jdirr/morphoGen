"""Models from images (morphology.segmentation, morphology.identification, models.image):
thresholds against their criteria, particles and their ellipsoids, the scores of a
segmentation, the image as a structure of implicit functions, and the model of a volume
or of a section found among the candidates, with its parameters."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest
from scipy import ndimage

import morphogen as mg
from morphogen.models.base import Microstructure
from morphogen.models.image import ImageModel, example_image, synthetic_tomography
from morphogen.morphology.identification import CANDIDATES, WEIGHTS, describe, fit, identify
from morphogen.morphology.segmentation import (
    equalize,
    multi_otsu,
    otsu,
    particle_shapes,
    scores,
    segment,
    stack,
)


def test_thresholds_maximize_the_variance_between_classes():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(50, 5, 4000), rng.normal(120, 8, 2000)])
    t = otsu(values)
    assert 60 < t < 100  # in the gap between the classes
    # the criterion by brute force over the bins: its maximum (the empty bins between the
    # classes all give it, the same classes)
    counts, edges = np.histogram(values, bins=256)
    centres = 0.5 * (edges[1:] + edges[:-1])

    def criterion(j):
        return (counts[:j] @ centres[:j]) ** 2 / counts[:j].sum() + (
            counts[j:] @ centres[j:]
        ) ** 2 / counts[j:].sum()

    best = max(criterion(j) for j in range(1, 256))
    assert criterion(int(np.searchsorted(edges, t))) == pytest.approx(best, rel=1e-12)
    three = np.concatenate([values, rng.normal(200, 6, 3000)])
    t1, t2 = multi_otsu(three, 3)
    assert 60 < t1 < 100 and 140 < t2 < 190
    eq = equalize(three.reshape(-1, 1))
    assert eq.min() >= 0.0 and eq.max() == pytest.approx(1.0)


def test_segmentation_of_a_noisy_volume_and_its_scores():
    img = synthetic_tomography()
    truth = mg.models.HardcoreSpheres(radius=1.2, volume_fraction=0.2).generate(
        mg.Domain.cube(12.0, periodic=True), seed=7
    ).voxelize(48)  # fmt: skip
    seg = segment(img, sigma=1.0)
    assert seg.metadata["thresholds"] and seg.data.max() == 1
    s = scores(seg, truth)
    assert s["iou"] > 0.8 and s["dice"] > 0.9 and s["accuracy"] > 0.95
    assert scores(truth, truth)["iou"] == 1.0
    sections = [img.data[:, :, k] for k in range(4)]
    assert stack(sections, (0.25, 0.25, 0.25)).data.shape == (48, 48, 4)


def test_particles_and_their_ellipsoids():
    micro = mg.models.HardcoreSpheres(radius=3.0, volume_fraction=0.15).generate(
        mg.Domain.cube(48.0), seed=1
    )
    shapes = particle_shapes(micro.voxelize(48))
    assert shapes.moments(1) == pytest.approx(3.0, rel=0.03)
    assert np.median(shapes.semi_axes[:, 0]) == pytest.approx(3.0, rel=0.08)
    assert np.median(shapes.aspect_ratios[:, 1]) > 0.85
    assert shapes.density == pytest.approx(0.15 / (4 / 3 * math.pi * 27), rel=0.05)
    law = shapes.radius_law("lognormal")
    assert law.moment(1) == pytest.approx(shapes.moments(1), rel=1e-6)
    # an ellipse in a section: the semi-axes of its moments
    x, y = np.meshgrid(np.arange(200) + 0.5, np.arange(200) + 0.5, indexing="ij")
    ellipse = ((((x - 100) / 60) ** 2 + ((y - 100) / 25) ** 2) <= 1).astype(np.uint8)
    one = particle_shapes(ellipse[:, :, None])
    assert one.count == 1 and one.planar
    assert one.semi_axes[0, :2] == pytest.approx([60.0, 25.0], rel=0.01)


def test_image_model_implicit_functions_and_windows(tmp_path):
    model = ImageModel()
    assert model.path() == example_image()
    img = model.image()
    whole = model.generate(mg.Domain.cube(12.0, periodic=False), seed=0)
    # the phases at the centres of the voxels of the image are its thresholded levels
    phases = whole.voxelize(grid=mg.Grid(whole.domain, (48, 48, 48))).data
    assert np.array_equal(phases, (img.data >= whole.thresholds[0]).astype(np.uint8))
    # the functions at points: a partition, and the same at the centres
    pts = np.random.default_rng(1).random((500, 3)) * 12.0
    f = whole.phase_level_sets_at(pts, 1.0)
    assert np.all((f[0] < 0) != (f[1] < 0))
    # the packaged image is the one its function makes
    np.testing.assert_array_equal(img.data, synthetic_tomography().data)
    # random windows, the round trip of a realization
    windows = ImageModel(window="random")
    a = windows.generate(mg.Domain.cube(8.0, periodic=False), seed=1)
    b = windows.generate(mg.Domain.cube(8.0, periodic=False), seed=2)
    assert not np.allclose(a.corner, b.corner)
    back = Microstructure.from_dict(json.loads(json.dumps(a.to_dict())))
    assert np.array_equal(back.voxelize(24).data, a.voxelize(24).data)
    with pytest.raises(ValueError, match="larger than the image"):
        model.generate(mg.Domain.cube(20.0, periodic=False))
    with pytest.raises(ValueError, match="whole image"):
        model.generate(mg.Domain.cube(8.0, periodic=True))
    # an image of phases: its own phases, the functions half-way between the voxels
    labels = (img.data >= whole.thresholds[0]).astype(np.uint8)
    path = tmp_path / "phases.npy"
    np.save(path, labels)
    own = ImageModel(file=str(path), spacing=0.25).generate(mg.Domain.cube(12.0, periodic=False))
    grid = mg.Grid(own.domain, (48, 48, 48))
    assert np.array_equal(own.voxelize(grid=grid).data, labels)
    assert own.lipschitz == pytest.approx(math.sqrt(3.0))


def test_identification_of_volumes():
    """Each model found first among the candidates, from an image of one of its
    realizations, with a score well below that of the next: 0.15 of it for the hard spheres,
    0.39 for the Boolean spheres, 0.56 for the Voronoi mosaic, 0.74 for the Gaussian field.
    Two realizations of each model tell the first from the others, but for the Gaussian field
    from a Voronoi mosaic: only these two and the first of the others are ranked on eight.
    (The Euler curves of the right models differ from that of the image by a fifth to a quarter
    of its area.)"""
    cases = {
        "boolean_spheres": (mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3), 0.6),
        "hardcore_spheres": (mg.models.HardcoreSpheres(radius=1.0, volume_fraction=0.25), 0.2),
        "gaussian_excursion": (
            mg.models.GaussianExcursion(correlation_length=0.8, volume_fraction=0.35),
            0.8,
        ),
        "voronoi": (mg.models.Voronoi(n_cells=150, phase_fractions=(0.6, 0.4)), 0.6),
    }
    found = {}
    for name, (model, ratio) in cases.items():
        image = model.generate(mg.Domain.cube(12.0), seed=11).voxelize(64)
        result = identify(image)
        assert result.best.name == name, result.table()
        assert result.best.total < ratio * result.candidates[1].total, result.table()
        near = {c.name for c in result.candidates if c.realizations == 8}
        assert near == {name} | ({"voronoi"} if name == "gaussian_excursion" else set())
        found[name] = result.best.model
    assert found["boolean_spheres"].radius.mean() == pytest.approx(1.0, rel=0.05)
    assert found["hardcore_spheres"].radius.mean() == pytest.approx(1.0, rel=0.05)
    assert found["gaussian_excursion"].correlation_length == pytest.approx(0.8, rel=0.05)


def test_identification_of_a_section():
    """Stereology: the model of a volume from one of its sections."""
    model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    micro = model.generate(mg.Domain.cube(25.6), seed=4)
    section = micro.voxelize(grid=mg.Grid(micro.domain, (256, 256, 1)))
    section = mg.VoxelImage(section.data, spacing=(0.1, 0.1, 0.1), periodic=True)
    desc = describe(section)
    assert desc.planar
    # the section's own fraction, and S_V = 4 L_A / π of the volume
    assert desc.specific_surface == pytest.approx(model.theory()["specific_surface"], rel=0.15)
    result = identify(section)
    assert result.best.name == "boolean_spheres", result.table()
    assert result.best.model.radius.mean() == pytest.approx(1.0, rel=0.12)


def test_more_realizations_where_two_do_not_tell():
    """Two sections of 128^2 pixels of Boolean spheres where two realizations of each model put
    a Voronoi mosaic first. By default the first model, and those whose scores exceed its own by
    less than the noise of two realizations, are ranked again on eight: the Boolean spheres come
    first, by far. The scores are those of eight realizations asked for, and for the other models
    those of two, to the last digit. An image of a single voxel, whose realizations are often
    empty and tell nothing of their noise, is ranked without a warning."""
    model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    for seed in (5009, 5021):
        micro = model.generate(mg.Domain.cube(24.0), seed=seed)
        section = micro.voxelize(grid=mg.Grid(micro.domain, (128, 128, 1)))
        section = mg.VoxelImage(section.data, spacing=(0.1875,) * 3, periodic=True)
        result = identify(section)
        assert result.best.name == "boolean_spheres", result.table()
        assert result.best.total < 0.7 * result.candidates[1].total, result.table()
    found = {c.name: c for c in result.candidates if c.score}
    assert {c.realizations for c in found.values()} == {2, 8}
    for number in (2, 8):
        names = [name for name, c in found.items() if c.realizations == number]
        for c in identify(section, candidates=names, realizations=number).candidates:
            assert c.realizations == number and c.score == found[c.name].score
    assert result.best.realizations == 8 and result.as_dict()["candidates"][0]["realizations"] == 8
    voxel = np.zeros((8, 8, 8), dtype=np.uint8)
    voxel[2, 3, 4] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert identify(mg.VoxelImage(voxel, spacing=(1.0,) * 3, periodic=True)).best.score
    with pytest.raises(ValueError, match="one at least"):
        identify(section, realizations=0)


def test_the_calibration_goes_on_through_an_imaging():
    """A blur as wide as the voxels are coarse biases the fraction and the surface of Boolean
    spheres together, and their calibration converges slowly. The candidate ranked again goes on
    from its first calibration: the images of the model have the fraction and the surface of the
    scan, and the model the fraction of the structure (0.5 points off when it starts again)."""

    def imaging(phases):
        grey = ndimage.gaussian_filter(phases.data.astype(float), 1.5, mode="wrap")
        return mg.VoxelImage(
            (grey > 0.35).astype(np.uint8), spacing=phases.spacing, periodic=phases.periodic
        )

    model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.2)
    for seed in (102, 106):
        exact = model.generate(mg.Domain.cube(16.0), seed=seed).voxelize(40)
        out = identify(imaging(exact), candidates=("boolean_spheres",), imaging=imaging)
        image, found = out.descriptors, out.best.predicted
        assert out.best.realizations == 8
        assert found.volume_fraction == pytest.approx(image.volume_fraction, abs=0.003)
        assert found.specific_surface == pytest.approx(image.specific_surface, rel=0.015)
        assert out.best.model.volume_fraction == pytest.approx(exact.data.mean(), abs=0.005)


def test_candidates_fit_their_closed_forms():
    model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    image = model.generate(mg.Domain.cube(12.0), seed=3).voxelize(48)
    desc = describe(image)
    for name in CANDIDATES:
        fitted = fit(name, desc)
        if fitted is None:
            continue
        th = fitted.theory(mg.Domain.cube(12.0))
        fraction = th.get("volume_fraction", th.get("volume_fraction_1"))
        assert fraction == pytest.approx(desc.volume_fraction, rel=1e-6), name
        if name in ("boolean_spheres", "gaussian_excursion"):
            assert th["specific_surface"] == pytest.approx(desc.specific_surface, rel=1e-6)


def test_command_identify(tmp_path, monkeypatch, capsys):
    """``morphogen identify``: the ranking printed, the best model written as a
    configuration that runs."""
    import yaml

    from morphogen import cli
    from morphogen.io import write_npz

    monkeypatch.chdir(tmp_path)
    image = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
        mg.Domain.cube(8.0), seed=2
    ).voxelize(32)  # fmt: skip
    write_npz(tmp_path / "scan.npz", image)
    code = cli.main(["identify", "scan.npz", "--candidates", "boolean_spheres",
                     "hardcore_spheres", "--realizations", "1", "-o", "model.yaml"])  # fmt: skip
    assert code == 0
    assert "boolean_spheres" in capsys.readouterr().out
    config = yaml.safe_load((tmp_path / "model.yaml").read_text(encoding="utf-8"))
    assert config["model"]["type"] == "boolean_spheres"
    assert config["domain"]["size"] == [8.0, 8.0, 8.0] and config["domain"]["periodic"]
    assert cli.main(["run", "model.yaml", "-o", "out", "-q"]) == 0


def test_poisson_mosaic_candidate():
    """The Poisson mosaic fitted to the fraction and the specific surface: its planes of
    ``S_V / (2 p q)`` per unit volume, its theory giving back both; rescaled as a length;
    found first among the candidates from an image of one of its realizations, before
    the others (its cells small against the box: large cells make the fractions of its
    realizations scatter, which the ranking, a comparison of means, penalizes)."""
    from morphogen.morphology.identification import _rescaled

    truth = mg.models.PoissonMosaic(surface_density=1.5, phase_fractions=(0.6, 0.4))
    image = truth.generate(mg.Domain((16.0, 16.0, 16.0), periodic=False), seed=5).voxelize(64)
    desc = describe(image)
    fitted = fit("poisson_mosaic", desc)
    p = desc.volume_fraction
    assert fitted.surface_density == pytest.approx(desc.specific_surface / (2 * p * (1 - p)))
    th = fitted.theory()
    assert th["volume_fraction_1"] == pytest.approx(p)
    assert th["specific_surface"] == pytest.approx(desc.specific_surface, rel=1e-6)
    assert _rescaled(fitted, 2.0).surface_density == pytest.approx(fitted.surface_density / 2)
    result = identify(image)
    assert result.best.name == "poisson_mosaic", result.table()
    assert result.best.total < 0.5 * result.candidates[1].total, result.table()


def test_lognormal_spheres_from_their_covariance():
    """The mean and the coefficient of variation of a lognormal law of radii given back from
    the exact covariance of the spheres, that of a volume and that of a section, at the lags
    of voxels of unequal sides; no law from spheres of one radius, of radii that differ by
    less than an image tells (0.2) or by more than their mean, nor from four lags, from lags
    shorter than the mean diameter, or when that diameter is under two voxels. One voxel in a
    hundred of the wrong phase moves the law little, and gives none to one radius."""
    from morphogen.distributions import LogNormal
    from morphogen.morphology.identification import Descriptors

    def found(mean, cv, p, planar, wrong=0.0, last=40):
        radius = LogNormal(mean, cv * mean) if cv else mean
        model = mg.models.BooleanSpheres(radius=radius, volume_fraction=p)
        spacing, axes, none = (0.1, 0.15, 0.1 if planar else 0.2), 2 if planar else 3, np.zeros(2)
        lags = np.arange(last + 1)
        covariance = np.mean([model.covariance(lags * h) for h in spacing[:axes]], axis=0)
        # two voxels in the phase: both right, one of them wrong or both
        right = 1.0 - 2.0 * wrong
        covariance = right**2 * covariance + 2.0 * wrong * right * p + wrong**2
        covariance[0] = right * p + wrong
        side = 4 * last
        fitted = fit("boolean_spheres_lognormal", Descriptors(
            planar=planar, periodic=True, shape=(side, side, 1 if planar else side),
            spacing=spacing, volume_fraction=covariance[0],
            specific_surface=model.theory()["specific_surface"], euler_density=0.0,
            lags=0.1 * lags, covariance=covariance,
            radii=none, ball=none, lengths=none, segment=none))  # fmt: skip
        if fitted is None:
            return None
        return fitted.radius.mean(), fitted.radius.std() / fitted.radius.mean(), fitted.theta

    for planar in (False, True):
        for mean, cv, p in ((1.0, 0.5, 0.3), (0.4, 0.25, 0.6), (2.0, 0.9, 0.1)):
            theta = mg.models.BooleanSpheres(LogNormal(mean, cv * mean), volume_fraction=p).theta
            assert found(mean, cv, p, planar) == pytest.approx((mean, cv, theta), rel=1e-3)
        for cv in (0.0, 0.15, 1.3):
            assert found(1.0, cv, 0.3, planar) is None
        assert found(1.0, 0.0, 0.3, planar, wrong=0.01) is None
        mean, cv, _ = found(1.0, 1 / 3, 0.3, planar, wrong=0.01)
        assert mean == pytest.approx(1.0, rel=0.02) and cv == pytest.approx(1 / 3, abs=0.03)
        # a mean diameter of two voxels (of 0.1, the smallest side) at least
        assert found(0.11, 0.5, 0.3, planar)[:2] == pytest.approx((0.11, 0.5), rel=1e-3)
        assert found(0.09, 0.5, 0.3, planar) is None
    # five lags at least, and the longest one (0.2 a lag) as long as the mean diameter
    for mean, enough, short in ((0.2, 5, 4), (1.0, 11, 9)):
        assert found(mean, 0.5, 0.3, False, last=enough) is not None
        assert found(mean, 0.5, 0.3, False, last=short) is None


def test_identification_of_lognormal_spheres():
    """From an image of Boolean spheres whose radii have a coefficient of variation of 0.4,
    a volume and a section: their own model first, before that of one radius and the others,
    with its two moments; from spheres of one radius, no law of radii. (Two images; how often
    it comes first over many is in the theory notes, §442.)"""
    from morphogen.distributions import LogNormal

    truth = mg.models.BooleanSpheres(radius=LogNormal(0.6, 0.24), volume_fraction=0.3)
    volume = truth.generate(mg.Domain.cube(12.0), seed=0).voxelize(64)
    micro = truth.generate(mg.Domain.cube(25.6), seed=1)
    section = micro.voxelize(grid=mg.Grid(micro.domain, (256, 256, 1)))
    section = mg.VoxelImage(section.data, spacing=(0.1, 0.1, 0.1), periodic=True)
    for image, mean, cv in ((volume, 0.05, 0.05), (section, 0.12, 0.12)):
        result = identify(image)
        assert result.best.name == "boolean_spheres_lognormal", result.table()
        assert result.best.total < 0.8 * result.candidates[1].total, result.table()
        radius = result.best.model.radius
        assert radius.mean() == pytest.approx(0.6, rel=mean)
        assert radius.std() / radius.mean() == pytest.approx(0.4, abs=cv)
    one = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    image = one.generate(mg.Domain.cube(12.0), seed=11).voxelize(48)
    out = identify(image, candidates=("boolean_spheres_lognormal", "boolean_spheres"))
    assert [c.name for c in out.candidates] == ["boolean_spheres", "boolean_spheres_lognormal"]
    assert out.candidates[1].model is None and "no law of radii found" in out.table()


def test_a_law_of_radii_or_one_radius():
    """Volumes of 48^3 voxels and sections of 128^2 pixels of Boolean spheres. Of lognormal
    radii (0.6 on average, a standard deviation of 0.2): the two moments found in each, and
    their own model first. Of one radius, on sections where least squares on the covariance
    itself, not on its second differences, found a law and ranked it first, on volumes six
    radii wide, whose lags do not reach the diameter, and on volumes of spheres 1.6 voxels
    wide: none found. Nor from single voxels at random, without a warning."""
    from morphogen.distributions import LogNormal

    def section(model, seed):
        micro = model.generate(mg.Domain.cube(24.0), seed=seed)
        image = micro.voxelize(grid=mg.Grid(micro.domain, (128, 128, 1)))
        return mg.VoxelImage(image.data, spacing=(0.1875,) * 3, periodic=True)

    truth = mg.models.BooleanSpheres(radius=LogNormal(0.6, 0.2), volume_fraction=0.3)
    for seed in range(1000, 1005):
        volume = truth.generate(mg.Domain.cube(12.0), seed=seed).voxelize(48)
        for image, mean, cv in ((volume, 0.05, 0.05), (section(truth, seed), 0.2, 0.12)):
            radius = fit("boolean_spheres_lognormal", describe(image)).radius
            assert radius.mean() == pytest.approx(0.6, rel=mean)
            assert radius.std() / radius.mean() == pytest.approx(1 / 3, abs=cv)
            if seed == 1004:  # (first with any realizations: of twenty pairs of seeds tried)
                result = identify(image)
                assert result.best.name == "boolean_spheres_lognormal", result.table()
    one = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    for seed in (5010, 5062, 5077, 5086, 5100):
        assert fit("boolean_spheres_lognormal", describe(section(one, seed))) is None
    for seeds, side, n in (((1004, 1010, 1014), 6.0, 48), ((1013, 1014, 1015), 40.0, 32)):
        for seed in seeds:
            volume = one.generate(mg.Domain.cube(side), seed=seed).voxelize(n)
            assert fit("boolean_spheres_lognormal", describe(volume)) is None
    noise = np.random.default_rng(0).random((24, 24, 24)) < 0.01
    found = describe(mg.VoxelImage(noise.astype(np.uint8), spacing=(1.0,) * 3, periodic=True))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fit("boolean_spheres_lognormal", found) is None


def test_the_euler_curve_among_the_measures():
    """The Euler characteristic of the phase eroded and dilated, voxel by voxel up to a
    quarter of the box: that of the image itself at zero; in the score, the area between two
    curves over that under the curve of the image, one at most."""
    import dataclasses

    from morphogen.analysis import parallel_sets
    from morphogen.morphology.identification import score

    image = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
        mg.Domain.cube(8.0), seed=2
    ).voxelize(32)  # fmt: skip
    desc = describe(image)
    assert desc.parallel_radii == pytest.approx(0.25 * np.arange(-8, 9))
    curves = parallel_sets(image, 1, desc.parallel_radii)
    assert desc.euler_curve.tolist() == curves["euler_density"].tolist()
    assert desc.euler_curve[8] == desc.euler_density
    assert json.loads(json.dumps(desc.as_dict()))["euler_curve"] == desc.euler_curve.tolist()
    for curve, expected in ((1.0, 0.0), (1.25, 0.25), (0.0, 1.0), (-3.0, 1.0)):
        other = dataclasses.replace(desc, euler_curve=curve * desc.euler_curve)
        parts = score(desc, other)
        assert parts["euler"] == pytest.approx(expected, abs=1e-12)
        assert parts["total"] == pytest.approx(expected * WEIGHTS["euler"], abs=1e-12)
    flat = dataclasses.replace(desc, euler_curve=0.0 * desc.euler_curve)
    assert score(flat, flat)["euler"] == 0.0 and score(flat, desc)["euler"] == 1.0


def test_a_periodic_image_against_a_model_of_boxes():
    """Poisson fibres have no periodic realization, spheres as wide as the box neither (the
    widest of a wide law of radii), and the faces of a box change the Euler characteristic
    of what they cut: a periodic image is then counted as a box too."""
    from morphogen.analysis import euler_characteristic
    from morphogen.distributions import LogNormal
    from morphogen.morphology.identification import envelope_test

    image = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
        mg.Domain.cube(8.0), seed=2
    ).voxelize(32)  # fmt: skip
    torus, box = (euler_characteristic(image, periodic=p) / 8.0**3 for p in (True, False))
    assert torus != box
    fibers = mg.models.PoissonFibers(radius=0.5, volume_fraction=0.3)
    spheres = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    wide = mg.models.BooleanSpheres(radius=LogNormal(0.5, 0.3), volume_fraction=0.3)
    assert 2.0 * wide.radius.upper() > 8.0
    for model, expected in ((fibers, box), (wide, box), (spheres, torus)):
        test = envelope_test(image, model, simulations=9, functions=("euler", "euler_density"))
        assert test.observed[test.parts["euler_density"]].tolist() == [expected]
        assert test.observed[test.parts["euler"]][8] == expected


def test_equal_values_share_their_mean_rank():
    """Where many of the images have one value (no hole left, say), none of them is extreme
    there: the ranks averaged over equal values (Myllymäki & Mrkvička 2024)."""
    from morphogen.morphology.identification import _pointwise_ranks

    t = np.array([[0.0, 7.0, 3.0], [0.0, 7.0, 1.0], [0.0, 7.0, 2.0], [1.0, 7.0, 2.0]])
    assert _pointwise_ranks(t).tolist() == [[2.0, 2.5, 1.0], [2.0, 2.5, 1.0],
                                            [2.0, 2.5, 2.5], [1.0, 2.5, 2.5]]  # fmt: skip


@pytest.mark.slow
def test_envelope_test_accepts_the_model_and_rejects_others():
    """The global envelope test (extreme rank length, its four functions combined in two
    steps, 39 realizations): an image of Boolean spheres against the model that made it
    and against the Boolean model fitted to it (not rejected; the image inside the band,
    which holds it when the model holds), against hard spheres and a Gaussian excursion
    fitted to it (rejected at 5 %, their Euler curve too when it is tested alone, and the
    image outside the band at some of its radii); its pointwise ranks and the order of
    extremeness on a small case. (Any image is rejected by the test of its own model one
    time in twenty.)"""
    from morphogen.morphology.identification import (
        _extremeness,
        _pointwise_ranks,
        envelope_test,
    )

    t = np.array([[0.0, 5.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    ranks = _pointwise_ranks(t)
    assert ranks.tolist() == [[1, 1], [2, 1], [2, 2], [1, 2]]
    assert _extremeness(ranks).tolist() == [0, 1, 3, 1]  # (1 and 3 tie: sorted [1, 2])
    truth = mg.models.BooleanSpheres(radius=2.5, volume_fraction=0.3)
    image = truth.generate(mg.Domain.cube(48.0), seed=12).voxelize(96)
    desc = describe(image)
    own = envelope_test(image, truth, simulations=39, seed=200)
    assert not own.rejected and max(own.outside.values()) == 0.0
    accepted = envelope_test(image, fit("boolean_spheres", desc), simulations=39, seed=200)
    assert not accepted.rejected
    assert max(accepted.outside.values()) == 0.0
    assert set(accepted.p_values) == {"covariance", "ball", "segment", "euler"}
    for name in ("hardcore_spheres", "gaussian_excursion"):
        rejected = envelope_test(image, fit(name, desc), simulations=39, seed=200)
        assert rejected.rejected, name
        assert rejected.outside["euler"] > 0.0 and rejected.p_values["euler"] <= 0.05
    one = envelope_test(image, truth, simulations=39, seed=200, functions=("covariance",))
    assert one.p_value == one.p_values["covariance"]  # one function: its own test
    assert accepted.as_dict()["simulations"] == 39
    with pytest.raises(ValueError, match="simulations"):
        envelope_test(image, truth, simulations=3)


def test_spheres_from_their_sections():
    """A section of hard spheres of radius 3 at a fraction of 0.25: the number of spheres
    per unit volume from Saltykov's unfolding of their sections (5 %), their fraction from
    that of the section (Delesse, 0.02), their radius (15 %); a model of hard spheres."""
    from morphogen.morphology.identification import spheres_from_sections

    micro = mg.models.HardcoreSpheres(radius=3.0, volume_fraction=0.25).generate(
        mg.Domain.cube(120.0), seed=3)  # fmt: skip
    grid = mg.Grid(mg.Domain((120.0, 120.0, 0.2), origin=(0.0, 0.0, 60.0), periodic=False),
                   (600, 600, 1))  # fmt: skip
    section = micro.voxelize(grid=grid)
    model, unfolding = spheres_from_sections(section, bins=15, separate=False)
    assert model.name == "hardcore_spheres"
    assert model.volume_fraction == pytest.approx(0.25, abs=0.02)
    assert unfolding.density.sum() == pytest.approx(0.25 / (4 / 3 * math.pi * 27), rel=0.05)
    law = unfolding.distribution()
    radii, weights = np.array(law.values), np.array(law.weights)
    assert radii @ weights / weights.sum() == pytest.approx(3.0, rel=0.15)


def _digital(step, lengths, q):
    """The capacity of segments of voxels ``step`` apart for Boolean spheres of radius 1 that
    leave a fraction ``q``: each voxel more adds ``V - |B ∩ (B + h)|`` to the dilated sphere."""
    h = min(step, 2.0)
    return 1.0 - q ** (1.0 + (0.75 * h - h**3 / 16.0) * np.asarray(lengths) / step)


@pytest.mark.parametrize("periodic", [True, False])
def test_descriptors_of_voxels_that_are_not_cubic(periodic):
    """Boolean spheres on slices 1 to 4 times as thick as the pixels are wide, whole ratios or
    not: the same radii and lengths as on cubic voxels, up to a quarter and a half of the box;
    the capacities of segments at these lengths on every axis, those of the closed form of
    segments of voxels and those of the cubic voxels; the covariance, that of the model at the
    lags of each axis; the capacities of balls of voxels, those of their closed form."""
    from scipy.spatial import cKDTree

    model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    box = mg.Domain(size=(12.0, 12.0, 12.0), periodic=periodic)
    micros = [model.generate(box, seed=s) for s in range(6)]
    x = np.arange(-2.55, 2.6, 0.1)
    space = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)

    def mean(parts, name):
        return np.mean([getattr(d, name) for d in parts], axis=0)

    cubic = None
    for n in (48, 38, 32, 24, 19, 12):
        parts = [describe(m.voxelize(shape=(48, 48, n))) for m in micros]
        d, spacing = parts[0], (0.25, 0.25, 12.0 / n)
        cubic = cubic or parts
        for name in ("radii", "lengths", "parallel_radii"):
            assert getattr(d, name) == pytest.approx(getattr(cubic[0], name), rel=1e-12)
        assert (d.radii[-1], d.lengths[-1], d.parallel_radii[-1]) == pytest.approx((3, 6, 3))
        p = float(mean(parts, "volume_fraction"))
        segment = mean(parts, "segment")
        exact = np.mean([_digital(h, d.lengths, 1.0 - p) for h in spacing], axis=0)
        assert segment == pytest.approx(exact, abs=0.015), n
        assert segment == pytest.approx(mean(cubic, "segment"), abs=0.01), n
        same = mg.models.BooleanSpheres(radius=1.0, volume_fraction=p)
        k = np.arange(len(d.lags))
        assert d.lags == pytest.approx(0.25 * k)
        exact = np.mean([same.covariance(k * h) for h in spacing], axis=0)
        assert mean(parts, "covariance") == pytest.approx(exact, abs=0.006), n
        # -log Q over that of the point: the volume of the sphere dilated by the voxels' centres
        for i in range(1, 6):  # (radii up to 1.36)
            grid = [np.arange(-6, 7) * h for h in spacing]
            ball = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)
            ball = ball[np.linalg.norm(ball, axis=1) <= d.radii[i] * (1 + 1e-12)]
            volume = 1e-3 * np.count_nonzero(cKDTree(ball).query(space, workers=1)[0] <= 1.0)
            exact = 1.0 - (1.0 - p) ** (volume / (4.0 / 3.0 * math.pi))
            assert mean(parts, "ball")[i] == pytest.approx(exact, abs=0.025), (n, i)
        assert mean(parts, "specific_surface") == pytest.approx(
            mean(cubic, "specific_surface"), rel=0.08)  # fmt: skip


@pytest.mark.parametrize("periodic", [True, False])
def test_sections_of_pixels_that_are_not_square(periodic):
    """The same for the pixels of a section, 1 to 4 times as long as they are wide, along
    either axis; a realization measured on them has as many values of each function."""
    from morphogen.morphology.identification import _mean_descriptors, _simulated, _vector

    model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    micro = model.generate(mg.Domain(size=(24.0,) * 3, periodic=periodic), seed=4)

    def section(nx, ny):
        data = micro.voxelize(grid=mg.Grid(micro.domain, (nx, ny, 1))).data
        return mg.VoxelImage(data, spacing=(24.0 / nx, 24.0 / ny, 0.1), periodic=periodic)

    square = describe(section(192, 192))
    for shape in ((192, 151), (192, 96), (77, 192), (192, 48)):
        d = describe(section(*shape))
        assert d.planar and d.lengths == pytest.approx(square.lengths)
        assert d.segment == pytest.approx(square.segment, abs=0.015), shape
        assert d.specific_surface == pytest.approx(square.specific_surface, rel=0.08), shape
        functions = ("covariance", "ball", "segment", "euler")
        other = _mean_descriptors([_simulated(model, d, 0)], d)
        assert _vector(other, functions)[1] == _vector(d, functions)[1]
        assert np.isfinite(_vector(other, functions)[0]).all()


def test_lags_no_longer_than_the_image():
    """More lags than an axis has voxels: those of the shortest axis, on every axis."""
    image = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
        mg.Domain.cube(8.0), seed=2
    ).voxelize(shape=(32, 32, 8))  # fmt: skip
    d = describe(image, lags=20)
    assert len(d.lags) == len(d.covariance) == 8
    assert len(describe(image, lags=4).covariance) == 5


@pytest.mark.parametrize("name, periodic, slices", [
    ("boolean_spheres", True, 24), ("boolean_spheres", False, 12),
    ("hardcore_spheres", True, 12), ("hardcore_spheres", False, 19)])  # fmt: skip
def test_identification_on_thick_slices(name, periodic, slices):
    """Slices 2 to 4 times as thick as the pixels are wide: the model of the image found first,
    with its radius, and not rejected by the envelope test."""
    from morphogen.morphology.identification import envelope_test

    model = {
        "boolean_spheres": mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3),
        "hardcore_spheres": mg.models.HardcoreSpheres(radius=1.0, volume_fraction=0.25),
    }[name]
    box = mg.Domain(size=(12.0, 12.0, 12.0), periodic=periodic)
    image = model.generate(box, seed=12).voxelize(shape=(48, 48, slices))
    result = identify(image)
    assert result.best.name == name, result.table()
    assert result.best.total < 0.8 * result.candidates[1].total, result.table()
    assert result.best.model.radius.mean() == pytest.approx(1.0, rel=0.08)
    test = envelope_test(image, model, simulations=19, seed=500)
    assert not test.rejected and np.isfinite(test.observed).all()


def test_command_identify_with_three_voxel_sizes(tmp_path, monkeypatch, capsys):
    """``morphogen identify --voxel-size`` with the three sides of the voxels of a scan."""
    import yaml

    from morphogen import cli

    monkeypatch.chdir(tmp_path)
    image = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
        mg.Domain.cube(8.0), seed=2
    ).voxelize(shape=(32, 32, 12))  # fmt: skip
    np.save(tmp_path / "scan.npy", image.data)
    code = cli.main(["identify", "scan.npy", "--voxel-size", "0.25", "0.25", str(8.0 / 12),
                     "--periodic", "--candidates", "boolean_spheres", "hardcore_spheres",
                     "--realizations", "1", "-o", "model.yaml"])  # fmt: skip
    assert code == 0 and "boolean_spheres" in capsys.readouterr().out
    config = yaml.safe_load((tmp_path / "model.yaml").read_text(encoding="utf-8"))
    assert config["domain"]["size"] == pytest.approx([8.0, 8.0, 8.0])
