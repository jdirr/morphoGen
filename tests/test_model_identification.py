"""Models from images (morphology.segmentation, morphology.identification, models.image):
thresholds against their criteria, particles and their ellipsoids, the scores of a
segmentation, the image as a structure of implicit functions, and the model of a volume
or of a section found among the candidates, with its parameters."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.models.base import Microstructure
from morphogen.models.image import ImageModel, example_image, synthetic_tomography
from morphogen.morphology.identification import CANDIDATES, describe, fit, identify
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
    realizations: the Boolean spheres, the hard spheres and the Gaussian excursion with a
    score less than half that of the next, the Voronoi mosaic first too."""
    cases = {
        "boolean_spheres": (mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3), 0.5),
        "hardcore_spheres": (mg.models.HardcoreSpheres(radius=1.0, volume_fraction=0.25), 0.5),
        "gaussian_excursion": (
            mg.models.GaussianExcursion(correlation_length=0.8, volume_fraction=0.35),
            0.5,
        ),
        "voronoi": (mg.models.Voronoi(n_cells=150, phase_fractions=(0.6, 0.4)), 1.0),
    }
    found = {}
    for name, (model, ratio) in cases.items():
        image = model.generate(mg.Domain.cube(12.0), seed=11).voxelize(64)
        result = identify(image)
        assert result.best.name == name, result.table()
        assert result.best.total < ratio * result.candidates[1].total, result.table()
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


def test_lognormal_spheres_from_their_capacities():
    """Boolean spheres of a lognormal law of radii fitted to the exact capacity of the balls
    of their volume (a cubic in the radius of the ball) and of their sections (discs: a
    quadratic, the third moment of the radii from the fraction): the law given back. (In a
    section, one radius had been assumed: the law was always refused.)"""
    from morphogen.morphology.identification import Descriptors

    mean, sd, p = 1.0, 0.5, 0.3
    s2 = math.log1p((sd / mean) ** 2)
    m = [math.exp(k * (math.log(mean) - s2 / 2) + k * k * s2 / 2) for k in (1, 2, 3)]
    q = 1.0 - p
    theta = -math.log(q) / (4.0 / 3.0 * math.pi * m[2])
    r = np.linspace(0.0, 1.5, 12)
    volume = 1.0 - q * np.exp(-4.0 / 3.0 * math.pi * theta * (3 * m[1] * r + 3 * m[0] * r**2
                                                              + r**3))  # fmt: skip
    section = 1.0 - q * np.exp(-(math.pi**2 * theta * m[1] * r
                                 + 2.0 * math.pi * theta * m[0] * r**2))  # fmt: skip
    common = dict(periodic=True, spacing=(0.05, 0.05, 0.05), volume_fraction=p,
                  specific_surface=1.0, euler_density=0.0, lags=np.zeros(2),
                  covariance=np.zeros(2), radii=r, lengths=np.zeros(2),
                  segment=np.zeros(2))  # fmt: skip
    for planar, ball in ((False, volume), (True, section)):
        shape = (800, 800, 1) if planar else (800, 800, 800)
        law = fit("boolean_spheres_lognormal",
                  Descriptors(planar=planar, shape=shape, ball=ball, **common)).radius  # fmt: skip
        assert law.mean_value == pytest.approx(mean, rel=1e-6), planar
        assert law.std_value == pytest.approx(sd, rel=1e-6), planar


@pytest.mark.slow
def test_envelope_test_accepts_the_model_and_rejects_others():
    """The global envelope test (extreme rank length, its four functions combined in two
    steps, 39 realizations): an image of Boolean spheres against the model that made it
    and against the Boolean model fitted to it (not rejected; the image inside the band,
    which holds it when the model holds), against hard spheres and a Gaussian excursion
    fitted to it (rejected at 5 %, their segments and Euler densities outside); its
    pointwise ranks and the order of extremeness on a small case. (Any image is rejected
    by the test of its own model one time in twenty: that of seed 11 is, its capacities
    of balls and segments the most extreme of the forty, p = 0.05.)"""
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
    assert not accepted.rejected and accepted.p_value > 0.2
    assert max(accepted.outside.values()) == 0.0
    assert set(accepted.p_values) == {"covariance", "ball", "segment", "euler"}
    for name in ("hardcore_spheres", "gaussian_excursion"):
        rejected = envelope_test(image, fit(name, desc), simulations=39, seed=200)
        assert rejected.rejected, name
        assert rejected.outside["euler"] == 1.0 and rejected.p_values["euler"] <= 0.05
    one = envelope_test(image, truth, simulations=39, seed=200, functions=("covariance",))
    assert one.p_value == one.p_values["covariance"]  # one function: its own test
    assert accepted.as_dict()["simulations"] == 39
    with pytest.raises(ValueError, match="simulations"):
        envelope_test(image, truth, simulations=3)


@pytest.mark.parametrize("imaging", [None, lambda image: image])
def test_envelope_test_of_each_phase_of_a_model(imaging):
    """Each phase of an image of three phases against that phase of the model that made it (not
    rejected) and against the other one (rejected)."""
    from morphogen.morphology.identification import envelope_test

    model = mg.models.GaussianExcursion(correlation_length=1.0, phase_fractions=(0.3, 0.1))
    image = model.generate(mg.Domain.cube(10.0), seed=100).voxelize(shape=20)
    for phase in (1, 2):
        for other in (1, 2):
            test = envelope_test(image, model, phase, phase_of_model=other, simulations=19,
                                 functions=("covariance", "euler"), imaging=imaging)  # fmt: skip
            assert test.rejected == (other != phase), (phase, other)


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
