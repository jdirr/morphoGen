"""Graded structures (morphogen.models.graded): the profiles of Liu et al. (2017), the
flexural rigidity of the palm stem in closed form and on realizations, gradients through the
thickness, the faces where the bands meet, the implicit functions, the labels and the
sections of graded structures."""

import json
import math

import numpy as np
import pytest
from scipy import stats

import morphogen as mg
from morphogen import analysis
from morphogen.image import VoxelImage
from morphogen.models import Microstructure, model_from_config
from morphogen.models import graded as gr
from morphogen.models.graded import (
    Graded,
    GradedStructure,
    flexural_rigidity_ratio,
    power_law_rigidity_ratio,
    profile_values,
)
from morphogen.viz import sections as vs

GYROID = {"type": "tpms", "surface": "gyroid", "cell_size": 1.0, "volume_fraction": 0.3}


def palm_gyroid(bands: int) -> Graded:
    """A gyroid whose solid fraction grows as the square of the radius, 0.6 (r / R)^2."""
    return Graded(model=GYROID, parameter="volume_fraction", profile="power", values=(0.0, 0.6),
                  exponent=2.0, bands=bands, radial=True)  # fmt: skip


# -- profiles and closed forms ------------------------------------------------------------------


def test_profiles_of_liu():
    """Liu et al. (2017, p. 472): the power law P0 z^k and the exponential P0 e^(a z), from
    the values at both ends; steps and a sigmoidal interface; the bands at the middle."""
    t = np.linspace(0.0, 1.0, 11)
    assert profile_values("linear", (2.0, 5.0), t) == pytest.approx(2.0 + 3.0 * t)
    # P0 z^k: the power profile from 0
    assert profile_values("power", (0.0, 3.0), t, exponent=0.5) == pytest.approx(3.0 * t**0.5)
    # P0 e^(a z), a = ln(P1 / P0): increasing for a > 0, decreasing for a < 0
    for p0, p1 in ((2.0, 8.0), (8.0, 2.0)):
        a = math.log(p1 / p0)
        assert profile_values("exponential", (p0, p1), t) == pytest.approx(p0 * np.exp(a * t))
    assert list(profile_values("steps", (1.0, 4.0, 2.0), [0.1, 0.4, 0.9, 1.0])) == [1, 4, 2, 2]
    s = profile_values("sigmoid", (0.0, 1.0), [0.0, 0.3, 0.4, 0.5, 0.6, 1.0], centre=0.5,
                       width=0.1)  # fmt: skip
    assert s[0] == 0.0 and s[-1] == 1.0 and s[3] == pytest.approx(0.5)
    assert s[2] == pytest.approx(0.5 * (1.0 - math.tanh(1.0)), abs=1e-3)  # 12 % at -width
    assert s[4] == pytest.approx(0.5 * (1.0 + math.tanh(1.0)), abs=1e-3)  # 88 % at +width
    model = Graded(model=GYROID, parameter="volume_fraction", values=(0.1, 0.5), bands=4)
    assert model.band_values() == pytest.approx([0.15, 0.25, 0.35, 0.45])
    steps = Graded(model=GYROID, parameter="volume_fraction", profile="steps",
                   values=(0.2, 0.4, 0.3))  # fmt: skip
    assert steps.n_bands == 3 and list(steps.band_values()) == pytest.approx([0.2, 0.4, 0.3])
    assert [m.volume_fraction for m in steps.band_models()] == pytest.approx([0.2, 0.4, 0.3])


def test_flexural_rigidity_of_the_palm_stem():
    """The palm stem (Liu et al. 2017, p. 485): density as r^2 and modulus as r^5 (E as rho^2.5)
    give a flexural rigidity about 2.5 times that of a uniform stem of the same radius and
    mass: 2^(n + 1) / (n + 2) = 2.514 in closed form, 2 for open foams (n = 2); the staircase
    of the bands tends to it as they thin."""
    assert power_law_rigidity_ratio(2.5) == pytest.approx(2.0**3.5 / 4.5, rel=1e-14)
    assert power_law_rigidity_ratio(2.5) == pytest.approx(2.514157, abs=1e-6)
    assert power_law_rigidity_ratio(2.0) == pytest.approx(2.0, rel=1e-14)
    assert power_law_rigidity_ratio(2.5, 0.0) == pytest.approx(1.0)  # uniform
    # rho as t^k, any k: the quadrature of the profile against the closed form
    for k in (1.0, 2.0, 3.0):
        for n in (1.0, 2.0, 2.5):
            quadrature = flexural_rigidity_ratio(lambda t, k=k: t**k, n)
            assert quadrature == pytest.approx(power_law_rigidity_ratio(n, k), rel=1e-12)
    # a density of the periphery only (a tube): the larger the further out
    assert flexural_rigidity_ratio([0.0, 0.0, 0.0, 1.0], 1.0) == pytest.approx(175 / 112)
    assert flexural_rigidity_ratio([1.0, 1.0, 1.0], 2.5) == pytest.approx(1.0)
    # the staircases of 0.6 t^2 at the middles of 4, 8, 16 and 96 rings
    gains = []
    for n in (4, 8, 16, 96):
        t = (np.arange(n) + 0.5) / n
        gains.append(flexural_rigidity_ratio(0.6 * t**2, 2.5))
    assert gains == pytest.approx([2.2982, 2.4586, 2.5002, 2.5138], abs=1e-4)
    assert power_law_rigidity_ratio(2.5) - gains[-1] < 5e-4
    with pytest.raises(ValueError, match="edges"):
        flexural_rigidity_ratio([1.0, 2.0], edges=[0.0, 0.7, 0.9])
    with pytest.raises(ValueError, match="density"):
        flexural_rigidity_ratio([-1.0, 2.0])


def test_rings_of_a_gyroid_follow_the_palm_profile():
    """A gyroid whose solid fraction grows as 0.6 (r / R)^2 in 4 and 8 rings (R = 8 cells): the
    rings measured on voxels (9.4 per cell, not a whole number: no aliasing with the cells)
    have the fractions of the profile, and their flexural rigidity, E as rho^2.5, is that of
    the staircase of the profile, approaching 2.514 as the rings thin."""
    domain = mg.Domain(size=(16.0, 16.0, 1.0), periodic=True)
    gains = []
    for bands in (4, 8):
        model = palm_gyroid(bands)
        micro = model.generate(domain, seed=0)
        assert micro.radius == 8.0 and isinstance(micro, GradedStructure)
        rho = micro.band_fractions(shape=(151, 151, 9))[1]
        assert rho == pytest.approx(model.band_values(), abs=3e-3)
        gain = micro.bending_gain(2.5, densities=rho)
        staircase = flexural_rigidity_ratio(model.band_values(), 2.5)
        assert gain == pytest.approx(staircase, rel=5e-3)
        if bands == 4:  # the expected fractions of the gyroids (their theory)
            assert model.bending_gain(2.5) == pytest.approx(staircase, rel=2e-3)
        gains.append(gain)
    assert gains[0] < gains[1] < power_law_rigidity_ratio(2.5)
    assert gains == pytest.approx([2.298, 2.459], abs=0.01)


@pytest.mark.slow
def test_thinner_rings_of_the_palm_gyroid():
    """16 and 32 rings of the palm gyroid (R = 12 cells): 2.500 and 2.510 against 2.514; the
    rings of 32, 0.375 cell wide, at their fractions within 0.004."""
    domain = mg.Domain(size=(24.0, 24.0, 1.0), periodic=True)
    for bands, expected in ((16, 2.5002), (32, 2.5107)):
        model = palm_gyroid(bands)
        micro = model.generate(domain, seed=0)
        rho = micro.band_fractions(shape=(227, 227, 9))[1]
        assert rho == pytest.approx(model.band_values(), abs=4e-3)
        staircase = flexural_rigidity_ratio(model.band_values(), 2.5)
        assert staircase == pytest.approx(expected, abs=1e-4)
        assert micro.bending_gain(2.5, densities=rho) == pytest.approx(staircase, rel=3e-3)


# -- gradients through the thickness ------------------------------------------------------------


def test_fraction_and_size_through_the_thickness():
    """Boolean spheres from 10 to 50 % along z: the bands at their fractions (a realization,
    within its fluctuations, about 0.007 for bands of 16 x 16 x 4) and the expected fraction
    0.3; a gyroid whose cell shrinks from 2 to 1 along z at a fraction of 0.3: the same
    fraction in each band and a specific surface inversely proportional to the cell."""
    model = Graded(model={"type": "boolean_spheres", "radius": 0.5, "volume_fraction": 0.3},
                   parameter="volume_fraction", values=(0.1, 0.5), bands=4)  # fmt: skip
    for periodic in (True, False):
        micro = model.generate(mg.Domain.cube(16.0, periodic=periodic), seed=2)
        measured = micro.band_fractions(shape=128)[1]
        assert measured == pytest.approx(model.band_values(), abs=0.03)
        assert model.theory(micro.domain)["volume_fraction"] == pytest.approx(0.3)
        assert micro.phase_fractions()[1] == pytest.approx(0.3)
        image = micro.voxelize(shape=128).data
        points = micro.domain.lower + np.random.default_rng(1).random((100_000, 3)) * 16.0
        assert float(micro.contains(points).mean()) == pytest.approx((image == 1).mean(), abs=6e-3)
    sizes = Graded(model=GYROID, parameter="cell_size", values=(2.0, 1.0), bands=4)
    assert sizes.band_values() == pytest.approx([1.875, 1.625, 1.375, 1.125])
    micro = sizes.generate(mg.Domain.cube(8.0, periodic=False), seed=0)
    image = micro.voxelize(shape=160)
    surfaces = []
    for b in range(4):
        layer = VoxelImage(image.data[:, :, 40 * b : 40 * (b + 1)], spacing=tuple(image.spacing),
                           periodic=False)  # fmt: skip
        m = analysis.measure(layer, ["phase_fractions", "specific_surface"])
        assert m["fraction_1"] == pytest.approx(0.3, abs=5e-3)
        surfaces.append(m["specific_surface"] * sizes.band_values()[b])
    assert np.ptp(surfaces) / np.mean(surfaces) < 0.015  # S_V times the cell: 2.85


def upper(a: float, b: float, rho: float) -> float:
    """P(Y1 > a, Y2 > b) for standard normal variables of correlation rho."""
    cov = [[1.0, rho], [rho, 1.0]]
    return float(stats.multivariate_normal(mean=[0.0, 0.0], cov=cov).cdf([-a, -b]))


def test_where_the_bands_meet():
    """An excursion of a Gaussian field from 20 to 60 % along z in 8 bands, voxels of a
    quarter of the correlation length: across a face, the phases of the neighbouring layers
    of voxels differ as often as the closed forms say. Shared seeds, one field at two
    thresholds: ``p_b + p_b+1 - 2 P(Y1 > l_b, Y2 > l_b+1)`` (0.085 on average, against 0.073
    between the layers within a band, ``2 (p - C(h))``); independent bands: ``p_b (1 - p_b+1)
    + p_b+1 (1 - p_b)`` (0.38 to 0.50): a plane of interfaces that no gradient has."""
    ell, h = 0.5, 0.125
    rho = math.exp(-0.5 * (h / ell) ** 2)  # the correlation of two neighbouring layers
    domain = mg.Domain(size=(24.0, 24.0, 8.0), periodic=True)
    found = {}
    for seeds in ("shared", "independent"):
        model = Graded(model={"type": "gaussian_excursion", "correlation_length": ell,
                              "volume_fraction": 0.4}, parameter="volume_fraction",
                       values=(0.2, 0.6), bands=8, seeds=seeds)  # fmt: skip
        image = model.generate(domain, seed=4).voxelize(voxel_size=h).data
        p = model.band_values()
        lam = stats.norm.isf(p)
        faces = np.array(
            [np.mean(image[:, :, 8 * j - 1] != image[:, :, 8 * j]) for j in range(1, 8)]
        )
        if seeds == "shared":
            expected = [p[j] + p[j + 1] - 2 * upper(lam[j], lam[j + 1], rho) for j in range(7)]
            within = [np.mean(image[:, :, 8 * b + 3] != image[:, :, 8 * b + 4]) for b in range(8)]
            inner = [2 * (p[b] - upper(lam[b], lam[b], rho)) for b in range(8)]
            assert np.mean(within) == pytest.approx(np.mean(inner), abs=0.01)
        else:
            expected = [p[j] * (1 - p[j + 1]) + p[j + 1] * (1 - p[j]) for j in range(7)]
        assert np.mean(faces) == pytest.approx(np.mean(expected), abs=0.02)
        assert np.abs(faces - expected).max() < 0.06
        found[seeds] = float(np.mean(faces))
    assert found["independent"] > 3.5 * found["shared"]


# -- the implicit functions, the voxels and the sections -------------------------------------

CASES = {
    "gyroid along z": ({"model": {**GYROID, "cell_size": 4.0}, "parameter": "volume_fraction",
                        "values": [0.15, 0.45], "bands": 4}, True),
    "spheres in rings": ({"model": {"type": "boolean_spheres", "radius": 0.8,
                                    "volume_fraction": 0.2}, "parameter": "volume_fraction",
                          "profile": "power", "values": [0.05, 0.4], "bands": 4, "radial": True},
                         True),
    "sizes along x": ({"model": {"type": "boolean_spheres", "radius": 0.8, "volume_fraction": 0.2},
                       "parameter": "radius", "values": [0.5, 1.2], "bands": 3, "axis": 0,
                       "seeds": "independent"}, False),
    "coated spheres": ({"model": {"type": "coating", "thickness": 0.2,
                                  "model": {"type": "hardcore_spheres", "radius": 0.8,
                                            "volume_fraction": 0.15}},
                        "parameter": "thickness", "values": [0.1, 0.4], "bands": 3}, True),
    # (the coatings of a gyroid: the distance transform of its voxels, on grids only)
    "coated gyroids": ({"model": {"type": "coating", "thickness": 0.2,
                                  "model": {**GYROID, "cell_size": 4.0}},
                        "parameter": "thickness", "values": [0.1, 0.3], "bands": 2, "axis": 0},
                       True),
    "grains along y": ({"model": {"type": "voronoi", "n_cells": 30, "phase_fractions": [0.5, 0.5],
                                  "boundary_thickness": 0.3, "crystal_orientations": True},
                        "parameter": "boundary_thickness", "values": [0.1, 0.5], "bands": 3,
                        "axis": 1}, True),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(set(CASES) - {"grains along y"}))
def test_implicit_functions_and_voxels_agree(name):
    """The sign of the function of each phase is the phase of the voxels on two grids (but
    at the points on an interface), the phases partition the points; the functions at the
    centres of the voxels are those of the grid (but for the bands whose functions are those
    of grids only); the same seed gives the same realization, which the JSON of its geometry
    gives back."""
    params, periodic = CASES[name]
    model = model_from_config({"type": "graded", **params})
    assert model_from_config(model.to_config()) == model
    domain = mg.Domain.cube(8.0, periodic=periodic)
    micro = model.generate(domain, seed=1)
    phases = micro.implicit_phases()
    for shape in ((37, 37, 37), (29, 29, 29)):
        image = np.asarray(micro.voxelize(shape).data)
        assert set(np.unique(image)) <= set(phases)
        inside = np.zeros(image.shape, dtype=int)
        ties = np.zeros(image.shape, dtype=bool)
        for k in phases:
            level = np.asarray(micro.phase_level_set(k, shape).data, dtype=float)
            tie = np.abs(level) < 1e-6
            assert np.all(((level < 0) == (image == k)) | tie)
            inside += level < 0
            ties |= tie
        assert np.all((inside == 1) | ties) and ties.mean() < 0.02
    grid = micro.grid(29)
    band = gr.band_of(grid)
    if name == "coated gyroids":
        with pytest.raises(NotImplementedError):
            micro.phase_level_sets_at(grid.center_points(), band)
    else:
        at = micro.phase_level_sets_at(grid.center_points(), band)
        for k in phases:
            level = np.asarray(micro.phase_level_set(k, grid=grid).data, dtype=float).ravel()
            assert np.asarray(at[k]) == pytest.approx(level, abs=2e-6)
    back = Microstructure.from_dict(json.loads(json.dumps(micro.to_dict())))
    assert back.model == model and back.seed == micro.seed
    assert np.array_equal(back.voxelize(24).data, micro.voxelize(24).data)
    again = model.generate(domain, seed=1)
    assert np.array_equal(again.voxelize(24).data, micro.voxelize(24).data)


@pytest.mark.parametrize("name", ["gyroid along z", "spheres in rings", "coated spheres"])
def test_sections_and_planes_are_slices_of_the_images(name, monkeypatch):
    """A slab one voxel thick (the grid of a section) gives the slice of the images of the
    whole grid, phases and functions; the bands evaluated plane by plane (large images)
    give the values of the whole grid."""
    params, periodic = CASES[name]
    micro = model_from_config({"type": "graded", **params}).generate(
        mg.Domain.cube(8.0, periodic=periodic), seed=3
    )
    full = vs.volume_grid(micro.domain, 2, 24)
    references = {"phase": micro.voxelize(grid=full).data}
    for k in micro.implicit_phases():
        references[k] = micro.phase_level_set(k, grid=full).data
    for axis in (0, 1, 2):
        for index in (0, 7, 23):
            slab = vs._slab(full, axis, index)
            found = {"phase": micro.voxelize(grid=slab).data}
            for k in micro.implicit_phases():
                found[k] = micro.phase_level_set(k, grid=slab).data
            for key, value in found.items():
                assert np.array_equal(value, np.take(references[key], [index], axis)), key
    monkeypatch.setattr(gr, "_WHOLE", 0)  # plane by plane
    assert np.array_equal(micro.voxelize(grid=full).data, references["phase"])
    for k in micro.implicit_phases():
        assert np.array_equal(micro.phase_level_set(k, grid=full).data, references[k])


def test_a_phase_that_crosses_a_face_has_no_interface_there():
    """A gyroid of 0.2, 0.3 and 0.4 along z (shared cells): on the faces of the bands, the
    points of the solid on both sides are inside the solid (a negative function), the points
    where only one side is solid on the interface (zero), the others outside."""
    model = Graded(model={**GYROID, "cell_size": 2.0}, parameter="volume_fraction",
                   values=(0.15, 0.45), bands=3)  # fmt: skip
    micro = model.generate(mg.Domain.cube(6.0, periodic=True), seed=0)
    xy = np.random.default_rng(3).random((4000, 2)) * 6.0
    for face, z in ((1, 2.0), (2, 4.0)):
        points = np.column_stack([xy, np.full(len(xy), z)])
        below = micro.bands[face - 1].contains(points)
        above = micro.bands[face].contains(points)
        phi = micro.level_set_at(points, 0.3)
        assert np.all(phi[below & above] < 0.0)
        assert np.all(phi[below ^ above] == 0.0)
        assert np.all(phi[~below & ~above] > 0.0)
        assert (below & above).mean() > 0.1 and (below ^ above).mean() > 0.05


def test_labels_of_the_bands(monkeypatch):
    """Grains whose boundary layers thicken along y: the labels of each band follow those of
    the bands before it, the orientations of the labels are those of the bands one after
    another; the labels of a slab, those of the grid, plane by plane too."""
    params, periodic = CASES["grains along y"]
    micro = model_from_config({"type": "graded", **params}).generate(
        mg.Domain.cube(8.0, periodic=periodic), seed=3
    )
    assert micro.has_labels and micro.n_labels == 90
    assert micro.implicit_phases() == [0, 1, 2]  # the boundaries: phase 2
    grid = micro.grid(24)
    labels = micro.labels(grid=grid).data
    band = np.broadcast_to(micro._band_of(micro._grid_coordinate(grid)), grid.shape)
    for b in range(3):
        own = micro.bands[b].labels(grid=grid).data
        assert np.array_equal(labels[band == b], own[band == b] + 30 * b)
    orientations = micro.orientations
    assert orientations.shape == (90, 3)
    assert np.array_equal(orientations[30:60], micro.bands[1].orientations)
    assert np.array_equal(micro.cell_phases[60:], micro.bands[2].cell_phases)
    for axis, index in ((0, 5), (1, 11), (2, 23)):
        slab = vs._slab(grid, axis, index)
        assert np.array_equal(micro.labels(grid=slab).data, np.take(labels, [index], axis))
    monkeypatch.setattr(gr, "_WHOLE", 0)
    assert np.array_equal(micro.labels(grid=grid).data, labels)


# -- fractions, shares and seeds -----------------------------------------------------------------


def test_fractions_against_random_points():
    """The fractions of the bands within their shares of the domain against 4 x 10^5 random
    points: a gyroid along z (bands of whole cells) and in rings (cut by the rings), the
    tubules of a hoof wall denser outward (their own fractions, in the whole domain)."""
    rng = np.random.default_rng(7)
    cases = [
        (Graded(model={**GYROID, "cell_size": 2.0}, parameter="volume_fraction",
                values=(0.1, 0.5), bands=4), mg.Domain.cube(8.0), 3e-3),
        (palm_gyroid(4), mg.Domain(size=(16.0, 16.0, 1.0)), 4e-3),
        (Graded(model={"type": "tubules", "tubule_size": 1.0, "lumen_ratio": 0.3,
                       "tubule_fraction": 0.3}, parameter="tubule_fraction",
                values=(0.15, 0.4), bands=3, axis=0), mg.Domain(size=(12.0, 12.0, 1.0)), 0.03),
    ]  # fmt: skip
    for model, domain, tolerance in cases:
        micro = model.generate(domain, seed=2)
        fractions = micro.phase_fractions()
        assert sum(fractions.values()) == pytest.approx(1.0)
        points = domain.lower + rng.random((400_000, 3)) * domain.lengths
        phases = micro.phases_at(points)
        for k, f in fractions.items():
            assert float(np.mean(phases == k)) == pytest.approx(f, abs=tolerance)


def test_shares_of_the_rings():
    """The rings of a square section: the inner ones whole (pi (r_b+1^2 - r_b^2)), the last
    with the corners; rings of a radius beyond the half edge, cut by the box, against the
    pixels of the section."""
    model = Graded(model=GYROID, parameter="volume_fraction", values=(0.1, 0.5), bands=4,
                   radial=True)  # fmt: skip
    shares = model.band_shares(mg.Domain(size=(10.0, 10.0, 1.0)))
    r = np.array([0.0, 1.25, 2.5, 3.75])
    assert shares[:3] == pytest.approx(np.pi * np.diff(r**2) / 100.0)
    assert shares.sum() == pytest.approx(1.0) and shares[3] > np.pi * (25 - 3.75**2) / 100
    assert model.band_shares() == pytest.approx([1 / 16, 3 / 16, 5 / 16, 7 / 16])
    wide = Graded(model=GYROID, parameter="volume_fraction", values=(0.1, 0.5), bands=4,
                  radial=True, radius=7.0, axis=0)  # fmt: skip
    domain = mg.Domain(size=(1.0, 12.0, 8.0))
    micro = wide.generate(domain, seed=0)
    centres = (np.arange(2400) + 0.5) / 2400
    y, z = np.meshgrid(12.0 * centres, 8.0 * centres[::2], indexing="ij")
    band = micro._band_of(np.hypot(y - 6.0, z - 4.0))
    counted = np.bincount(band.ravel(), minlength=4) / band.size
    assert wide.band_shares(domain) == pytest.approx(counted, abs=2e-4)
    assert micro.band_shares() == pytest.approx(wide.band_shares(domain))


def test_seeds_of_the_bands():
    """Shared seeds: one seed derived from that of the realization for all the bands (the
    same field at each threshold: the excursions nested); independent: one each."""
    params = {"model": {"type": "gaussian_excursion", "correlation_length": 1.0,
                        "volume_fraction": 0.3}, "parameter": "volume_fraction",
              "values": [0.2, 0.5], "bands": 3}  # fmt: skip
    shared = model_from_config({"type": "graded", **params}).generate(mg.Domain.cube(8.0), 5)
    seeds = [b.seed for b in shared.bands]
    assert seeds[0] == seeds[1] == seeds[2] and seeds[0] != shared.seed
    images = [b.voxelize(24).data == 1 for b in shared.bands]
    assert np.all(images[0] <= images[1]) and np.all(images[1] <= images[2])
    alone = model_from_config({"type": "graded", **params, "seeds": "independent"})
    seeds = [b.seed for b in alone.generate(mg.Domain.cube(8.0), 5).bands]
    assert len({json.dumps(s) for s in seeds}) == 3


def test_configuration_errors():
    def graded(**kw):
        cfg = {"type": "graded", "model": GYROID, "parameter": "volume_fraction",
               "values": [0.1, 0.5], **kw}  # fmt: skip
        return model_from_config(cfg)

    with pytest.raises(ValueError, match=r"not a parameter of the model 'tpms'.*cell_size"):
        graded(parameter="radius")
    with pytest.raises(ValueError, match="'surface' is a str parameter"):
        graded(parameter="surface")
    with pytest.raises(ValueError, match=r"band 3 \(volume_fraction = 1\.0875\): .*\(0, 1\)"):
        graded(values=[0.3, 1.2], bands=4)
    with pytest.raises(ValueError, match="one band per step"):
        graded(profile="steps", values=[0.1, 0.2, 0.3], bands=4)
    with pytest.raises(ValueError, match="one sign"):
        graded(profile="exponential", values=[0.0, 0.5])
    with pytest.raises(ValueError, match="radial"):
        graded(radius=2.0)
    with pytest.raises(ValueError, match="bands"):
        graded(bands=1)
    with pytest.raises(ValueError, match="profile"):
        graded(profile="cubic")
    with pytest.raises(ValueError, match="seeds"):
        graded(seeds="random")
    with pytest.raises(ValueError, match="t = 0 and t = 1"):
        graded(values=[0.1, 0.2, 0.3])
    spheres = {"type": "boolean_spheres", "volume_fraction": 0.2,
               "radius": {"type": "uniform", "low": 0.5, "high": 1.0}}  # fmt: skip
    with pytest.raises(ValueError, match="distribution"):
        graded(model=spheres, parameter="radius", values=[0.5, 1.0])
    with pytest.raises(ValueError, match="one value"):
        graded(model={**GYROID, "cell_size": [1.0, 1.0, 2.0]}, parameter="cell_size",
               values=[1.0, 2.0])  # fmt: skip
    # the realizations whose domain the band models refuse (whole cells of a periodic TPMS)
    model = graded(parameter="cell_size", values=[1.0, 2.0], bands=2)
    with pytest.raises(ValueError, match="whole number of unit cells"):
        model.generate(mg.Domain.cube(4.0), seed=0)
