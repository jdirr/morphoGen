"""Jeulin's checks of the Boolean hypothesis on the capacities of an image
(morphology.boolean_checks): Boolean realizations pass them, in a volume and in a section,
periodic or not; hard spheres, a Gaussian excursion and a Voronoi mosaic fail those that
their structures break; the convex hulls of digital balls, the Euler characteristic
anchored voxel by voxel, the block jackknife, and the report."""

from __future__ import annotations

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.analysis.morphology import euler_characteristic
from morphogen.morphology.boolean_checks import (
    HYPOTHESES,
    VERDICTS,
    _ball_offsets,
    _Blocks,
    _box_functionals,
    _euler_field,
    _hull_functionals,
    _jackknife,
    boolean_checks,
)
from morphogen.morphology.identification import euler_density_2d


def boolean_discs(n: int, radius: float, fraction: float, seed: int, periodic: bool = True):
    """A Boolean model of discs of one radius on ``n`` x ``n`` pixels of unit size, its
    germs plus-sampled when it is not periodic."""
    rng = np.random.default_rng(seed)
    theta = -math.log(1.0 - fraction) / (math.pi * radius**2)
    margin = 0.0 if periodic else radius
    side = n + 2.0 * margin
    centres = rng.uniform(-margin, n + margin, (rng.poisson(theta * side * side), 2))
    x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
    image = np.zeros((n, n), dtype=bool)
    for cx, cy in centres:
        dx, dy = x - cx, y - cy
        if periodic:
            dx -= n * np.round(dx / n)
            dy -= n * np.round(dy / n)
        image |= dx * dx + dy * dy <= radius * radius
    return mg.VoxelImage(image.astype(np.uint8)[:, :, None], periodic=periodic)


def test_hulls_of_digital_balls_and_boxes():
    """The Minkowski functionals of the convex hulls: the digital ball of radius 1 (seven
    voxels, a regular octahedron of edge √2: its 12 edges of exterior angle π - arccos(-1/3)),
    a cube, a square, segments, a flat square in space; the boxes in closed form."""
    ball = _ball_offsets(1.0, np.ones(3), (0, 1, 2)).astype(float)
    assert len(ball) == 7
    m, s, v = _hull_functionals(ball, planar=False)
    exterior = math.pi - math.acos(-1.0 / 3.0)
    assert m == pytest.approx(12 * math.sqrt(2.0) * exterior / 2.0 / (4.0 * math.pi))
    assert s == pytest.approx(8 * math.sqrt(3.0) / 4.0 * 2.0 / (4.0 * math.pi))
    assert v == pytest.approx(4.0 / 3.0)
    cube = np.array([[i, j, k] for i in (0, 2) for j in (0, 2) for k in (0, 2)], dtype=float)
    assert _hull_functionals(cube, planar=False) == pytest.approx((1.5, 24 / (4 * math.pi), 8))
    assert _box_functionals((2.0, 2.0, 2.0), planar=False) == pytest.approx(
        _hull_functionals(cube, planar=False)
    )
    disc = _ball_offsets(1.0, np.ones(3), (0, 1)).astype(float)
    assert len(disc) == 5  # a square of diagonal 2
    assert _hull_functionals(disc, planar=True) == pytest.approx(
        (4 * math.sqrt(2) / (2 * math.pi), 2)
    )
    assert _box_functionals((3.0, 1.0, 0.0), planar=True) == pytest.approx((8 / (2 * math.pi), 3))
    segment = np.array([[-1.0, 0, 0], [0, 0, 0], [1, 0, 0]])
    assert _hull_functionals(segment, planar=True) == pytest.approx((4 / (2 * math.pi), 0))
    assert _hull_functionals(segment, planar=False) == pytest.approx((2 / 4, 0, 0))
    flat = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])  # M = π L / 2, S = 2 A
    assert _hull_functionals(flat, planar=False) == pytest.approx((0.5, 2 / (4 * math.pi), 0))


def test_the_euler_terms_sum_to_the_euler_characteristic():
    """Anchored at their first voxel, the terms of the Euler characteristic sum to that of
    the library, in a volume and in a section, periodic or not."""
    rng = np.random.default_rng(3)
    for periodic in (True, False):
        data = (rng.random((14, 15, 16)) < 0.45).astype(np.uint8)
        image = mg.VoxelImage(data, periodic=periodic)
        mask = data == 1
        assert int(_euler_field(mask, (0, 1, 2), periodic).sum()) == euler_characteristic(image)
        plane = mg.VoxelImage(data[:, :, :1], spacing=(0.5, 0.5, 0.5), periodic=periodic)
        terms = _euler_field(data[:, :, :1] == 1, (0, 1), periodic).sum()
        assert terms / (14 * 15 * 0.25) == pytest.approx(euler_density_2d(plane))


def test_the_block_jackknife():
    """The estimates over all the anchors and without each block; the error of a mean of
    equal blocks is that of the means of its blocks; the anchors of a probe that leaves the
    box, by block, without periodicity."""
    rng = np.random.default_rng(5)
    field = rng.random((12, 12, 1)) < 0.3
    grid = _Blocks(field.shape, (3, 3, 1), periodic=True)
    p = grid.probability(field, np.zeros((1, 3), dtype=int))
    assert p[0] == pytest.approx(field.mean())
    means = field[:, :, 0].reshape(3, 4, 3, 4).mean(axis=(1, 3)).ravel()
    assert p[1:] == pytest.approx((field.sum() - 16 * means) / (144 - 16))
    _, error = _jackknife(p)
    assert error == pytest.approx(np.std(means, ddof=1) / 3.0)
    flat = _Blocks(field.shape, (3, 3, 1), periodic=False)
    probe = np.array([[0, 0, 0], [2, 0, 0]])  # anchors with x < 10
    q = flat.probability(field, probe)
    assert q[0] == pytest.approx(field[:10].mean())
    assert flat._counts((0, 0, 0), (10, 12, 1)).sum() == 120


def test_boolean_models_pass():
    """Boolean realizations fail none of the checks: discs in a section, spheres in a volume,
    periodic or not (a volume whose checks once mixed the anchors of their terms, failing the
    third order), and give back their parameters within three of their errors: ``θ L̄`` and
    ``θ`` of the discs, ``θ S̄`` of the spheres (``3 (-log q) / R``, from the fraction of the
    image itself)."""
    discs = boolean_discs(256, 5.0, 0.4, seed=1)
    result = boolean_checks(discs)
    assert not result.rejected, result.table()
    assert result.planar and result.blocks == 16
    q = 1.0 - float(np.mean(discs.data))
    theta = -math.log(q) / (math.pi * 25.0)
    for name, truth in (("θ L̄", theta * 10.0 * math.pi), ("θ", theta)):
        assert abs(result.parameters[name] - truth) < 3.0 * result.parameters[f"{name} error"]
    assert not boolean_checks(boolean_discs(200, 5.0, 0.4, seed=2, periodic=False)).rejected
    spheres = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    for seed, periodic in ((11, True), (304, False)):
        image = spheres.generate(mg.Domain.cube(12.0, periodic=periodic), seed=seed).voxelize(64)
        result = boolean_checks(image)
        assert not result.rejected, result.table()
        assert result.verdict == "not rejected"
        q = 1.0 - float(np.mean(image.data))
        error = 3.0 * result.parameters["θ S̄ error"]
        assert abs(result.parameters["θ S̄"] - 3.0 * -math.log(q)) < error < 0.25


def test_other_models_fail():
    """Hard spheres have negative correlations (the third order of infinite divisibility
    fails); the capacity of balls of a Gaussian excursion is not a cubic (its grains are not
    convex); a Voronoi mosaic keeps the inequalities of infinite divisibility on these
    images, and fails only Miles' formula: its Euler density is not that of Boolean grains."""
    domain = mg.Domain.cube(12.0)
    hard = mg.models.HardcoreSpheres(radius=1.0, volume_fraction=0.25)
    result = boolean_checks(hard.generate(domain, seed=11).voxelize(64))
    assert result.verdict == VERDICTS["boolean"]
    assert result.check("q Q(h₁, h₂) >= Q(h₁) Q(h₂)").passed is False
    gaussian = mg.models.GaussianExcursion(correlation_length=0.8, volume_fraction=0.35)
    result = boolean_checks(gaussian.generate(domain, seed=11).voxelize(64))
    assert result.verdict == VERDICTS["convex"]
    assert result.check("balls: -log Q of degree 3").passed is False
    voronoi = mg.models.Voronoi(n_cells=150, phase_fractions=(0.6, 0.4))
    result = boolean_checks(voronoi.generate(domain, seed=11).voxelize(64))
    assert result.verdict == VERDICTS["isotropic"]
    assert [c.name for c in result.failed] == ["Euler density = Miles' formula"]


def test_the_report():
    """The checks by name, their classes and tolerances (Student's quantile of the blocks,
    larger for more points; or a fixed one), the table and the dictionary; a phase absent
    or everywhere, or too few blocks, refused; a small image leaves checks undecided."""
    image = boolean_discs(128, 4.0, 0.35, seed=4)
    result = boolean_checks(image)
    names = [c.name for c in result.checks]
    assert len(names) == len(set(names)) == 15
    assert {c.hypothesis for c in result.checks} == set(HYPOTHESES)
    one = result.check("Euler density = Miles' formula")
    many = result.check("Q(h₁, h₂) >= q³")
    assert one.points == 1 and many.points > 10 and many.tolerance > one.tolerance > 3.0
    assert result.false_alarm == 1e-3
    fixed = boolean_checks(image, z=2.0)
    assert fixed.false_alarm is None
    assert {c.tolerance for c in fixed.checks if c.passed is not None} == {2.0}
    assert result.table().splitlines()[-1] == f"verdict: {result.verdict}"
    data = result.as_dict()
    assert data["verdict"] == result.verdict and len(data["checks"]) == 15
    with pytest.raises(KeyError):
        result.check("no such check")
    with pytest.raises(ValueError, match="phase"):
        boolean_checks(image, phase=7)
    with pytest.raises(ValueError, match="blocks"):
        boolean_checks(image, blocks=1)
    tiny = boolean_checks(boolean_discs(24, 3.0, 0.3, seed=5), max_size=2.0)
    assert any(c.passed is None for c in tiny.checks)
