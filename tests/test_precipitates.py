"""Precipitates in a matrix: their volume fraction and smallest gap, their specific surface,
mean width and number of sections against the closed forms, the variants of the plates of a
crystal, the placements on a lattice, in clusters, rows and bands, the law of Lifshitz,
Slyozov and Wagner, windows that are not periodic and the errors of the parameters."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

import morphogen as mg
from morphogen.distributions import LSW, _lsw_density, ks_statistic
from morphogen.kernels import convex as K
from morphogen.models import particles as P
from morphogen.orientations import euler_to_matrix

UNIT = mg.Domain.cube(1.0, periodic=True)


def test_fraction_gap_and_closed_forms():
    """Hard-core spheres at 15 % with a gap of 0.01: the fraction of the box within half a
    sphere, every gap at least 0.01, the voxels at the exact volume, and the specific surface
    and mean free path of the realization (its areas exact) against the theory."""
    model = mg.models.Precipitates(diameter=0.08, volume_fraction=0.15, gap=0.01)
    s = model.generate(UNIT, seed=1)
    v = math.pi * 0.08**3 / 6
    assert abs(s.summary()["volume_fraction"] - 0.15) <= v / 2
    centre, gaps = s.nearest()
    assert gaps.min() >= 0.01 - 1e-9
    assert np.all(centre >= 0.09 - 1e-9)
    assert s.voxelize(shape=128).data.mean() == pytest.approx(s.volume_fraction(), rel=0.01)
    th = model.theory(UNIT)
    n = s.n_bodies
    assert th["number_density"] == pytest.approx(0.15 / v)
    s_v = n * math.pi * 0.08**2  # the areas of the spheres of the realization
    assert s_v == pytest.approx(th["specific_surface"], rel=v / 0.15 / 2 + 1e-12)
    assert th["mean_free_path"] == pytest.approx(4 * 0.85 / th["specific_surface"])
    assert th["mean_width"] == pytest.approx(0.08, rel=1e-4)
    assert th["poisson_nearest_distance"] == pytest.approx(
        math.gamma(4 / 3) * (4 * math.pi * th["number_density"] / 3) ** (-1 / 3)
    )


def test_mean_width_and_sections_of_random_plates():
    """Plates turned at random: the mean of their caliper widths along the axes of the box
    (the support functions of the bodies) is the mean width of the theory, and the number
    of plates that a plane across the box cuts is the number of sections per unit area."""
    model = mg.models.Precipitates(
        shape="plate", aspect_ratio=0.15, diameter=0.04, number_density=2000.0
    )
    s = model.generate(UNIT, seed=2)
    th = model.theory(UNIT)
    b = s.bodies
    widths = []
    for i in range(len(b)):
        for axis in np.eye(3):
            hi = K.world_support(
                b.codes[i],
                b.params[i],
                -1,
                1.0,
                0.0,
                0.0,
                0.0,
                b.rotations[i],
                *axis,
                *b.table.kernel_args()[:3],
            )
            widths.append(2.0 * float(np.dot(hi, axis)))
    assert np.mean(widths) == pytest.approx(th["mean_width"], rel=0.03)
    # the plates that the plane z = z0 cuts, over 20 planes
    lo = b.centers[:, 2] - 0.5 * np.array(widths).reshape(-1, 3)[:, 2]
    hi = b.centers[:, 2] + 0.5 * np.array(widths).reshape(-1, 3)[:, 2]
    counts = []
    for z0 in np.linspace(0.025, 0.975, 20):
        cut = (
            ((lo <= z0) & (hi >= z0))
            | ((lo <= z0 + 1) & (hi >= z0 + 1))
            | ((lo <= z0 - 1) & (hi >= z0 - 1))
        )
        counts.append(cut.sum())
    assert np.mean(counts) == pytest.approx(th["sections_per_area"], rel=0.06)


def test_plates_on_the_variants_of_a_crystal():
    """θ'-like plates on {100} of a turned crystal: the normal of each plate is one of the
    three cube axes of the crystal, all three used; aligned cuboids take the axes of the
    crystal; needles along <110> follow the six directions; the matrix carries the crystal."""
    euler = (30.0, 40.0, 10.0)
    g = euler_to_matrix(euler)[0]  # crystal = g sample: the cube axes are the rows of g
    s = mg.models.Precipitates(
        shape="plate", diameter=0.05, volume_fraction=0.03, orientation="{100}", crystal=euler
    ).generate(UNIT, seed=3)
    normals = s.bodies.rotations[:, :, 2]
    cosines = np.abs(normals @ g.T)  # against the three cube axes
    np.testing.assert_allclose(cosines.max(axis=1), 1.0, atol=1e-12)
    assert set(np.argmax(cosines, axis=1)) == {0, 1, 2}
    np.testing.assert_allclose(s.orientations[-1], euler)
    cubes = mg.models.Precipitates(
        shape="cuboid",
        exponent=8,
        diameter=0.06,
        volume_fraction=0.05,
        orientation="aligned",
        crystal=euler,
    ).generate(UNIT, seed=3)
    np.testing.assert_allclose(
        cubes.bodies.rotations, np.broadcast_to(g.T, cubes.bodies.rotations.shape), atol=1e-12
    )
    needles = mg.models.Precipitates(
        shape="needle", diameter=0.03, volume_fraction=0.01, orientation="<110>"
    ).generate(UNIT, seed=4)
    axes = needles.bodies.rotations[:, :, 2]
    dirs = P.family_directions("<110>")
    np.testing.assert_allclose(np.abs(axes @ dirs.T).max(axis=1), 1.0, atol=1e-12)
    assert len(set(np.argmax(np.abs(axes @ dirs.T), axis=1))) == 6
    spread = mg.models.Precipitates(
        shape="plate", diameter=0.05, volume_fraction=0.03, orientation="{100}", spread=3.0
    ).generate(UNIT, seed=3)
    angles = np.degrees(
        np.arccos(np.clip(np.abs(spread.bodies.rotations[:, :, 2]).max(axis=1), -1, 1))
    )
    assert 1.0 < np.sqrt(np.mean(angles**2)) < 6.0


def test_placements():
    """A lattice: the centres within the disorder of its sites; clusters: closer neighbours
    than a random placement of the same particles; rows: few positions across them; bands:
    every centre within its band; a Boolean model: the fraction 1 - exp(-f) of the theory."""
    common = {"diameter": 0.05, "volume_fraction": 0.05}
    lattice = mg.models.Precipitates(placement="lattice", lattice="fcc", disorder=0.1, **common)
    s = lattice.generate(UNIT, seed=5)
    n = s.n_bodies
    cells = round((n / 4) ** (1 / 3))
    assert 4 * cells**3 == n
    h = 1.0 / cells
    sites = P.np.mod(s.bodies.centers / h, 1.0)  # within 0.05 h of a site of the fcc basis
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    d = np.abs(sites[:, None, :] - basis[None])
    d = np.minimum(d, 1 - d).max(axis=2).min(axis=1)
    assert d.max() <= 0.05 + 1e-9
    assert s.summary()["volume_fraction"] == pytest.approx(0.05)
    sparse = {"diameter": 0.04, "volume_fraction": 0.02}
    random = mg.models.Precipitates(**sparse).generate(UNIT, seed=6)
    clusters = mg.models.Precipitates(
        placement="clustered", cluster_radius=0.06, cluster_size=8, **sparse
    ).generate(UNIT, seed=6)
    assert clusters.nearest()[0].mean() < 0.7 * random.nearest()[0].mean()
    rows = mg.models.Precipitates(placement="rows", spacing=0.1, axis=0, **common).generate(
        UNIT, seed=7
    )
    across = np.round(rows.bodies.centers[:, 1:], 9)
    n_rows = len(np.unique(across, axis=0))
    assert n_rows <= round(rows.n_bodies * 0.1) + 5
    bands = mg.models.Precipitates(
        placement="bands", spacing=0.25, band_width=0.08, axis=2, **common
    ).generate(UNIT, seed=8)
    z = np.mod(bands.bodies.centers[:, 2], 0.25)
    offset = np.min(z)
    assert np.all(np.mod(z - offset, 0.25) <= 0.08 + 1e-9)
    boolean = mg.models.Precipitates(placement="boolean", diameter=0.1, volume_fraction=0.2)
    th = boolean.theory(UNIT)
    assert th["volume_fraction"] == pytest.approx(1 - math.exp(-0.2))
    fractions = [boolean.generate(UNIT, seed=k).voxelize(shape=64).data.mean() for k in range(4)]
    assert np.mean(fractions) == pytest.approx(th["volume_fraction"], abs=0.015)


def test_the_law_of_lifshitz_slyozov_and_wagner():
    """The density of the LSW law sums to 1, its mean is 1 and its largest value 3/2; drawn
    sizes follow it; its moments scale with its mean."""
    assert quad(_lsw_density, 0, 1.5, limit=200)[0] == pytest.approx(1.0, abs=1e-9)
    assert quad(lambda u: u * _lsw_density(u), 0, 1.5, limit=200)[0] == pytest.approx(1.0)
    law = mg.distributions.distribution_from_config({"type": "lsw", "mean": 2.0})
    assert isinstance(law, LSW) and law.upper() == 3.0
    assert law.mean() == pytest.approx(2.0, rel=1e-9)
    m3 = quad(lambda u: u**3 * _lsw_density(u), 0, 1.5, limit=200)[0]
    assert law.moment(3) == pytest.approx(8.0 * m3, rel=1e-6)
    x = law.sample(np.random.default_rng(0), 50_000)
    assert ks_statistic(x, law) < 0.01
    assert law.scaled(0.5).mean() == pytest.approx(1.0)
    s = mg.models.Precipitates(
        diameter={"type": "lsw", "mean": 0.06}, volume_fraction=0.05
    ).generate(UNIT, seed=9)
    d = np.cbrt(6 * s.bodies.volumes() / math.pi)
    assert d.max() <= 0.09 + 1e-12


def test_windows_configurations_and_errors():
    """A window that is not periodic holds the precipitates that meet it, at the fraction;
    a configuration builds the model; wrong parameters are explicit."""
    model = mg.models.Precipitates(shape="cube", diameter=0.1, volume_fraction=0.2)
    s = model.generate(mg.Domain.cube(1.0, periodic=False), seed=3)
    assert s.voxelize(shape=96).data.mean() == pytest.approx(0.2, abs=0.02)
    assert np.all(
        mg.Domain.cube(1.0, periodic=False).distance_to_box(s.bodies.centers)
        <= s.bodies.body_radii()
    )
    cfg = {
        "type": "precipitates",
        "shape": "lens",
        "aspect_ratio": 0.2,
        "diameter": {"type": "lsw", "mean": 0.05},
        "volume_fraction": 0.02,
        "orientation": "{111}",
        "crystal": [0, 0, 0],
    }
    m = mg.models.model_from_config(cfg)
    assert m.to_config()["diameter"] == {"type": "lsw", "mean": 0.05}
    assert m.generate(UNIT, seed=1).n_bodies > 0
    with pytest.raises(ValueError, match="exactly one"):
        mg.models.Precipitates(volume_fraction=0.1, number=10)
    with pytest.raises(ValueError, match="orientation"):
        mg.models.Precipitates(volume_fraction=0.1, orientation="{11}")
    with pytest.raises(ValueError, match="band_width"):
        mg.models.Precipitates(volume_fraction=0.1, placement="bands", spacing=0.2)
    with pytest.raises(ValueError, match="shape"):
        mg.models.Precipitates(volume_fraction=0.1, shape="star")
    with pytest.raises(ValueError, match="needle"):
        mg.models.Precipitates(volume_fraction=0.1, shape="needle", aspect_ratio=0.5)
