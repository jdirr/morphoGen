"""Dense packings of spheres by the force-biased algorithm of Mościński and Bargieł, as
given by Bezrukov, Bargieł & Stoyan (2002): the algorithm, its packings against the
paper, the hard-core spheres and the Laguerre germs it packs, the laws of the sizes of
Redenbach (2009) and the exact statistics of the cells of tessellations."""

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

import morphogen as mg
from morphogen import theory
from morphogen.distributions import (
    Gamma,
    LogNormal,
    RadiusOfVolume,
    distribution_from_config,
)
from morphogen.models.hardcore import (
    FORCE_BIASED_CONTRACTION,
    contact_numbers,
    force_biased_packing,
    pushed_packing,
)
from morphogen.models.tessellation import Tessellation

CUBE = mg.Domain.cube(1.0, periodic=True)


def _gaps(centers, radii, box):
    """The gaps between the surfaces of the neighbouring spheres (periodic box)."""
    box = np.asarray(box, dtype=float)
    tree = cKDTree(np.mod(centers, box), boxsize=box)
    pairs = tree.query_pairs(3.0 * radii.max(), output_type="ndarray")
    d = centers[pairs[:, 0]] - centers[pairs[:, 1]]
    d -= box * np.round(d / box)
    return np.linalg.norm(d, axis=1) - radii[pairs[:, 0]] - radii[pairs[:, 1]]


def _equal(n, fraction=0.5):
    """``n`` spheres of radius 1/2 and the side of the cube they fill to ``fraction``."""
    return np.full(n, 0.5), (n * math.pi / 6.0 / fraction) ** (1.0 / 3.0)


def test_packings_of_the_algorithm():
    """No overlap and one contact at the end; the radii in proportion to the given ones;
    the fraction of the packed spheres; the same packing for the same seed; a target
    reached exactly when below where the spheres jam; the errors."""
    rng = np.random.default_rng(0)
    radii = rng.uniform(0.3, 0.6, 400)
    side = (4.0 / 3.0 * math.pi * np.sum(radii**3) / 0.4) ** (1.0 / 3.0)
    box = np.full(3, side)
    pk = force_biased_packing(radii, box, np.random.default_rng(1), nominal=1.0)
    gaps = _gaps(pk.positions, pk.radii, box)
    assert gaps.min() == pytest.approx(0.0, abs=1e-9)  # the closest pair in contact
    assert np.allclose(pk.radii / radii, pk.factor)
    assert pk.fraction == pytest.approx(4 / 3 * math.pi * np.sum(pk.radii**3) / side**3)
    assert 0.62 < pk.fraction < 0.70 and pk.reached and pk.steps > 100
    assert np.all((pk.positions >= 0) & (pk.positions < side))
    again = force_biased_packing(radii, box, np.random.default_rng(1), nominal=1.0)
    assert np.array_equal(again.positions, pk.positions)
    target = force_biased_packing(radii, box, np.random.default_rng(1), nominal=1.0, target=0.5)
    assert target.reached and target.fraction >= 0.5 and target.steps < pk.steps
    assert _gaps(target.positions, radii * (0.5 / 0.4) ** (1 / 3), box).min() >= -1e-12
    stuck = force_biased_packing(radii, box, np.random.default_rng(1), nominal=1.0, target=0.75)
    assert not stuck.reached and stuck.fraction < 0.75
    light = force_biased_packing(radii, box, np.random.default_rng(1))  # nominal: the given
    assert light.fraction == pytest.approx(0.4, rel=0.02) and light.fraction <= 0.4
    with pytest.raises(ValueError, match="nominal"):
        force_biased_packing(radii, box, rng, nominal=2.5)
    with pytest.raises(ValueError, match="target"):
        force_biased_packing(radii, box, rng, nominal=0.5, target=0.6)
    with pytest.raises(ValueError, match="largest outer"):
        force_biased_packing([0.5, 3.0], np.full(3, 8.0), rng, nominal=1.0)
    with pytest.raises(RuntimeError, match="no packing"):
        force_biased_packing(radii, box, rng, nominal=1.0, max_steps=10)
    empty = force_biased_packing(np.zeros(0), box, rng)
    assert empty.positions.shape == (0, 3)


def test_the_contraction_and_the_scale_of_the_forces():
    """Bezrukov et al. (2002, Fig. 3): what sets the density is the product ``ρ τ`` (their
    curves 2 and 3 coincide); equal spheres from a nominal fraction of 1 jam at 0.633 for
    ``ρ τ = 1920`` (the paper: 0.636) and 0.629 for 960 (0.631), after some 900 steps (a
    thousand iterations for a porosity of 0.36 in the paper)."""
    radii, side = _equal(1000)
    box = np.full(3, side)
    fractions = {}
    for tau, rho in ((3200, 0.6), (6400, 0.3), (3200, 0.3)):
        pk = force_biased_packing(radii, box, np.random.default_rng(2), nominal=1.0,
                                  scaling=rho, contraction=tau)  # fmt: skip
        fractions[(tau, rho)] = pk.fraction
        assert pk.steps < 2000
    assert fractions[(3200, 0.6)] == pytest.approx(fractions[(6400, 0.3)], abs=0.002)
    assert fractions[(3200, 0.6)] == pytest.approx(0.636, abs=0.006)
    assert fractions[(3200, 0.3)] == pytest.approx(0.631, abs=0.006)
    assert fractions[(3200, 0.3)] < fractions[(3200, 0.6)]


@pytest.mark.slow
def test_dense_packings_against_the_paper():
    """Slower contractions pack denser: 0.650 for ``ρ τ = 61 200`` (Fig. 3, curve 1:
    0.649) in some 27 000 steps, with 6.6 contacts per sphere for gaps below 1 % of the
    diameter (their porosity 0.349 after 2·10⁴ iterations: 6.70); lognormal diameters of
    geometric standard deviation 1.4: 0.660 and 0.649 for curves 3 and 4 (0.660, 0.651)."""
    radii, side = _equal(1000)
    box = np.full(3, side)
    pk = force_biased_packing(radii, box, np.random.default_rng(2), nominal=1.0,
                              scaling=0.6, contraction=102_000)  # fmt: skip
    assert pk.fraction == pytest.approx(0.649, abs=0.006)
    contacts = contact_numbers(pk.positions, pk.radii, box, 0.01 * 2 * pk.radii.mean())
    assert contacts.mean() == pytest.approx(6.7, abs=0.4)
    rng = np.random.default_rng(5)
    radii = 0.15 * np.exp(math.log(1.4) * rng.standard_normal(1000))
    side = (4.0 / 3.0 * math.pi * np.sum(radii**3) / 0.5) ** (1.0 / 3.0)
    for rho, paper in ((0.6, 0.660), (0.3, 0.651)):
        pk = force_biased_packing(radii, np.full(3, side), np.random.default_rng(7),
                                  nominal=1.0, scaling=rho, contraction=3200)  # fmt: skip
        assert pk.fraction == pytest.approx(paper, abs=0.006)


def test_contact_numbers():
    """The six neighbours of the spheres of a simple cubic lattice, in contact or within
    the tolerance, and none beyond it."""
    g = np.arange(4) + 0.5
    centers = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    box = np.full(3, 4.0)
    assert np.all(contact_numbers(centers, np.full(64, 0.5), box, 0.0) == 6)
    assert np.all(contact_numbers(centers, np.full(64, 0.49), box, 0.021) == 6)
    assert np.all(contact_numbers(centers, np.full(64, 0.49), box, 0.019) == 0)
    assert len(contact_numbers(np.zeros((0, 3)), np.zeros(0), box, 0.1)) == 0
    with pytest.raises(ValueError, match="box"):
        contact_numbers(centers, np.full(64, 0.5), np.full(3, 1.9), 0.0)


def test_hardcore_and_penetrable_spheres():
    """``method: force_biased``: the exact fraction without overlap beyond random
    sequential addition, polydisperse spheres, windows of other domains, the minimal gap,
    the cores of penetrable spheres; jamming beyond reach."""
    for fraction in (0.3, 0.6):
        model = mg.models.HardcoreSpheres(radius=0.06, volume_fraction=fraction,
                                          method="force_biased")  # fmt: skip
        s = model.generate(CUBE, seed=0).spheres
        assert _gaps(s.centers, s.radii, np.ones(3)).min() > -1e-12
        assert 4 / 3 * math.pi * np.sum(s.radii**3) == pytest.approx(fraction, abs=0.002)
    assert model.theory()["jamming_fraction_equal_spheres"] == theory.MRJ_FRACTION
    poly = mg.models.HardcoreSpheres(radius={"type": "lognormal", "mean": 0.05, "std": 0.01},
                                     volume_fraction=0.62, method="force_biased")  # fmt: skip
    s = poly.generate(CUBE, seed=3).spheres
    assert _gaps(s.centers, s.radii, np.ones(3)).min() > -1e-12
    window = mg.models.HardcoreSpheres(radius=0.06, volume_fraction=0.55, method="force_biased")
    image = window.generate(mg.Domain.cube(0.6, periodic=False), seed=4).voxelize((48,) * 3)
    assert image.data.mean() == pytest.approx(0.55, abs=0.03)
    spaced = mg.models.HardcoreSpheres(radius=0.06, volume_fraction=0.45, min_gap=0.01,
                                       method="force_biased").generate(CUBE, seed=1)  # fmt: skip
    assert _gaps(spaced.spheres.centers, spaced.spheres.radii, np.ones(3)).min() > 0.01 - 1e-12
    cores = mg.models.PenetrableSpheres(radius=0.05, impenetrability=0.95, reduced_density=0.55,
                                        method="force_biased")  # fmt: skip
    s = cores.generate(CUBE, seed=2).spheres
    assert _gaps(s.centers, 0.95 * s.radii, np.ones(3)).min() > -1e-12
    radii, _ = _equal(300)
    with pytest.raises(RuntimeError, match="jammed"):
        pushed_packing(radii, np.full(3, (300 * math.pi / 6 / 0.7) ** (1 / 3)),
                       np.random.default_rng(0), FORCE_BIASED_CONTRACTION)  # fmt: skip
    with pytest.raises(ValueError, match="contraction"):
        mg.models.HardcoreSpheres(radius=0.1, volume_fraction=0.3, method="force_biased",
                                  contraction=0.0)  # fmt: skip


def test_laguerre_germs_of_dense_packings():
    """Packed germs by the three methods: the weights the squares of the radii, packed to
    the fraction; force-biased germs beyond the reach of random sequential addition;
    cells more regular than the Poisson-Voronoi cells (fewer faces)."""
    for method, fraction in (("lubachevsky_stillinger", 0.55), ("force_biased", 0.6)):
        model = mg.models.Laguerre(
            n_cells=300,
            germs="packing",
            packing_method=method,
            packing_fraction=fraction,
            radius=LogNormal(1.0, 0.1),
        )
        tess = model.generate(CUBE, seed=1)
        r = np.sqrt(tess.weights)
        assert 4 / 3 * math.pi * np.sum(r**3) == pytest.approx(fraction)
        assert _gaps(tess.germs, r, np.ones(3)).min() > -1e-12
        assert tess.cell_statistics()["faces"].mean() < 14.6
    with pytest.raises(ValueError, match="packing_method"):
        mg.models.Laguerre(n_cells=10, germs="packing", packing_method="sedimentation")
    with pytest.raises(ValueError, match="packing_fraction"):
        mg.models.Laguerre(n_cells=10, germs="packing", packing_fraction=0.65)
    mg.models.Laguerre(n_cells=10, germs="packing", packing_method="force_biased",
                       packing_fraction=0.65)  # fmt: skip


def test_laws_of_the_volumes():
    """The gamma law and the radius of a sphere of random volume: moments of any order,
    draws, the distribution function, the scale and the configuration."""
    rng = np.random.default_rng(0)
    g = Gamma(2.0, 1.0)
    x = g.sample(rng, 200_000)
    assert g.mean() == pytest.approx(2.0) and g.std() == pytest.approx(1.0)
    assert np.mean(x**1.5) == pytest.approx(g.moment(1.5), rel=0.01)
    assert g.cdf(g.median()) == pytest.approx(0.5, abs=0.01)
    assert g.scaled(3.0) == Gamma(6.0, 3.0)
    for volume in (LogNormal(1.0, 2.0), Gamma(1.0, 2.0)):
        r = RadiusOfVolume(volume)
        assert r.moment(3) == pytest.approx(3.0 / (4.0 * math.pi))  # E[V] = 1
        y = r.sample(rng, 400_000)
        assert np.mean(y) == pytest.approx(r.mean(), rel=0.01)
        assert r.cdf(r.median()) == pytest.approx(0.5, abs=0.01)
        assert r.scaled(2.0).moment(3) == pytest.approx(8.0 * r.moment(3))
        assert distribution_from_config(r.to_config()) == r
        assert r.upper() >= np.max(y)
    cfg = {"type": "radius_of_volume", "volume": {"type": "gamma", "mean": 1.0, "std": 0.2}}
    assert distribution_from_config(cfg) == RadiusOfVolume(Gamma(1.0, 0.2))
    with pytest.raises(ValueError, match="volume"):
        distribution_from_config({"type": "radius_of_volume"})


def test_exact_statistics_of_cells():
    """The cells of lattices, exactly: a cube (one germ), the truncated octahedra of the
    bcc lattice (14 faces, 24 vertices, a mean width of three edges), the rhombic
    dodecahedra of the fcc lattice (12 rhombi, a mean width of twice their edge); the
    relations of normal tessellations; the cells inside a box that is not periodic."""
    cube = Tessellation(CUBE, [[0.3, 0.6, 0.2]]).cell_statistics()
    assert cube["volume"][0] == pytest.approx(1.0) and cube["area"][0] == pytest.approx(6.0)
    assert cube["mean_width"][0] == pytest.approx(1.5) and cube["faces"][0] == 6
    assert cube["vertices"][0] == 8 and cube["edges"][0] == 12
    assert list(cube["face_edges"]) == [4] * 6
    bcc = Tessellation(CUBE, [[0.1, 0.1, 0.1], [0.6, 0.6, 0.6]]).cell_statistics()
    a = (0.5 / (8.0 * math.sqrt(2.0))) ** (1.0 / 3.0)  # edge of the truncated octahedra
    assert np.allclose(bcc["volume"], 0.5) and np.all(bcc["faces"] == 14)
    assert np.all(bcc["vertices"] == 24) and np.all(bcc["edges"] == 36)
    assert np.allclose(bcc["area"], (6.0 + 12.0 * math.sqrt(3.0)) * a**2)
    assert np.allclose(bcc["mean_width"], 3.0 * a) and np.allclose(bcc["edge_length"], 36 * a)
    assert sorted(set(bcc["face_edges"].tolist())) == [4, 6] and len(bcc["face_edges"]) == 28
    fcc_germs = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
    fcc = Tessellation(CUBE, np.array(fcc_germs) + 0.05).cell_statistics()
    edge = math.sqrt(3.0) / 4.0
    assert np.allclose(fcc["volume"], 0.25) and np.all(fcc["faces"] == 12)
    assert np.all(fcc["vertices"] == 14) and np.allclose(fcc["mean_width"], 2.0 * edge)
    radius = {"type": "uniform", "low": 0.02, "high": 0.06}
    st = mg.models.Laguerre(n_cells=200, radius=radius).generate(CUBE, seed=3).cell_statistics()
    nv, inside = st["cell_intensity"], st["inside"]
    assert np.nansum(st["volume"]) == pytest.approx(1.0) and nv == inside.sum()
    faces = st["faces"][inside]
    assert faces.mean() == pytest.approx(2.0 * (st["vertex_intensity"] + nv) / nv)
    assert np.nanmean(st["mean_width"]) == pytest.approx(st["edge_density"] / (4.0 * nv))
    assert np.nanmean(st["area"]) == pytest.approx(2.0 * st["surface_density"] / nv)
    assert len(st["face_edges"]) == st["faces"].sum()
    window = mg.models.Voronoi(intensity=400.0).generate(
        mg.Domain.cube(1.0, periodic=False), seed=2
    )
    ws = window.cell_statistics()
    inside = ws["inside"]
    assert 0 < inside.sum() < len(inside) and np.all(np.isnan(ws["volume"][~inside]))
    assert np.all(ws["faces"][~inside] == 0) and "cell_intensity" not in ws


@pytest.mark.slow
def test_poisson_voronoi_cells():
    """The cells of 3000 Poisson germs against the moments of the Poisson-Voronoi
    tessellation (Meijering 1953; Kumar et al. 1992): faces 15.535 ± 3.335, edges per
    face 5.228 ± 1.576, vertices 27.07, area 5.821, mean width 1.458 (unit intensity)."""
    st = mg.models.Voronoi(n_cells=3000).generate(CUBE, seed=1).cell_statistics()
    unit = (1.0 / 3000) ** (1.0 / 3.0)
    assert st["faces"].mean() == pytest.approx(15.535, abs=0.15)
    assert st["faces"].std() == pytest.approx(3.335, abs=0.15)
    assert st["face_edges"].mean() == pytest.approx(5.228, abs=0.03)
    assert st["face_edges"].std() == pytest.approx(1.576, abs=0.03)
    assert st["vertices"].mean() == pytest.approx(27.07, abs=0.3)
    assert np.mean(st["area"]) / unit**2 == pytest.approx(5.821, rel=0.01)
    assert np.mean(st["mean_width"]) / unit == pytest.approx(1.458, rel=0.005)
