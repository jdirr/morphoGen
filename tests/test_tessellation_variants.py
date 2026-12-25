"""The tessellations of Jeulin (2021), ch. 7–8, beyond the STIT, Cauwe and geodesic ones:
Laguerre cells of the L^p metrics and growth speeds set by the birth (§7.4.2), the opening
size distributions of Poisson polyhedra and of Cauwe cells (§7.6.5, p. 252), the STIT
started from an initial tessellation and the modified STITs of León et al. (2020)
(Remark 7.2), the random trees of the divisions of a STIT, the hierarchical mosaic
(§8.9.3) and concrete of Poisson polyhedra (§7.7)."""

import math
from dataclasses import replace

import numpy as np
import pytest

import morphogen as mg
from morphogen.models import concrete, model_from_config
from morphogen.models import geodesic as G
from morphogen.models.concrete import Concrete, inradius
from morphogen.models.hierarchical_mosaic import HierarchicalMosaic
from morphogen.models.poisson_mosaic import opening_survival
from morphogen.models.polyhedra import _facets, typical_poisson_polyhedron
from morphogen.models.stit import Cell, StitTessellation, StitTree
from morphogen.orientations import uniform_unit_vectors


def test_laguerre_and_growth_speeds_of_the_lp_metrics():
    """The labels of Laguerre germs (d_p^p - R^p) and of Johnson-Mehl germs growing at the
    speeds of their births (Eq. 7.7, among the germs born outside the grains), against
    the brute-force arg-min."""
    dom = mg.Domain.cube(6.0, periodic=False)
    rng = np.random.default_rng(1)
    m = model_from_config(
        {
            "type": "geodesic_voronoi",
            "metric": "lp",
            "p": 3.0,
            "intensity": 0.15,
            "cell_size": 0.5,
            "radius": {"type": "uniform", "low": 0.3, "high": 1.5},
        }
    )
    window, grid, _ = m._lattice(dom)
    germs = m._germs(rng, window, dom)
    pts = grid.center_points()
    radii = rng.uniform(0.3, 1.5, len(germs))
    labels = m._lp_labels(germs, None, grid, False, None, radii).reshape(-1)
    power = (np.abs(pts[:, None, :] - germs[None, :, :]) ** 3).sum(-1) - radii[None, :] ** 3
    assert np.array_equal(labels, np.argmin(power, axis=1))
    delays = rng.uniform(0.0, 2.0, len(germs))
    speeds = (1.0 + delays / 2.0) ** 2.0
    labels = m._lp_labels(germs, delays, grid, False, speeds, None).reshape(-1)
    alive = G._born(germs, delays, speeds, 3.0)
    d = (np.abs(pts[:, None, :] - germs[None, alive, :]) ** 3).sum(-1) ** (1.0 / 3.0)
    assert np.array_equal(labels, alive[np.argmin(d / speeds[alive] + delays[alive], axis=1)])
    assert len(alive) < len(germs)  # some germs fall in a grain before their birth
    for metric in ("lp", "speed"):
        model = model_from_config(
            {
                "type": "geodesic_voronoi",
                "metric": metric,
                "delay": 2.0,
                "growth_exponent": 2.0,
                "intensity": 0.15,
                "cell_size": 0.5,
            }
        )
        assert len(np.unique(model.generate(dom, seed=2).cell_labels)) > 1
    with pytest.raises(ValueError, match="growth_exponent"):
        model_from_config({"type": "geodesic_voronoi", "intensity": 1.0, "growth_exponent": 1.0})
    with pytest.raises(ValueError, match="radius"):
        model_from_config(
            {
                "type": "geodesic_voronoi",
                "intensity": 1.0,
                "metric": "lp",
                "p": float("inf"),
                "radius": 1.0,
            }
        )


def test_the_opening_size_distribution_of_poisson_polyhedra():
    """Eq. 7.34 on exact typical Poisson polyhedra: the volume of each kept by the opening by
    a ball, ``V(P ⊖ B ⊕ B)`` by Steiner's formula on the inner parallel body, against the
    corrected Eq. 7.35; the book's π⁴/6 falls far below. The line and the plane."""
    rng = np.random.default_rng(3)
    radii = np.array([0.2, 0.4])
    kept, total = np.zeros(2), 0.0
    for _ in range(500):
        p = typical_poisson_polyhedron(rng, 1.0)
        n, d = _facets(p)
        lo, hi = p.min(axis=0) - 1.0, p.max(axis=0) + 1.0

        def body(shift, n=n, d=d, lo=lo, hi=hi):
            cell = Cell.box(lo, hi)
            for nn, dd in zip(n, d, strict=True):
                cell = cell.clip(nn, dd - shift, 0)
                if cell is None:
                    return None
            return cell

        total += body(0.0).volume_area()[0]
        for i, r in enumerate(radii):
            c = body(r)
            if c is not None:
                v, s = c.volume_area()
                kept[i] += v + s * r + 2 * math.pi * c.mean_width() * r * r + 4 * math.pi / 3 * r**3
    exact = kept / total
    theory = opening_survival(radii, 2.0, 3)
    book = (1 + 4 * radii + math.pi**2 / 6 * radii**2 + 2 * math.pi**2 / 9 * radii**3) * np.exp(
        -4 * radii
    )
    assert exact == pytest.approx(theory, abs=0.04)
    assert np.all(exact > book + 0.04)
    assert opening_survival(0.0, 2.0, 3) == pytest.approx(1.0)
    lam = 1.3
    assert opening_survival(0.7, 2 * lam, 1) == pytest.approx(
        (1 + lam * 0.7) * math.exp(-lam * 0.7)
    )
    la = math.pi / 4 * 2.0
    assert opening_survival(0.5, 2.0, 2) == pytest.approx((1 + la * 0.5) ** 2 * math.exp(-la))
    stit = StitTessellation(surface_density=2.0)
    assert stit.opening_distribution(radii) == pytest.approx(1 - theory)
    started = StitTessellation(surface_density=1.0, initial="poisson", initial_density=1.0)
    assert started.opening_distribution(radii) == pytest.approx(1 - theory)
    with pytest.raises(NotImplementedError):
        StitTessellation(surface_density=2.0, division="gaussian").opening_distribution(radii)


def test_the_opening_of_cauwe_sections():
    """Without doublets the planar formula of Poisson lines; the spacing of a section a law
    (from the atom 1 - p at 0 to 1)."""
    plain = model_from_config(
        {"type": "cauwe_tessellation", "surface_density": 2.0, "doublets": 0.0}
    )
    r = np.array([0.2, 0.6, 1.0])
    assert plain.opening_distribution(r) == pytest.approx(1 - opening_survival(r, 2.0, 2), abs=1e-4)
    cauwe = model_from_config(
        {
            "type": "cauwe_tessellation",
            "surface_density": 2.0,
            "doublets": 0.5,
            "spacing": {"type": "uniform", "low": 0.0, "high": 0.8},
        }
    )
    f = cauwe.section_spacing(np.array([0.0, 0.5, 100.0]))
    assert f[0] == pytest.approx(0.5, abs=1e-3) and f[2] == pytest.approx(1.0, abs=1e-3)
    assert f[0] <= f[1] <= f[2]
    with pytest.raises(NotImplementedError):
        cauwe.opening_distribution(r, 3)


@pytest.mark.slow
def test_the_opening_of_sections_against_realizations():
    """Plane sections of 3D realizations (pixels of 0.01): each cell opened by discs, the
    area kept in the middle of the section (the cells there are whole), over 30 of them."""
    from scipy import ndimage

    from morphogen.domain import Grid

    def kept(lab, radii, h, region):
        counts, total = np.zeros(len(radii)), 0
        lab = np.unique(lab, return_inverse=True)[1].reshape(lab.shape)
        for k, sl in enumerate(ndimage.find_objects(lab + 1)):
            if sl is None:
                continue
            sp = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
            m = lab[sp] == k
            reg = region[sp] & m
            if not reg.any():
                continue
            m, reg = np.pad(m, 1), np.pad(reg, 1)
            dist = ndimage.distance_transform_edt(m, sampling=h) - 0.5 * h
            total += reg.sum()
            for i, r in enumerate(radii):
                c = dist >= r
                if c.any():
                    reach = ndimage.distance_transform_edt(~c, sampling=h)
                    counts[i] += (reg & (reach <= r + 1e-9)).sum()
        return counts / total

    radii = np.array([0.2, 0.4, 0.6])
    for cfg in (
        {"type": "poisson_mosaic", "surface_density": 2.0},
        {
            "type": "cauwe_tessellation",
            "surface_density": 2.0,
            "spacing": {"type": "uniform", "low": 0.0, "high": 0.8},
        },
    ):
        model = model_from_config(cfg)
        dom = mg.Domain.cube(12.0, periodic=False)
        out = []
        for seed in range(30):
            lab = np.asarray(
                model.generate(dom, seed=seed).labels(grid=Grid(dom, (1200, 1200, 1))).data
            )
            region = np.zeros((1200, 1200), bool)
            region[300:900, 300:900] = True
            out.append(kept(lab[:, :, 0], radii, 0.01, region))
        measured = np.mean(out, axis=0)
        # Matheron's formula for Cauwe sections (exact on a line) lies 0.03 to 0.06 above
        # these openings at r >= 0.4, the Poisson polygons within 0.02
        tol = 0.03 if cfg["type"] == "poisson_mosaic" else 0.08
        assert measured == pytest.approx(1 - model.opening_distribution(radii, 2), abs=tol)


def _same_cell(model, hs, n=8, pairs=3000):
    rng = np.random.default_rng(0)
    dom = mg.Domain.cube(8.0, periodic=False)
    out = {h: [] for h in hs}
    for s in range(n):
        st = model.generate(dom, seed=s)
        a = 2.0 + 4.0 * rng.random((pairs, 3))
        u = uniform_unit_vectors(rng, pairs)
        for h in hs:
            out[h].append(np.mean(st.cells_at(a) == st.cells_at(a + h * u)))
    return np.array([np.mean(out[h]) for h in hs])


def test_stit_started_from_a_tessellation_and_modified():
    """Remark 7.2: started from Poisson planes or a STIT of density γ0, a set lies in one
    cell with the probability exp(-(γ0 + γ) b(K)); from a STIT, the STIT of the summed
    density (stability under iteration). The lives by volume add N_V V cells on average;
    a Gaussian division gives more regular cells (León et al. 2020)."""
    hs = [0.5, 1.0]
    for initial in ("poisson", "stit"):
        model = StitTessellation(surface_density=1.0, initial=initial, initial_density=1.0)
        # the plain STIT scatters as much: 0.395 against 0.368 at h = 1 on these seeds
        assert _same_cell(model, hs, n=16) == pytest.approx(np.exp(-np.array(hs)), abs=0.04)
    model = StitTessellation(surface_density=1.0, initial="stit", initial_density=1.0)
    assert model.theory(mg.Domain.cube(8.0, periodic=False))["node_intensity"] == pytest.approx(
        StitTessellation(surface_density=2.0).theory(mg.Domain.cube(8.0, periodic=False))[
            "node_intensity"
        ]
    )
    dom = mg.Domain.cube(8.0, periodic=False)
    volume = StitTessellation(surface_density=2.0, lifetime="volume")
    counts = [volume.generate(dom, seed=s).n_cells for s in range(10)]
    expected = volume.expected_count(dom)
    assert np.mean(counts) == pytest.approx(expected, abs=4.0 * math.sqrt(expected / 10))
    assert "node_intensity" not in volume.theory(dom)

    def cv(model):
        v = np.array(
            [c.volume_area()[0] for s in range(3) for c in model.generate(dom, seed=s).cells]
        )
        return v.std() / v.mean()

    assert cv(StitTessellation(surface_density=2.0, division="gaussian", spread=0.1)) < 0.75 * cv(
        StitTessellation(surface_density=2.0)
    )
    with pytest.raises(ValueError, match="initial_density"):
        StitTessellation(surface_density=1.0, initial="poisson")
    with pytest.raises(ValueError, match="division"):
        StitTessellation(surface_density=1.0, division="normal")


def test_the_tree_of_the_divisions_of_a_stit():
    """Each division adds two branches; each node lies in its parent's cell (the branch with
    it, the cell being convex)."""
    model = StitTree(surface_density=1.5)
    dom = mg.Domain.cube(8.0, periodic=False)
    t = model.tree(dom, np.random.default_rng(2))
    k = np.flatnonzero(t["parent"] >= 0)
    assert len(k) == 2 * (t["leaves"] - 1)
    for c in k:
        cell = t["cells"][t["parent"][c]]
        assert np.all(cell.normals @ t["points"][c] <= cell.offsets + 1e-9)
    assert np.all(t["generation"][k] == t["generation"][t["parent"][k]] + 1)
    micro = model.generate(dom, seed=1)
    assert micro.metadata["summary"]["branches"] == 2 * (micro.metadata["summary"]["leaves"] - 1)
    th = model.theory(dom)
    assert th["expected_branches"] == pytest.approx(2.0 * (th["expected_leaves"] - 1.0))
    with pytest.raises(ValueError):
        model.generate(mg.Domain.cube(8.0, periodic=True))


@pytest.mark.slow
def test_the_hierarchical_mosaic_against_realizations():
    """The fraction and the covariance p² + r1(h)(E C_θ(h) - p²) (Eq. 8.52) of the
    realizations of a STIT of Boolean spheres of random fractions."""
    model = HierarchicalMosaic(tessellation=StitTessellation(surface_density=0.8))
    dom = mg.Domain.cube(8.0, periodic=False)
    hs = np.array([0.5, 1.0, 2.0])
    fr, cov = [], []
    for seed in range(24):
        x = model.generate(dom, seed=seed).voxelize(shape=64).data.astype(float)
        fr.append(x.mean())
        steps = np.round(hs / (8.0 / 64)).astype(int)
        cov.append([np.mean(x[: 64 - s] * x[s:]) for s in steps])
    assert np.mean(fr) == pytest.approx(model.theory()["volume_fraction"], abs=0.015)
    assert np.mean(cov, axis=0) == pytest.approx(model.covariance(hs), abs=0.015)


@pytest.mark.parametrize(
    "law", (mg.distributions.TruncatedNormal(0.4, 0.12), mg.distributions.LogNormal(0.3, 0.09))
)
def test_the_hierarchical_mosaic_of_a_law_beyond_the_fractions(law):
    """A law without an upper bound of the fraction of the cells: its values above 1, which the
    spheres of a cell refuse, are left out of the theory, not an error."""
    model = HierarchicalMosaic(tessellation=StitTessellation(surface_density=0.8), law=law)
    theory = model.theory()
    assert theory["volume_fraction"] == pytest.approx(law.moment(1), rel=2e-3)
    assert theory["mean_parameter"] == pytest.approx(law.moment(1), rel=2e-3)
    assert float(model.covariance(0.0)) == pytest.approx(theory["volume_fraction"], rel=1e-9)
    beyond = mg.distributions.Uniform(1.5, 2.0)
    with pytest.raises(ValueError, match="volume_fraction"):
        replace(model, law=beyond).theory()


def test_concrete_of_poisson_polyhedra():
    """The classes sieved by the inscribed balls, their shares of the volume, the fraction of
    a periodic box, and the granulometry of the fit at the sieves (the shares)."""
    model = Concrete(volume_fraction=0.12, chord_intensities=(1.6, 1.0, 0.7), sieves=(0.35, 0.6))
    dom = mg.Domain.cube(8.0, periodic=True)
    micro = model.generate(dom, seed=4)
    b = micro.bodies
    rho = np.array([inradius(b.table.polyhedron(k)[0])[1] for k in range(len(b.centers))])
    summary = micro.metadata["summary"]
    counts = [np.sum(rho < 0.35), np.sum((rho >= 0.35) & (rho < 0.6)), np.sum(rho >= 0.6)]
    assert counts == [summary["class_0"], summary["class_1"], summary["class_2"]]
    assert summary["aggregate_fraction"] == pytest.approx(0.12, abs=0.02)
    assert micro.voxelize(shape=48).data.mean() == pytest.approx(0.12, abs=0.02)
    assert model.granulometry(np.array([0.35, 0.6])) == pytest.approx([0.41, 0.58])
    with pytest.raises(ValueError, match="shares"):
        Concrete(shares=(0.5, 0.5))


def _cubes(monkeypatch, radius):
    """Concretes of cubes in place of the Poisson polyhedra: the ``k``-th draw has an inscribed ball
    of ``radius(k)``. Returns the list of their radii, one for each draw."""
    ball = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
    drawn = []

    def draw(rng, lam):
        drawn.append(radius(len(drawn) + 1))
        return drawn[-1] * ball

    monkeypatch.setattr(concrete, "typical_poisson_polyhedron", draw)
    monkeypatch.setattr(concrete, "_inradius", lambda v, unit: (np.zeros(3), float(v.max())))
    return drawn


COARSE = Concrete(volume_fraction=0.1, chord_intensities=(1.4, 0.9), shares=(0.0, 1.0),
                  sieves=(0.45,))  # fmt: skip


@pytest.mark.parametrize(("radius", "side", "draws", "told"), [
    (0.8, 3.0, 60_000, r"60000 of the 60000 polyhedra of class 1 are larger than a quarter of the "
                       r"shortest side of the periodic box \(3\); lengthen it"),
    (0.3, 3.0, 60_000, "class 1 yields too few polyhedra between its sieves"),
    (0.8, 1.8, 0, r"the sieve of class 1 \(0.45\) is not below a quarter of the shortest side of "
                  r"the periodic box \(1.8\); lengthen it or lower the sieve"),
])  # fmt: skip
def test_a_concrete_that_its_box_or_its_sieves_refuse(
    monkeypatch, caplog, radius, side, draws, told
):
    """It says so once the pace of its draws shows that they would not do, or without a draw where
    the ball of a polyhedron alone is too large (it drew 200,000 polyhedra, for ten minutes or
    more, then named the sieves whatever the reason); a warning comes before, after 20,000."""
    drawn = _cubes(monkeypatch, lambda k: radius)
    with caplog.at_level("WARNING", logger="morphogen"), pytest.raises(ValueError, match=told):
        COARSE.generate(mg.Domain((8.0, 8.0, side), periodic=True), seed=1)
    assert len(drawn) == draws
    assert [r.message[:40] for r in caplog.records] == (
        ["concrete: after 20000 draws of 200000 at"] if draws else [])  # fmt: skip


def test_a_concrete_whose_polyhedra_are_rare(monkeypatch):
    """A class is refused once 200,000 draws would not fill it, by what is known of their pace, not
    for the chance of the first ones: one that needs a single polyhedron waits for it, one that
    keeps a draw in 12,000 has the two that it needs, below its sieve as above it, one whose
    polyhedra come three times slower at first has its hundred, by 110,000 draws, and one whose
    volume is that of a few large polyhedra waits for them. Where hundreds are needed, one draw in
    5,000 is too few, and none in 20,000; one in 1,000 too, which takes them all to say. Nothing is
    drawn for a sieve that no polyhedron reaches."""
    drawn = _cubes(monkeypatch, lambda k: 0.5 if k == 150_000 else 0.3)
    micro = COARSE.generate(mg.Domain.cube(2.1, periodic=False), seed=1)
    assert len(drawn) == 150_000 and micro.metadata["summary"]["class_1"] == 1
    drawn = _cubes(monkeypatch, lambda k: 0.5 if k % 12_000 == 0 else 0.3)
    micro = COARSE.generate(mg.Domain.cube(2.5, periodic=False), seed=1)
    assert len(drawn) == 24_000 and micro.metadata["summary"]["class_1"] == 2
    drawn = _cubes(monkeypatch, lambda k: 0.3 if k % 12_000 == 0 else 0.5)
    fine = replace(COARSE, shares=(1.0, 0.0), sieves=(0.35,))
    micro = fine.generate(mg.Domain.cube(1.5, periodic=False), seed=1)
    assert len(drawn) == 24_000 and micro.metadata["summary"]["class_0"] == 2
    drawn = _cubes(monkeypatch,
                   lambda k: 0.5 if k % (3000 if k <= 15_000 else 1000) == 0 else 0.3)  # fmt: skip
    micro = COARSE.generate(mg.Domain.cube(10.0, periodic=False), seed=1)
    assert len(drawn) == 110_000 and micro.metadata["summary"]["class_1"] == 100
    late = (60_000, 100_000, 140_000)  # three cubes of a volume of 216 among those of one
    drawn = _cubes(monkeypatch, lambda k: 3.0 if k in late else 0.5 if k % 1000 == 0 else 0.3)
    polyhedra = COARSE._draw(np.random.default_rng(0), 1, 800.0, np.inf)
    assert len(drawn) == 155_000 and len(polyhedra) == 155  # 3 * 216 + 152
    for every, model, draws in ((5000, COARSE, 40_000), (10**6, COARSE, 20_000),
                                (1000, COARSE, 200_000),
                                (10**6, replace(COARSE, sieves=(5.0,)), 0)):  # fmt: skip
        drawn = _cubes(monkeypatch, lambda k, every=every: 0.5 if k % every == 0 else 0.3)
        with pytest.raises(ValueError, match="class 1 yields too few polyhedra"):
            model.generate(mg.Domain.cube(16.0, periodic=False), seed=1)
        assert len(drawn) == draws


def test_a_concrete_of_flakes_between_two_thin_sieves(monkeypatch):
    """The polyhedra between sieves a thousand times finer than they are long are flat: a hundred
    times the volume of a cube there. One draw in 1,000 fills the class, though the first 5,000 have
    none."""
    flake, cube = 0.5 * np.array([0.013, 0.013, 0.0022]), np.full(3, 0.5)
    ball = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
    drawn = []

    def draw(rng, lam):
        drawn.append(1)
        return ball * (flake if len(drawn) > 6000 and len(drawn) % 1000 == 0 else cube)

    monkeypatch.setattr(concrete, "typical_poisson_polyhedron", draw)
    monkeypatch.setattr(concrete, "_inradius",
                        lambda v, unit: (np.zeros(3), float(v.max(axis=0).min())))  # fmt: skip
    model = Concrete(volume_fraction=65.5 * 8.0 * float(np.prod(flake)), sieves=(1e-3, 1.25e-3),
                     chord_intensities=(1.0, 1.0, 1.0), shares=(0.0, 1.0, 0.0))  # fmt: skip
    micro = model.generate(mg.Domain.cube(1.0, periodic=False), seed=1)
    assert len(drawn) == 72_000 and micro.metadata["summary"]["class_1"] == 66
