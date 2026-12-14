"""Point processes of interacting points (Jeulin 2021, §5.7–5.8): the Strauss and hard-core
Gibbs processes against their limits and the saddlepoint approximation of their intensity,
the Gaussian determinantal process against its intensity and pair correlation, Poisson
points of a varying intensity, Cox germs, the spheres and the Voronoi cells on them, and the
Weibull law."""

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

import morphogen as mg
from morphogen.distributions import Weibull, distribution_from_config
from morphogen.kernels import point_processes as pp
from morphogen.models import model_from_config
from morphogen.models.germ_grain import GermGrainSpheres

BOX = np.array([8.0, 8.0, 8.0])


def test_strauss_between_poisson_and_the_hard_core():
    """``γ = 1``: Poisson of intensity ``β`` (mean and variance of the count); ``γ = 0``: no
    pair closer than ``R``; between, the intensity near the Poisson–saddlepoint
    approximation ``W(β G)/G`` (within 6 % at ``γ = 0.5``, 15 % at the hard core, where the
    approximation is known to overshoot)."""
    rng = np.random.default_rng(4)
    counts = [len(pp.strauss(rng, (0, 0, 0), BOX, 0.4, 1.0, 1.0)) for _ in range(30)]
    mean = 0.4 * BOX.prod()
    assert np.mean(counts) == pytest.approx(mean, rel=0.05)
    assert np.var(counts) == pytest.approx(mean, rel=0.5)
    for gamma, tol in ((0.5, 0.06), (0.0, 0.15)):
        pts = [pp.strauss(rng, (0, 0, 0), BOX, 0.5, gamma, 1.0) for _ in range(8)]
        lam = np.mean([len(p) for p in pts]) / BOX.prod()
        assert lam == pytest.approx(pp.strauss_intensity(0.5, gamma, 1.0), rel=tol)
    tree = cKDTree(pts[0], boxsize=BOX)
    assert tree.query(pts[0], k=2)[0][:, 1].min() >= 1.0  # the hard core
    g = pp.pair_correlation(np.vstack([pts[0]]), BOX, [1.0, 1.5, 2.5])
    assert g[0] > 0.9  # no attraction beyond the core
    assert pp.strauss_beta(pp.strauss_intensity(2.0, 0.3, 0.7), 0.3, 0.7) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="interaction"):
        pp.strauss(rng, (0, 0, 0), BOX, 1.0, 1.5, 1.0)


@pytest.mark.slow
def test_determinantal_intensity_and_pair_correlation():
    """The Gaussian determinantal process: the intensity ``ρ``, and the pairs within ``r``
    over ``n (n - 1) / |W|``, Ripley's ``K(r) = ∫ 4π s² g(s) ds`` of the pair correlation
    ``g(s) = 1 - exp(-2 s²/α²)``, over 20 realizations of a periodic box; no range above
    ``1/(√π ρ^{1/d})``."""
    rng = np.random.default_rng(5)
    rho, box = 0.5, np.array([6.0, 6.0, 6.0])
    alpha = 0.9 * pp.dpp_max_range(rho)
    radii = np.array([0.5, 1.0, 1.5]) * alpha
    counts, ks = [], []
    for _ in range(20):
        pts = pp.determinantal_gaussian(rng, (0, 0, 0), box, rho, alpha)
        n = len(pts)
        tree = cKDTree(np.mod(pts, box), boxsize=box)
        pairs = np.array([tree.count_neighbors(tree, r) - n for r in radii], dtype=float)
        counts.append(n)
        ks.append(pairs / (n * (n - 1) / box.prod()))
    assert np.mean(counts) == pytest.approx(rho * box.prod(), rel=0.04)
    expected = []
    for r in radii:
        s = np.linspace(0.0, r, 2001)
        expected.append(np.trapezoid(4.0 * math.pi * s * s * pp.dpp_pair_correlation(s, alpha), s))
    assert np.mean(ks, axis=0) == pytest.approx(expected, rel=0.12)
    poisson = 4.0 / 3.0 * math.pi * radii**3  # far more pairs without the repulsion
    assert np.all(np.mean(ks, axis=0)[:2] < 0.75 * poisson[:2])
    with pytest.raises(ValueError, match="range"):
        pp.determinantal_gaussian(rng, (0, 0, 0), box, rho, 1.1 * pp.dpp_max_range(rho))


def test_determinantal_intensity():
    """The Gaussian determinantal process holds ``ρ |W|`` points on average (3 boxes)."""
    rng = np.random.default_rng(8)
    box = np.array([5.0, 5.0, 5.0])
    alpha = 0.8 * pp.dpp_max_range(0.6)
    n = [len(pp.determinantal_gaussian(rng, (0, 0, 0), box, 0.6, alpha)) for _ in range(3)]
    assert np.mean(n) == pytest.approx(0.6 * box.prod(), rel=0.1)


def test_varying_and_cox_germs():
    """Poisson points of the intensity ``θ (1 + g (z - z_c)/H)``: the two halves hold ``θ V
    (1 ∓ g/2)/2``; Cox germs with no intensity outside lie in the directing phase."""
    rng = np.random.default_rng(6)
    m = GermGrainSpheres(radius=0.2, intensity=1.0, germs="gradient", gradient=0.8)
    domain = mg.Domain.cube(10.0, periodic=False)
    low = high = 0
    for seed in range(6):
        c = m.generate(domain, seed=seed).spheres.centers
        low += int(np.sum(c[:, 2] < 5.0))
        high += int(np.sum(c[:, 2] >= 5.0))
    assert high / low == pytest.approx(1.4 / 0.6, rel=0.12)
    directing = model_from_config({"type": "boolean_spheres", "radius": 1.2,
                                   "volume_fraction": 0.3})  # fmt: skip
    window = mg.Domain.cube(8.0, periodic=True)
    from morphogen.models.germ_grain import process_germs

    pts = process_germs("cox", rng, window, 2.0, directing=directing, seed=7)
    medium = directing.generate(window, 7)
    assert len(pts) > 50 and medium.contains(pts).all()


def test_spheres_and_cells_on_the_germs():
    """Spheres on Poisson germs: the Boolean model (its volume fraction); Voronoi cells of
    determinantal germs more regular than those of Poisson germs (the variance of their
    volumes below 0.8 of Poisson's 0.179); the Cox–Voronoi intensity from the directing
    fraction."""
    domain = mg.Domain.cube(8.0, periodic=True)
    m = GermGrainSpheres(radius=0.5, intensity=0.6, germs="poisson")
    img = np.mean([m.generate(domain, seed=s).voxelize(shape=(32, 32, 32)).data.mean()
                   for s in range(4)])  # fmt: skip
    assert img == pytest.approx(m.theory()["volume_fraction"], abs=0.02)
    cv2 = {}
    for germs in ("poisson", "determinantal"):
        v = model_from_config({"type": "voronoi", "germs": germs, "intensity": 0.5})
        volumes = []
        for s in range(2):
            labels = v.generate(domain, seed=s).labels(shape=(32, 32, 32)).data
            volumes.append(np.bincount(labels.ravel()))
        vol = np.concatenate([x[x > 0] for x in volumes]).astype(float)
        cv2[germs] = vol.var() / vol.mean() ** 2
    assert cv2["poisson"] == pytest.approx(0.179, abs=0.04)
    assert cv2["determinantal"] < 0.8 * 0.179
    t = model_from_config({"type": "voronoi", "germs": "cox", "intensity": 1.0,
                           "outside_ratio": 0.1, "directing": {
                               "type": "boolean_spheres", "radius": 1.5,
                               "volume_fraction": 0.3}}).theory(domain)  # fmt: skip
    assert t["intensity"] == pytest.approx(0.3 + 0.7 * 0.1)
    with pytest.raises(ValueError, match="directing"):
        GermGrainSpheres(germs="cox")
    with pytest.raises(ValueError, match="germs"):
        model_from_config({"type": "voronoi", "germs": "matern", "intensity": 1.0})


def test_weibull_law():
    """The Weibull law: ``E[X^a] = λ^a Γ(1 + a/k)``, its distribution function, exponential
    for ``k = 1``, its configuration both ways, scaled."""
    w = distribution_from_config({"type": "weibull", "shape": 2.0, "scale": 1.5})
    assert isinstance(w, Weibull) and w.to_config() == {"type": "weibull", "shape": 2.0,
                                                        "scale": 1.5}  # fmt: skip
    assert w.mean() == pytest.approx(1.5 * math.gamma(1.5))
    assert w.moment(2) == pytest.approx(2.25)
    x = w.sample(np.random.default_rng(0), 100_000)
    assert x.mean() == pytest.approx(w.mean(), rel=0.01)
    assert np.mean(x <= 1.0) == pytest.approx(float(w.cdf(1.0)), abs=0.005)
    e = Weibull(1.0, 2.0)
    assert e.moment(2) == pytest.approx(2.0 * e.moment(1) ** 2)  # exponential
    assert w.scaled(2.0).mean() == pytest.approx(2.0 * w.mean())
    tree = model_from_config(
        {
            "type": "random_tree",
            "walk": "isotropic",
            "length": {"type": "weibull", "shape": 1.5, "scale": 1.0},
        }
    )
    assert isinstance(tree.length, Weibull)
    with pytest.raises(ValueError, match="weibull"):
        Weibull(0.0, 1.0)
