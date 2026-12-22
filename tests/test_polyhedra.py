"""Boolean models of polyhedra (Jeulin 2021, §6.10.2, §14.2): the typical Poisson polyhedron
sampled exactly against its mean measures and numbers of faces, the covariograms of
parallelepipeds, and the realizations against the closed forms."""

import math

import numpy as np
import pytest
from scipy.spatial import ConvexHull

import morphogen as mg
from morphogen.distributions import Gamma, Uniform
from morphogen.models import BooleanPolyhedra, PolyhedronUnion
from morphogen.models.concrete import inradius
from morphogen.models.polyhedra import _facets, _hull_measures, typical_poisson_polyhedron


def test_typical_poisson_polyhedron():
    """``E V = 6/(π λ³)``, ``E S = 24/(π λ²)``, ``E M = 3π/λ``, 6 faces, 8 vertices and 12
    edges on average (Miles; Schneider & Weil, Thm 10.3.1), the lowest vertex at the
    origin."""
    rng = np.random.default_rng(2)
    lam = 2.0
    cells = [typical_poisson_polyhedron(rng, lam) for _ in range(1500)]
    assert all(abs(c[:, 2].min()) < 1e-9 for c in cells[:50])  # above its vertex
    m = np.array([_hull_measures(c) for c in cells])
    err = m.std(axis=0) / math.sqrt(len(m))
    theory = [6.0 / (math.pi * lam**3), 24.0 / (math.pi * lam**2), 3.0 * math.pi / lam, 6.0]
    assert np.all(np.abs(m.mean(axis=0) - theory) <= 4.0 * err)
    vertices = [len(ConvexHull(c).vertices) for c in cells]
    assert np.mean(vertices) == pytest.approx(8.0, abs=0.15)


@pytest.mark.parametrize("unit", [1e-9, 2.0**-20, 1e6])
def test_polyhedra_in_any_unit(unit):
    """The same polyhedra, with the same faces and largest balls, whatever the unit of
    length: the tolerances of linear programs and the digits of a rounding are absolute."""
    for seed in range(25):
        one = typical_poisson_polyhedron(np.random.default_rng(seed), 1.0)
        other = typical_poisson_polyhedron(np.random.default_rng(seed), 1.0 / unit)
        assert ConvexHull(other / unit).volume == pytest.approx(ConvexHull(one).volume, rel=1e-9)
        n, d = _facets(one)
        m, e = _facets(other, 1.0 / unit)
        assert np.allclose(m, n, atol=1e-9) and np.allclose(e / unit, d, atol=1e-9)
        (_, radius), (centre, rho) = inradius(one), inradius(other)
        assert rho / unit == pytest.approx(radius, rel=1e-5)
        assert np.all(m @ centre <= e - rho * (1.0 - 1e-5))


_LENGTHS = {
    "boolean_polyhedra": lambda u: {"grain": "poisson", "mean_volume": 0.3 * u**3,
                                    "volume_fraction": 0.25},
    "concrete": lambda u: {"volume_fraction": 0.03, "chord_intensities": [2.0 / u, 1.5 / u],
                           "shares": [0.5, 0.5], "sieves": [0.2 * u]},
    "harmonic": lambda u: {"particle_diameter": 2.5 * u, "shell_fraction": 0.35,
                           "fine_grain_size": 0.5 * u, "coarse_grain_size": 1.2 * u},
    "defective_polycrystal": lambda u: {"grain_size": 2.0 * u, "defects": [
        {"kind": "pores", "site": "edges", "diameter": 0.4 * u, "fraction": 0.01}]},
}  # fmt: skip


@pytest.mark.parametrize("name", _LENGTHS)
def test_models_of_polyhedra_in_any_unit(name):
    """A structure of micrometres given in metres is that of the same numbers in
    micrometres, for the models drawn from polyhedra or exact cells."""

    def phases(unit):
        model = mg.model_from_config({"type": name, **_LENGTHS[name](unit)})
        return model.generate(mg.Domain.cube(5.0 * unit), seed=3).voxelize(shape=24).data

    assert np.array_equal(phases(2.0**-20), phases(1.0))


def test_parallelepipeds_and_poisson_polyhedra_in_closed_form():
    """Aligned exponential edges: ``K(h) = Π (1/λ_i) exp(-λ_i |h_i|)``; turned boxes:
    ``K(0) = E V`` and ``K'(0) = -E S/4``; Poisson polyhedra: ``Q(h) = q^(2 - exp(-λh))``
    and ``P(l) = q^(1 + λ l)``."""
    m = BooleanPolyhedra(grain="box", edges=(Gamma(1.0, 1.0), Gamma(0.5, 0.5), Gamma(2.0, 2.0)),
                         orientation="aligned", intensity=0.2)  # fmt: skip
    h = np.array([0.0, 0.4, 1.5])
    for direction, rate in (((1, 0, 0), 1.0), ((0, 1, 0), 2.0), ((0, 0, 1), 0.5)):
        k = m._covariogram(h, direction)
        assert k == pytest.approx(1.0 * 0.5 * 2.0 * np.exp(-rate * h), rel=2e-2)  # quantile rule
    turned = BooleanPolyhedra(grain="box", edges=(1.0, Uniform(0.5, 1.5), 2.0), intensity=0.3)
    g = turned.grain_measures()
    assert turned._covariogram(0.0) == pytest.approx(g["volume"], rel=1e-6)
    slope = (turned._covariogram(1e-3) - turned._covariogram(0.0)) / 1e-3
    assert slope == pytest.approx(-g["surface"] / 4.0, rel=2e-2)
    p = BooleanPolyhedra(grain="poisson", mean_volume=2.0, volume_fraction=0.3)
    lam = p.chord_intensity
    assert 6.0 / (math.pi * lam**3) == pytest.approx(2.0)
    q = 0.7
    assert p.covariance(h) == pytest.approx(1.0 - 2.0 * q + q ** (2.0 - np.exp(-lam * h)))
    assert p.lineal_path(h) == pytest.approx(q ** (1.0 + lam * h))
    t = p.theory()
    assert t["specific_surface"] == pytest.approx(p.theta * q * 24.0 / (math.pi * lam**2))
    assert "euler_density" in t and "euler_density" not in m.theory()
    with pytest.raises(ValueError, match="grain"):
        BooleanPolyhedra(grain="sphere", intensity=1.0)
    with pytest.raises(ValueError, match="edges"):
        BooleanPolyhedra(grain="box", edges=(1.0, 1.0), intensity=1.0)


def test_realizations_against_the_closed_forms():
    """The volume fraction and the covariance along x of parallelepipeds, turned and
    aligned; the faces of the realizations agree with their points."""
    for orientation, edges in (("isotropic", (1.0, Uniform(0.5, 2.0), 1.5)),
                               ("aligned", (Gamma(1.0, 1.0), 1.0, Uniform(0.5, 1.5)))):  # fmt: skip
        m = BooleanPolyhedra(grain="box", edges=edges, orientation=orientation,
                             volume_fraction=0.3)  # fmt: skip
        fractions, cov = [], []
        for seed in range(6):
            img = m.generate(mg.Domain.cube(14.0, periodic=True), seed=seed).voxelize(shape=70)
            a = img.data.astype(float)
            fractions.append(a.mean())
            cov.append([np.mean(a * np.roll(a, k, axis=0)) for k in (2, 5, 10)])
        assert np.mean(fractions) == pytest.approx(0.3, abs=0.012)
        theory = m.covariance(np.array([2, 5, 10]) * 0.2, (1, 0, 0))
        assert np.mean(cov, axis=0) == pytest.approx(theory, abs=0.012)
    micro = BooleanPolyhedra(grain="poisson", mean_volume=1.0, volume_fraction=0.3).generate(
        mg.Domain.cube(6.0, periodic=False), seed=1
    )
    assert isinstance(micro, PolyhedronUnion) and len(micro) > 0
    img = micro.voxelize(shape=20)
    inside = micro.contains(img.grid().center_points()).reshape(img.shape)
    assert np.array_equal(inside, img.data == 1)


@pytest.mark.slow
def test_poisson_boolean_model_of_realizations():
    """The volume fraction of the Poisson Boolean model: the polyhedra are large at times
    (their volume-weighted mean is ``8π/λ³``), hence many realizations."""
    m = BooleanPolyhedra(grain="poisson", mean_volume=1.0, volume_fraction=0.3)
    rng = np.random.default_rng(4)
    values = []
    for seed in range(16):
        micro = m.generate(mg.Domain.cube(10.0, periodic=True), seed=seed)
        values.append(micro.contains(rng.random((20000, 3)) * 10.0).mean())
    err = np.std(values) / math.sqrt(len(values))
    assert abs(np.mean(values) - 0.3) <= 4.0 * err + 0.005
