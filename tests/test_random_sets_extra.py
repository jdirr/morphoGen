"""The random sets of Jeulin (2021) left out of the first models: three phases of truncated
Gaussian fields (§4.4, §9.11.3), the Boolean models of Poisson polyhedra of random
intensities (14.25), the multi-component Boolean models on Poisson varieties (§6.14.5),
the hierarchical Boolean model on a mosaic (§6.15.2), the Boolean aggregates (§14.2.5,
§14.3.1), and the options of the dead leaves (§11.2.10, §11.4.1, §11.7)."""

import numpy as np
import pytest

import morphogen as mg
from morphogen import theory
from morphogen.domain import Grid
from morphogen.models import GaussianExcursion


def _pair_counts(img, shift, axis=0):
    """``P(x in i, x + shift in j)`` along an axis of a periodic image, a 3 x 3 matrix."""
    moved = np.roll(img, -shift, axis=axis)
    return np.array([[np.mean((img == i) & (moved == j)) for j in range(3)] for i in range(3)])


def test_bivariate_normal_boxes():
    """Plackett's integral against scipy's bivariate normal, and the boxes of two levels
    against the upper orthant."""
    from scipy import stats

    for rho in (-0.6, 0.0, 0.4, 0.95):
        ref = stats.multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([0.3, -0.8])
        assert float(theory.bivariate_normal_cdf(0.3, -0.8, rho)) == pytest.approx(ref, abs=1e-9)
        assert float(theory.bivariate_normal_box(0.5, np.inf, 0.5, np.inf, rho)) == pytest.approx(
            float(theory.bivariate_normal_upper(0.5, rho)), abs=1e-12
        )


@pytest.mark.parametrize("fields", [1, 2])
def test_three_phases_of_gaussian_fields(fields):
    """Two levels of one field (§9.11.3) or the excursions of two independent fields
    (§4.4.2, (4.29)-(4.34)): the fractions and all the covariances against realizations,
    the margins of the covariances, the specific surfaces as -4 C_ii'(0), the implicit
    functions and the round trip."""
    model = GaussianExcursion(correlation_length=1.0, phase_fractions=(0.3, 0.25),
                              fields=fields, correlation_length_2=0.6)  # fmt: skip
    th = model.theory()
    f = np.array([th[f"phase_fraction_{k}"] for k in range(3)])
    assert f == pytest.approx([0.45, 0.3, 0.25])
    for h in (0.0, 0.7, 3.0):
        c = np.array([[float(model.covariance(h, i, j)) for j in range(3)] for i in range(3)])
        assert c.sum(axis=1) == pytest.approx(f, abs=1e-9)  # the margins
        if h == 0.0:
            assert np.diag(c) == pytest.approx(f, abs=1e-9)
    eps = 1e-3
    for k in range(3):  # S_V = -4 C'(0) for isotropic phases
        slope = (float(model.covariance(eps, k, k)) - f[k]) / eps
        assert -4.0 * slope == pytest.approx(th[f"specific_surface_{k}"], rel=0.02)
    dom = mg.Domain.cube(16.0, periodic=True)
    n, sims = 64, []
    for seed in range(3):
        img = model.generate(dom, seed=seed).voxelize(shape=(n, n, n)).data
        sims.append([_pair_counts(img, s) for s in (0, 2, 4)])
    sim = np.mean(sims, axis=0)
    for k, h in enumerate((0.0, 0.5, 1.0)):
        c = np.array([[float(model.covariance(h, i, j)) for j in range(3)] for i in range(3)])
        assert sim[k] == pytest.approx(c, abs=0.015)
    micro = model.generate(mg.Domain.cube(5.0, periodic=False), seed=4)
    grid = Grid.for_domain(micro.domain, shape=(10, 10, 10))
    img = micro.voxelize(grid=grid).data
    pts = np.stack(np.meshgrid(*[grid.centers(a) for a in range(3)], indexing="ij"), -1)
    pts = pts.reshape(-1, 3)
    assert np.array_equal(micro.phases_at(pts).reshape(img.shape), img)
    funcs = micro.phase_level_sets_at(pts)
    for k in range(3):
        assert np.all(funcs[k].reshape(img.shape)[img == k] <= 0.0)
        assert np.all(funcs[k].reshape(img.shape)[img != k] > 0.0)
    back = type(micro)._from_geometry(micro.domain, micro._geometry())
    assert np.array_equal(back.voxelize(grid=grid).data, img)


def test_three_phases_errors():
    with pytest.raises(ValueError, match="exactly one"):
        GaussianExcursion(volume_fraction=0.3, thresholds=(0.0, 1.0))
    with pytest.raises(ValueError, match="a < b"):
        GaussianExcursion(thresholds=(1.0, 0.0))
    with pytest.raises(ValueError, match="fields: 2"):
        GaussianExcursion(volume_fraction=0.3, fields=2)
    with pytest.raises(ValueError, match="phase_fractions"):
        GaussianExcursion(phase_fractions=(0.6, 0.5))


def test_poisson_polyhedra_of_random_intensities():
    """(14.25): the grains' mean measures and covariogram are those of fixed intensities
    averaged over the law of λ; a constant law gives back the fixed intensity; the mean
    volume of sampled typical polyhedra agrees."""
    from scipy import integrate

    from morphogen.models import model_from_config
    from morphogen.models.polyhedra import _hull_measures, typical_poisson_polyhedron

    law = {"type": "uniform", "low": 1.5, "high": 4.0}
    m = model_from_config({"type": "boolean_polyhedra", "volume_fraction": 0.3, "chord_law": law})
    g = m.grain_measures()
    ref = integrate.quad(lambda x: 6.0 / (np.pi * x**3) / 2.5, 1.5, 4.0)[0]
    assert g["volume"] == pytest.approx(ref, rel=1e-6)
    k = integrate.quad(lambda x: 6.0 / (np.pi * x**3) * np.exp(-0.7 * x) / 2.5, 1.5, 4.0)[0]
    assert float(m._covariogram(0.7)) == pytest.approx(k, rel=1e-6)
    assert float(m.lineal_path(0.0)) == pytest.approx(0.7)
    fixed = model_from_config({"type": "boolean_polyhedra", "volume_fraction": 0.3,
                               "mean_volume": 0.5})  # fmt: skip
    lam = fixed.chord_intensity
    same = model_from_config({"type": "boolean_polyhedra", "volume_fraction": 0.3,
                              "chord_law": lam})  # fmt: skip
    for key in ("volume", "surface", "curvature"):
        assert same.grain_measures()[key] == pytest.approx(fixed.grain_measures()[key])
    assert float(same.covariance(0.4)) == pytest.approx(float(fixed.covariance(0.4)))
    assert float(same.lineal_path(0.4)) == pytest.approx(float(fixed.lineal_path(0.4)))
    rng = np.random.default_rng(3)
    vols = [_hull_measures(typical_poisson_polyhedron(rng, rng.uniform(1.5, 4.0)))[0]
            for _ in range(1500)]  # fmt: skip
    assert np.mean(vols) == pytest.approx(g["volume"], abs=4 * np.std(vols) / np.sqrt(1500))
    with pytest.raises(ValueError, match="chord_law"):
        model_from_config({"type": "boolean_polyhedra", "grain": "box", "intensity": 1.0,
                           "chord_law": law})  # fmt: skip


@pytest.mark.slow
def test_realizations_of_poisson_polyhedra_of_random_intensities():
    """Realizations of the Boolean model of randomized Poisson polyhedra against (14.25)."""
    from morphogen.models import model_from_config

    m = model_from_config({"type": "boolean_polyhedra", "volume_fraction": 0.3,
                           "chord_law": {"type": "uniform", "low": 1.5, "high": 4.0}})  # fmt: skip
    dom = mg.Domain.cube(8.0, periodic=True)
    fr, cov = [], []
    for seed in range(10):
        img = m.generate(dom, seed=seed).voxelize(shape=(80, 80, 80)).data
        fr.append(img.mean())
        cov.append(np.mean(img & np.roll(img, -6, axis=0)))
    se = np.std(fr) / np.sqrt(len(fr))
    assert np.mean(fr) == pytest.approx(0.3, abs=4 * se + 0.005)
    assert np.mean(cov) == pytest.approx(float(m.covariance(0.6)), abs=4 * se + 0.01)


def test_hierarchical_boolean_model_on_a_mosaic():
    """Exercise 6.15.2: the fraction 1 - Φ(E V) and the covariance r(h) Φ(E μ(A' ∪ A'_h)) +
    (1 - r(h)) Φ(E V)²; with one intensity in every cell, the fraction of the Boolean model
    and the covariance ``r(h) C_B(h) + (1 - r(h)) p²`` (independent models in two cells),
    ``r(h) = exp(-S_V h / 2)`` for Poisson planes; the realizations against the theory; the
    point queries, the voxels and the round trip."""
    from morphogen.models import BooleanSpheres, model_from_config

    tess = {"type": "poisson_mosaic", "surface_density": 1.5, "phase_fractions": [0.5, 0.5]}
    plain = model_from_config({"type": "hierarchical_boolean", "tessellation": tess,
                               "radius": 0.4, "intensity": 1.2})  # fmt: skip
    boolean = BooleanSpheres(radius=0.4, intensity=1.2)
    p = boolean.theory()["volume_fraction"]
    assert plain.theory()["volume_fraction"] == pytest.approx(p, rel=1e-9)
    for h in (0.3, 1.0):
        r = np.exp(-0.75 * h)
        assert float(plain.same_cell(h)) == pytest.approx(r, rel=1e-9)
        expected = r * float(boolean.covariance(h)) + (1.0 - r) * p * p
        assert float(plain.covariance(h)) == pytest.approx(expected, abs=1e-6)
    m = model_from_config({"type": "hierarchical_boolean", "tessellation": tess, "radius": 0.4,
                           "intensity": {"type": "uniform", "low": 0.5, "high": 3.0},
                           "occupancy": 0.6})  # fmt: skip
    p = m.theory()["volume_fraction"]
    assert float(m.covariance(0.0)) == pytest.approx(p, abs=1e-9)
    assert float(m.covariance(50.0)) == pytest.approx(p * p, abs=1e-6)
    dom = mg.Domain.cube(10.0, periodic=False)
    fr, cov = [], []
    for seed in range(4):
        img = m.generate(dom, seed=seed).voxelize(shape=(50, 50, 50)).data.astype(bool)
        fr.append(img.mean())
        cov.append(np.mean(img[:-3] & img[3:]))
    assert np.mean(fr) == pytest.approx(p, abs=0.04)
    assert np.mean(cov) == pytest.approx(float(m.covariance(0.6)), abs=0.04)
    micro = m.generate(mg.Domain.cube(4.0, periodic=False), seed=2)
    grid = Grid.for_domain(micro.domain, shape=(16, 16, 16))
    img = micro.voxelize(grid=grid).data
    pts = np.stack(np.meshgrid(*[grid.centers(a) for a in range(3)], indexing="ij"), -1)
    assert np.array_equal(micro.contains(pts.reshape(-1, 3)).reshape(img.shape), img.astype(bool))
    back = type(micro)._from_geometry(micro.domain, micro._geometry())
    assert np.array_equal(back.voxelize(grid=grid).data, img)


@pytest.mark.parametrize("construction", ["germs", "cut"])
def test_boolean_aggregates(construction):
    """§14.2.5: the fraction 1 - exp(-θ E μ(A')) of the aggregates against realizations;
    (14.29) for the cut aggregates (their covariance), (14.33) for the aggregates of spheres
    (a single sphere at the centre of each ball gives back the Boolean model of spheres)."""
    from morphogen.models import BooleanSpheres, model_from_config

    if construction == "germs":
        cfg = {"construction": "germs", "radius": 1.5, "grain_radius": 0.35,
               "grain_intensity": 1.5, "volume_fraction": 0.3}  # fmt: skip
        tiny = model_from_config({"type": "boolean_aggregates", "construction": "germs",
                                  "radius": 1e-3, "grain_radius": 0.5,
                                  "grain_intensity": 1.0 / (4.0 / 3.0 * np.pi * 1e-9),
                                  "intensity": 0.2})  # fmt: skip
        # one sphere almost surely, at the centre: the Boolean model of spheres
        ref = BooleanSpheres(radius=0.5, intensity=0.2 * (1.0 - np.exp(-1.0)))
        assert tiny.theory()["volume_fraction"] == pytest.approx(
            ref.theory()["volume_fraction"], rel=1e-3
        )
    else:
        cfg = {
            "construction": "cut",
            "radius": 1.5,
            "volume_fraction": 0.25,
            "inner": {"type": "boolean_spheres", "radius": 0.3, "volume_fraction": 0.5},
        }
    m = model_from_config({"type": "boolean_aggregates", **cfg})
    dom = mg.Domain.cube(10.0, periodic=True)
    fr, cov = [], []
    for seed in range(3):
        img = m.generate(dom, seed=seed).voxelize(shape=(50, 50, 50)).data.astype(bool)
        fr.append(img.mean())
        cov.append(np.mean(img & np.roll(img, -5, axis=0)))
    assert np.mean(fr) == pytest.approx(m.theory()["volume_fraction"], abs=0.04)
    if construction == "cut":
        assert np.mean(cov) == pytest.approx(float(m.covariance(1.0)), abs=0.04)
    else:
        assert m.capacity(0.0)[0] == pytest.approx(0.3)
        assert m.capacity(0.3)[0] > 0.3


@pytest.mark.parametrize("variety", ["planes", "lines"])
def test_multi_component_boolean_models_on_varieties(variety):
    """(6.63)-(6.64): the fractions of the phases and the cross covariance of concentric
    strata or coaxial fibres against realizations; one component gives back the Boolean
    varieties."""
    from morphogen.models import model_from_config

    radii = [0.3, 0.6] if variety == "planes" else [0.35, 0.6]
    m = model_from_config({"type": "multi_boolean", "variety": variety, "radii": radii,
                           "volume_fraction": 0.4})  # fmt: skip
    one = model_from_config({"type": "multi_boolean", "variety": variety, "radii": [0.5],
                             "intensity": 0.3})  # fmt: skip
    ref = model_from_config({"type": "boolean_varieties", "variety": variety, "radius": 0.5,
                             "density": 0.3})  # fmt: skip
    assert one.theory()["volume_fraction"] == pytest.approx(ref.theory()["volume_fraction"])
    for h in (0.4, 1.5):
        assert float(one.cross_covariance(0, 0, h)) == pytest.approx(float(ref.covariance(h)),
                                                                   abs=2e-3)  # fmt: skip
    th = m.theory()
    f = [th[f"phase_{k}_fraction"] for k in range(3)]
    dom = mg.Domain.cube(10.0, periodic=False)
    sims, covs = [], []
    runs = 16 if variety == "planes" else 4  # strata: an infinite integral range
    for seed in range(runs):
        img = m.generate(dom, seed=seed).voxelize(shape=(40, 40, 40)).data
        sims.append(np.bincount(img.ravel(), minlength=3) / img.size)
        covs.append(np.mean((img == 1)[:-4] & (img >= 1)[4:]))
    se = np.std(sims, axis=0) / np.sqrt(runs)
    assert np.all(np.abs(np.mean(sims, axis=0) - f) <= 4.0 * se + 0.01)
    c = float(m.cross_covariance(0, 1, 1.0))
    assert abs(np.mean(covs) - c) <= 4.0 * np.std(covs) / np.sqrt(runs) + 0.01
    with pytest.raises(ValueError, match="non-periodic"):
        m.generate(mg.Domain.cube(5.0, periodic=True), seed=0)


def test_dead_leaves_of_rank_m_with_a_finite_coverage():
    """§11.7 with a finite coverage ``c``: a point short of ``m`` leaves is background, with
    the probability ``Σ_{k<m} e^{-c} c^k / k!``; the phases share the rest."""
    from math import exp, factorial

    from morphogen.models import model_from_config

    m = model_from_config({"type": "dead_leaves", "radius": 1.0, "phase_fractions": [0.5, 0.5],
                           "coverage": 2.0, "background": 2, "rank": 2})  # fmt: skip
    bare = sum(exp(-2.0) * 2.0**k / factorial(k) for k in range(2))
    th = m.theory()
    assert th["background_fraction"] == pytest.approx(bare)
    assert th["volume_fraction_0"] == pytest.approx(0.5 * (1.0 - bare))
    dom = mg.Domain.cube(16.0, periodic=True)
    fr = [np.mean(m.generate(dom, seed=s).voxelize(shape=(48, 48, 48)).data == 2)
          for s in range(6)]  # fmt: skip
    assert np.mean(fr) == pytest.approx(bare, abs=4 * np.std(fr) / np.sqrt(6) + 0.005)
    with pytest.raises(NotImplementedError, match="finite coverage"):
        m.covariance(0.5)


def test_cox_dead_leaves():
    """§11.2.10: the fall thinned by the phase of another model keeps the fractions of the
    marks (complete coverage) and fragments the tessellation where the intensity changes;
    a contrast of 0 needs a finite coverage; no closed form of P(K) (11.24) to give."""
    from morphogen.models import model_from_config

    cox = {"type": "boolean_spheres", "radius": 2.0, "volume_fraction": 0.3}
    m = model_from_config({"type": "dead_leaves", "radius": 0.5, "phase_fractions": [0.5, 0.5],
                           "cox": cox, "contrast": 0.05})  # fmt: skip
    plain = model_from_config({"type": "dead_leaves", "radius": 0.5,
                               "phase_fractions": [0.5, 0.5]})  # fmt: skip
    assert m.theory()["volume_fraction_1"] == pytest.approx(0.5)
    dom = mg.Domain.cube(10.0, periodic=False)
    fr, cells, plain_cells = [], [], []
    for seed in range(3):
        micro = m.generate(dom, seed=seed)
        fr.append(np.mean(micro.voxelize(shape=(40, 40, 40)).data == 1))
        cells.append(len(np.unique(micro.labels(shape=(40, 40, 40)).data)))
        plain_cells.append(len(np.unique(plain.generate(dom, seed=seed).labels(
            shape=(40, 40, 40)).data)))  # fmt: skip
    assert np.mean(fr) == pytest.approx(0.5, abs=0.04)
    assert np.mean(cells) > np.mean(plain_cells)
    with pytest.raises(NotImplementedError, match="Cox"):
        m.covariance(0.5)
    with pytest.raises(ValueError, match="finite coverage"):
        model_from_config({"type": "dead_leaves", "radius": 0.5, "cox": cox, "contrast": 0.0})


def test_multi_component_sequential_cox_components():
    """§12.2.6: the overlapping components of the grains of each colour, the phases the sets
    of colours covering each point; without conditions they are independent Boolean models
    (the first-order theory exact); the point queries, voxels, implicit functions and round
    trip agree."""
    from morphogen.models import model_from_config

    same = [[0.8, 0.8], [0.8, 0.8], [0.8, 0.8]]
    m = model_from_config({"type": "conditional_dead_leaves", "coverage": same, "radius": 1.0,
                           "keep": "last", "output": "components"})  # fmt: skip
    th = m.theory()
    q = np.exp(-0.8)
    expected = [q * q, (1 - q) * q, q * (1 - q), (1 - q) ** 2]
    assert [th[f"volume_fraction_{k}"] for k in range(4)] == pytest.approx(expected, abs=1e-6)
    dom = mg.Domain.cube(12.0, periodic=True)
    fr = [np.bincount(m.generate(dom, seed=s).voxelize(shape=(48, 48, 48)).data.ravel(),
                      minlength=4) / 48**3 for s in range(3)]  # fmt: skip
    assert np.mean(fr, axis=0) == pytest.approx(expected, abs=0.02)
    micro = m.generate(mg.Domain.cube(5.0, periodic=False), seed=1)
    grid = Grid.for_domain(micro.domain, shape=(12, 12, 12))
    img = micro.voxelize(grid=grid).data
    pts = np.stack(np.meshgrid(*[grid.centers(a) for a in range(3)], indexing="ij"), -1)
    pts = pts.reshape(-1, 3)
    assert np.array_equal(micro.phases_at(pts).reshape(img.shape), img)
    funcs = micro.phase_level_sets_at(pts)
    for k in range(4):
        assert np.all(funcs[k].reshape(img.shape)[img == k] <= 0.0)
    back = type(micro)._from_geometry(micro.domain, micro._geometry())
    assert np.array_equal(back.voxelize(grid=grid).data, img)
