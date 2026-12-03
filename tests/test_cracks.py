"""Pre-cracked media: the crack density, P32 and porosity of a realization summed over its
cracks, the mean number of intersections of a Poisson network against the excluded volume of
its cracks, its clusters and percolation, cracks kept apart, the moduli of non-interacting
cracks against their closed forms, the self-consistent scheme, and the truncated power law of
sizes."""

from __future__ import annotations

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.distributions import PowerLaw, distribution_from_config, ks_statistic
from morphogen.models.cracks import (
    compliance_moduli,
    crack_clusters,
    crack_density_tensors,
    ellipse_perimeter,
    isotropic_nia,
    mean_sine,
    nia_compliance,
    self_consistent,
)
from morphogen.orientations import Aligned, VonMisesFisher

BOX = mg.Domain.cube(1.0, periodic=True)


def test_measures_of_a_network():
    """The crack density reached by summing the cracks drawn (within the last one), the P32
    and porosity of oblate spheroids, the theory of the number of cracks; elliptic cracks of
    the perimeter of Ramanujan; polygons of the measures of their prisms."""
    model = mg.models.Cracks(diameter=0.2, crack_density=0.3, aspect_ratio=0.02)
    s = model.generate(BOX, seed=1)
    out = s.summary()
    assert out["crack_density"] == pytest.approx(0.3, abs=0.1**3 / 2)
    a = s.crack_measures()["radius"]
    np.testing.assert_allclose(a, 0.1)
    assert out["p32"] == pytest.approx(len(a) * math.pi * 0.01)
    assert out["porosity"] == pytest.approx(len(a) * 4 * math.pi * 0.1**3 * 0.02 / 3)
    th = model.theory(BOX)
    assert th["number_density"] == pytest.approx(300.0) and len(a) == 300
    assert th["p32"] == pytest.approx(out["p32"])
    # an ellipse of axes 1 and 1/2: its perimeter 4.84422... (an elliptic integral)
    assert float(ellipse_perimeter(1.0, 0.5)) == pytest.approx(4.844224110273838, rel=1e-6)
    poly = mg.models.Cracks(shape="polygon", sides=4, diameter=0.2, number=20).generate(BOX, 2)
    m = poly.crack_measures()
    np.testing.assert_allclose(m["area"], 2 * 0.1**2)  # a square inscribed in the circle
    np.testing.assert_allclose(m["perimeter"], 4 * math.sqrt(2) * 0.1)
    rng = np.random.default_rng(0)
    pts = rng.random((100_000, 3))
    frac = np.mean(~poly.contains(pts))
    assert frac == pytest.approx(poly.summary()["porosity"], rel=0.15)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": "spheroid"},
        {"shape": "polygon", "sides": 5, "elongation": 0.6},
        {"shape": "disc", "normals": {"type": "von_mises_fisher", "kappa": 10, "axis": [0, 0, 1]}},
    ],
)
def test_intersections_against_the_excluded_volume(kwargs):
    """The mean number of cracks that a crack of a Poisson network meets, ``n sin γ (A₁ P₂ +
    A₂ P₁) / π`` on average over the pairs (thin cracks: within 8 % over four networks)."""
    model = mg.models.Cracks(diameter=0.16, crack_density=0.4, aspect_ratio=0.004, **kwargs)
    found = [model.generate(BOX, seed=k).summary()["mean_intersections"] for k in range(4)]
    assert np.mean(found) == pytest.approx(model.theory(BOX)["mean_intersections"], rel=0.08)


def test_clusters_percolation_and_separated_cracks():
    """A dense network (about four intersections per crack) percolates along every axis, its
    largest cluster holding most cracks; a sparse one (a fifth of one) does not; cracks kept
    apart never meet; the clusters of a ring of three cracks around the periodic box wrap
    along its axis."""
    dense = mg.models.Cracks(diameter=0.2, crack_density=0.4, aspect_ratio=0.01)
    out = dense.generate(BOX, seed=3).summary()
    assert out["mean_intersections"] > 3.0
    assert out["percolates_x"] and out["percolates_y"] and out["percolates_z"]
    assert out["largest_cluster_fraction"] > 0.8
    sparse = mg.models.Cracks(diameter=0.1, crack_density=0.02, aspect_ratio=0.01)
    out = sparse.generate(BOX, seed=3).summary()
    assert not (out["percolates_x"] or out["percolates_y"] or out["percolates_z"])
    assert out["largest_cluster_fraction"] < 0.2
    apart = mg.models.Cracks(
        diameter=0.2, crack_density=0.3, aspect_ratio=0.02, placement="separated", gap=0.005
    )
    s = apart.generate(BOX, seed=4)
    assert s.summary()["mean_intersections"] == 0.0
    assert len(s.contacts(0.005 - 1e-9)) == 0
    # three cracks joined in a ring around x: 0 -> 1 -> 2 -> 0 by thirds of the box
    pairs = [(0, 1), (1, 2), (2, 0)]
    disp = [(1 / 3, 0, 0), (1 / 3, 0, 0), (1 / 3, 0, 0)]
    label, wraps = crack_clusters(3, pairs, disp, [1.0, 1.0, 1.0], True)
    assert np.all(label == 0) and wraps.tolist() == [[True, False, False]]
    back = mg.models.Microstructure.from_dict(s.to_dict())
    assert type(back).__name__ == "CrackNetwork"
    assert np.array_equal(back.labels(shape=32).data, s.labels(shape=32).data)


def test_moduli_of_cracked_solids():
    """Non-interacting cracks: the isotropic closed forms from the tensors of isotropic
    normals, the closed form across parallel cracks, a bulk modulus that depends on the crack
    density alone; the self-consistent scheme of Budiansky & O'Connell: its Poisson's ratio
    that of its bulk and shear moduli, all vanishing at 9/16; a realization near its theory."""
    nu, eps = 0.25, 0.2
    u, w = mg.orientations.Isotropic().quadrature(24)
    m = compliance_moduli(nia_compliance(*crack_density_tensors(u, eps * w), nu))
    iso = isotropic_nia(eps, nu)
    for axis in "xyz":
        assert m[f"young_{axis}"] == pytest.approx(iso["young"], rel=1e-3)
    assert m["shear_xy"] * 2 * (1 + nu) == pytest.approx(iso["shear"], rel=1e-3)
    assert m["bulk"] * 3 * (1 - 2 * nu) == pytest.approx(iso["bulk"], rel=1e-12)
    z = compliance_moduli(nia_compliance(*crack_density_tensors([[0, 0, 1]], [eps]), nu))
    assert 1 / z["young_z"] == pytest.approx(1 + 16 * (1 - nu**2) * eps / 3)
    assert z["young_x"] == pytest.approx(1.0)  # the cracks open only under normal loads
    assert z["bulk"] * 3 * (1 - 2 * nu) == pytest.approx(iso["bulk"], rel=1e-12)
    sc = self_consistent(eps, nu)
    k, g = sc["bulk"] / (3 * (1 - 2 * nu)), sc["shear"] / (2 * (1 + nu))
    assert (3 * k - 2 * g) / (2 * (3 * k + g)) == pytest.approx(sc["poisson"], abs=1e-9)
    assert sc["young"] == pytest.approx(9 * k * g / (3 * k + g), rel=1e-9)
    assert self_consistent(9 / 16, nu)["young"] == 0.0
    small = isotropic_nia(1e-4, nu)["young"]
    assert self_consistent(1e-4, nu)["young"] == pytest.approx(small, rel=1e-6)
    model = mg.models.Cracks(diameter=0.2, crack_density=eps, aspect_ratio=0.01)
    out = model.generate(BOX, seed=5).summary()
    th = model.theory(BOX)
    assert out["nia_bulk"] == pytest.approx(th["nia_bulk"], rel=1e-3)
    for axis in "xyz":
        assert out[f"nia_young_{axis}"] == pytest.approx(th["nia_young"], rel=0.05)
    assert mean_sine(None) == pytest.approx(math.pi / 4)
    assert mean_sine(VonMisesFisher(0.0, (0, 0, 1))) == pytest.approx(math.pi / 4, rel=1e-3)
    assert mean_sine(Aligned((0, 0, 1))) == pytest.approx(0.0, abs=1e-12)


def test_power_law_and_errors():
    """The truncated power law: its moments, distribution function and draws (log-uniform for
    an exponent of 1); a window that is not periodic keeps the density of the process; the
    errors."""
    law = distribution_from_config({"type": "power_law", "exponent": 3.0, "low": 0.5, "high": 5})
    assert isinstance(law, PowerLaw)
    assert law.moment(1) == pytest.approx((1 / 0.5 - 1 / 5) / (0.5 * (1 / 0.25 - 1 / 25)))
    assert law.moment(2) == pytest.approx(math.log(10) / (0.5 * (1 / 0.25 - 1 / 25)))
    x = law.sample(np.random.default_rng(0), 20_000)
    assert x.min() >= 0.5 and x.max() <= 5.0 and ks_statistic(x, law) < 0.012
    flat = PowerLaw(1.0, 1.0, math.e)
    assert flat.moment(1) == pytest.approx(math.e - 1) and flat.cdf(math.sqrt(math.e)) == 0.5
    assert law.scaled(2.0).to_config() == {"type": "power_law", "exponent": 3.0, "low": 1.0,
                                           "high": 10.0}  # fmt: skip
    window = mg.models.Cracks(diameter=0.2, crack_density=0.3, aspect_ratio=0.02)
    s = window.generate(mg.Domain.cube(1.0, periodic=False), seed=6)
    assert s.summary()["crack_density"] == pytest.approx(0.3, abs=1e-3)
    with pytest.raises(ValueError, match="exactly one"):
        mg.models.Cracks(crack_density=0.1, p32=1.0)
    with pytest.raises(ValueError, match="shape"):
        mg.models.Cracks(shape="star", crack_density=0.1)
    with pytest.raises(ValueError, match="disc"):
        mg.models.Cracks(shape="disc", elongation=0.5, crack_density=0.1)
    with pytest.raises(ValueError, match="too large"):
        mg.models.Cracks(diameter=0.6, crack_density=0.1).generate(BOX, seed=1)
    with pytest.raises(ValueError, match="high must exceed"):
        PowerLaw(2.0, 1.0, 1.0)
