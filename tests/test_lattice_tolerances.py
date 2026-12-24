"""Tolerances of printed lattices (:mod:`morphogen.lattices.tolerances`, docs/theory.md
§346): the probability of failure of a lattice beam in three-point bending whose struts are
printed with random radii, its smoothed Monte Carlo estimate against the count of failures,
its pathwise derivatives against the finite differences of the same samples and against the
noisier likelihood ratio, FORM against its finite differences and its linear limit, and the
tolerances allocated for a target probability."""

import numpy as np
import pytest
from scipy.special import ndtr

from morphogen.lattices import force, lattice_structure, pinned
from morphogen.lattices.analysis import BeamModel
from morphogen.lattices.tolerances import ToleranceStudy

MATERIAL = {"young": 110e3, "poisson": 0.3}
SIGMA = np.array([0.006, 0.004])  # bcc, cubic


def _beam(n=(4, 2, 2)):
    s = lattice_structure(n, 1.0, ("bcc", "cubic"), (0.08, 0.06))
    nx, ny, nz = n
    conditions = [
        pinned({"box": [[0, 0, 0], [0, ny, 0]]}),
        pinned({"box": [[nx, 0, 0], [nx, ny, 0]]}),
        force({"box": [[nx / 2, 0, nz], [nx / 2, ny, nz]]}, [0, 0, -10.0]),
    ]
    compliance = BeamModel.from_structure(s, MATERIAL).solve(conditions, radii=s.radii).compliance
    return s, conditions, compliance


@pytest.fixture(scope="module")
def beam():
    return _beam()


@pytest.fixture(scope="module")
def study(beam):
    s, conditions, c0 = beam
    return ToleranceStudy(s, conditions, MATERIAL, limit=1.02 * c0, samples=150, seed=1)


def test_failure_and_its_derivatives(study):
    """The smoothed estimate within the error of the count of failures; its derivatives with
    respect to the tolerances, the mean deviations and the nominal radii against the centred
    differences of the same samples; the likelihood ratio, about the same, several times
    noisier."""
    f = study.failure(SIGMA)
    assert 0.03 < f.crude < 0.3
    assert abs(f.probability - f.crude) < 3.0 * f.error
    assert study.tau == pytest.approx(0.1 * f.margins.std())
    h = 1e-6
    for k in range(2):
        e = np.zeros(2)
        e[k] = h
        up, down = study.failure(SIGMA + e), study.failure(SIGMA - e)
        fd = (up.probability - down.probability) / (2 * h)
        assert f.d_sigma[k] == pytest.approx(fd, rel=1e-4)
        m = np.zeros(2)
        m[k] = h
        fd = (study.failure(SIGMA, m).probability - study.failure(SIGMA, -m).probability) / (2 * h)
        assert f.d_mean[k] == pytest.approx(fd, rel=1e-4)
    strut = int(np.argmax(np.abs(f.d_radii)))
    r = study.nominal.copy()
    r[strut] += h
    up = study.failure(SIGMA, nominal=r).probability
    r[strut] -= 2 * h
    down = study.failure(SIGMA, nominal=r).probability
    assert f.d_radii[strut] == pytest.approx((up - down) / (2 * h), rel=1e-4)
    assert np.all(f.d_sigma > 0) and np.all(f.d_mean < 0)  # looser and thinner: weaker
    assert np.all(f.lr_error > 3.0 * f.sigma_error)
    assert np.all(np.abs(f.lr_sigma - f.d_sigma) < 3.0 * (f.lr_error + f.sigma_error))


def test_form(study, beam):
    """FORM: its probability within the Monte Carlo error; its derivatives against the
    centred differences of β; at small tolerances, the index of the linearized margin, in
    two iterations."""
    form = study.form(SIGMA)
    f = study.failure(SIGMA)
    assert abs(form.probability - f.crude) < 3.5 * f.error
    assert abs(form.margin) < 1e-3 * study.limit  # on the surface
    h = 1e-6
    for k in range(2):
        e = np.zeros(2)
        e[k] = h
        fd = (study.form(SIGMA + e).beta - study.form(SIGMA - e).beta) / (2 * h)
        assert form.d_sigma[k] == pytest.approx(fd, rel=1e-2)
    # the linear limit: struts without the lengths of their joints (whose lengths follow the
    # largest radius about them, a kink in the margin where the radii tie)
    small = 0.002 * SIGMA
    s, conditions, c0 = beam
    smooth = ToleranceStudy(s, conditions, MATERIAL, limit=c0, samples=10, joints="none")
    g, dg = smooth.margin(smooth.nominal)
    compliance = smooth.limit - g  # that of these struts
    spread = np.linalg.norm(smooth._du(dg, small))  # the gradient in the normal variables
    near = ToleranceStudy(s, conditions, MATERIAL, limit=compliance + 1.2 * spread,
                          samples=10, joints="none")  # fmt: skip
    g0, dg = near.margin(near.nominal)
    linear = g0 / np.linalg.norm(near._du(dg, small))
    assert linear == pytest.approx(1.2, rel=1e-6)
    form = near.form(small)
    assert form.beta == pytest.approx(linear, rel=2e-4) and form.iterations <= 3
    assert form.probability == pytest.approx(float(ndtr(-linear)), rel=1e-3)


@pytest.mark.slow
def test_allocations(beam):
    """The tolerances allocated by FORM for a target probability: the constraint holds at
    the end (the target within 3 %), within the bounds; a single family by bisection."""
    s, conditions, c0 = beam
    study = ToleranceStudy(s, conditions, MATERIAL, limit=1.02 * c0, samples=50, seed=2)
    a = study.allocate(0.05, (1e-4, 0.02), method="form")
    assert np.all((a.sigma >= 1e-4 - 1e-12) & (a.sigma <= 0.02 + 1e-12))
    assert study.form(a.sigma).probability == pytest.approx(0.05, rel=0.03)
    one = ToleranceStudy(s, conditions, MATERIAL, limit=1.02 * c0, families=["bcc"],
                         samples=50, seed=2)  # fmt: skip
    b = one.allocate(0.05, (1e-4, 0.02), method="form", tol=1e-4)
    assert b.sigma.shape == (1,)
    assert one.form(b.sigma).probability == pytest.approx(0.05, rel=0.02)
    with pytest.raises(ValueError, match="already fails"):
        one.allocate(0.05, (0.05, 0.06), method="form")


def test_options_and_errors(beam):
    """The deviations shared by a family fail more often than those of each strut (no
    averaging over the struts); the mean displacement of the loaded nodes as the
    requirement, its derivatives; the errors of the arguments."""
    s, conditions, c0 = beam
    per_strut = ToleranceStudy(s, conditions, MATERIAL, limit=1.02 * c0, samples=200, seed=3)
    per_family = ToleranceStudy(s, conditions, MATERIAL, limit=1.02 * c0, per="family",
                                samples=200, seed=3)  # fmt: skip
    assert per_family.failure(SIGMA).crude > per_strut.failure(SIGMA).crude
    nx, ny, nz = 4, 2, 2
    where = {"box": [[nx / 2, 0, nz], [nx / 2, ny, nz]]}
    d0 = per_strut.limit  # any positive limit to build the study
    disp = ToleranceStudy(s, conditions, MATERIAL, limit=d0, objective="displacement",
                          where=where, samples=60, seed=4)  # fmt: skip
    g0, _ = disp.margin(disp.nominal)
    deflection = d0 - g0
    assert deflection > 0
    disp = ToleranceStudy(s, conditions, MATERIAL, limit=1.02 * deflection,
                          objective="displacement", where=where, samples=60, seed=4)  # fmt: skip
    f = disp.failure(SIGMA)
    h = 1e-6
    e = np.array([h, 0.0])
    fd = (disp.failure(SIGMA + e).probability - disp.failure(SIGMA - e).probability) / (2 * h)
    assert f.d_sigma[0] == pytest.approx(fd, rel=1e-4)
    with pytest.raises(ValueError, match="objective"):
        ToleranceStudy(s, conditions, MATERIAL, limit=1.0, objective="weight")
    with pytest.raises(ValueError, match="per"):
        ToleranceStudy(s, conditions, MATERIAL, limit=1.0, per="cell")
    with pytest.raises(ValueError, match="limit"):
        ToleranceStudy(s, conditions, MATERIAL, limit=0.0)
    with pytest.raises(ValueError, match="families"):
        ToleranceStudy(s, conditions, MATERIAL, limit=1.0, families=["octet"])
    with pytest.raises(ValueError, match="where"):
        ToleranceStudy(s, conditions, MATERIAL, limit=1.0, objective="displacement")
    with pytest.raises(ValueError, match="non-negative"):
        per_strut.failure([-0.01, 0.0])
    with pytest.raises(ValueError, match="target"):
        per_strut.allocate(1.5, (1e-4, 0.01))
    with pytest.raises(ValueError, match="bounds"):
        per_strut.allocate(0.05, (0.01, 0.001))
    with pytest.raises(ValueError, match="method"):
        per_strut.allocate(0.05, (1e-4, 0.01), method="sorm")
