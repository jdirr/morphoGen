"""The Bayesian calibration (morphogen.behaviours.posterior): the posterior and the evidence of
linear models with Gaussian priors, known in closed form; an unknown noise against the
quadrature of its posterior; two modes of known weights; the parameters of a brick law found
again from tests made with it; and the inference that Wu et al. (2023) published for sintered
polyamide 12, its likelihood on their own samples and its posterior."""

from __future__ import annotations

import math

import numpy as np
import pytest

from morphogen.behaviours import (
    Behaviour,
    Isotropic,
    LogNormal,
    LogUniform,
    Mechanism,
    Normal,
    Norton,
    Uniform,
    Voce,
    calibrate,
    infer,
    infer_behaviour,
    tension,
)
from morphogen.behaviours.posterior import gaussian, sample
from morphogen.homogenization.thermoplastics import Thermoplastic


def _linear(d, n, seed):
    """A linear model ``A x`` with unit Gaussian errors and a unit Gaussian prior: its
    matrix, its data, and the mean, covariance and log-evidence of its posterior."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, d))
    y = a @ rng.normal(size=d) + rng.normal(size=n)
    cov = np.linalg.inv(a.T @ a + np.eye(d))
    s = a @ a.T + np.eye(n)
    evidence = -0.5 * (y @ np.linalg.solve(s, y) + np.linalg.slogdet(2.0 * np.pi * s)[1])
    return a, y, cov @ a.T @ y, cov, evidence


@pytest.mark.parametrize("d", [2, 5])
def test_linear_model_with_gaussian_prior(d):
    """The mean, the covariance and the evidence of the conjugate linear model."""
    a, y, mean, cov, evidence = _linear(d, 8, seed=d)
    names = [f"x{i}" for i in range(d)]
    post = infer(lambda x: np.stack([x[n] for n in names], axis=1) @ a.T, y,
                 {n: Normal(0.0, 1.0) for n in names}, noise=1.0, scale=1.0,
                 vectorized=True, particles=1500, runs=4, seed=1)  # fmt: skip
    sd = np.sqrt(np.diag(cov))
    assert np.abs((post.samples.mean(axis=0) - mean) / sd).max() < 0.07
    got = np.cov(post.samples.T)
    assert np.abs((got - cov) / np.outer(sd, sd)).max() < 0.09
    assert post.log_evidence == pytest.approx(evidence, abs=0.15)
    assert max(post.rhat.values()) < 1.02


def test_unknown_noise_against_quadrature():
    """The mean of a normal sample and its unknown standard deviation: their marginals by a
    quadrature of the posterior on a fine grid."""
    y = np.array([9.2, 10.4, 10.1, 11.3, 9.7, 10.9])
    post = infer(lambda x: np.repeat(np.asarray(x["m"])[:, None], len(y), axis=1), y,
                 {"m": Uniform(5.0, 15.0)}, noise=LogUniform(0.1, 5.0), scale=1.0,
                 vectorized=True, particles=2000, runs=4, seed=2)  # fmt: skip
    m, u = np.meshgrid(np.linspace(5, 15, 801), np.linspace(-1, math.log10(5.0), 801))
    s = 10.0**u
    log = -0.5 * ((y[:, None, None] - m) ** 2).sum(axis=0) / s**2 - len(y) * np.log(s)
    w = np.exp(log - log.max())
    w /= w.sum()
    for name, x in (("m", m), ("noise", s)):
        mean = (w * x).sum()
        sd = math.sqrt((w * (x - mean) ** 2).sum())
        assert post.mean()[name] == pytest.approx(mean, abs=0.06 * sd), name
        assert post.std()[name] == pytest.approx(sd, rel=0.08), name


def test_two_modes_keep_their_weights():
    """Two narrow modes far apart, one with three times the mass of the other."""

    def loglik(x):
        a = np.asarray(x["a"])
        near = -0.5 * ((a + 6.0) / 0.1) ** 2 + math.log(0.75)
        return np.logaddexp(near, -0.5 * ((a - 6.0) / 0.1) ** 2 + math.log(0.25))

    post = sample(loglik, {"a": Uniform(-10.0, 10.0)}, particles=2000, runs=4, seed=3,
                  vectorized=True)  # fmt: skip
    left = np.mean(post["a"] < 0.0)
    assert left == pytest.approx(0.75, abs=0.05)
    assert post.log_evidence == pytest.approx(math.log(math.sqrt(2 * np.pi) * 0.1 / 20), abs=0.1)


def test_priors():
    """The priors: their draws within their bounds, the median and the factor of a log-normal
    one, and what they refuse; a posterior without data beyond its prior."""
    flat = {"a": Uniform(1.0, 2.0), "b": LogUniform(1e-2, 1e2), "c": LogNormal(5.0, 2.0)}
    post = sample(lambda x: np.zeros(len(x["a"])), flat, particles=3000, runs=1, seed=4,
                  vectorized=True)  # fmt: skip
    assert post["a"].min() >= 1.0 and post["a"].max() <= 2.0
    assert np.mean(post["b"] < 1.0) == pytest.approx(0.5, abs=0.04)
    assert np.median(post["c"]) == pytest.approx(5.0, rel=0.05)
    assert np.std(np.log(post["c"])) == pytest.approx(math.log(2.0), rel=0.06)
    assert post.log_evidence == pytest.approx(0.0, abs=1e-12)
    for wrong in (lambda: Uniform(2.0, 1.0), lambda: LogUniform(0.0, 1.0),
                  lambda: Normal(0.0, -1.0), lambda: LogNormal(1.0, 1.0)):  # fmt: skip
        with pytest.raises(ValueError):
            wrong()


def test_brick_law_from_its_own_test():
    """A viscoplastic law found again from a tension made with it and 1 % of noise: the true
    values within the posterior, whose best sample is as good as the least squares."""
    law = Behaviour.chain(
        Isotropic(200e3, 0.3),
        [Mechanism(200.0, flow=Norton(150.0, 6.0), isotropic=[Voce(120.0, 40.0)])],
    )
    test = tension(strain=0.05, rate=1e-3, points=12)
    stress = test.run(law).stress[:, 0]
    errors = 0.01 * stress.max() * np.random.default_rng(5).normal(size=len(stress))
    tests = [test.with_measured(stress + errors)]
    truth = {"R0": 200.0, "Q1": 120.0}
    post = infer_behaviour(law, tests, free=list(truth), particles=50, runs=1, moves=4, seed=6)
    fit = calibrate(law, tests, free=list(truth))
    for name, value in truth.items():
        low, high = post.quantile([0.005, 0.995])[name]
        assert low < value < high, name
        assert abs(post.best()[name] - fit.values[name]) < 3.0 * post.std()[name], name
    assert 0.004 < post.mean()["noise"] < 0.04


#: The tests of sintered PA12 along its layers' normal of the Bayesian inference of Wu et al.
#: (2023): the sign of the loading, its strain rate (1/s), the strains and the mean stresses
#: (MPa) of the points; then the relaxation held after 5.732 s at 1.57 %, its times (s) and
#: stresses. Data of the paper on Zenodo, doi:10.5281/zenodo.7792804, CC BY 4.0
PA12_TESTS = [
    (1, 7.37e-4, (0.005, 0.0135, 0.022), (8.6013, 21.3352, 30.8131)),
    (1, 7.37e-3, (0.005, 0.0135, 0.022), (9.1486, 23.1031, 34.256)),
    (1, 7.37e-2, (0.005, 0.0135, 0.022), (9.6504, 24.5787, 36.637)),
    (-1, 2.78e-3, (0.005, 0.0175, 0.03), (8.0124, 27.8354, 45.0702)),
    (-1, 2.78e-2, (0.005, 0.0175, 0.03), (7.9983, 28.0051, 46.2163)),
    (-1, 2.78e-1, (0.005, 0.0175, 0.03), (7.72, 27.0186, 45.8044)),
    (-1, 1.0, (0.005, 0.0175, 0.03), (8.5074, 29.6606, 49.7776)),
    (-1, 10.0, (0.005, 0.0175, 0.03), (8.2274, 32.6625, 53.8219)),
    (-1, 379.0, (0.012, 0.03), (37.6353, 73.4091)),
    (-1, 639.0, (0.012, 0.03), (41.7498, 75.7278)),
    (-1, 752.0, (0.012, 0.03), (54.8262, 82.6349)),
    (-1, 894.0, (0.012, 0.03), (52.9446, 83.012)),
    (-1, 166.0, (0.012, 0.03), (31.5043, 67.7394)),
    (0, 0.0157 / 5.732, (30.0, 374.0, 718.0, 1062.0, 1406.0, 1750.0),
     (23.7474, 22.2181, 21.75, 21.4405, 21.2318, 21.038)),
]  # fmt: skip
#: Six states of the published Markov chain: E, nu, the decimal logarithms of K1, G1, ... K8,
#: G8 (MPa) and of the times of the bulk and shear branches (s), the noise; and the natural
#: logarithm of the likelihood stored with each
PA12_CHAIN = [
    (1353.952, 0.271367, 0.4160863, 0.8970186, 2.404679, 1.279845, 4.171874, -0.6454798,
     -0.9901502, 1.042661, 1.481228, -0.6409536, 2.60999, 0.8291188, 0.2532252, 2.970951,
     4.432483, 1.702002, 2.744932, 1.168854, 0.08516183, -98.96034),
    (1320.138, 0.2952069, 1.98601, 1.642454, 3.88601, -0.3338821, -0.1538996, 1.20961,
     -0.2110413, -0.2503996, -0.8058751, 1.415195, 0.3347917, 1.813385, 1.962412, 3.345696,
     0.9834377, 1.166389, 2.22318, 0.7385638, 0.07934119, -92.55712),
    (1361.472, 0.3165286, 0.05874121, 0.824169, 3.502026, 1.346872, 3.803532, 1.285127,
     2.177693, -0.6880864, 1.461979, 1.886425, 0.7778395, 0.2931417, 3.477376, 3.42935,
     -0.008957084, 1.059291, 2.028693, 0.5952434, 0.06569197, -93.77583),
    (1353.444, 0.3046103, 3.906469, 1.513941, -0.03136694, -0.7145206, 1.938119, 0.5551585,
     3.438845, -0.1011474, 2.805677, 1.961323, -0.2115576, -0.6151762, 3.917297, 3.461053,
     -0.591689, -0.5229184, 1.345252, 0.6065008, 0.06542908, -90.79667),
    (1311.242, 0.3408633, 4.218575, 1.515641, 0.9998883, 1.031745, 4.234495, 0.5001055,
     2.656678, 0.2054728, 2.112413, -0.5059221, 1.421995, 0.1807157, 2.779086, 1.457806,
     4.11172, 3.677566, 1.68484, 1.451897, 0.07090948, -95.00173),
    (1385.986, 0.3001369, 3.687497, 0.924352, 1.729036, -0.6077472, 1.353715, 0.7465968,
     -0.6405957, -0.3342013, 2.735822, 2.154712, 3.458153, 1.774022, -0.6327777, 3.295292,
     2.080721, 2.797352, 1.098298, 0.7544006, 0.0987051, -101.21775),
]  # fmt: skip


def _pa12(state):
    """The predictions of the points of :data:`PA12_TESTS` by a state of the chain, with the
    steps of the authors: 60 to a strain 2 % beyond the last point, 150 for the relaxation;
    their six points of relaxation counted twice, as their likelihood does."""
    k, g = 10.0 ** np.array(state[2:18:2]), 10.0 ** np.array(state[3:18:2])
    decades = 10.0 ** -np.arange(8.0)
    law = Thermoplastic(state[0], state[1], convolution="midpoint",
                        bulk=np.stack([k, 10.0 ** state[18] * decades], axis=1).tolist(),
                        shear=np.stack([g, 10.0 ** state[19] * decades], axis=1).tolist(),
                        )  # fmt: skip
    out = []
    for sign, rate, at, _ in PA12_TESTS:
        if sign:
            u = np.linspace(0.0, 1.02 * at[-1], 61)
            strain, times = sign * u, u / rate
        else:
            u = times = np.linspace(0.0, 1785.0, 151)
            strain = -np.minimum(times * rate, 0.0157)
        out.append(np.interp(at, u, np.abs(law.uniaxial(strain, times).stress)))
    return np.concatenate([*out, out[-1]])


def test_published_likelihoods_of_pa12():
    """The likelihood of the published chain of sintered PA12, 21 parameters: with the model
    and the errors of this module, equal on its states to the values stored with them, but for
    the factor that they leave out."""
    data = np.concatenate([np.array(t[3]) for t in PA12_TESTS])
    data = np.concatenate([data, data[-6:]])
    gaps = [float(gaussian(_pa12(s), data, s[20], data)[0]) - s[21] for s in PA12_CHAIN]
    assert np.ptp(gaps) < 2e-3


def test_refusals():
    model = lambda x: np.array([x["a"], x["a"]])  # noqa: E731
    with pytest.raises(ValueError, match="positive scales"):
        infer(model, [0.0, 1.0], {"a": Uniform(0, 1)})
    with pytest.raises(ValueError, match="the model gives"):
        infer(model, [1.0, 1.0, 1.0], {"a": Uniform(0, 1)}, particles=20, runs=1)
    with pytest.raises(ValueError, match="fails on every draw"):
        infer(lambda x: np.full(2, np.nan), [1.0, 1.0], {"a": Uniform(0, 1)}, particles=20)
    with pytest.raises(ValueError, match="no parameter"):
        infer_behaviour(
            Behaviour.chain(Isotropic(1.0, 0.3), []),
            [tension(measured=np.ones(61))],
            {"zz": Uniform(0, 1)},
        )
