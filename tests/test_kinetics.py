"""The reaction–diffusion systems of Jeulin (2021, §16.4): their Turing conditions against
the dispersion relations, the states their realizations settle in, and their wavelength."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.automata.kinetics import KINETICS, dispersion, integrate, turing
from morphogen.models import ReactionDiffusionModel


def test_turing_conditions_of_the_brusselator_and_maginu():
    """Brusselator: Turing-unstable for ``β > (1 + α √(D₁/D₂))²`` (3.287 at ``α = 2.3``,
    ``D₂/D₁ = 8``), uniformly unstable (Hopf) for ``β > 1 + α²``, its fastest wavelength
    near ``2π (D₁ D₂)^(1/4) / √α`` at the onset; Maginu: Turing-unstable for ``√(D₁/D₂) <=
    (1 - √(1 - k)) √c / k`` (0.510 at ``k = 0.9``, ``c = 0.45``)."""
    b = KINETICS["brusselator"]
    onset = (1.0 + 2.3 * math.sqrt(1.0 / 8.0)) ** 2
    assert turing(b, (2.3, onset + 0.05), (1.0, 8.0))[0]
    assert not turing(b, (2.3, onset - 0.05), (1.0, 8.0))[0]
    assert not turing(b, (2.3, 1.0 + 2.3**2 + 0.1), (1.0, 8.0))[0]  # oscillating
    assert dispersion(b, (2.3, 6.4), (1.0, 8.0), np.array([0.0]))[0] > 0.0
    wavelength = turing(b, (2.3, onset + 0.01), (1.0, 8.0))[1]
    assert wavelength == pytest.approx(2.0 * math.pi * 8.0**0.25 / math.sqrt(2.3), rel=0.03)
    m = KINETICS["maginu"]
    bound = (1.0 - math.sqrt(0.1)) * math.sqrt(0.45) / 0.9
    for ratio in (5.0, 6.0, 1.0 / bound**2 + 0.5):
        assert turing(m, (0.9, 0.45), (1.0, ratio))[0]
    for ratio in (2.0, 3.0, 1.0 / bound**2 - 0.3):
        assert not turing(m, (0.9, 0.45), (1.0, ratio))[0]


def test_realizations_settle_in_their_states():
    """Schlögl: the cells gather at the two stable roots of its cubic; complex
    Ginzburg–Landau: ``|Z|`` below ``√(α/β)``, the modulus of the uniform oscillation, and near
    it away from the cores of the spirals (their waves of wavenumber ``q`` have ``|Z|² = (α -
    D q²)/β``); Brusselator:
    the wavelength of its spots that of the fastest growing mode; the membrane model
    stays bounded."""
    rng = np.random.default_rng(1)
    s = KINETICS["schlogl"]
    z = integrate(s, (96, 96, 1), rng, steps=4000)[0]
    roots = np.sort(np.roots([-0.030625, 0.07125, -0.039, 0.002]).real)
    near = (np.abs(z - roots[0]) < 0.05) | (np.abs(z - roots[2]) < 0.05)
    assert near.mean() > 0.6 and (z > 1.45).any() and (z < 0.1).any()
    g = KINETICS["ginzburg_landau"]
    z = integrate(g, (64, 64, 1), rng, steps=3000)
    modulus = np.hypot(z[0], z[1])
    assert modulus.max() <= 1.02 and np.median(modulus) > 0.85  # (the Euler step overshoots)
    b = KINETICS["brusselator"]
    z = integrate(b, (128, 128, 1), rng, steps=6000)[0]
    power = np.abs(np.fft.fft2(z[..., 0] - z.mean())) ** 2
    k = 2.0 * math.pi * np.hypot(*np.meshgrid(np.fft.fftfreq(128), np.fft.fftfreq(128),
                                              indexing="ij"))  # fmt: skip
    bins = np.linspace(0.0, math.pi, 65)
    radial = np.histogram(k, bins, weights=power)[0] / np.maximum(np.histogram(k, bins)[0], 1)
    peak = 0.5 * (bins[np.argmax(radial)] + bins[np.argmax(radial) + 1])
    assert 2.0 * math.pi / peak == pytest.approx(turing(b, b.coefficients, b.diffusion)[1],
                                                 rel=0.25)  # fmt: skip
    z = integrate(KINETICS["membrane"], (48, 48, 1), rng, steps=3000)
    assert np.all(np.isfinite(z)) and np.abs(z).max() < 5.0


def test_walgraef_keeps_its_total_and_grows_its_band():
    """Walgraef (16.21): ``Z₁ + Z₂`` kept to round-off by the reaction and the diffusion;
    Turing-unstable for ``1 < Z₁/Z₂ < D₂/D₁`` (``Z₁ Z₂ = α/β`` on ``Z₁ + Z₂ = m``), not
    beyond; the early pattern at the wavelength of the fastest growing mode."""
    w = KINETICS["walgraef"]
    z0 = w.homogeneous(w.coefficients)
    assert z0 == pytest.approx([2.0, 0.5]) and z0[0] * z0[1] == pytest.approx(1.0)
    unstable, wavelength = turing(w, w.coefficients, w.diffusion)
    assert unstable and wavelength == pytest.approx(13.06, rel=0.01)
    assert not turing(w, w.coefficients, (1.0, 3.0))[0]  # D2/D1 below Z1/Z2 = 4
    rng = np.random.default_rng(1)
    z = integrate(w, (128, 128, 1), rng, steps=300)
    assert (z[0] + z[1]).mean() == pytest.approx(2.5, abs=0.01)
    power = np.abs(np.fft.fft2(z[0][..., 0] - z[0].mean())) ** 2
    k = 2.0 * math.pi * np.hypot(*np.meshgrid(np.fft.fftfreq(128), np.fft.fftfreq(128),
                                              indexing="ij"))  # fmt: skip
    bins = np.linspace(0.0, math.pi, 65)
    radial = np.histogram(k, bins, weights=power)[0] / np.maximum(np.histogram(k, bins)[0], 1)
    peak = 0.5 * (bins[np.argmax(radial)] + bins[np.argmax(radial) + 1])
    assert 2.0 * math.pi / peak == pytest.approx(wavelength, rel=0.25)
    with pytest.raises(ValueError, match="mass"):
        w.homogeneous((1.0, 1.0, 1.5))


def test_the_model_takes_the_kinetics():
    domain = mg.Domain((16.0, 16.0, 0.5), periodic=True)
    for kinetics in KINETICS:
        m = ReactionDiffusionModel(kinetics=kinetics, steps=300, cell_size=0.5, dimension=2)
        micro = m.generate(domain, seed=2)
        assert micro.attributes["kinetics"] == kinetics
        assert set(np.unique(micro.voxelize(shape=(32, 32, 1)).data)) <= {0, 1}
    m = ReactionDiffusionModel(kinetics="maginu", volume_fraction=0.3, steps=600, cell_size=0.5,
                               dimension=2)  # fmt: skip
    img = m.generate(domain, seed=3).voxelize(shape=(32, 32, 1)).data
    assert img.mean() == pytest.approx(0.3, abs=0.03)
    assert m.theory()["turing_unstable"] == 1.0
    assert ReactionDiffusionModel(kinetics="schlogl").theory()["stable_high"] == pytest.approx(
        1.5138, abs=1e-3)  # fmt: skip
    with pytest.raises(ValueError, match="kinetics"):
        ReactionDiffusionModel(kinetics="lotka")
    with pytest.raises(ValueError, match="square"):
        ReactionDiffusionModel(kinetics="maginu", lattice="hexagonal", dimension=2)
    with pytest.raises(ValueError, match="coefficients"):
        ReactionDiffusionModel(kinetics="brusselator", coefficients=(1.0,))
    with pytest.raises(ValueError, match="other kinetics"):
        ReactionDiffusionModel(coefficients=(1.0, 2.0))
