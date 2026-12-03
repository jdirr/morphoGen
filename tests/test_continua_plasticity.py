"""Generalized continuum crystal plasticity (morphogen.continua.plasticity and .laminate):
the consistent tangents of the slip update, the homogeneous shear of a crystal, the
closed forms of the periodic laminate in single slip against the values of Cordero et al.
(2010; their Cosserat and microcurl models, signs corrected) and their size effects, and the
finite elements of the laminate against the closed forms."""

import numpy as np
import pytest

from morphogen.continua import CauchyElasticity, CosseratElasticity
from morphogen.continua.laminate import (
    cosserat_laminate,
    gradient_plasticity_hardening,
    micromorphic_laminate,
    size_effect,
)
from morphogen.continua.meshes import graded, tensor_mesh
from morphogen.continua.plasticity import PlasticProblem, SlipCrystal, _slip_tensors, slip_update
from morphogen.mesh.triangles import rectangle_mesh

MU, MU_C, TAU_C = 35000.0, 1e6, 40.0
L, FS = 1e-3, 0.7  # a period of 1 µm (mm), 70 % of soft channel
S, H = FS * L, (1 - FS) * L


@pytest.mark.parametrize("kind", ["cauchy", "cosserat"])
def test_slip_update_tangents(kind):
    rng = np.random.default_rng(0)
    if kind == "cosserat":
        c = CosseratElasticity(2.0, 1.0, 0.5, 0.0, 0.1, 0.1).matrix[:9, :9]
        p = _slip_tensors((0.3, 1.2), 0.0)
    else:
        c = CauchyElasticity.isotropic(2.0, 1.0).matrix
        p = _slip_tensors((0.3, 1.2), 0.0)
        p = 0.5 * (p + p.reshape(2, 3, 3).transpose(0, 2, 1).reshape(2, 9))
    n = 6
    eps = rng.normal(scale=0.05, size=(n, 9))
    eps[:, [2, 5, 6, 7, 8]] = 0.0
    if kind == "cauchy":
        eps = 0.5 * (eps + eps.reshape(n, 3, 3).transpose(0, 2, 1).reshape(n, 9))
    g0 = rng.normal(scale=0.01, size=(n, 2))
    p0 = np.abs(g0).sum(axis=1)
    chi = rng.normal(scale=0.01, size=n)
    args = dict(dt=0.5, tau_c=0.02, hardening=0.1, viscosity=0.01, exponent=5.0, h_chi=0.3)
    cc, pp = np.broadcast_to(c, (n, 9, 9)), np.broadcast_to(p, (n, 2, 9))
    _, gam, _, tan, _, ddc = slip_update(cc, pp, eps, g0, p0, chi=chi, **args)
    assert np.any(gam != g0)
    num = np.zeros((n, 9, 9))
    step = 1e-7
    for a in range(9):
        de = np.zeros(9)
        de[a] = step
        up = slip_update(cc, pp, eps + de, g0, p0, chi=chi, **args)[0]
        down = slip_update(cc, pp, eps - de, g0, p0, chi=chi, **args)[0]
        num[:, :, a] = (up - down) / (2 * step)
    assert np.abs(num - tan).max() < 1e-8 * np.abs(tan).max()
    up = slip_update(cc, pp, eps, g0, p0, chi=chi + step, **args)[1]
    down = slip_update(cc, pp, eps, g0, p0, chi=chi - step, **args)[1]
    assert np.abs((up - down) / (2 * step) - ddc).max() < 1e-7


@pytest.mark.parametrize("kind", ["cauchy", "cosserat", "scalar"])
def test_homogeneous_shear_of_a_crystal(kind):
    """A periodic cell in simple shear along its slip system: the stress saturates at the
    critical resolved shear stress plus Norton's overstress, the slip takes the rest."""
    if kind == "cosserat":
        law = SlipCrystal(CosseratElasticity(2.0, 1.0, 0.5, 0.0, 0.01, 0.01), (0.0,), 0.01,
                          viscosity=1e-4, exponent=10.0)  # fmt: skip
    else:
        law = SlipCrystal(CauchyElasticity.isotropic(2.0, 1.0), (0.0,), 0.01, viscosity=1e-4,
                          exponent=10.0, h_chi=1.0 if kind == "scalar" else 0.0,
                          a_chi=1e-3 if kind == "scalar" else 0.0)  # fmt: skip
    p = PlasticProblem(rectangle_mesh((0, 0), (1, 1), (3, 3), order=2, periodic=True), law)
    y = p.mesh.nodes[:, 1] - 0.5
    macro = p.space.vector(displacement=np.column_stack([y, np.zeros_like(y)]))
    path = p.run(np.linspace(0.005, 0.05, 10), macro=macro, periodic=(0, 1))
    assert np.isclose(path.means[-1]["stress"][0, 1], 0.01 + 1e-4, rtol=1e-6)
    assert np.isclose(path.means[-1]["p"], 0.05 - 0.0101, rtol=1e-6)
    assert path.iterations[1:].max() <= 4


@pytest.mark.parametrize("beta_h, expected", [
    (1e-5, (0.00865, -0.00818, -0.00935, 45.50)),
    (1e-7, (0.00619, -0.00300, -0.00939, 43.00)),
    (1e-11, (0.00328, 0.00310, -0.00943, 40.06)),
])  # fmt: skip
def test_cosserat_laminate_reproduces_cordero_et_al(beta_h, expected):
    """Their figure 3 (μ = 35 000 MPa, μ_c = 10⁶ MPa, τ_c = 40 MPa, f_s = 0.7, l = 1 µm, β_s
    = 10⁻⁵ MPa mm², γ̄ = 0.01): the microrotation at the centre, at the interface, in the
    hard layer, and the macroscopic stress."""
    sol = cosserat_laminate(0.01, S, H, TAU_C, MU, MU_C, 1e-5, beta_h)
    phi = sol.field([0.0, S / 2, L / 2])
    assert np.allclose(phi, expected[:3], atol=6e-5)
    assert np.isclose(sol.stress, expected[3], atol=0.02)
    assert np.isclose((sol.stress - TAU_C) / sol.mean_slip, sol.hardening, rtol=1e-9)


def test_microcurl_laminate_and_size_effects():
    hc = 4 * MU * MU_C / (MU + MU_C)
    micro = micromorphic_laminate(0.01, S, H, TAU_C, MU, hc, 2e-5, 2e-5)
    cos = cosserat_laminate(0.01, S, H, TAU_C, MU, MU_C, 1e-5, 1e-5)
    assert np.isclose(micro.hardening, cos.hardening, rtol=1e-12)  # A = 2β, H_χ = 4μμ_c/(μ+μ_c)
    assert np.isclose((micro.stress - TAU_C) / micro.mean_slip, micro.hardening, rtol=1e-9)
    # their table 3 at l = 1 µm: H = 6393 MPa, Σ(γ̄ = 0.01) = 87.9 MPa
    t3 = micromorphic_laminate(0.01, S, H, TAU_C, MU, 133829.0, 2e-2, 2e-5)
    assert np.isclose(t3.hardening, 6393.0, rtol=1e-3) and np.isclose(t3.stress, 87.9, atol=0.05)
    # the transition length and the exponent of the size effect (their section 5)
    ls = np.logspace(-6, 0, 600)
    _, lc, n = size_effect(
        lambda v: (
            micromorphic_laminate(
                0.01, FS * v, (1 - FS) * v, TAU_C, MU, 133829.0, 2e-2, 2e-5
            ).hardening
        ),
        ls,
        tau_c=TAU_C,
    )
    assert np.isclose(lc, 2.20e-4, rtol=0.02) and np.isclose(n, -0.465, atol=0.01)
    # small periods: H tends to (1 - f_s)/f_s H_χ (microcurl), bounded for Cosserat
    tiny = 1e-9
    s_t, h_t = FS * tiny, (1 - FS) * tiny
    micro_t = micromorphic_laminate(0.01, s_t, h_t, TAU_C, MU, 1e5, 2e-2, 2e-5)
    assert np.isclose(micro_t.hardening, 0.3 / 0.7 * 1e5, rtol=1e-3)
    cos_t = cosserat_laminate(0.01, s_t, h_t, TAU_C, MU, MU_C, 1e-2, 1e-5)
    assert np.isclose(cos_t.hardening, 0.3 / 0.7 * 4 * MU * MU_C / (MU + MU_C), rtol=1e-3)
    # large coupling: gradient plasticity, 12 A / (f_s³ l²)
    big = micromorphic_laminate(0.01, S, H, TAU_C, MU, 1e14, 2e-5, 2e-5)
    assert np.isclose(big.hardening, gradient_plasticity_hardening(2e-5, S, H), rtol=1e-3)


def _strip(n_soft=20, n_hard=20, ratio=0.8):
    soft = np.linspace(-S / 2, S / 2, n_soft + 1)
    half = graded(S / 2, L / 2, n_hard, 1 / ratio)
    xs = np.unique(np.round(np.concatenate([-half[::-1], soft, half]), 15))
    return tensor_mesh(xs, [0.0, L / 50], lambda c: (np.abs(c[:, 0]) > S / 2).astype(int))


@pytest.mark.parametrize("kind", ["cosserat", "micromorphic"])
def test_laminate_finite_elements_match_the_closed_forms(kind):
    """The strip of the laminate (periodic, graded towards the interfaces in the hard
    layers), sheared to γ̄ = 0.01 by the viscoplastic crystal (a small overstress): the
    macroscopic stress, the mean slip and the microrotation (micromorphic variable) at the
    centre of the channel of the closed forms."""
    if kind == "cosserat":
        law = CosseratElasticity(2 * MU, MU, MU_C, 0.0, 1e-5, 1e-5)
        soft = SlipCrystal(law, (0.0,), TAU_C, viscosity=0.04, exponent=20.0)
        hard = SlipCrystal(law)
        ref = cosserat_laminate(0.01, S, H, TAU_C, MU, MU_C, 1e-5, 1e-5)
    else:
        hc = 4 * MU * MU_C / (MU + MU_C)
        law = CauchyElasticity.isotropic(2 * MU, MU)
        soft = SlipCrystal(law, (0.0,), TAU_C, viscosity=0.04, exponent=20.0, h_chi=hc, a_chi=2e-5)
        hard = SlipCrystal(law, h_chi=hc, a_chi=2e-5)
        ref = micromorphic_laminate(0.01, S, H, TAU_C, MU, hc, 2e-5, 2e-5)
    p = PlasticProblem(_strip(), {0: soft, 1: hard})
    y = p.mesh.nodes[:, 1] - L / 100
    macro = p.space.vector(displacement=np.column_stack([y, np.zeros_like(y)]))
    path = p.run(np.linspace(0.0005, 0.01, 20), macro=macro, periodic=(0, 1))
    stress = path.means[-1]["stress"]
    sigma = stress[1, 0] if kind == "cosserat" else stress[0, 1]
    assert np.isclose(sigma, ref.stress, rtol=2e-3)  # Norton's overstress: about 0.05 MPa
    assert np.isclose(path.means[-1]["p"], ref.mean_slip, rtol=5e-3)
    x = p.mesh.nodes
    centre = np.flatnonzero(p.space.corner & (np.abs(x[:, 1]) < 1e-15))
    centre = centre[np.argmin(np.abs(x[centre, 0]))]
    assert np.isclose(p.space.generalized(path.values)[centre, 0], ref.field(0.0), rtol=1e-2)
